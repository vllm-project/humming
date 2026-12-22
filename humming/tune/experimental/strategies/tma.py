import math
from collections.abc import Iterator
from typing import Any, ClassVar

from humming import dtypes
from humming.config import GemmType
from humming.config.mma import get_mma_b_dtype
from humming.tune.candidate import TuningProblem
from humming.tune.experimental.strategies.base import BaseMmaStrategy
from humming.utils.math import round_up


class TmaMmaStrategy(BaseMmaStrategy):
    """Shared TMA + WarpSpec + Multicast MMA base for Hopper (SM90) and Blackwell (SM10x)."""

    evict_l2_ratio: ClassVar[float] = 0.30
    guard_dp_sm_saturated: ClassVar[bool] = True
    update_unroll_on_schedule: ClassVar[bool] = True

    use_multicast: ClassVar[bool] = True
    allow_bm8_int8: ClassVar[bool] = False
    plain_stage_cap: ClassVar[int] = 6
    ws_stage_cap: ClassVar[int] = 8
    ws_reuse_order: ClassVar[tuple[str, ...]] = ("none", "last_stage", "all_stages")

    @classmethod
    def _has_supported_dtypes_and_scales(cls, problem: TuningProblem) -> bool:
        layer = problem.layer_config
        if layer.use_packed_k_layout or layer.use_block_scaled_mma:
            return False

        is_a16 = layer.a_dtype in (dtypes.float16, dtypes.bfloat16) and layer.b_dtype.num_bits <= 8
        if is_a16:
            if layer.is_group_input_scale:
                return False
            if layer.weight_scale_group_size and layer.weight_scale_group_size < 16:
                return False
            if layer.is_block_weight_scale:
                return (
                    not layer.has_zero_point
                    and layer.weight_scale_group_size_n >= 64
                    and layer.bs_dtype == dtypes.float32
                )
            return True

        if layer.has_zero_point and layer.is_fp_zero_point:
            return False

        is_int4 = layer.a_dtype == dtypes.int4
        is_fp8 = layer.a_dtype in (dtypes.float8e4m3, dtypes.float8e5m2)
        if is_int4 or is_fp8:
            if is_int4:
                is_valid_b_sign = (
                    layer.b_dtype == dtypes.int4
                    if layer.b_dtype.num_bits == 4
                    else not layer.b_dtype.is_signed
                )
                is_valid_b = layer.b_dtype.is_integer_type and layer.b_dtype.num_bits <= 4 and is_valid_b_sign
                min_group = 64
            else:
                mma_b = get_mma_b_dtype(
                    layer.a_dtype, layer.b_dtype, layer.has_zero_point, problem.device.sm_version
                )
                is_valid_b = (
                    layer.b_dtype.num_bits <= 8
                    and mma_b != dtypes.float8e3m4
                    and not (layer.use_raw_weight and layer.a_dtype.num_bits != layer.b_dtype.num_bits)
                    and cls._is_supported_fp_int_weight(problem)
                    and not (layer.b_dtype.is_floating_point_type and not layer.b_dtype.is_signed)
                )
                min_group = 32
            if not is_valid_b:
                return False
            has_invalid_group = (
                bool(layer.input_scale_group_size) and layer.input_scale_group_size < min_group
            ) or (bool(layer.weight_scale_group_size) and layer.weight_scale_group_size < min_group)
            if has_invalid_group:
                return False
            if layer.is_block_weight_scale:
                has_matching_gs = (
                    not layer.is_group_input_scale
                    or layer.input_scale_group_size == layer.weight_scale_group_size
                )
                return not layer.has_zero_point and layer.weight_scale_group_size_n >= 64 and has_matching_gs
            has_non_fused_group_weight = layer.is_group_weight_scale and not (
                is_fp8 and layer.use_fused_e8m0_scale
            )
            return layer.shape_n >= 64 or not has_non_fused_group_weight

        is_int8 = layer.a_dtype == dtypes.int8 and layer.b_dtype.num_bits <= 8
        if not is_int8:
            return False
        has_valid_b_fp = (
            not layer.b_dtype.is_floating_point_type
            or layer.b_dtype.exponent_bits == 0
            or bool(layer.use_fused_e8m0_scale)
        )
        if not has_valid_b_fp:
            return False
        if layer.b_dtype.is_integer_type and layer.b_dtype.num_bits < 8 and layer.b_dtype.is_signed:
            return False
        has_invalid_input_group = bool(layer.input_scale_group_size) and layer.input_scale_group_size < 32
        has_invalid_weight_group = (
            not layer.use_fused_e8m0_scale
            and bool(layer.weight_scale_group_size)
            and layer.weight_scale_group_size < 32
        )
        if has_invalid_input_group or has_invalid_weight_group:
            return False
        if layer.is_block_weight_scale:
            has_matching_gs = (
                not layer.is_group_input_scale
                or layer.input_scale_group_size == layer.weight_scale_group_size
            )
            return not layer.has_zero_point and layer.weight_scale_group_size_n >= 64 and has_matching_gs
        has_non_fused_group_weight = layer.is_group_weight_scale and not layer.use_fused_e8m0_scale
        return layer.shape_n >= 64 or not has_non_fused_group_weight

    @classmethod
    def _has_supported_accum(cls, problem: TuningProblem) -> bool:
        return cls._has_supported_f16_accum(problem)

    def _min_block_m(self, problem: TuningProblem) -> int:
        a_dtype = problem.layer_config.a_dtype
        if a_dtype.is_floating_point_type and a_dtype.num_bits < 16:
            return 16
        is_int8 = a_dtype == dtypes.int8
        return 8 if (not is_int8 or self.allow_bm8_int8) else 16

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_supported_device_match(problem)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
        )

    def propose(self, problem: TuningProblem) -> Iterator[dict[str, Any]]:
        if not self.is_applicable(problem):
            return
        yield from self._propose_candidates(problem, batch_invariant=problem.use_batch_invariant)

    def _fits_config(self, problem: TuningProblem, config: dict[str, Any]) -> bool:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        block, warp = config["block_shape"], config["warp_shape"]
        if problem.use_batch_invariant:
            if config.get("use_stream_k", False) or warp[2] != block[2]:
                return False
            if not self._is_bi_partial_accum_depth_valid(problem, block[2]):
                return False
        if any(b % w != 0 for b, w in zip(block, warp, strict=True)):
            return False
        if layer.shape_n % 64 != 0:
            return False

        if not self._is_depth_aligned_to_scales(problem, block[2]):
            return False
        has_group_weight = layer.is_group_weight_scale and not layer.use_fused_e8m0_scale
        if layer.a_dtype.num_bits < 16 and has_group_weight and block[1] < 64:
            return False

        k_scale = self._k_scale(problem)
        min_warp_n = 32 if layer.a_dtype.num_bits == 16 else 16
        min_warp_m = 16 if (layer.a_dtype.is_floating_point_type and layer.a_dtype.num_bits < 16) else 8
        if warp[0] % min_warp_m != 0 or warp[1] < min_warp_n or warp[1] > 64 or warp[2] < 32 * k_scale:
            return False
        if self._uses_forbidden_indexed_tma(problem, config):
            return False
        if problem.gemm_type != GemmType.DENSE and block[0] + 4 > 256 and config.get("use_tma_as", False):
            return False
        if config["num_stages"] < 2:
            return False
        if not self._fits_multicast_config(problem, config, allow_multicast=True):
            return False

        accum_div = 64 if problem.use_f16_accum else 32
        accum_regs = ((warp[0] * warp[1]) // accum_div) * (2 if self._has_partial_accum(problem) else 1)
        if accum_regs > 128:
            return False
        if not config.get("use_warp_spec", False) and block[0] >= 64 and block[2] >= 256:
            return False
        if (
            not config.get("use_warp_spec", False)
            and self._has_partial_accum(problem)
            and (warp[2] >= 512 or (accum_regs >= 128 and warp[2] >= 256))
        ):
            return False

        return self._fits_tuning_resources(problem, config)

    def _stage_unroll_for_config(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        num_stages: int,
        use_stream_k: bool,
    ) -> tuple[int, int]:
        if config.get("use_warp_spec", False):
            return (1, 1)
        if num_stages >= 5:
            return (1, 1)
        if self._has_partial_accum(problem) and config["block_shape"][2] >= 256:
            return (1, 1)
        return (num_stages, num_stages)

    def _make_plain_tile(
        self,
        problem: TuningProblem,
        *,
        bm: int,
        bn: int,
        bk: int,
        wm: int,
        wn: int,
        wk: int,
        ctas: int,
        use_tma: bool = False,
        tile_cache: dict[tuple, dict[str, Any] | None],
    ) -> dict[str, Any] | None:
        cache_key = ("plain", bm, bn, bk, wm, wn, wk, ctas, use_tma)
        if cache_key in tile_cache:
            return tile_cache[cache_key]

        layer = problem.layer_config
        if layer.shape_n % 64 != 0:
            tile_cache[cache_key] = None
            return None
        if bm % wm != 0 or bn % wn != 0 or bk % wk != 0:
            tile_cache[cache_key] = None
            return None

        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(self.plain_stage_cap, k_iters))
        tma_fields: dict[str, Any] = {}
        is_indexed = problem.gemm_type == GemmType.INDEXED
        if use_tma:
            tma_fields = {"use_tma": True, "use_tma_c": False, "smem_reuse_mode": "all_stages"}
            if is_indexed:
                tma_fields["use_tma_a"] = False
            if layer.is_group_input_scale:
                tma_fields["use_tma_as"] = self._can_use_tma_as(problem, bm)

        for num_stages in range(top_stages, 1, -1):
            candidate = {
                "mma_type": "mma",
                "block_shape": (bm, bn, bk),
                "warp_shape": (wm, wn, wk),
                "num_ctas_per_sm": ctas,
                "num_stages": num_stages,
                "output_chunk_rows": 0,
                "evict_weights_first": False,
                "raster_group_m": 1,
                "producer_stage_unroll": num_stages,
                "consumer_stage_unroll": num_stages,
            } | tma_fields
            if self._fits_config(problem, candidate):
                template = candidate | {"raster_group_m": None}
                tile_cache[cache_key] = template
                return template
        tile_cache[cache_key] = None
        return None

    def _make_ws_tile(
        self,
        problem: TuningProblem,
        *,
        bm: int,
        bn: int,
        bk: int,
        wm: int,
        wn: int,
        wk: int,
        ctas: int,
        multi_cast_b: int = 1,
        tile_cache: dict[tuple, dict[str, Any] | None],
    ) -> dict[str, Any] | None:
        cache_key = ("ws", bm, bn, bk, wm, wn, wk, ctas, multi_cast_b)
        if cache_key in tile_cache:
            return tile_cache[cache_key]

        layer = problem.layer_config
        if layer.shape_n % 64 != 0:
            tile_cache[cache_key] = None
            return None
        if bm % wm != 0 or bn % wn != 0 or bk % wk != 0:
            tile_cache[cache_key] = None
            return None

        is_low_bit = layer.a_dtype.num_bits < 16
        is_moe = self._is_moe(problem)
        is_indexed = problem.gemm_type == GemmType.INDEXED
        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(self.ws_stage_cap, k_iters))
        if is_indexed:
            tma_c_order: tuple[bool, ...] = (False,)
        elif is_moe:
            tma_c_order = (False, True) if (wk == bk and bm >= 32) else (False,)
        else:
            tma_c_order = (True, False) if (wk == bk and bm >= 32) else (False,)
        tma_extra_fields: dict[str, Any] = (
            {"use_tma_as": self._can_use_tma_as(problem, bm)} if layer.is_group_input_scale else {}
        )
        if is_indexed:
            tma_extra_fields["use_tma_a"] = False
        producer_regs = 24 if ctas >= 2 else (40 if is_low_bit else 32)
        reuse_order = ("none", "last_stage", "all_stages") if bm >= 192 else self.ws_reuse_order
        overlap_modes = tuple(mode for mode in reuse_order if mode != "all_stages")
        min_overlap_stages = min(top_stages, 3 if bk >= 128 * self._k_scale(problem) else 4)

        def build_ws(use_tma_c: bool, num_stages: int, reuse: str, chunk: int) -> dict[str, Any] | None:
            candidate = {
                "mma_type": "mma",
                "block_shape": (bm, bn, bk),
                "warp_shape": (wm, wn, wk),
                "num_ctas_per_sm": ctas,
                "num_stages": num_stages,
                "output_chunk_rows": chunk,
                "evict_weights_first": False,
                "raster_group_m": 1,
                "producer_stage_unroll": 1,
                "consumer_stage_unroll": 1,
                "use_tma": True,
                "use_tma_c": use_tma_c,
                "use_warp_spec": True,
                "producer_registers": producer_regs,
                "smem_reuse_mode": reuse,
                "multi_cast_size_a": 1,
                "multi_cast_size_b": multi_cast_b,
            } | tma_extra_fields
            return candidate | {"raster_group_m": None} if self._fits_config(problem, candidate) else None

        for use_tma_c in tma_c_order:
            for reuse in overlap_modes:
                chunks = (0, 64) if (reuse == "none" and bm >= 128) else (0,)
                for chunk in chunks:
                    for num_stages in range(top_stages, min_overlap_stages - 1, -1):
                        fitted = build_ws(use_tma_c, num_stages, reuse, chunk)
                        if fitted is not None:
                            tile_cache[cache_key] = fitted
                            return fitted
            for reuse in ("all_stages", "last_stage", "none"):
                for num_stages in range(top_stages, 1, -1):
                    fitted = build_ws(use_tma_c, num_stages, reuse, 0)
                    if fitted is not None:
                        tile_cache[cache_key] = fitted
                        return fitted
        tile_cache[cache_key] = None
        return None

    def _pick_schedules(self, problem: TuningProblem, config: dict[str, Any]) -> tuple[bool, ...]:
        """Constructive DP vs Stream-K preference for SM90/SM10x TMA MMA (first = primary)."""
        return self._pick_tma_stream_k_schedules(problem, config)

    def _get_candidate_depths(self, problem: TuningProblem, *, batch_invariant: bool) -> list[int]:
        layer = problem.layer_config
        is_moe = self._is_moe(problem)
        eff_m = self._moe_tpe(problem) if is_moe else float(problem.shape_m)
        a_bits = layer.a_dtype.num_bits
        is_int4 = layer.a_dtype == dtypes.int4
        base_k = 32 * self._k_scale(problem)

        if is_int4:
            raw_bks: tuple[int, ...] = (
                (base_k, 2 * base_k, 4 * base_k) if eff_m <= 48 else (base_k, 2 * base_k)
            )
        elif a_bits == 16:
            if is_moe and layer.shape_k <= 1024:
                raw_bks = (base_k, 2 * base_k, 4 * base_k, 8 * base_k)
            else:
                raw_bks = (2 * base_k, 4 * base_k, 8 * base_k) if eff_m <= 256 else (2 * base_k, 4 * base_k)
        else:
            raw_bks = (
                (base_k, 2 * base_k, 4 * base_k, 8 * base_k)
                if eff_m <= 32
                else (base_k, 2 * base_k, 4 * base_k)
            )
        eff_k = max(1, layer.shape_k - layer.pad_shape_k)
        bks = [
            bk
            for bk in raw_bks
            if (layer.shape_k % bk == 0 or (eff_k >= bk and (math.ceil(eff_k / bk) * bk) / eff_k <= 1.25))
            and self._is_depth_aligned_to_scales(problem, bk)
            and (not batch_invariant or self._is_bi_partial_accum_depth_valid(problem, bk))
        ]
        if not bks and self._is_depth_aligned_to_scales(problem, base_k):
            if not batch_invariant or self._is_bi_partial_accum_depth_valid(problem, base_k):
                bks = [base_k]
        return bks

    def _align_bm(self, problem: TuningProblem, rows: int, *, min_bm: int, max_bm: int) -> int:
        if rows > 128:
            return min(max_bm, round_up(rows, 64))
        step = 16 if (rows >= 16 or min_bm >= 16) else 8
        return min(max_bm, max(min_bm, round_up(rows, step)))

    def _wave_matched_bm(
        self,
        problem: TuningProblem,
        *,
        bn: int,
        ctas: int,
        min_bm: int,
        max_bm: int,
    ) -> int:
        step = 16 if (problem.shape_m >= 16 or min_bm >= 16) else 8
        return self._wave_matched_block_m(
            problem,
            bn=bn,
            ctas=ctas,
            group_n=1,
            max_bm=max_bm,
            min_bm=min_bm,
            step=step,
            align_bm=lambda rows: self._align_bm(problem, rows, min_bm=min_bm, max_bm=max_bm),
            tc_ref_bm=32.0,
        )

    @staticmethod
    def _iter_plain_warps(
        problem: TuningProblem,
        *,
        bm: int,
        bn: int,
        bk: int,
        base_k: int,
        batch_invariant: bool,
    ) -> list[tuple[int, int, int]]:
        layer = problem.layer_config
        a_bits = layer.a_dtype.num_bits
        is_int4 = layer.a_dtype == dtypes.int4
        half_k = bk // 2
        can_split_k = not batch_invariant and half_k >= base_k
        wm_plain = 64 if bm == 128 else bm

        warps: list[tuple[int, int, int]] = []
        is_moe = BaseMmaStrategy._is_moe(problem)
        if bn == 256:
            warps.append((wm_plain, 64, bk))
            if is_int4 or (is_moe and bm <= 128):
                warps.append((bm, 32, bk))
            if is_moe and is_int4 and bm <= 64:
                warps.append((wm_plain, 16, bk))
            if is_moe and can_split_k and bm <= 80:
                warps.append((wm_plain, 64, half_k))
        elif bn == 128:
            warps.extend([(wm_plain, 32, bk), (wm_plain, 64, bk)])
            if is_moe and bm == 128:
                warps.append((128, 32, bk))
            if a_bits < 16 and bm <= 64:
                warps.append((wm_plain, 16, bk))
            if can_split_k and bm <= 32:
                warps.extend([(wm_plain, 64, half_k), (wm_plain, 32, half_k)])
                if bk >= 4 * base_k:
                    warps.append((wm_plain, 64, bk // 4))
                    if is_int4:
                        warps.append((wm_plain, 32, base_k))
        else:  # bn == 64
            warps.append((wm_plain, 32, bk))
            if a_bits < 16:
                warps.append((wm_plain, 16, bk))
            if can_split_k:
                if a_bits < 16:
                    warps.append((wm_plain, 16, half_k))
                if is_moe and is_int4 and bk >= 4 * base_k and bm <= 32:
                    warps.append((wm_plain, 16, base_k))
                if bk >= 4 * base_k and bm <= 32:
                    warps.append((wm_plain, 32, bk // 4))
                warps.extend([(wm_plain, 64, base_k), (wm_plain, 32, half_k), (wm_plain, 64, half_k)])
                if is_moe and bm == 128:
                    warps.append((128, 32, half_k))
        return list(dict.fromkeys(warps))

    @staticmethod
    def _iter_warp_spec_warps(
        problem: TuningProblem,
        *,
        bm: int,
        bn: int,
        bk: int,
        base_k: int,
        batch_invariant: bool,
    ) -> list[tuple[int, int, int]]:
        a_bits = problem.layer_config.a_dtype.num_bits
        min_warp_m = 16 if problem.layer_config.a_dtype.is_floating_point_type and a_bits < 16 else 8
        half_k = bk // 2
        can_split_k = not batch_invariant and half_k >= base_k

        warps: list[tuple[int, int, int]] = []
        if bn == 256:
            if bm >= 192:
                if bm % (2 * min_warp_m) == 0:
                    warps.append((bm // 2, 64, bk))
            elif bm == 128:
                warps.extend([(64, 64, bk), (128, 32, bk)])
            else:
                warps.extend([(bm, 32, bk), (bm, 64, bk)])
        elif bn == 128:
            if bm >= 192:
                if bm % (2 * min_warp_m) == 0:
                    warps.append((bm // 2, 32, bk))
            elif bm == 128:
                warps.extend([(128, 32, bk), (64, 32, bk)])
                if a_bits < 16:
                    warps.append((128, 16, bk))
            else:
                warps.append((bm, 32, bk))
                if a_bits < 16:
                    warps.append((bm, 16, bk))
                if can_split_k and bm <= 32 and bk >= 4 * base_k:
                    warps.append((bm, 32, half_k))
        else:  # bn == 64
            if a_bits < 16:
                warps.append((bm, 16, bk))
            elif bm >= 64 and bm % 16 == 0:
                warps.append((bm // 2, 32, bk))
        return list(dict.fromkeys(warps))

    def _pick_plain_warp(
        self,
        problem: TuningProblem,
        *,
        bm: int,
        bn: int,
        bk: int,
        base_k: int,
        batch_invariant: bool,
        split_k: bool = False,
    ) -> tuple[int, int, int]:
        layer = problem.layer_config
        a_bits = layer.a_dtype.num_bits
        wm = 64 if bm == 128 else bm
        half_k = bk // 2
        wk = half_k if (split_k and not batch_invariant and half_k >= base_k) else bk
        if bn == 256:
            wn = 64 if (wm >= 32 or wk < bk or self._is_moe(problem)) else 32
        elif bn == 128:
            is_split_k_small_m = bm <= 8 and wk < bk
            wn = 64 if is_split_k_small_m else (32 if (a_bits == 16 or bm > 32) else 64)
        else:  # bn == 64
            wn = 32 if a_bits == 16 else 16
        return (wm, wn, wk)

    def _pick_ws_warp(
        self,
        problem: TuningProblem,
        *,
        bm: int,
        bn: int,
        bk: int,
    ) -> tuple[int, int, int]:
        a_bits = problem.layer_config.a_dtype.num_bits
        min_wm = 16 if (problem.layer_config.a_dtype.is_floating_point_type and a_bits < 16) else 8
        if bn == 256:
            if bm >= 192 and bm % (2 * min_wm) == 0:
                return (bm // 2, 64, bk)
            if bm == 128:
                return (64, 64, bk)
            return (bm, 32 if bm >= 32 else 64, bk)
        if bn == 128:
            if bm >= 192 and bm % (2 * min_wm) == 0:
                return (bm // 2, 32, bk)
            if bm == 128:
                return (64, 32, bk)
            return (bm, 32 if a_bits == 16 else 16, bk)
        # bn == 64
        if a_bits < 16:
            return (bm, 16, bk)
        if bm >= 64 and bm % 16 == 0:
            return (bm // 2, 32, bk)
        return (bm, 32, bk)

    def _multi_cta_spills(self, problem: TuningProblem, tile: dict[str, Any]) -> bool:
        if tile["num_ctas_per_sm"] < 2:
            return False
        wm, wn, _ = tile["warp_shape"]
        has_partial = self._has_partial_accum(problem)
        accum_div = 64 if problem.use_f16_accum else 32
        accum_regs = ((wm * wn) // accum_div) * (2 if has_partial else 1)
        is_ws = bool(tile.get("use_warp_spec", False))
        non_accum = (36 if is_ws else 44) + (12 if has_partial else 0)
        budget = self._math_register_budget(problem, tile)
        margin = 4 if (self._is_moe(problem) and not has_partial) else 0
        return accum_regs + non_accum > budget + margin

    def _propose_candidates(
        self, problem: TuningProblem, *, batch_invariant: bool
    ) -> Iterator[dict[str, Any]]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        num_sms = device.num_sms
        is_moe = self._is_moe(problem)
        is_int4 = layer.a_dtype == dtypes.int4
        a_bits = layer.a_dtype.num_bits
        eff_n = max(1, layer.shape_n - layer.pad_shape_n)
        eff_k = max(1, layer.shape_k - layer.pad_shape_k)
        base_k = 32 * self._k_scale(problem)
        min_bm = self._min_block_m(problem)
        tile_cache = self._get_layer_tile_cache(problem)

        bks = self._get_candidate_depths(problem, batch_invariant=batch_invariant)
        if not bks:
            return
        valid_bns = self._valid_block_ns(problem, (64, 128, 256))
        if not valid_bns:
            return

        eff_m = self._moe_tpe(problem) if is_moe else float(problem.shape_m)
        if is_int4:
            max_bm = 64
        elif self._has_partial_accum(problem) and not problem.use_f16_accum:
            max_bm = 128
        elif eff_m >= 256.0 or problem.use_f16_accum:
            max_bm = 256
        else:
            max_bm = 128

        # Primary bk: wider bk (128) for Dense small-M memory-bound and SM10x deep-K MoE;
        # compact bk (64) for SM90 MoE (higher stage residency at ctas=3/4) and compute-bound large-M.
        is_tiny_l2_dense = not is_moe and eff_n <= 1024 and eff_k <= 1024
        if a_bits == 16:
            is_small_m_dense = eff_m <= 64.0 or (is_tiny_l2_dense and eff_m <= 256.0)
            want_bk128_dense = not is_moe and eff_k >= 512 and is_small_m_dense
            want_bk128_moe = is_moe and device.sm_version >= 100 and eff_m <= 64.0 and eff_k >= 1536
            want_bk = 128 if (want_bk128_dense or want_bk128_moe) else 64
        elif a_bits == 8 and is_moe and eff_m <= 8.0 and eff_k >= 1536 and 256 in bks:
            want_bk = 256
        elif a_bits == 8 and not is_moe and eff_m > 128.0 and 64 in bks:
            want_bk = 64
        else:
            want_bk = 128 if eff_k >= 512 else base_k
        primary_bk = want_bk if want_bk in bks else bks[0]
        alt_bks = [bk for bk in bks if bk != primary_bk]

        bn_64 = 64 if 64 in valid_bns else None
        bn_128 = 128 if 128 in valid_bns else None
        bn_256 = 256 if 256 in valid_bns else None

        branches: list[dict[str, Any]] = []
        seen_keys: set[tuple] = set()

        def emit_plain(
            bm: int,
            bn: int,
            bk: int,
            *,
            ctas: int = 1,
            use_tma: bool = False,
            split_k: bool = False,
            warp_override: tuple[int, int, int] | None = None,
            sk_override: bool | None = None,
            emit_alt_sk: bool = False,
        ) -> bool:
            if len(branches) >= self.max_candidates or bn not in valid_bns or bm > 128:
                return False
            bm_a = self._align_bm(problem, bm, min_bm=min_bm, max_bm=min(128, max_bm))
            wm, wn, wk = (
                self._pick_plain_warp(
                    problem,
                    bm=bm_a,
                    bn=bn,
                    bk=bk,
                    base_k=base_k,
                    batch_invariant=batch_invariant,
                    split_k=split_k,
                )
                if warp_override is None
                else warp_override
            )
            tile = self._make_plain_tile(
                problem,
                bm=bm_a,
                bn=bn,
                bk=bk,
                wm=wm,
                wn=wn,
                wk=wk,
                ctas=ctas,
                use_tma=use_tma,
                tile_cache=tile_cache,
            )
            if tile is None or self._multi_cta_spills(problem, tile):
                return False
            if batch_invariant:
                schedules: tuple[bool, ...] = (False,)
            elif sk_override is not None:
                schedules = (sk_override,)
            else:
                schedules = self._pick_schedules(problem, tile)
            if not emit_alt_sk:
                schedules = schedules[:1]
            added = False
            for use_sk in schedules:
                if len(branches) >= self.max_candidates:
                    break
                if use_sk and self._disallows_stream_k(problem, tile):
                    continue
                cfg = self._apply_schedule(problem, tile, use_sk)
                key = self._config_key(cfg)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                branches.append(cfg)
                added = True
            return added

        def emit_ws(
            bm: int,
            bn: int,
            bk: int,
            *,
            ctas: int = 1,
            mc_b: int = 1,
            sk_override: bool | None = None,
            emit_alt_sk: bool = False,
        ) -> bool:
            if len(branches) >= self.max_candidates or bn not in valid_bns:
                return False
            bm_a = self._align_bm(problem, bm, min_bm=min_bm, max_bm=max_bm)
            wm, wn, wk = self._pick_ws_warp(problem, bm=bm_a, bn=bn, bk=bk)
            tile = self._make_ws_tile(
                problem,
                bm=bm_a,
                bn=bn,
                bk=bk,
                wm=wm,
                wn=wn,
                wk=wk,
                ctas=ctas,
                multi_cast_b=mc_b,
                tile_cache=tile_cache,
            )
            if tile is None or self._multi_cta_spills(problem, tile):
                return False
            if batch_invariant:
                schedules: tuple[bool, ...] = (False,)
            elif sk_override is not None:
                schedules = (sk_override,)
            else:
                schedules = self._pick_schedules(problem, tile)
            if not emit_alt_sk:
                schedules = schedules[:1]
            added = False
            for use_sk in schedules:
                if len(branches) >= self.max_candidates:
                    break
                if use_sk and self._disallows_stream_k(problem, tile):
                    continue
                cfg = self._apply_schedule(problem, tile, use_sk)
                key = self._config_key(cfg)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                branches.append(cfg)
                added = True
            return added

        if is_moe:
            tpe = eff_m
            if tpe <= 4.0:
                # Regime 1 (MoE Small-M): plain cp.async with high multi-CTA dominates.
                # Wide-N short-K A16 MoE (e.g. 4096x512, 5120x640) saturates SMs at bn=256 and
                # halves A-traffic; deep-K N=512 (512x4096) prefers bn=128 + Stream-K over bn=64.
                bm_lead = min_bm
                exp_m_blocks = self._moe_profile(problem, bm_lead).expected_m_blocks
                exp_tiles_256 = exp_m_blocks * math.ceil(eff_n / 256)
                exp_tiles_128 = exp_m_blocks * math.ceil(eff_n / 128)
                is_wide_short_k_a16 = (
                    bn_256 is not None
                    and a_bits == 16
                    and eff_n >= 3072
                    and eff_k <= 1024
                    and exp_tiles_256 >= device.num_sms
                )
                is_underfilled_short_k = (
                    bn_64 is not None and eff_k <= 1024 and exp_tiles_128 < 0.70 * device.num_sms
                )
                if is_wide_short_k_a16:
                    bn_lead = 256
                elif is_underfilled_short_k:
                    bn_lead = bn_64
                elif bn_128 is not None and (eff_n > 512 or (eff_n == 512 and eff_k >= 2048)):
                    bn_lead = bn_128
                else:
                    bn_lead = bn_64 or valid_bns[0]
                ctas_order = (2, 3, 4, 1) if a_bits == 8 else (4, 3, 2, 1)
                use_split_k = bn_lead < 128 or primary_bk >= 128
                for c in ctas_order:
                    if emit_plain(bm_lead, bn_lead, primary_bk, ctas=c, split_k=use_split_k):
                        break
                is_sm10x_same_a8 = device.sm_version >= 100 and a_bits == 8 and layer.b_dtype.num_bits == 8
                if is_sm10x_same_a8:
                    emit_ws(bm_lead, bn_lead, primary_bk, ctas=2)
                for c in ctas_order:
                    if emit_plain(bm_lead, bn_lead, primary_bk, ctas=c, use_tma=True):
                        break
                if bn_256 is not None and bn_lead != 256:
                    for c in ctas_order:
                        if emit_plain(bm_lead, bn_256, primary_bk, ctas=c):
                            break
                elif bn_128 is not None and bn_lead != 128:
                    for c in ctas_order:
                        if emit_plain(bm_lead, bn_128, primary_bk, ctas=c, split_k=primary_bk >= 128):
                            break
                if bn_64 is not None and bn_lead != 64:
                    for c in ctas_order:
                        if emit_plain(bm_lead, 64, primary_bk, ctas=c, split_k=True):
                            break
                for abk in alt_bks:
                    for c in (4, 3, 2, 1):
                        if emit_plain(bm_lead, bn_lead, abk, ctas=c, split_k=True):
                            break
                    if bn_256 is not None:
                        for c in (4, 3, 2, 1):
                            if emit_plain(bm_lead, bn_256, abk, ctas=c):
                                break
                emit_plain(bm_lead, bn_lead, primary_bk, ctas=4, emit_alt_sk=True)
                emit_ws(bm_lead, bn_lead, primary_bk, ctas=2)
                if bn_128 is not None:
                    emit_plain(min(16, max_bm), 128, primary_bk, ctas=4)
            elif tpe <= 32.0:
                # Regime 2 (MoE Medium-M): plain ctas=4..2 on bn=128/256 + warp_spec competition.
                bm_lead = self._align_bm(
                    problem, min(32, max(min_bm, math.ceil(tpe))), min_bm=min_bm, max_bm=max_bm
                )
                bn_lead = bn_256 if (bn_256 is not None and eff_n >= 1024) else (bn_128 or valid_bns[0])
                for c in (4, 3, 2, 1):
                    if emit_plain(bm_lead, bn_lead, primary_bk, ctas=c):
                        break
                if bn_128 is not None and bn_lead != 128:
                    for c in (4, 3, 2, 1):
                        if emit_plain(bm_lead, 128, primary_bk, ctas=c):
                            break
                emit_plain(bm_lead, bn_lead, primary_bk, ctas=2, use_tma=True)
                emit_ws(bm_lead, bn_lead, primary_bk, ctas=2)
                if bn_128 is not None:
                    emit_ws(bm_lead, 128, primary_bk, ctas=2)
                for abk in alt_bks:
                    for c in (4, 3, 2, 1):
                        if emit_plain(bm_lead, bn_lead, abk, ctas=c):
                            break
                    emit_ws(bm_lead, bn_lead, abk, ctas=1)
                emit_plain(min_bm, bn_lead, primary_bk, ctas=4)
            else:
                # Regime 3 (MoE Large-M): bn=256 dominates; warp_spec + plain multi-CTA co-lead.
                bm_ws = self._align_bm(
                    problem, min(128, max(32, math.ceil(tpe))), min_bm=min_bm, max_bm=max_bm
                )
                bm_pl = self._align_bm(
                    problem, min(64, max(32, math.ceil(tpe * 0.6))), min_bm=min_bm, max_bm=min(128, max_bm)
                )
                bn_lead = bn_256 if bn_256 is not None else (bn_128 or valid_bns[0])
                emit_ws(bm_ws, bn_lead, primary_bk, ctas=1)
                for c in (2, 1):
                    if emit_plain(bm_pl, bn_lead, primary_bk, ctas=c, use_tma=True):
                        break
                if bn_128 is not None and bn_lead != 128:
                    emit_ws(min(128, bm_ws), 128, primary_bk, ctas=2)
                    emit_plain(bm_pl, 128, primary_bk, ctas=2)
                emit_plain(bm_pl, bn_lead, primary_bk, ctas=2, use_tma=False)
                for abk in alt_bks:
                    emit_ws(bm_ws, bn_lead, abk, ctas=1)
                    emit_plain(bm_pl, bn_lead, abk, ctas=2, use_tma=True)
                    if bn_128 is not None:
                        emit_ws(min(128, bm_ws), 128, abk, ctas=2)
                emit_ws(bm_ws, bn_lead, primary_bk, ctas=1, emit_alt_sk=True)
        else:
            # Dense TMA MMA: 3-regime constructive branches.
            m = problem.shape_m
            bm_tight = self._align_bm(problem, m, min_bm=min_bm, max_bm=max_bm)
            n_tiles_64 = max(1, math.ceil(eff_n / (bn_64 or valid_bns[0])))
            sat_tiles = math.ceil(m / 64) * max(1, math.ceil(eff_n / (bn_128 or valid_bns[0])))

            if m <= 32:
                # Regime 1 (Dense Small-M): bn=64 plain dominates with wide bk=128/256;
                # ultra-wide N (>= 128 * num_sms) already saturates SMs at bn=128.
                bn_lead = (
                    bn_128
                    if (bn_128 is not None and eff_n >= 128 * num_sms)
                    else (bn_64 if bn_64 is not None else valid_bns[0])
                )
                want_bk256_small = 256 in bks and (
                    (a_bits == 16 and eff_k >= 1024 and n_tiles_64 < num_sms)
                    or (a_bits == 8 and eff_n <= 1024 and eff_k >= 512)
                )
                bk_small = 256 if want_bk256_small else primary_bk
                small_alt_bks = [bk for bk in bks if bk != bk_small]
                prefer_c2 = (n_tiles_64 * math.ceil(m / bm_tight) > num_sms) or (
                    eff_k >= 4096 and n_tiles_64 >= num_sms // 2
                )
                c_lead = 2 if prefer_c2 else 1
                c_alt = 1 if prefer_c2 else 2
                emit_plain(bm_tight, bn_lead, bk_small, ctas=c_lead, split_k=True, emit_alt_sk=True)
                if eff_n <= 256 and bm_tight > min_bm:
                    emit_plain(min_bm, bn_lead, bk_small, ctas=c_lead, split_k=True)
                if bn_128 is not None and bn_lead != 128:
                    emit_plain(bm_tight, 128, bk_small, ctas=c_lead, split_k=True)
                    emit_ws(bm_tight, 128, primary_bk, ctas=1)
                if (
                    bn_lead == 64
                    and not batch_invariant
                    and bk_small >= 4 * base_k
                    and n_tiles_64 <= num_sms // 4
                ):
                    emit_plain(
                        bm_tight,
                        64,
                        bk_small,
                        ctas=2,
                        warp_override=(bm_tight, 32, bk_small // 4),
                    )
                for abk in small_alt_bks:
                    emit_plain(bm_tight, bn_lead, abk, ctas=c_lead, split_k=True)
                emit_plain(bm_tight, bn_lead, bk_small, ctas=c_alt, split_k=True)
                emit_plain(bm_tight, bn_lead, bk_small, ctas=c_lead, split_k=False)
                if bn_256 is not None:
                    emit_plain(bm_tight, 256, primary_bk, ctas=1)
                if bm_tight > min_bm:
                    emit_plain(min_bm, bn_lead, bk_small, ctas=c_lead, split_k=True)
                for abk in small_alt_bks:
                    if bn_128 is not None:
                        emit_plain(bm_tight, 128, abk, ctas=c_lead, split_k=True)
            elif m <= 256 or sat_tiles < 2 * num_sms:
                # Regime 2 (Dense Wave-Transition): bn=64 plain only for narrow N (<= 1024) with
                # split-K >= 4 warps; wide N uses bn=128/256 warp_spec (never 2-warp bn=64).
                is_narrow_n = bn_64 is not None and eff_n <= 1024 and m <= 256
                bn_lead = 64 if is_narrow_n else (bn_128 or valid_bns[0])
                bm_pl = self._wave_matched_bm(
                    problem, bn=bn_lead, ctas=1, min_bm=min_bm, max_bm=min(128, max_bm)
                )
                bm_ws = self._wave_matched_bm(
                    problem, bn=bn_128 or bn_lead, ctas=1, min_bm=max(16, min_bm), max_bm=max_bm
                )
                bm_ws_lead = bm_tight if (eff_k >= 2048 and m <= 128) else bm_ws
                if is_narrow_n:
                    emit_plain(bm_pl, 64, primary_bk, ctas=1, split_k=True)
                    if bn_128 is not None:
                        emit_ws(bm_ws_lead, 128, primary_bk, ctas=1)
                else:
                    if bn_128 is not None:
                        emit_ws(bm_ws_lead, 128, primary_bk, ctas=1)
                    if bn_256 is not None:
                        bm_256 = self._wave_matched_bm(
                            problem, bn=256, ctas=1, min_bm=max(16, min_bm), max_bm=max_bm
                        )
                        emit_ws(bm_tight if (eff_k >= 2048 and m <= 128) else bm_256, 256, primary_bk, ctas=1)
                    emit_plain(bm_pl, bn_lead, primary_bk, ctas=1)
                if bn_64 is not None and not is_narrow_n and eff_n <= 2048 and m <= 256:
                    emit_plain(min(64, bm_pl), 64, primary_bk, ctas=1, split_k=True)
                for abk in alt_bks:
                    if bn_128 is not None:
                        emit_ws(bm_ws_lead, 128, abk, ctas=1)
                    emit_plain(bm_pl, bn_lead, abk, ctas=1, split_k=is_narrow_n)
                if bn_256 is not None:
                    bm_256 = self._wave_matched_bm(
                        problem, bn=256, ctas=1, min_bm=max(16, min_bm), max_bm=max_bm
                    )
                    emit_ws(bm_256, 256, primary_bk, ctas=1, emit_alt_sk=True)
                emit_plain(bm_pl, bn_lead, primary_bk, ctas=2, split_k=is_narrow_n)
                if bn_128 is not None and bn_lead != 128:
                    emit_plain(min(128, bm_ws), 128, primary_bk, ctas=1)
                emit_plain(bm_pl, bn_lead, primary_bk, ctas=1, split_k=is_narrow_n, emit_alt_sk=True)
            else:
                # Regime 3 (Dense Saturated Compute-Bound): warp_spec dominates (~75%).
                bm_128 = self._wave_matched_bm(
                    problem, bn=bn_128 or valid_bns[0], ctas=1, min_bm=64, max_bm=max_bm
                )
                bm_256 = (
                    self._wave_matched_bm(problem, bn=256, ctas=1, min_bm=64, max_bm=max_bm)
                    if bn_256 is not None
                    else max_bm
                )
                allow_mc_b = self.use_multicast and not batch_invariant and eff_n >= 4096
                prefer_bn256_r3 = (
                    bn_256 is not None and eff_n >= 2048 and not self._has_partial_accum(problem)
                )
                if prefer_bn256_r3:
                    emit_ws(
                        min(128, bm_256),
                        256,
                        primary_bk,
                        ctas=1,
                        mc_b=2 if (allow_mc_b and bm_256 >= 128) else 1,
                    )
                if bn_128 is not None:
                    emit_ws(bm_128, 128, primary_bk, ctas=1, mc_b=2 if (allow_mc_b and bm_128 >= 128) else 1)
                    if allow_mc_b and bm_128 >= 128:
                        emit_ws(bm_128, 128, primary_bk, ctas=1, mc_b=1)
                if bn_256 is not None and not prefer_bn256_r3:
                    emit_ws(bm_256, 256, primary_bk, ctas=1, mc_b=2 if (allow_mc_b and bm_256 >= 128) else 1)
                if bn_128 is not None:
                    emit_ws(min(128, bm_128), 128, primary_bk, ctas=2)
                    emit_plain(min(128, bm_128), 128, primary_bk, ctas=1)
                if bn_256 is not None:
                    emit_plain(min(128, bm_256), 256, primary_bk, ctas=1)
                if bn_64 is not None:
                    emit_plain(min(64, max_bm), 64, primary_bk, ctas=1)
                for abk in alt_bks:
                    if bn_128 is not None:
                        emit_ws(bm_128, 128, abk, ctas=1)
                    if bn_256 is not None:
                        emit_ws(bm_256, 256, abk, ctas=1)
                if bn_128 is not None:
                    emit_ws(bm_128, 128, primary_bk, ctas=1, emit_alt_sk=True)
                if bn_256 is not None:
                    emit_ws(bm_256, 256, primary_bk, ctas=1, emit_alt_sk=True)

        # Fallback if tight resource limits rejected all preferred branches.
        if not branches:
            fb_bms = tuple(dict.fromkeys((min(64, max_bm), min(32, max_bm), min_bm)))
            for fb_bm in fb_bms:
                for bn in valid_bns:
                    for bk in bks:
                        emit_ws(fb_bm, bn, bk, ctas=1)
                        emit_plain(fb_bm, bn, bk, ctas=1)

        if not branches:
            return
        yield from self._finalize_proposed_configs(problem, branches)

    def _refine_warp_spec(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        max_stages: int,
        cluster_size: int,
        validate,
    ) -> Iterator[dict[str, Any]]:
        block_m, _, block_k = config["block_shape"]
        _, _, warp_k = config["warp_shape"]

        is_moe = self._is_moe(problem)
        is_indexed = problem.gemm_type == GemmType.INDEXED
        current_tma_c = bool(config.get("use_tma_c", False))
        can_flip_tma_c = (
            not is_indexed
            and warp_k == block_k
            and ((block_m >= 32) if is_moe else (not current_tma_c or problem.shape_m <= 256))
        )
        if can_flip_tma_c:
            tma_c_flipped = validate(config | {"use_tma_c": not current_tma_c})
            if tma_c_flipped is not None:
                yield tma_c_flipped

        if is_moe and not is_indexed and block_m <= 32:
            current_tma_a = bool(config.get("use_tma_a", True))
            tma_a_flipped = validate(config | {"use_tma_a": not current_tma_a})
            if tma_a_flipped is not None:
                yield tma_a_flipped

        if is_moe and block_m <= 48 and cluster_size == 1:
            for delta in (1, -1):
                next_ctas = config["num_ctas_per_sm"] + delta
                if 1 <= next_ctas <= 4:
                    stage_opts = range(config["num_stages"], 1, -1) if delta > 0 else (config["num_stages"],)
                    for next_stages in stage_opts:
                        cta_patch: dict[str, Any] = {
                            "num_ctas_per_sm": next_ctas,
                            "num_stages": next_stages,
                        }
                        if next_ctas >= 2 and (config.get("producer_registers") or 24) > 24:
                            cta_patch["producer_registers"] = 24
                        resized = validate(
                            self._apply_schedule(
                                problem,
                                config | cta_patch,
                                config["use_stream_k"],
                            )
                        )
                        if resized is not None:
                            yield resized
                            break

        current_reuse = config.get("smem_reuse_mode", "all_stages")
        alt_reuse = "last_stage" if current_reuse == "none" else "none"
        chunk_options = (0, 64) if (alt_reuse == "none" and block_m >= 128) else (0,)
        current_stages = config["num_stages"]
        if is_moe:
            stage_options: tuple[int, ...] = (current_stages,)
        elif alt_reuse == "none":
            stage_options = (current_stages, current_stages - 1)
        else:
            stage_options = (min(max_stages, current_stages + 1), current_stages)
        found_reuse = False
        for next_stages in dict.fromkeys(stage_options):
            if next_stages < 3:
                continue
            for chunk in chunk_options:
                reused = validate(
                    self._with_num_stages(
                        problem,
                        config | {"smem_reuse_mode": alt_reuse, "output_chunk_rows": chunk},
                        next_stages,
                    )
                )
                if reused is not None:
                    yield reused
                    found_reuse = True
                    break
            if found_reuse:
                break

    def refine(
        self, problem: TuningProblem, config: dict[str, Any], *, level: int = 1
    ) -> Iterator[dict[str, Any]]:
        if level <= 0 or not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        block_m, block_n, block_k = config["block_shape"]
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        multi_cast_a, multi_cast_b, cluster_size = self._get_cluster_dims(config)
        m_tiles = math.ceil(problem.shape_m / block_m)
        m_groups = math.ceil(problem.shape_m / (block_m * multi_cast_b))
        n_groups = math.ceil(shape_n / (block_n * multi_cast_a))
        k_iters = math.ceil(shape_k / block_k)
        is_warp_spec = bool(config.get("use_warp_spec", False))
        seen = {self._config_key(config)}

        def validate(candidate: dict[str, Any]) -> dict[str, Any] | None:
            key = self._config_key(candidate)
            if key in seen or not self._fits_config(problem, candidate):
                return None
            seen.add(key)
            return candidate

        is_moe = self._is_moe(problem)
        max_dp_ctas = 4 if is_moe else self._max_useful_dp_ctas(problem, config)
        if not problem.use_batch_invariant and self._can_flip_stream_k_in_refine(problem, config):
            next_sk = not config["use_stream_k"]
            flip_base = config
            if not is_moe and not next_sk and config["num_ctas_per_sm"] > max_dp_ctas:
                flip_base = config | {"num_ctas_per_sm": max_dp_ctas}
            flipped = validate(self._apply_schedule(problem, flip_base, next_sk))
            if flipped is not None:
                yield flipped

        mode_stage_cap = self.ws_stage_cap if is_warp_spec else self.plain_stage_cap
        stage_cap = 8 if level >= 2 else max(mode_stage_cap, config["num_stages"])
        max_stages = min(stage_cap, max(2, k_iters))
        if level >= 2:
            stage_list = [s for s in range(2, max_stages + 1) if s != config["num_stages"]]
        else:
            stage_list = [
                config["num_stages"] + d for d in (1, -1) if 2 <= config["num_stages"] + d <= max_stages
            ]
        for next_stages in stage_list:
            staged = validate(self._with_num_stages(problem, config, next_stages))
            if staged is not None:
                yield staged

        if not is_warp_spec:
            max_ctas = 4 if (is_moe or config["use_stream_k"]) else min(4, max_dp_ctas)
            total_groups = m_groups * n_groups
            for delta in (1, -1):
                next_ctas = config["num_ctas_per_sm"] + delta
                if 1 <= next_ctas <= max_ctas:
                    next_sk = config["use_stream_k"]
                    next_cta_groups = max(1, (device.num_sms // cluster_size) * next_ctas)
                    if not is_moe and next_sk and total_groups % next_cta_groups == 0:
                        next_sk = False
                    stage_opts = range(config["num_stages"], 1, -1) if delta > 0 else (config["num_stages"],)
                    for next_stages in stage_opts:
                        resized = validate(
                            self._apply_schedule(
                                problem,
                                config | {"num_ctas_per_sm": next_ctas, "num_stages": next_stages},
                                next_sk,
                            )
                        )
                        if resized is not None:
                            yield resized
                            break
        else:
            yield from self._refine_warp_spec(
                problem,
                config,
                max_stages=max_stages,
                cluster_size=cluster_size,
                validate=validate,
            )

        cur_warp = tuple(config["warp_shape"])
        base_k = 32 * self._k_scale(problem)
        raw_alt_warps = (
            self._iter_warp_spec_warps(
                problem,
                bm=block_m,
                bn=block_n,
                bk=block_k,
                base_k=base_k,
                batch_invariant=problem.use_batch_invariant,
            )
            if is_warp_spec
            else self._iter_plain_warps(
                problem,
                bm=block_m,
                bn=block_n,
                bk=block_k,
                base_k=base_k,
                batch_invariant=problem.use_batch_invariant,
            )
        )
        alt_warps = [
            ws
            for ws in raw_alt_warps
            if ws != cur_warp and (not config.get("use_tma", False) or ws[2] == block_k or is_moe)
        ]
        if alt_warps:
            max_alt_warps = len(alt_warps) if level >= 2 else 1
            emitted_warps = 0
            for ws in alt_warps:
                warp_cfg = self._apply_schedule(problem, config | {"warp_shape": ws}, config["use_stream_k"])
                valid_warp = validate(warp_cfg)
                if valid_warp is not None:
                    yield valid_warp
                    emitted_warps += 1
                    if emitted_warps >= max_alt_warps:
                        break

        if level >= 2:
            cur_stages = config["num_stages"]
            unroll_pairs = (
                ((1, 1), (1, 2), (1, cur_stages), (2, 2))
                if is_warp_spec
                else ((1, 1), (2, 2), (cur_stages, cur_stages))
            )
            for p_u, c_u in unroll_pairs:
                if p_u > cur_stages or c_u > cur_stages:
                    continue
                unroll_cfg = validate(config | {"producer_stage_unroll": p_u, "consumer_stage_unroll": c_u})
                if unroll_cfg is not None:
                    yield unroll_cfg

            if not is_moe and self._can_flip_evict_weights(
                problem,
                config,
                m_tiles=m_tiles,
                max_m_tiles=2,
                cluster_size=cluster_size,
                allow_disable_dense=False,
            ):
                evicted = validate(config | {"evict_weights_first": not config["evict_weights_first"]})
                if evicted is not None:
                    yield evicted

            for raster in self._iter_refine_rasters(
                problem,
                config,
                m_groups=m_groups,
                n_groups=n_groups,
                multi_cast_a=multi_cast_a,
                multi_cast_b=multi_cast_b,
                max_dense_raster=8,
                allow_dense_raster_one=True,
                allowed_moe_rasters=(1, 4, 8),
            ):
                raster_cfg = validate(config | {"raster_group_m": raster})
                if raster_cfg is not None:
                    yield raster_cfg
        elif config.get("raster_group_m", 1) > 1:
            raster_fallback = validate(config | {"raster_group_m": 1})
            if raster_fallback is not None:
                yield raster_fallback
