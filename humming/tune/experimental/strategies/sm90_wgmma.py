import math
from collections.abc import Iterator
from typing import Any, ClassVar

from humming import dtypes
from humming.config import GemmType, MmaType
from humming.tune.candidate import DeviceProfile, TuningProblem
from humming.tune.experimental.strategies.base import BaseMmaStrategy
from humming.utils.math import round_up

_PER_OPERAND_TMA_KEYS = (
    "use_tma_a",
    "use_tma_b",
    "use_tma_bs",
    "use_tma_bs2",
    "use_tma_bzp",
    "use_tma_bias",
    "use_tma_as",
    "use_tma_as2",
    "use_tma_c",
)


class Sm90WgmmaStrategy(BaseMmaStrategy):
    """Dense WGMMA (mma_type='wgmma') strategy for Hopper SM90 (H100/H200/H800)."""

    name: ClassVar[str] = "sm90_wgmma"
    backend: ClassVar[MmaType] = MmaType.WGMMA
    architectures: ClassVar[tuple[int, ...]] = (90,)
    evict_l2_ratio: ClassVar[float] = 0.30
    guard_dp_sm_saturated: ClassVar[bool] = True
    use_multicast: ClassVar[bool] = True
    compute_to_bw_scale: ClassVar[float] = 1.0

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and not cls._is_h20_device(device)

    @staticmethod
    def _has_supported_dtypes_and_scales(problem: TuningProblem) -> bool:
        layer = problem.layer_config
        if layer.use_block_scaled_mma:
            return False

        a_dtype, b_dtype = layer.a_dtype, layer.b_dtype
        supported_a = (dtypes.float16, dtypes.bfloat16, dtypes.int8, dtypes.float8e4m3, dtypes.float8e5m2)
        if a_dtype not in supported_a:
            return False
        if b_dtype.num_bits > 8 or b_dtype.num_bits > a_dtype.num_bits:
            return False
        if not BaseMmaStrategy._is_supported_fp_int_weight(problem):
            return False

        a_bits = a_dtype.num_bits
        if layer.shape_n % (128 if a_bits == 16 else 64) != 0:
            return False
        if layer.shape_k % (512 // a_bits) != 0:
            return False

        if a_bits == 16:
            if layer.use_packed_k_layout or layer.is_group_input_scale:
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

        if layer.as_dtype != dtypes.float32:
            return False
        if layer.has_zero_point and layer.is_fp_zero_point:
            return False

        if layer.use_packed_k_layout:
            if layer.shape_k % 128 != 0:
                return False
            weight_group = 0 if layer.use_fused_e8m0_scale else layer.weight_scale_group_size
            has_valid_packed_groups = (
                not layer.input_scale_group_size or layer.input_scale_group_size >= 128
            ) and (not weight_group or weight_group >= 128)
            if not has_valid_packed_groups:
                return False

        has_invalid_a8_group = (bool(layer.input_scale_group_size) and layer.input_scale_group_size < 32) or (
            not layer.use_fused_e8m0_scale
            and bool(layer.weight_scale_group_size)
            and layer.weight_scale_group_size < 32
        )
        if has_invalid_a8_group:
            return False

        if layer.is_block_weight_scale:
            has_matching_gs = (
                not layer.is_group_input_scale
                or layer.input_scale_group_size == layer.weight_scale_group_size
            )
            has_valid_block = (
                not layer.has_zero_point
                and layer.weight_scale_group_size_n >= 64
                and layer.bs_dtype == dtypes.float32
                and has_matching_gs
            )
            if not has_valid_block:
                return False

        if a_dtype.is_integer_type:
            if b_dtype.is_integer_type:
                return (b_dtype == a_dtype) if b_dtype.num_bits == 8 else (not b_dtype.is_signed)
            if b_dtype.exponent_bits == 0:
                return not layer.has_zero_point
            return bool(layer.use_fused_e8m0_scale)

        if b_dtype.is_integer_type:
            return not b_dtype.is_signed and b_dtype.num_bits < 8
        return b_dtype.is_signed

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_supported_device_match(problem)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_f16_accum(problem)
        )

    @staticmethod
    def _is_valid_wgmma_m(problem: TuningProblem, block_m: int) -> bool:
        if block_m < 8 or block_m > 256 or block_m % 8 != 0:
            return False
        if problem.layer_config.a_dtype == dtypes.int8 and block_m > 32 and block_m % 16 != 0:
            return False
        return True

    @staticmethod
    def _has_partial_accum_a8(problem: TuningProblem) -> bool:
        layer = problem.layer_config
        if layer.a_dtype.num_bits != 8:
            return False
        has_group_weight = (
            layer.is_group_weight_scale or layer.is_block_weight_scale
        ) and not layer.use_fused_e8m0_scale
        return bool(layer.is_group_input_scale or has_group_weight)

    def _fits_config(self, problem: TuningProblem, config: dict[str, Any]) -> bool:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        block, warp = config["block_shape"], config["warp_shape"]
        bm, bn, bk = block
        wm, wn, wk = warp
        a_bits = layer.a_dtype.num_bits

        if bm != wm or not self._is_valid_wgmma_m(problem, bm):
            return False
        if any(b % w != 0 for b, w in zip(block, warp, strict=True)):
            return False
        if layer.shape_n % 64 != 0:
            return False

        min_wn = 32 if a_bits == 16 else 16
        if wn < min_wn or wn > 64 or (bn // wn) % 4 != 0:
            return False

        swizzle_bits = 1024 if bk * a_bits >= 1024 else 512
        if wk * a_bits < 512 or wk * a_bits > swizzle_bits:
            return False
        if layer.use_packed_k_layout and wk != 128:
            return False
        if problem.use_batch_invariant:
            if config.get("use_stream_k", False):
                return False
            if wk != bk or not self._is_bi_partial_accum_depth_valid(problem, bk):
                return False
        if not self._is_depth_aligned_to_scales(problem, bk):
            return False
        if config["num_stages"] < 3:
            return False
        if config.get("wgmma_use_late_as", False) and not layer.is_group_input_scale:
            return False
        if config.get("use_tma_as", False):
            can_tma_as = (
                bool(config.get("use_tma", False))
                and layer.is_group_input_scale
                and self._can_use_tma_as(problem, bm)
            )
            if not can_tma_as:
                return False
        if self._uses_forbidden_indexed_tma(problem, config):
            return False

        is_warp_spec = bool(config.get("use_warp_spec", False))
        ctas = config["num_ctas_per_sm"]
        is_same_width = a_bits == layer.b_dtype.num_bits
        if self._has_partial_accum_a8(problem):
            # Dual partial + outer accumulators double register footprint on group/block-scale A8.
            if wn <= 16:
                max_wm = 160 if layer.is_group_input_scale else 200
            elif wn == 32:
                max_wm = 96
            else:
                max_wm = 48
        elif problem.use_f16_accum:
            max_wm = 256 if wn <= 32 else 128
        elif wn <= 16:
            max_wm = 256 if is_same_width else 192
        elif wn == 32:
            max_wm = 192 if (is_warp_spec and ctas == 1) else 128
        else:
            max_wm = 64

        math_warps = (bn // wn) * (bk // wk)
        if math_warps > 8 or ctas >= 3:
            max_wm = min(max_wm, 64)
        if bm > max_wm:
            return False

        if not self._fits_multicast_config(problem, config, allow_multicast=self.use_multicast):
            return False
        if not self._fits_tuning_resources(problem, config):
            return False
        # Non-WS WGMMA unrolling >=4 fused-E8M0 scale groups or deep bk>=256 at bm>=32 causes severe spills.
        if not is_warp_spec and ((layer.use_fused_e8m0_scale and bk >= 128) or (bm >= 32 and bk >= 256)):
            return False

        # Guard against severe local-memory spills on dual-accumulator or register-sourced tiles.
        accum_div = 64 if problem.use_f16_accum else 32
        has_partial_a8 = self._has_partial_accum_a8(problem)
        accum_regs = (bm * wn) // accum_div
        total_acc = (accum_regs * 2) if has_partial_a8 else accum_regs
        non_accum = (
            (28 if (is_same_width and is_warp_spec) else (40 if (is_same_width or is_warp_spec) else 52))
            + (16 if not is_warp_spec else 0)
            + (8 if int(config.get("consumer_stage_unroll", 1)) > 1 else 0)
            + (24 if (has_partial_a8 and not is_same_width) else (12 if has_partial_a8 else 0))
        )
        return total_acc + non_accum <= self._math_register_budget(problem, config)

    def _has_multi_scale_subiters_a8(self, problem: TuningProblem, *, bk: int) -> bool:
        layer = problem.layer_config
        group_sizes = [gs for gs in (layer.input_scale_group_size, layer.weight_scale_group_size) if gs > 0]
        min_scale_group = min(group_sizes, default=0)
        return self._has_partial_accum_a8(problem) and min_scale_group > 0 and bk > min_scale_group

    def _ws_consumer_stage_unroll(
        self,
        problem: TuningProblem,
        *,
        bn: int,
        bk: int,
        num_stages: int,
    ) -> int:
        # When each K-stage already runs multiple partial-accum scale sub-iterations
        # (e.g. gs=32/64 with bk=64/128) on wide tiles, unrolling 2 stages inflates
        # live registers and slows the inner loop by 10-37%.
        has_multi_scale_subiters = self._has_multi_scale_subiters_a8(problem, bk=bk) and bn >= 128
        return 1 if has_multi_scale_subiters else min(num_stages, 2)

    def _stage_unroll_for_config(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        num_stages: int,
        use_stream_k: bool,
    ) -> tuple[int, int]:
        del use_stream_k
        _, bn, bk = config["block_shape"]
        if config.get("use_warp_spec", False):
            consumer_unroll = self._ws_consumer_stage_unroll(problem, bn=bn, bk=bk, num_stages=num_stages)
            return (1, consumer_unroll)
        # Unrolling all stages on non-WS partial-accum A8 with multiple scale sub-iters per stage
        # (e.g. gs=32/64, bk=128, stages=5) explodes register/icache pressure by 10-16x.
        if self._has_multi_scale_subiters_a8(problem, bk=bk):
            return (1, 1)
        return (num_stages, num_stages)

    def _make_tile(
        self,
        problem: TuningProblem,
        *,
        mode: str,
        bm: int,
        bn: int,
        bk: int,
        wn: int,
        wk: int,
        ctas: int,
        multi_cast_a: int = 1,
        multi_cast_b: int = 1,
        tile_cache: dict[tuple, dict[str, Any] | None],
    ) -> dict[str, Any] | None:
        cache_key = (mode, bm, bn, bk, wn, wk, ctas, multi_cast_a, multi_cast_b)
        if cache_key in tile_cache:
            return tile_cache[cache_key]

        layer = problem.layer_config
        if layer.shape_n % 64 != 0:
            tile_cache[cache_key] = None
            return None

        use_warp_spec = mode == "warp_spec"
        use_tma = mode in ("warp_spec", "tma")
        a_bits = layer.a_dtype.num_bits
        is_same_width = a_bits == layer.b_dtype.num_bits
        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        # Multi-CTA A16 RS-WGMMA achieves peak SK overlap at 4 stages (shorter drain & lower SMEM).
        if a_bits == 16 and not is_same_width and ctas >= 2:
            stage_cap = 4
        else:
            stage_cap = 6 if use_warp_spec else 5
        top_stages = max(3, min(stage_cap, k_iters))

        is_moe = self._is_moe(problem)
        is_indexed = problem.gemm_type == GemmType.INDEXED
        can_tma_c = use_tma and not is_indexed and (wk == bk or layer.use_packed_k_layout)
        prefer_tma_c = False if is_moe else (can_tma_c and bm >= 32)
        tma_c_order = (prefer_tma_c, not prefer_tma_c) if can_tma_c else (False,)

        if use_warp_spec:
            if a_bits == 16 and bm <= 128 and ctas >= 2:
                reuse_order: tuple[str, ...] = ("all_stages", "last_stage", "none")
            else:
                reuse_order = ("none", "last_stage", "all_stages")
        else:
            reuse_order = ("all_stages",)

        use_tma_as = use_tma and layer.is_group_input_scale and self._can_use_tma_as(problem, bm)
        use_late_as = bool(layer.is_group_input_scale and is_same_width)
        split_issue_wait = bool(use_warp_spec and a_bits == 8 and not is_same_width and bm >= 64)
        extra_fields: dict[str, Any] = {}
        if use_warp_spec:
            needs_indexed_producer_regs = is_indexed and bm > 64 and ctas <= 2
            needs_more_prod_regs = (ctas == 1 and a_bits != 16) or needs_indexed_producer_regs
            extra_fields["producer_registers"] = 40 if needs_more_prod_regs else 24
        if use_tma and is_indexed:
            extra_fields["use_tma_a"] = False
        if layer.is_group_input_scale:
            extra_fields["use_tma_as"] = use_tma_as
            extra_fields["wgmma_use_late_as"] = use_late_as

        for use_tma_c in tma_c_order:
            for reuse_mode in reuse_order:
                for num_stages in range(top_stages, 2, -1):
                    producer_unroll, consumer_unroll = self._stage_unroll_for_config(
                        problem,
                        {"block_shape": (bm, bn, bk), "use_warp_spec": use_warp_spec},
                        num_stages=num_stages,
                        use_stream_k=False,
                    )
                    candidate = {
                        "mma_type": "wgmma",
                        "block_shape": (bm, bn, bk),
                        "warp_shape": (bm, wn, wk),
                        "num_ctas_per_sm": ctas,
                        "num_stages": num_stages,
                        "output_chunk_rows": 0,
                        "evict_weights_first": False,
                        "raster_group_m": 1,
                        "producer_stage_unroll": producer_unroll,
                        "consumer_stage_unroll": consumer_unroll,
                        "use_tma": use_tma,
                        "use_tma_c": use_tma_c,
                        "use_warp_spec": use_warp_spec,
                        "smem_reuse_mode": reuse_mode,
                        "wgmma_split_issue_wait": split_issue_wait,
                        "multi_cast_size_a": multi_cast_a,
                        "multi_cast_size_b": multi_cast_b,
                    } | extra_fields
                    if self._fits_config(problem, candidate):
                        template = candidate | {"raster_group_m": None}
                        tile_cache[cache_key] = template
                        return template
        tile_cache[cache_key] = None
        return None

    def _pick_schedules(self, problem: TuningProblem, config: dict[str, Any]) -> tuple[bool, ...]:
        """Constructive DP vs Stream-K preference for SM90 WGMMA (first = primary)."""
        return self._pick_tma_stream_k_schedules(problem, config)

    def _get_candidate_depths(self, problem: TuningProblem) -> list[int]:
        layer = problem.layer_config
        eff_m = self._moe_tpe(problem) if self._is_moe(problem) else float(problem.shape_m)
        a_bits = layer.a_dtype.num_bits
        is_batch_invariant = problem.use_batch_invariant

        needs_a8_bk64 = (
            layer.shape_k < 1024
            or layer.shape_k % 128 != 0
            or (not is_batch_invariant and eff_m >= 128)
            or layer.input_scale_group_size in (32, 64)
            or (not layer.use_fused_e8m0_scale and layer.weight_scale_group_size in (32, 64))
        )
        if a_bits == 16:
            raw_bks: tuple[int, ...] = (64, 128, 256) if layer.shape_k % 64 == 0 else (32, 64, 128, 256)
        elif layer.use_packed_k_layout:
            raw_bks = (128, 256, 512) if (not is_batch_invariant and eff_m <= 48) else (128, 256)
        elif needs_a8_bk64:
            raw_bks = (64, 128, 256, 512) if (not is_batch_invariant and eff_m <= 48) else (64, 128, 256)
        else:
            raw_bks = (128, 256, 512) if (not is_batch_invariant and eff_m <= 48) else (128, 256)

        eff_k = max(1, layer.shape_k - layer.pad_shape_k)
        return [
            bk
            for bk in raw_bks
            if (layer.shape_k % bk == 0 or (eff_k >= bk and (math.ceil(eff_k / bk) * bk) / eff_k <= 1.25))
            and self._is_depth_aligned_to_scales(problem, bk)
            and (not is_batch_invariant or self._is_bi_partial_accum_depth_valid(problem, bk))
        ]

    def _get_max_bm(self, problem: TuningProblem) -> int:
        layer = problem.layer_config
        a_bits = layer.a_dtype.num_bits
        is_same_width = a_bits == layer.b_dtype.num_bits
        is_h20 = self.compute_to_bw_scale > 1.5
        if is_h20:
            return 128
        if self._has_partial_accum_a8(problem):
            return 192
        if is_same_width or problem.use_f16_accum:
            return 256
        return 192

    def _align_bm(self, problem: TuningProblem, rows: int, max_bm: int) -> int:
        step = 16 if (problem.layer_config.a_dtype == dtypes.int8 and rows > 32) else 8
        return min(max_bm, max(8, round_up(rows, step)))

    def _wave_matched_bm(
        self,
        problem: TuningProblem,
        *,
        bn: int,
        ctas: int,
        mc_a: int,
        max_bm: int,
        min_bm: int,
    ) -> int:
        step = 16 if (problem.layer_config.a_dtype == dtypes.int8 and max_bm > 32) else 8
        return self._wave_matched_block_m(
            problem,
            bn=bn,
            ctas=ctas,
            group_n=mc_a,
            max_bm=max_bm,
            min_bm=min_bm,
            step=step,
            align_bm=lambda rows: self._align_bm(problem, rows, max_bm),
        )

    def _default_wn_wk(
        self, problem: TuningProblem, bn: int, bk: int, *, prefer_wide_wn: bool = False
    ) -> tuple[int, int]:
        layer = problem.layer_config
        a_bits = layer.a_dtype.num_bits
        if bn == 64:
            wn = 16
        elif bn == 128:
            wn = 32 if (a_bits == 16 or not prefer_wide_wn) else 16
        elif bn == 512:
            wn = 64
        else:
            wn = 64 if prefer_wide_wn else 32
        max_wk = 128 if layer.use_packed_k_layout else (1024 // a_bits)
        wk = min(bk, max_wk)
        return wn, wk

    def propose(self, problem: TuningProblem) -> Iterator[dict[str, Any]]:
        if not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        num_sms = device.num_sms
        is_moe = self._is_moe(problem)
        is_indexed = problem.gemm_type == GemmType.INDEXED
        is_h20 = self.compute_to_bw_scale > 1.5
        a_bits = layer.a_dtype.num_bits
        is_same_width = a_bits == layer.b_dtype.num_bits
        eff_n = max(1, layer.shape_n - layer.pad_shape_n)
        eff_k = max(1, layer.shape_k - layer.pad_shape_k)
        tile_cache = self._get_layer_tile_cache(problem)

        bks = self._get_candidate_depths(problem)
        if not bks:
            return
        max_bm = self._get_max_bm(problem)
        allow_narrow_bn64 = a_bits != 16 and (layer.shape_n <= 512 or layer.shape_n % 128 != 0)
        raw_bns: tuple[int, ...] = (
            ((64, 128, 256, 512) if allow_narrow_bn64 else (128, 256, 512))
            if is_moe
            else ((64, 128, 256) if allow_narrow_bn64 else (128, 256))
        )
        valid_bns = self._valid_block_ns(problem, raw_bns)
        if not valid_bns:
            return

        eff_m = self._moe_tpe(problem) if is_moe else float(problem.shape_m)
        is_tiny_l2_dense = not is_moe and eff_n <= 1024 and eff_k <= 1024
        if a_bits == 16:
            want_bk128_tiny = is_tiny_l2_dense and eff_m <= 256.0 and 128 in bks
            want_bk64_h20_moe = is_moe and is_h20 and eff_m <= 8.0 and 64 in bks
            primary_bk = (
                128
                if want_bk128_tiny
                else (
                    64
                    if (64 in bks and (eff_m > 48.0 or eff_k <= 1024 or want_bk64_h20_moe))
                    else (128 if 128 in bks else bks[0])
                )
            )
        else:
            want_bk256_a8 = (
                a_bits == 8
                and not is_moe
                and 256 in bks
                and eff_k >= 2048
                and ((allow_narrow_bn64 and eff_n <= 256) or (eff_m <= 16.0 and not is_h20))
            )
            if want_bk256_a8:
                primary_bk = 256
            else:
                primary_bk = 128 if 128 in bks else bks[0]
        alt_bks = [bk for bk in bks if bk != primary_bk]

        bn_128 = 128 if 128 in valid_bns else valid_bns[0]
        bn_256 = 256 if 256 in valid_bns else None
        bn_512 = 512 if (is_moe and 512 in valid_bns) else None
        bn_64 = 64 if 64 in valid_bns else None

        can_mc_a_128 = (
            not is_moe
            and self.use_multicast
            and (eff_n % 256 == 0 or (eff_n >= 256 and (math.ceil(eff_n / 256) * 256) / eff_n <= 1.15))
        )
        can_mc_a_256 = (
            not is_moe
            and self.use_multicast
            and (eff_n % 512 == 0 or (eff_n >= 512 and (math.ceil(eff_n / 512) * 512) / eff_n <= 1.15))
        )

        branches: list[dict[str, Any]] = []
        seen_keys: set[tuple] = set()

        def emit(
            mode: str,
            bm: int,
            bn: int,
            bk: int,
            *,
            wn: int | None = None,
            wk: int | None = None,
            ctas: int = 1,
            mc_a: int = 1,
            mc_b: int = 1,
            sk_override: bool | None = None,
            emit_alt_sk: bool = False,
        ) -> bool:
            if len(branches) >= self.max_candidates:
                return False
            if bn not in valid_bns:
                return False
            if wn is None or wk is None:
                d_wn, d_wk = self._default_wn_wk(problem, bn, bk)
                wn = d_wn if wn is None else wn
                wk = d_wk if wk is None else wk
            bm_aligned = self._align_bm(problem, bm, max_bm)
            tile = self._make_tile(
                problem,
                mode=mode,
                bm=bm_aligned,
                bn=bn,
                bk=bk,
                wn=wn,
                wk=wk,
                ctas=ctas,
                multi_cast_a=mc_a,
                multi_cast_b=mc_b,
                tile_cache=tile_cache,
            )
            if tile is None:
                return False
            schedules = (sk_override,) if sk_override is not None else self._pick_schedules(problem, tile)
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
            if tpe <= 8.0:
                # Regime 1 (MoE Small-M): plain WGMMA with multi-CTA dominates tiny tpe;
                # keep warp_spec and wide bn=256/512 in Top-4.
                bm_lead = min(24, max(8, self._align_bm(problem, max(8, math.ceil(tpe * 1.5)), max_bm)))
                lead_mode = "plain" if (tpe <= 4.0 or is_indexed) else "warp_spec"
                alt_mode = "warp_spec" if lead_mode == "plain" else "plain"
                use_bn256_moe_r1 = bn_256 is not None and (
                    (is_h20 and eff_n >= 512) or (eff_n >= 1024 and tpe >= 2.0)
                )
                bn_lead = bn_256 if use_bn256_moe_r1 else bn_128
                wn_lead = 64 if (bn_lead == 256 and bm_lead <= 24) else (32 if bn_lead >= 128 else 16)
                for c in (4, 3, 2, 1):
                    if emit(lead_mode, bm_lead, bn_lead, primary_bk, wn=wn_lead, ctas=c):
                        break
                for c in (4, 3, 2, 1):
                    if emit(alt_mode, bm_lead, bn_lead, primary_bk, wn=wn_lead, ctas=c):
                        break
                other_bn = bn_128 if bn_lead != bn_128 else bn_256
                if other_bn is not None:
                    wn_other = 64 if (other_bn == 256 and bm_lead <= 24) else (32 if other_bn >= 128 else 16)
                    for c in (4, 3, 2, 1):
                        if emit(lead_mode, bm_lead, other_bn, primary_bk, wn=wn_other, ctas=c):
                            break
                if bn_512 is not None:
                    for c in (3, 2, 1):
                        if emit(lead_mode, bm_lead, bn_512, primary_bk, wn=64, ctas=c):
                            break
                for abk in alt_bks:
                    for c in (4, 3, 2, 1):
                        if emit(lead_mode, bm_lead, bn_lead, abk, wn=wn_lead, ctas=c):
                            break
                    for c in (3, 2, 1):
                        if emit(alt_mode, bm_lead, bn_128, abk, ctas=c):
                            break
                emit("tma", bm_lead, bn_lead, primary_bk, wn=wn_lead, ctas=2)
                emit(lead_mode, 8, bn_128, primary_bk, ctas=4, emit_alt_sk=True)
                if bn_256 is not None:
                    emit(alt_mode, bm_lead, bn_256, primary_bk, wn=32, ctas=2)
                if bn_64 is not None:
                    emit(lead_mode, bm_lead, bn_64, primary_bk, wn=16, ctas=3)
            elif tpe <= 64.0:
                # Regime 2 (MoE Medium-M): warp_spec leads; bn=256 (wn=32/64) vs bn=128 ctas=2 vs bn=512.
                bm_ws = min(max_bm, max(24, self._align_bm(problem, math.ceil(tpe * 1.1), max_bm)))
                bm_c2 = min(64, max(24, self._align_bm(problem, math.ceil(tpe * 0.85), max_bm)))
                bn_lead = bn_256 if bn_256 is not None else bn_128
                wn_256 = 64 if bm_ws <= 32 else 32
                if bn_lead == 256:
                    if bm_ws >= 32:
                        emit("warp_spec", bm_ws, 256, primary_bk, wn=32, ctas=1)
                        emit("warp_spec", bm_ws, 256, primary_bk, wn=wn_256, ctas=2)
                    elif not emit("warp_spec", bm_ws, 256, primary_bk, wn=wn_256, ctas=2):
                        emit("warp_spec", bm_ws, 256, primary_bk, wn=32, ctas=1)
                    emit("warp_spec", bm_c2, bn_128, primary_bk, ctas=2)
                    if alt_bks:
                        emit("warp_spec", bm_ws, 256, alt_bks[0], wn=32, ctas=1)
                else:
                    emit("warp_spec", bm_c2, bn_128, primary_bk, ctas=2)
                    emit("warp_spec", bm_ws, bn_128, primary_bk, ctas=1)
                    if alt_bks:
                        emit("warp_spec", bm_c2, bn_128, alt_bks[0], ctas=2)
                if bn_512 is not None:
                    emit("warp_spec", min(48, bm_c2), bn_512, primary_bk, wn=64, ctas=1)
                if bm_c2 <= 48:
                    emit("plain", bm_c2, bn_lead, primary_bk, wn=wn_256 if bn_lead == 256 else 32, ctas=2)
                for abk in alt_bks:
                    if bn_256 is not None:
                        emit("warp_spec", bm_ws, 256, abk, wn=32, ctas=1)
                    emit("warp_spec", bm_c2, bn_128, abk, ctas=2)
                if bn_256 is not None:
                    emit("warp_spec", bm_ws, 256, primary_bk, wn=32, ctas=1, emit_alt_sk=True)
                emit("warp_spec", bm_ws, bn_128, primary_bk, ctas=1, emit_alt_sk=True)
                if a_bits == 8 and bn_128 == 128:
                    emit("warp_spec", bm_ws, 128, primary_bk, wn=16, ctas=1)
            else:
                # Regime 3 (MoE Large-M): saturated compute-bound warp_spec WGMMA.
                bm_uncapped = min(max_bm, max(64, self._align_bm(problem, math.ceil(tpe * 1.1), max_bm)))
                has_partial_a8 = self._has_partial_accum_a8(problem)
                bm_big = min(bm_uncapped, 64 if not is_same_width else 96) if has_partial_a8 else bm_uncapped
                bm_c2 = min(
                    128 if not is_h20 else 64, max(48, self._align_bm(problem, math.ceil(tpe * 0.5), max_bm))
                )
                # For mixed-width A8 with dual partial accumulators (e.g. FP8xW2/W3/FP6, INT8xW2/W3/W5),
                # tall [128, 128] wn=16 halves A-traffic; INT8xW4 has fast unpack and prefers [64, 256] wn=32.
                is_int8_w4 = layer.a_dtype == dtypes.int8 and layer.b_dtype.num_bits == 4
                if has_partial_a8 and not is_same_width and not is_int8_w4 and bn_128 == 128 and not is_h20:
                    bm_w16 = min(128, bm_uncapped)
                    emit("warp_spec", bm_w16, 128, primary_bk, wn=16, ctas=1)
                if is_h20:
                    # H20 is compute-bound above M~32: prefer 2-CTA bn=128 with smaller bm
                    # to minimize M-padding TFLOPS waste and keep both WGMMA pipelines full.
                    emit("warp_spec", bm_c2, bn_128, primary_bk, wn=32, ctas=2)
                    if bn_256 is not None:
                        emit("warp_spec", bm_big, 256, primary_bk, wn=32, ctas=1)
                else:
                    if bn_256 is not None:
                        emit("warp_spec", bm_big, 256, primary_bk, wn=32, ctas=1)
                    emit("warp_spec", bm_c2, bn_128, primary_bk, wn=32, ctas=2)
                emit("warp_spec", bm_big, bn_128, primary_bk, wn=32, ctas=1)
                if bn_512 is not None:
                    emit("warp_spec", min(48, bm_big), bn_512, primary_bk, wn=64, ctas=1)
                if a_bits == 8 and bn_128 == 128:
                    emit("warp_spec", min(128, bm_uncapped), 128, primary_bk, wn=16, ctas=1)
                for abk in alt_bks:
                    if bn_256 is not None:
                        emit("warp_spec", bm_big, 256, abk, wn=32, ctas=1)
                    emit("warp_spec", bm_c2, bn_128, abk, wn=32, ctas=2)
                    emit("warp_spec", bm_big, bn_128, abk, wn=32, ctas=1)
                for extra_bm in (64, 96, 128, 160):
                    if extra_bm <= max_bm and bn_256 is not None:
                        emit("warp_spec", extra_bm, 256, primary_bk, wn=32, ctas=1)
        else:
            # Dense WGMMA: 3-regime constructive branches.
            m = problem.shape_m
            bm_tight = self._align_bm(problem, m, max_bm)
            n_tiles_128 = max(1, math.ceil(eff_n / bn_128))
            sat_tiles = math.ceil(m / 64) * n_tiles_128

            if m <= 32:
                # Regime 1 (Dense Small-M): plain vs warp_spec on tight bm; bn=128 primary + bn=256/64.
                # On H20 (high HBM3 BW/SM), wide-N deep-K small-M is 100% weight-BW bound so
                # TMA warp_spec with bn=256 saturates HBM3 cleanly (wins 55/58 on H20).
                is_h20_wide_deep = is_h20 and bn_256 is not None and eff_n >= 2048 and eff_k >= 4096
                if is_h20_wide_deep:
                    bn_lead = 256
                    lead_mode = "warp_spec"
                else:
                    use_narrow_a8_bn64 = bn_64 is not None and a_bits == 8 and eff_n <= 512 and m <= 16
                    use_bn64 = bn_64 is not None and (eff_n <= 256 or use_narrow_a8_bn64)
                    bn_lead = bn_64 if use_bn64 else bn_128
                    lead_mode = (
                        "warp_spec"
                        if (
                            (bn_lead == 64 and eff_k >= 2048 and not use_narrow_a8_bn64)
                            or (a_bits == 8 and primary_bk == 256)
                        )
                        else ("plain" if (m <= 16 or eff_k <= 1024) else "warp_spec")
                    )
                alt_mode = "warp_spec" if lead_mode == "plain" else "plain"
                prefer_c2_small = not is_h20_wide_deep and math.ceil(eff_n / bn_lead) > num_sms
                c_lead = 2 if prefer_c2_small else 1
                c_alt = 1 if prefer_c2_small else 2
                bm_r1 = 8 if is_tiny_l2_dense else bm_tight
                emit(lead_mode, bm_r1, bn_lead, primary_bk, ctas=c_lead, emit_alt_sk=True)
                emit(alt_mode, bm_r1, bn_lead, primary_bk, ctas=c_lead, emit_alt_sk=False)
                if alt_bks:
                    use_c2_alt_bk = not is_h20 and a_bits == 16 and alt_bks[0] == 64 and m > 16
                    alt_bk_ctas = 2 if use_c2_alt_bk else c_lead
                    emit(lead_mode, bm_r1, bn_lead, alt_bks[0], ctas=alt_bk_ctas, emit_alt_sk=False)
                if bn_lead == 64 and bn_128 == 128:
                    emit(lead_mode, bm_r1, 128, primary_bk, ctas=c_lead, emit_alt_sk=False)
                emit(lead_mode, bm_r1, bn_lead, primary_bk, ctas=c_alt, emit_alt_sk=False)
                if bm_r1 != bm_tight:
                    emit(lead_mode, bm_tight, bn_lead, primary_bk, ctas=c_lead, emit_alt_sk=False)
                if is_h20_wide_deep:
                    emit("plain", bm_tight, bn_128, primary_bk, ctas=1, emit_alt_sk=False)
                    emit("warp_spec", bm_tight, bn_128, primary_bk, ctas=1, emit_alt_sk=False)
                elif bn_256 is not None:
                    emit(alt_mode, bm_tight, bn_256, primary_bk, wn=32, ctas=1, emit_alt_sk=False)
                    emit(lead_mode, bm_tight, bn_256, primary_bk, wn=64, ctas=1, emit_alt_sk=False)
                for abk in alt_bks:
                    emit(lead_mode, bm_tight, bn_lead, abk, ctas=1, emit_alt_sk=False)
                    emit(alt_mode, bm_tight, bn_lead, abk, ctas=1, emit_alt_sk=False)
                emit("tma", bm_tight, bn_lead, primary_bk, ctas=1, emit_alt_sk=False)
                emit(alt_mode, bm_tight, bn_lead, primary_bk, ctas=2, emit_alt_sk=False)
                if a_bits == 8 and bn_lead == 128:
                    emit("warp_spec", bm_tight, 128, primary_bk, wn=16, ctas=1, emit_alt_sk=False)
                if bn_64 is not None and bn_lead != 64:
                    emit(lead_mode, bm_tight, 64, primary_bk, wn=16, ctas=1, emit_alt_sk=False)
                if bm_tight > 8:
                    emit(lead_mode, max(8, bm_tight // 2), bn_lead, primary_bk, ctas=1, emit_alt_sk=False)
            elif m <= 256 or sat_tiles < 2 * num_sms:
                # Regime 2 (Dense Wave-Transition): under Stream-K, tight bm maximizes weight reuse
                # and TC efficiency; under DP, wave-matched bm avoids tail-wave waste.
                has_partial_a8 = self._has_partial_accum_a8(problem)
                is_int8_w4 = layer.a_dtype == dtypes.int8 and layer.b_dtype.num_bits == 4
                bn_lead = bn_64 if (bn_64 is not None and eff_n <= 256) else bn_128
                use_w16_c1 = (
                    a_bits == 8
                    and bn_lead == 128
                    and (is_h20 or (has_partial_a8 and not is_same_width and not is_int8_w4))
                )
                max_bm_r2_c1 = min(max_bm, 128 if use_w16_c1 else (96 if has_partial_a8 else max_bm))
                max_bm_r2_c2 = min(max_bm, 96 if has_partial_a8 else 128)
                bm_w1 = self._wave_matched_bm(
                    problem, bn=bn_lead, ctas=1, mc_a=1, max_bm=max_bm_r2_c1, min_bm=16
                )
                bm_w2 = self._wave_matched_bm(
                    problem, bn=bn_lead, ctas=2, mc_a=1, max_bm=max_bm_r2_c2, min_bm=16
                )
                is_sk_deep_k = (
                    eff_k >= 2048 and n_tiles_128 >= 4 and math.ceil(m / bm_tight) * n_tiles_128 < num_sms
                )
                bm_primary = bm_tight if (is_sk_deep_k and m <= max_bm_r2_c1) else bm_w1
                wn_r2_c1 = 16 if (use_w16_c1 and bm_primary >= 32) else None
                # On Hopper, bn=128 wn=32 is a 1-WG CTA; 2 CTAs/SM saturates both WGMMA slots
                # whenever the grid has >= num_sms tiles (even at bm=128).
                # For wide N (>= 2048) and M >= 96 without partial A8 accum, 2-WG bn=256 leads.
                prefer_bn256 = (
                    bn_256 is not None
                    and not is_h20
                    and not self._has_partial_accum_a8(problem)
                    and ((m >= 96 and eff_n >= 2048) or (m >= 48 and eff_n >= 8192 and eff_k >= 8192))
                )
                bm_256 = None
                if bn_256 is not None:
                    max_bm_256 = (
                        64
                        if (self._has_partial_accum_a8(problem) and not is_same_width)
                        else (96 if self._has_partial_accum_a8(problem) else max_bm)
                    )
                    bm_256 = self._wave_matched_bm(
                        problem, bn=256, ctas=1, mc_a=1, max_bm=min(max_bm, max_bm_256), min_bm=24
                    )
                    bm_256_lead = (
                        bm_tight
                        if (
                            eff_k >= 2048
                            and m <= max_bm_256
                            and math.ceil(m / bm_tight) * math.ceil(eff_n / 256) < num_sms
                        )
                        else bm_256
                    )
                prefer_c2 = (
                    (not is_sk_deep_k or (n_tiles_128 > num_sms // 2 and eff_k <= 4096))
                    and bm_w2 <= 128
                    and (math.ceil(m / bm_w2) * n_tiles_128 >= num_sms)
                )
                if prefer_bn256 and bm_256 is not None:
                    emit("warp_spec", bm_256_lead, 256, primary_bk, wn=32, ctas=1, emit_alt_sk=False)
                is_tiny_l2_plain = is_tiny_l2_dense and m <= 512 and bm_w1 <= 32
                if is_tiny_l2_plain:
                    emit("plain", bm_w1, bn_lead, primary_bk, ctas=1, emit_alt_sk=False)
                    emit("plain", bm_w2, bn_lead, primary_bk, ctas=2, emit_alt_sk=False)
                if prefer_c2:
                    emit("warp_spec", bm_w2, bn_lead, primary_bk, ctas=2, emit_alt_sk=False)
                    if (
                        not emit(
                            "warp_spec",
                            bm_primary,
                            bn_lead,
                            primary_bk,
                            wn=wn_r2_c1,
                            ctas=1,
                            emit_alt_sk=False,
                        )
                        and bn_lead == 128
                        and has_partial_a8
                    ):
                        emit("warp_spec", 64, 128, primary_bk, wn=16, ctas=1, emit_alt_sk=False)
                else:
                    if (
                        not emit(
                            "warp_spec",
                            bm_primary,
                            bn_lead,
                            primary_bk,
                            wn=wn_r2_c1,
                            ctas=1,
                            emit_alt_sk=False,
                        )
                        and bn_lead == 128
                        and has_partial_a8
                    ):
                        emit("warp_spec", 64, 128, primary_bk, wn=16, ctas=1, emit_alt_sk=False)
                    emit("warp_spec", bm_w2, bn_lead, primary_bk, ctas=2, emit_alt_sk=False)
                if alt_bks:
                    emit("warp_spec", bm_primary, bn_lead, alt_bks[0], wn=wn_r2_c1, ctas=1, emit_alt_sk=False)
                if bm_w1 != bm_primary:
                    emit("warp_spec", bm_w1, bn_lead, primary_bk, ctas=1, emit_alt_sk=False)
                if bn_256 is not None and bm_256 is not None and not prefer_bn256:
                    emit("warp_spec", bm_256, 256, primary_bk, wn=32, ctas=1, emit_alt_sk=False)
                elif prefer_bn256 and bm_256 is not None and bm_256_lead != bm_256:
                    emit("warp_spec", bm_256, 256, primary_bk, wn=32, ctas=1, emit_alt_sk=False)
                if a_bits == 8 and bn_lead == 128:
                    emit("warp_spec", bm_w1, 128, primary_bk, wn=16, ctas=1, emit_alt_sk=False)
                if bm_w1 <= 64:
                    emit("plain", bm_w1, bn_lead, primary_bk, ctas=1, emit_alt_sk=False)
                    emit("plain", bm_w2, bn_lead, primary_bk, ctas=2, emit_alt_sk=False)
                if can_mc_a_128 and bm_w1 >= 64:
                    emit("warp_spec", bm_w1, 128, primary_bk, ctas=1, mc_a=2, emit_alt_sk=False)
                emit("warp_spec", bm_w1, bn_lead, primary_bk, ctas=1, emit_alt_sk=True)
                for abk in alt_bks:
                    emit("warp_spec", bm_w1, bn_lead, abk, ctas=1, emit_alt_sk=False)
                    emit("warp_spec", bm_w2, bn_lead, abk, ctas=2, emit_alt_sk=False)
                    if bn_256 is not None:
                        emit("warp_spec", bm_256, 256, abk, wn=32, ctas=1, emit_alt_sk=False)
                if bm_tight != bm_w1:
                    emit("warp_spec", bm_tight, bn_lead, primary_bk, ctas=1, emit_alt_sk=False)
            else:
                # Regime 3 (Dense Saturated Compute-Bound): warp_spec dominates (>95%).
                has_partial_a8 = self._has_partial_accum_a8(problem)
                max_bm_256 = (
                    64 if (has_partial_a8 and not is_same_width) else (96 if has_partial_a8 else max_bm)
                )
                max_bm_128_w32 = 96 if has_partial_a8 else max_bm
                max_bm_128_w16 = 128 if has_partial_a8 else max_bm
                bm_256 = (
                    self._wave_matched_bm(
                        problem, bn=256, ctas=1, mc_a=1, max_bm=min(max_bm, max_bm_256), min_bm=64
                    )
                    if bn_256
                    else max_bm
                )
                # Prefer 4-stage pipeline over 3-stage on Hopper bn=256: stepping bm down slightly
                # (192->176 or 256->192) recovers a 4th TMA stage and avoids HBM latency stalls.
                if bn_256 is not None and not is_h20 and bm_256 >= 192:
                    d_wn, d_wk = self._default_wn_wk(problem, 256, primary_bk)
                    t_cur = self._make_tile(
                        problem, mode="warp_spec", bm=bm_256, bn=256, bk=primary_bk,
                        wn=d_wn, wk=d_wk, ctas=1, tile_cache=tile_cache,
                    )
                    if t_cur is not None and t_cur["num_stages"] <= 3:
                        for stepped_bm in (192, 176, 160):
                            if stepped_bm >= bm_256:
                                continue
                            t_step = self._make_tile(
                                problem, mode="warp_spec", bm=stepped_bm, bn=256, bk=primary_bk,
                                wn=d_wn, wk=d_wk, ctas=1, tile_cache=tile_cache,
                            )
                            if t_step is not None and t_step["num_stages"] >= 4:
                                bm_256 = stepped_bm
                                break
                bm_128_c2 = self._wave_matched_bm(
                    problem, bn=bn_128, ctas=2, mc_a=1, max_bm=min(128, max_bm_128_w32), min_bm=48
                )
                bm_128_c1 = self._wave_matched_bm(
                    problem, bn=bn_128, ctas=1, mc_a=1, max_bm=min(max_bm, max_bm_128_w32), min_bm=64
                )
                bm_128_w16 = self._wave_matched_bm(
                    problem, bn=bn_128, ctas=1, mc_a=1, max_bm=min(max_bm, max_bm_128_w16), min_bm=64
                )
                is_int8_w4 = layer.a_dtype == dtypes.int8 and layer.b_dtype.num_bits == 4
                prefer_bn128_r3 = (
                    is_h20
                    or bn_256 is None
                    or (has_partial_a8 and not is_same_width and not is_int8_w4 and m > 64)
                )
                if prefer_bn128_r3:
                    if is_h20 or bn_256 is None:
                        emit("warp_spec", bm_128_c2, bn_128, primary_bk, wn=32, ctas=2, emit_alt_sk=False)
                        if bn_256 is not None:
                            emit("warp_spec", bm_256, 256, primary_bk, wn=32, ctas=1, emit_alt_sk=False)
                        if a_bits == 8 and bn_128 == 128:
                            if not emit(
                                "warp_spec", bm_128_w16, 128, primary_bk, wn=16, ctas=1, emit_alt_sk=False
                            ):
                                emit("warp_spec", 64, 128, primary_bk, wn=16, ctas=1, emit_alt_sk=False)
                        emit("warp_spec", bm_128_c1, bn_128, primary_bk, wn=32, ctas=1, emit_alt_sk=False)
                    else:
                        if a_bits == 8 and bn_128 == 128:
                            if not emit(
                                "warp_spec", bm_128_w16, 128, primary_bk, wn=16, ctas=1, emit_alt_sk=False
                            ):
                                emit("warp_spec", 64, 128, primary_bk, wn=16, ctas=1, emit_alt_sk=False)
                        emit("warp_spec", bm_128_c1, bn_128, primary_bk, wn=32, ctas=1, emit_alt_sk=False)
                        emit("warp_spec", bm_128_c2, bn_128, primary_bk, wn=32, ctas=2, emit_alt_sk=False)
                        emit("warp_spec", bm_256, 256, primary_bk, wn=32, ctas=1, emit_alt_sk=False)
                else:
                    mc_a_256 = 2 if (can_mc_a_256 and eff_n >= 1024) else 1
                    emit(
                        "warp_spec", bm_256, 256, primary_bk, wn=32, ctas=1, mc_a=mc_a_256, emit_alt_sk=False
                    )
                    emit("warp_spec", bm_128_c2, bn_128, primary_bk, wn=32, ctas=2, emit_alt_sk=False)
                    if a_bits == 8 and bn_128 == 128:
                        if not emit(
                            "warp_spec", bm_128_w16, 128, primary_bk, wn=16, ctas=1, emit_alt_sk=False
                        ):
                            emit("warp_spec", 64, 128, primary_bk, wn=16, ctas=1, emit_alt_sk=False)
                    if mc_a_256 == 2:
                        emit("warp_spec", bm_256, 256, primary_bk, wn=32, ctas=1, mc_a=1, emit_alt_sk=False)
                    emit("warp_spec", bm_128_c1, bn_128, primary_bk, wn=32, ctas=1, emit_alt_sk=False)
                if can_mc_a_128 and bn_128 == 128:
                    emit("warp_spec", bm_128_c1, 128, primary_bk, wn=32, ctas=1, mc_a=2, emit_alt_sk=False)
                if self.use_multicast and bn_256 is not None and math.ceil(m / bm_256) >= 2:
                    emit("warp_spec", bm_256, 256, primary_bk, wn=32, ctas=1, mc_b=2, emit_alt_sk=False)
                for abk in alt_bks:
                    if bn_256 is not None:
                        emit("warp_spec", bm_256, 256, abk, wn=32, ctas=1, emit_alt_sk=False)
                    emit("warp_spec", bm_128_c2, bn_128, abk, wn=32, ctas=2, emit_alt_sk=False)
                    if a_bits == 8 and bn_128 == 128:
                        emit("warp_spec", bm_128_c1, 128, abk, wn=16, ctas=1, emit_alt_sk=False)
                if bn_256 is not None:
                    emit("warp_spec", bm_256, 256, primary_bk, wn=32, ctas=1, emit_alt_sk=True)
                emit("warp_spec", bm_128_c2, bn_128, primary_bk, wn=32, ctas=2, emit_alt_sk=True)
                if bn_64 is not None:
                    emit("warp_spec", min(128, max_bm), 64, primary_bk, wn=16, ctas=1, emit_alt_sk=False)

        # Fallback if tight resource limits rejected all preferred branches.
        if not branches:
            for mode in ("warp_spec", "plain", "tma"):
                for bn in valid_bns:
                    for bk in bks:
                        emit(mode, min(64, max_bm), bn, bk, ctas=1)

        if not branches:
            return
        yield from self._finalize_proposed_configs(problem, branches)

    def _refine_plain_wgmma(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        validate,
    ) -> Iterator[dict[str, Any]]:
        layer = problem.layer_config
        bm, _, bk = config["block_shape"]
        _, _, wk = config["warp_shape"]
        is_moe = self._is_moe(problem)
        is_indexed = problem.gemm_type == GemmType.INDEXED
        max_plain_ctas = 4 if is_moe else 3
        if not is_moe and not config["use_stream_k"]:
            max_plain_ctas = min(max_plain_ctas, self._max_useful_dp_ctas(problem, config))
        cta_deltas = (1,) if is_moe else (1, -1)
        device = problem.device
        assert device.num_sms is not None
        shape_n = layer.shape_n - layer.pad_shape_n
        multi_cast_a, multi_cast_b, cluster_size = self._get_cluster_dims(config)
        total_groups = math.ceil(problem.shape_m / (bm * multi_cast_b)) * math.ceil(
            shape_n / (config["block_shape"][1] * multi_cast_a)
        )

        for delta in cta_deltas:
            next_cta = config["num_ctas_per_sm"] + delta
            if 1 <= next_cta <= max_plain_ctas:
                next_sk = config["use_stream_k"]
                next_cta_groups = max(1, (device.num_sms // cluster_size) * next_cta)
                if not is_moe and next_sk and total_groups % next_cta_groups == 0:
                    next_sk = False
                stage_opts = range(config["num_stages"], 2, -1) if delta > 0 else (config["num_stages"],)
                for next_stages in stage_opts:
                    resized = validate(
                        self._apply_schedule(
                            problem,
                            config | {"num_ctas_per_sm": next_cta, "num_stages": next_stages},
                            next_sk,
                        )
                    )
                    if resized is not None:
                        yield resized
                        break

        current_tma = bool(config.get("use_tma", False))
        next_tma = not current_tma
        # Strip explicit per-operand TMA flags from normalized seeds before toggling use_tma.
        tma_base = {key: value for key, value in config.items() if key not in _PER_OPERAND_TMA_KEYS}
        use_tma_c_after_flip = (
            next_tma
            and not is_indexed
            and not is_moe
            and bm >= 32
            and (wk == bk or layer.use_packed_k_layout)
        )
        tma_patch: dict[str, Any] = {
            "use_tma": next_tma,
            "use_tma_c": use_tma_c_after_flip,
        }
        if next_tma and is_indexed:
            tma_patch["use_tma_a"] = False
        if layer.is_group_input_scale:
            tma_patch["use_tma_as"] = next_tma and self._can_use_tma_as(problem, bm)
        tma_flipped = validate(tma_base | tma_patch)
        if tma_flipped is not None:
            yield tma_flipped

        if is_moe and current_tma and not is_indexed and bm <= 32:
            tma_a_flipped = validate(config | {"use_tma_a": not config.get("use_tma_a", True)})
            if tma_a_flipped is not None:
                yield tma_a_flipped

    def _refine_warp_spec_wgmma(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        max_stages: int,
        cluster_size: int,
        validate,
    ) -> Iterator[dict[str, Any]]:
        layer = problem.layer_config
        bm, _, bk = config["block_shape"]
        _, _, wk = config["warp_shape"]
        is_moe = self._is_moe(problem)
        is_indexed = problem.gemm_type == GemmType.INDEXED

        current_tma_c = bool(config.get("use_tma_c", False))
        # Only try enabling TMA-C (0->1); disabling TMA-C (1->0) rarely improves latency.
        if not current_tma_c and not is_indexed and (wk == bk or layer.use_packed_k_layout):
            tma_c_flipped = validate(config | {"use_tma_c": True})
            if tma_c_flipped is not None:
                yield tma_c_flipped

        if is_moe and not is_indexed and bm <= 32:
            tma_a_flipped = validate(config | {"use_tma_a": not config.get("use_tma_a", True)})
            if tma_a_flipped is not None:
                yield tma_a_flipped

        can_bump_indexed_regs = (
            is_indexed
            and bm > 64
            and config["num_ctas_per_sm"] <= 2
            and config.get("producer_registers") != 56
        )
        if can_bump_indexed_regs:
            producer_regs_cfg = validate(config | {"producer_registers": 56})
            if producer_regs_cfg is not None:
                yield producer_regs_cfg

        current_reuse = config.get("smem_reuse_mode", "all_stages")
        if current_reuse == "none":
            alt_reuses: tuple[str, ...] = ("last_stage",)
        elif current_reuse == "all_stages":
            alt_reuses = ("none", "last_stage") if is_moe else ("last_stage",)
        else:
            alt_reuses = ("none",)
        for alt_reuse in alt_reuses:
            for next_stages in dict.fromkeys(
                (max_stages, config["num_stages"], max(3, config["num_stages"] - 1))
            ):
                reused = validate(
                    self._with_num_stages(problem, config | {"smem_reuse_mode": alt_reuse}, next_stages)
                )
                if reused is not None:
                    yield reused
                    break

        if is_moe and cluster_size == 1:
            max_ws_ctas = 4 if bm <= 48 else 2
            for delta in (1, -1):
                next_cta = config["num_ctas_per_sm"] + delta
                if 1 <= next_cta <= max_ws_ctas:
                    stage_opts = range(config["num_stages"], 2, -1) if delta > 0 else (config["num_stages"],)
                    for next_stages in stage_opts:
                        cta_patch: dict[str, Any] = {
                            "num_ctas_per_sm": next_cta,
                            "num_stages": next_stages,
                        }
                        if next_cta >= 2 and (config.get("producer_registers") or 24) > 24:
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

        # Only try disabling multicast back to 1x1; enabling/flipping cluster dims in refine is redundant.
        can_disable_multicast = (
            not is_moe and self.use_multicast and config["num_ctas_per_sm"] == 1 and cluster_size > 1
        )
        if can_disable_multicast:
            mc_base = config | {
                "multi_cast_size_a": 1,
                "multi_cast_size_b": 1,
                "raster_group_m": None,
            }
            mc_cfg = validate(self._apply_schedule(problem, mc_base, config["use_stream_k"]))
            if mc_cfg is not None:
                yield mc_cfg

    def refine(
        self, problem: TuningProblem, config: dict[str, Any], *, level: int = 1
    ) -> Iterator[dict[str, Any]]:
        if level <= 0 or not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        bm, bn, bk = config["block_shape"]
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        multi_cast_a, multi_cast_b, cluster_size = self._get_cluster_dims(config)
        m_tiles = math.ceil(problem.shape_m / bm)
        m_groups = math.ceil(problem.shape_m / (bm * multi_cast_b))
        n_groups = math.ceil(shape_n / (bn * multi_cast_a))
        k_iters = math.ceil(shape_k / bk)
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
        can_flip_sk = self._can_flip_stream_k_in_refine(problem, config)
        if can_flip_sk:
            next_sk = not config["use_stream_k"]
            flip_base = config
            if not is_moe and not next_sk and config["num_ctas_per_sm"] > max_dp_ctas:
                flip_base = config | {"num_ctas_per_sm": max_dp_ctas}
            flipped = validate(self._apply_schedule(problem, flip_base, next_sk))
            if flipped is not None:
                yield flipped

        if layer.is_group_input_scale:
            late_as_flipped = validate(
                config | {"wgmma_use_late_as": not config.get("wgmma_use_late_as", False)}
            )
            if late_as_flipped is not None:
                yield late_as_flipped

        split_flipped = validate(
            config | {"wgmma_split_issue_wait": not config.get("wgmma_split_issue_wait", False)}
        )
        if split_flipped is not None:
            yield split_flipped

        a_bits = layer.a_dtype.num_bits
        is_same_width = a_bits == layer.b_dtype.num_bits
        if a_bits == 16 and not is_same_width and config["num_ctas_per_sm"] >= 2:
            mode_stage_cap = 4
        else:
            mode_stage_cap = 6 if is_warp_spec else 5
        stage_cap = 8 if level >= 2 else max(mode_stage_cap, config["num_stages"])
        max_stages = min(stage_cap, max(3, k_iters))
        if level >= 2:
            stage_list = [s for s in range(3, max_stages + 1) if s != config["num_stages"]]
        else:
            stage_list = [
                config["num_stages"] + d for d in (1, -1) if 3 <= config["num_stages"] + d <= max_stages
            ]
        for next_stages in stage_list:
            staged = validate(self._with_num_stages(problem, config, next_stages))
            if staged is not None:
                yield staged

        if not is_warp_spec:
            yield from self._refine_plain_wgmma(problem, config, validate=validate)
        else:
            yield from self._refine_warp_spec_wgmma(
                problem,
                config,
                max_stages=max_stages,
                cluster_size=cluster_size,
                validate=validate,
            )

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

        yield from self._refine_evict_and_raster(
            problem,
            config,
            level=level,
            validate=validate,
            m_tiles=m_tiles,
            n_tiles=n_groups,
            m_groups=m_groups,
            n_groups=n_groups,
            cluster_size=cluster_size,
            multi_cast_a=multi_cast_a,
            multi_cast_b=multi_cast_b,
            allow_moe_evict=True,
            allow_disable_dense=False,
        )


class Sm90H20WgmmaStrategy(Sm90WgmmaStrategy):
    """Dense WGMMA (mma_type='wgmma') strategy for Hopper H20 (low-TFLOPS SM90)."""

    name: ClassVar[str] = "sm90_h20_wgmma"
    use_multicast: ClassVar[bool] = False
    compute_to_bw_scale: ClassVar[float] = 3.2

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and cls._is_h20_device(device)
