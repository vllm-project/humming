import math
from collections.abc import Iterator
from typing import Any, ClassVar

from humming import dtypes
from humming.config import GemmType
from humming.tune.candidate import TuningProblem
from humming.tune.experimental.strategies.base import BaseMmaStrategy, _ProblemEvalContext
from humming.utils.math import round_up

_TMA_MMA_CLEAN_M_STEPS = (8, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256)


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
                is_valid_b = (
                    layer.b_dtype.num_bits <= 8
                    and not (layer.use_raw_weight and layer.a_dtype.num_bits != layer.b_dtype.num_bits)
                    and not (
                        layer.b_dtype.is_integer_type
                        and (layer.b_dtype.is_signed or layer.b_dtype.num_bits >= 8)
                    )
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
        if layer.shape_k % block[2] != 0 or layer.shape_n % block[1] != 0:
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
        if not self._is_moe(problem) and use_stream_k and num_stages >= 5:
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
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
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
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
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

    def _score_config(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        eval_ctx: _ProblemEvalContext | None = None,
    ) -> float:
        """Physical SM-cycle latency estimator for SM90/SM10x TMA MMA."""
        if eval_ctx is None:
            eval_ctx = self._make_eval_context(problem)
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        use_sk = bool(config["use_stream_k"])
        lctx = eval_ctx.layer
        ts = eval_ctx.get_tile_static(config)
        bm, bn, bk = ts.bm, ts.bn, ts.bk
        wk = ts.wk
        ctas = ts.ctas
        use_ws = ts.use_ws
        use_tma = ts.use_tma
        multi_cast_b = ts.mc_b
        a_bits, b_bits = lctx.a_bits, lctx.b_bits
        k_scale = lctx.k_scale
        is_moe = lctx.is_moe
        warps_m, warps_k, math_warps = ts.warps_m, ts.warps_k, ts.math_warps
        tiles = eval_ctx.get_tile_geometry(ts)[0]
        shape_n = lctx.shape_n

        k_ratio = bk / (32.0 * k_scale)
        is_native = a_bits == b_bits
        has_partial = self._has_partial_accum(problem)

        active_ctas = ctas if use_sk else min(ctas, max(1, (tiles + device.num_sms - 1) // device.num_sms))
        total_math_warps = math_warps * active_ctas

        per_cta_eff = 1.85 if math_warps < 4 else 1.0
        if bm <= 16 and total_math_warps >= 12:
            sched_eff = per_cta_eff * 0.92
        else:
            sched_eff = per_cta_eff * (
                1.0 if total_math_warps >= 8 else (1.14 if total_math_warps >= 4 else 1.35)
            )
        is_int4_a = layer.a_dtype == dtypes.int4
        is_int4_ws_fast = (
            is_moe
            and is_int4_a
            and bm == 8
            and bn == 128
            and math_warps >= 8
            and ctas >= 2
            and self._moe_tpe(problem) <= 12.0
        )
        is_small_bm_ws = (bm < 16) if (is_moe and is_native and a_bits == 8) else (bm <= 16)
        is_decode_ws = (
            use_ws
            and not is_int4_ws_fast
            and (
                is_small_bm_ws
                or (bn == 64 and math_warps <= 4)
                or (not is_native and (bm <= 32 or math_warps <= 4))
            )
        )
        tc_warp_eff = sched_eff * (1.12 if is_decode_ws else (0.90 if use_ws else 1.0))
        alu_warp_div = 6.0 if is_moe else 4.0
        alu_warp_eff = min(1.0, total_math_warps / alu_warp_div) / per_cta_eff
        tma_load_eff = 1.0 if is_moe else 0.94
        load_eff = (1.15 if is_decode_ws else 0.82) if use_ws else (tma_load_eff if use_tma else 1.0)

        extra_iter_clk = 0.0
        partial_depth = wk if is_moe else bk
        if has_partial and partial_depth > 64 * k_scale:
            extra_iter_clk += 140.0 * (partial_depth / (64.0 * k_scale) - 1.0)
        if a_bits == 16 and wk >= 256:
            extra_iter_clk += 90.0
        if is_moe and not is_native and a_bits >= 8 and bk >= 256 * k_scale and bm <= 32:
            extra_iter_clk += 140.0
        if not is_native and k_ratio >= 4.0 and bm * bn >= 64 * 128:
            extra_iter_clk += 80.0
        if is_decode_ws:
            extra_iter_clk += 95.0
        if multi_cast_b > 1:
            extra_iter_clk += 35.0
        split_k_epilogue = 0.0
        is_exempt_bn64_split_k = bn == 64 and (has_partial or is_int4_a)
        if is_moe and warps_k >= 4 and shape_n > 256 and not is_exempt_bn64_split_k:
            extra_iter_clk += 95.0 * (warps_k - 2)
            split_k_epilogue = 240.0 * (warps_k - 2)

        iter_mult = 1.0
        if is_moe:
            if layer.a_dtype == dtypes.int8 and not self.allow_bm8_int8 and bm < 16:
                iter_mult *= 2.50
            if bm >= 160 and not problem.use_f16_accum:
                iter_mult *= 1.32

        is_h20 = device.sm_version == 90 and self._is_h20_device(device)
        epilogue_base = (
            (520.0 if is_decode_ws else 240.0) if use_ws else (160.0 if use_tma else 110.0)
        ) + split_k_epilogue
        sk_barrier = 360.0 + (260.0 if warps_k >= 4 else 0.0)
        if is_moe:
            is_m16_a8 = a_bits == 8 and (layer.a_dtype != dtypes.int8 or not self.allow_bm8_int8 or bm > 8)
            is_m16_emulated_i4 = is_int4_a and device.sm_version >= 90
            eff_bm_tc = float(round_up(bm, 16)) if (is_m16_a8 or is_m16_emulated_i4) else float(max(bm, 8))
        else:
            eff_bm_tc = float(max(bm, 16))
        spill_excess = ts.spill_partial if has_partial else ts.spill_no_partial
        return self._score_physical_cycles(
            problem,
            config,
            mma_type="mma",
            eff_bm_tc=eff_bm_tc,
            warps_m_dequant=warps_m,
            tc_warp_eff=tc_warp_eff,
            alu_warp_eff=alu_warp_eff,
            mem_warp_eff=sched_eff,
            load_eff=load_eff,
            compute_to_bw_scale=2.2 if is_h20 else 1.0,
            mem_lat_clk=460.0,
            loop_overhead_clk=95.0,
            extra_iter_clk=extra_iter_clk,
            iter_mult=iter_mult,
            spill_excess=spill_excess,
            math_warps=math_warps,
            sk_drain_mult=1.50,
            sk_barrier_clk=sk_barrier,
            epilogue_base_clk=epilogue_base,
            eval_ctx=eval_ctx,
            tile_static=ts,
        )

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
        bks = [
            bk
            for bk in raw_bks
            if layer.shape_k % bk == 0
            and self._is_depth_aligned_to_scales(problem, bk)
            and (not batch_invariant or self._is_bi_partial_accum_depth_valid(problem, bk))
        ]
        if not bks and layer.shape_k % base_k == 0 and self._is_depth_aligned_to_scales(problem, base_k):
            if not batch_invariant or self._is_bi_partial_accum_depth_valid(problem, base_k):
                bks = [base_k]
        return bks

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

    def _build_candidate_pool(
        self,
        problem: TuningProblem,
        *,
        batch_invariant: bool,
        eval_ctx: _ProblemEvalContext | None = None,
    ) -> list[dict[str, Any]]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        is_moe = self._is_moe(problem)
        eff_m = self._moe_tpe(problem) if is_moe else float(shape_m)
        shape_n = layer.shape_n - layer.pad_shape_n
        a_bits = layer.a_dtype.num_bits
        is_int4 = layer.a_dtype == dtypes.int4
        is_int8 = layer.a_dtype == dtypes.int8
        base_k = 32 * self._k_scale(problem)
        min_bm = self._min_block_m(problem)
        has_partial = self._has_partial_accum(problem)

        bks = self._get_candidate_depths(problem, batch_invariant=batch_invariant)
        if not bks:
            return []

        if is_int4:
            max_bm = 64
            anchors: tuple[int, ...] = (16, 32, 48, 64)
        elif eff_m >= 256 or problem.use_f16_accum:
            max_bm = 256
            anchors = (64, 96, 128, 192, 256)
        else:
            max_bm = 128
            anchors = (32, 48, 64, 96, 128)

        def align_bm(rows: int) -> int:
            if rows > 128:
                return min(max_bm, round_up(rows, 64))
            step = 16 if (rows >= 16 or min_bm >= 16) else 8
            return min(max_bm, max(min_bm, round_up(rows, step)))

        if eval_ctx is None:
            eval_ctx = self._make_eval_context(problem)
        pool: list[dict[str, Any]] = []
        seen_keys: set[tuple] = set()
        tile_cache = eval_ctx.layer.tile_cache
        fixed_schedules = (False,) if batch_invariant else None

        max_multi_cta_spill = 8 if is_moe else 0

        def append_if_no_multi_cta_spill(tile: dict[str, Any] | None) -> None:
            if tile is None:
                return
            if tile["num_ctas_per_sm"] >= 2:
                ts = eval_ctx.get_tile_static(tile, cache_id=True)
                spill = ts.spill_partial if has_partial else ts.spill_no_partial
                if spill > max_multi_cta_spill:
                    return
            self._append_scheduled_tile(
                problem, tile, pool, seen_keys, schedules=fixed_schedules, eval_ctx=eval_ctx
            )

        allow_plain_tma = (
            (is_moe and device.sm_version in (90, 100, 103, 107, 110))
            or is_int4
            or (is_int8 and bool(layer.use_flat_weight) and shape_n >= 4096)
        )
        for bn in (64, 128, 256):
            if layer.shape_n % bn != 0:
                continue
            is_underfilled_dense_bn256 = (
                not is_moe
                and shape_m <= 16
                and bn == 256
                and math.ceil(shape_n / 128) < int(0.75 * device.num_sms)
            )
            if is_underfilled_dense_bn256:
                continue
            block_ms = self._dynamic_block_m_candidates(
                problem,
                bn,
                min_bm=min_bm,
                max_bm=max_bm,
                align_fn=align_bm,
                ctas_options=(1, 2),
                anchors=anchors,
                clean_steps=_TMA_MMA_CLEAN_M_STEPS,
            )
            if not is_moe and not batch_invariant and shape_m <= 37 and bn <= 128 and min_bm not in block_ms:
                block_ms = [min_bm, *block_ms]
            for bm in block_ms:
                for bk in bks:
                    if a_bits == 16 and bk >= 8 * base_k and (bm > 48 or (eff_m > 48 and bn > 64)):
                        continue
                    if is_int4 and bk >= 4 * base_k and (bm > 32 or bn > 128):
                        continue
                    if a_bits == 8 and bk >= 8 * base_k and (bm > 32 or bn > 64):
                        continue

                    if bm <= 128:
                        plain_warps = self._iter_plain_warps(
                            problem, bm=bm, bn=bn, bk=bk, base_k=base_k, batch_invariant=batch_invariant
                        )
                        if bm <= 48 and bn <= 128:
                            plain_ctas: tuple[int, ...] = (1, 2, 3, 4)
                        elif is_moe and bm <= 32 and bn == 256:
                            plain_ctas = (1, 2, 3, 4)
                        elif bm <= 64 and bn <= 128:
                            plain_ctas = (1, 2, 3)
                        else:
                            plain_ctas = (1, 2)
                        max_plain_tma_bm = 128 if is_moe else 64
                        tma_opts = (False, True) if (allow_plain_tma and bm <= max_plain_tma_bm) else (False,)
                        for use_tma in tma_opts:
                            for wm, wn, wk in plain_warps:
                                if use_tma and wk != bk and not is_moe:
                                    continue
                                for ctas in plain_ctas:
                                    append_if_no_multi_cta_spill(
                                        self._make_plain_tile(
                                            problem,
                                            bm=bm,
                                            bn=bn,
                                            bk=bk,
                                            wm=wm,
                                            wn=wn,
                                            wk=wk,
                                            ctas=ctas,
                                            use_tma=use_tma,
                                            tile_cache=tile_cache,
                                        )
                                    )

                    ws_warps = self._iter_warp_spec_warps(
                        problem, bm=bm, bn=bn, bk=bk, base_k=base_k, batch_invariant=batch_invariant
                    )
                    if is_moe and bm <= 32:
                        ws_ctas: tuple[int, ...] = (1, 2, 3, 4)
                    elif is_moe and bm <= 64 and bn <= 256:
                        ws_ctas = (1, 2, 3)
                    else:
                        ws_ctas = (1, 2) if (bm <= 128 and (bn <= 128 or is_int4)) else (1,)
                    allow_mc_b = (
                        not is_moe
                        and not batch_invariant
                        and self.use_multicast
                        and shape_m >= 256
                        and bm >= 128
                        and bn >= 128
                        and shape_n >= 4096
                    )
                    for wm, wn, wk in ws_warps:
                        for ctas in ws_ctas:
                            append_if_no_multi_cta_spill(
                                self._make_ws_tile(
                                    problem,
                                    bm=bm,
                                    bn=bn,
                                    bk=bk,
                                    wm=wm,
                                    wn=wn,
                                    wk=wk,
                                    ctas=ctas,
                                    tile_cache=tile_cache,
                                )
                            )
                            if allow_mc_b and ctas == 1:
                                append_if_no_multi_cta_spill(
                                    self._make_ws_tile(
                                        problem,
                                        bm=bm,
                                        bn=bn,
                                        bk=bk,
                                        wm=wm,
                                        wn=wn,
                                        wk=wk,
                                        ctas=1,
                                        multi_cast_b=2,
                                        tile_cache=tile_cache,
                                    )
                                )
        return pool

    def _propose_candidates(
        self, problem: TuningProblem, *, batch_invariant: bool
    ) -> Iterator[dict[str, Any]]:
        eval_ctx = self._make_eval_context(problem)
        pool = self._build_candidate_pool(problem, batch_invariant=batch_invariant, eval_ctx=eval_ctx)
        if not pool:
            return
        scored = [(self._score_config(problem, cfg, eval_ctx=eval_ctx), cfg) for cfg in pool]
        axis_fn = (
            (lambda cfg: (bool(cfg.get("use_warp_spec", False)), cfg["block_shape"][1] >= 128))
            if batch_invariant
            else (lambda cfg: (bool(cfg.get("use_warp_spec", False)), bool(cfg["use_stream_k"])))
        )

        is_moe = eval_ctx.layer.is_moe

        def get_regime_key(cfg: dict[str, Any]) -> tuple:
            ts = eval_ctx.get_tile_static(cfg)
            if is_moe:
                return (
                    ts.use_ws,
                    ts.use_tma,
                    bool(cfg["use_stream_k"]),
                    cfg["block_shape"],
                    eval_ctx.effective_ctas(cfg, ts),
                )
            return (
                ts.use_ws,
                ts.use_tma,
                bool(cfg["use_stream_k"]),
                cfg["block_shape"],
                eval_ctx.effective_ctas(cfg, ts),
                ts.cluster_size,
            )

        ranked = self._select_diverse_top_k(
            scored,
            regime_key_fn=get_regime_key,
            axis_fn=axis_fn,
            top_k=self.max_candidates,
            diverse_prefix=4,
            axis_ratio_limit=1.40,
            config_key_fn=eval_ctx.config_key,
        )
        yield from self._finalize_proposed_configs(problem, ranked)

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
            eval_ctx = self._make_eval_context(problem)
            seed_score = self._score_config(problem, config, eval_ctx=eval_ctx)
            warp_score_limit = seed_score * 1.12
            scored_warps: list[tuple[float, dict[str, Any]]] = []
            for ws in alt_warps:
                warp_cfg = self._apply_schedule(problem, config | {"warp_shape": ws}, config["use_stream_k"])
                if self._fits_config(problem, warp_cfg):
                    warp_score = self._score_config(problem, warp_cfg, eval_ctx=eval_ctx)
                    if level >= 2 or warp_score <= warp_score_limit:
                        scored_warps.append((warp_score, warp_cfg))
            scored_warps.sort(key=lambda item: item[0])
            max_alt_warps = len(scored_warps) if level >= 2 else 1
            for _, warp_cfg in scored_warps[:max_alt_warps]:
                valid_warp = validate(warp_cfg)
                if valid_warp is not None:
                    yield valid_warp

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
