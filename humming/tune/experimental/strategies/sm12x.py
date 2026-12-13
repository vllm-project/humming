import math
from collections.abc import Iterator
from typing import Any, ClassVar

from humming import dtypes
from humming.config import GemmType
from humming.config.mma import get_mxmma_scale_config, supports_undocumented_fp_dtypes
from humming.tune.candidate import TuningProblem
from humming.tune.experimental.strategies.base import BaseMmaStrategy, _ProblemEvalContext
from humming.utils.math import round_up

_SM12X_CLEAN_M_STEPS = (8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160)
_SM12X_MOE_LARGE_M_STEPS = (8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256)


class Sm12xMmaStrategy(BaseMmaStrategy):
    """Dense MMA / MXMMA strategy for Blackwell GeForce/Workstation SM120/121."""

    name: ClassVar[str] = "sm12x_mma"
    architectures: ClassVar[tuple[int, ...]] = (120, 121)
    evict_l2_ratio: ClassVar[float] = 0.20

    @staticmethod
    def _has_supported_dtypes_and_scales(problem: TuningProblem) -> bool:
        layer = problem.layer_config
        if layer.use_packed_k_layout:
            return False

        a_dtype, b_dtype = layer.a_dtype, layer.b_dtype
        is_a16 = a_dtype in (dtypes.float16, dtypes.bfloat16) and b_dtype.num_bits < 16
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

        if a_dtype.num_bits not in (4, 8) or b_dtype.num_bits > a_dtype.num_bits:
            return False
        if layer.has_zero_point and layer.is_fp_zero_point:
            return False
        if layer.mxmma_supported:
            has_undoc_fp = dtypes.float8e3m4 in (a_dtype, b_dtype) or dtypes.float4e0m3 in (a_dtype, b_dtype)
            if has_undoc_fp and not supports_undocumented_fp_dtypes(problem.device.sm_version):
                return False
            if b_dtype.num_bits == 8 and a_dtype.is_floating_point_type and b_dtype.is_integer_type:
                return False
            if dtypes.float4e0m3 in (a_dtype, b_dtype):
                scale_vectors, _ = get_mxmma_scale_config(layer)
                if scale_vectors != 4:
                    return False
            return True

        supported_non_mx_a = (dtypes.int8, dtypes.int4, dtypes.float8e4m3, dtypes.float8e5m2)
        if a_dtype not in supported_non_mx_a:
            return False

        min_group_size = 256 // a_dtype.num_bits
        has_invalid_group = (
            bool(layer.input_scale_group_size) and layer.input_scale_group_size < min_group_size
        ) or (bool(layer.weight_scale_group_size) and layer.weight_scale_group_size < min_group_size)
        if has_invalid_group:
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
        if not problem.use_f16_accum:
            return True
        if problem.layer_config.use_block_scaled_mma:
            return False
        return cls._has_supported_f16_accum(problem)

    @staticmethod
    def _min_block_m(problem: TuningProblem) -> int:
        layer = problem.layer_config
        is_fp_low_bit = layer.a_dtype.is_floating_point_type and layer.a_dtype.num_bits < 16
        return 16 if (layer.mxmma_supported or is_fp_low_bit) else 8

    @classmethod
    def _min_warp_k(cls, problem: TuningProblem, *, use_warp_spec: bool) -> int:
        layer = problem.layer_config
        base = 32 * cls._k_scale(problem)
        is_plain_mxfp8 = (
            not use_warp_spec
            and layer.mxmma_supported
            and layer.is_group_input_scale
            and layer.a_dtype.num_bits == 8
        )
        if is_plain_mxfp8:
            group_word_k = 4 * layer.input_scale_group_size
            if layer.shape_k >= group_word_k and layer.shape_k % group_word_k == 0:
                return max(base, group_word_k)
        return base

    @staticmethod
    def _mma_type_str(problem: TuningProblem) -> str:
        return "mxmma" if problem.layer_config.mxmma_supported else "mma"

    def _disallows_stream_k(self, problem: TuningProblem, config: dict[str, Any]) -> bool:
        mma_type = self._normalize_mma_type(config.get("mma_type", "mma"))
        return problem.use_batch_invariant or (mma_type == "mxmma" and problem.layer_config.has_zero_point)

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_supported_device_match(problem)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
        )

    def _fits_config(self, problem: TuningProblem, config: dict[str, Any]) -> bool:
        layer = problem.layer_config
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
        if layer.a_dtype.num_bits == 16 and warp[1] < 32:
            return False
        if layer.a_dtype.num_bits < 16:
            min_warp_m = self._min_block_m(problem)
            min_warp_k = 32 * self._k_scale(problem)
            has_valid_warp_m = warp[0] >= min_warp_m and warp[0] % min_warp_m == 0
            has_valid_warp_nk = 16 <= warp[1] <= 64 and warp[2] >= min_warp_k
            if not (has_valid_warp_m and has_valid_warp_nk):
                return False
        if self._uses_forbidden_indexed_tma(problem, config):
            return False
        if problem.gemm_type != GemmType.DENSE and block[0] + 4 > 256 and config.get("use_tma_as", False):
            return False
        accum_div = 64 if problem.use_f16_accum else 32
        accum_regs = ((warp[0] * warp[1]) // accum_div) * (2 if self._has_partial_accum(problem) else 1)
        if accum_regs > 128 or (accum_regs >= 128 and config["num_ctas_per_sm"] >= 2):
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
        del use_stream_k
        if config.get("use_warp_spec", False):
            raw_mma = config["mma_type"]
            mma_type = raw_mma.value if hasattr(raw_mma, "value") else str(raw_mma)
            if mma_type == "mxmma":
                consumer_unroll = min(num_stages, 2) if self._is_moe(problem) else num_stages
                return (1, consumer_unroll)
            return (1, 1)

        layer = problem.layer_config
        bm = config["block_shape"][0]
        _, warp_n, warp_k = config["warp_shape"]
        ctas = config.get("num_ctas_per_sm", 1)
        is_plain_mxfp8 = layer.mxmma_supported and layer.is_group_input_scale and layer.a_dtype.num_bits == 8
        should_cap_unroll = is_plain_mxfp8 and (warp_k == 64 or warp_n == 64)
        use_full_unroll = not self._is_moe(problem) and bm <= 32 and ctas == 1 and not should_cap_unroll
        unroll = num_stages if use_full_unroll else 1
        return (unroll, unroll)

    def _make_tile(
        self,
        problem: TuningProblem,
        *,
        mode: str,
        bm: int,
        bn: int,
        bk: int,
        wm: int,
        wn: int,
        wk: int,
        ctas: int,
        tile_cache: dict[tuple, dict[str, Any] | None],
    ) -> dict[str, Any] | None:
        cache_key = (mode, bm, bn, bk, wm, wn, wk, ctas)
        if cache_key in tile_cache:
            return tile_cache[cache_key]

        layer = problem.layer_config
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
            tile_cache[cache_key] = None
            return None
        if bm % wm != 0 or bn % wn != 0 or bk % wk != 0:
            tile_cache[cache_key] = None
            return None
        if problem.use_batch_invariant and (
            wk != bk or not self._is_bi_partial_accum_depth_valid(problem, bk)
        ):
            tile_cache[cache_key] = None
            return None

        use_warp_spec = mode == "warp_spec"
        use_tma = mode in ("tma", "warp_spec")
        math_warps = (bm // wm) * (bn // wn) * (bk // wk)
        allow_16_warps = not use_warp_spec and self._is_moe(problem) and layer.a_dtype == dtypes.int4
        allow_2_warps = not use_warp_spec and bm == 8 and bn == 64 and problem.use_batch_invariant
        if allow_16_warps:
            valid_math_warps: tuple[int, ...] = (4, 8, 16)
        elif allow_2_warps:
            valid_math_warps = (2, 4, 8)
        else:
            valid_math_warps = (4, 8)
        if math_warps not in valid_math_warps or (use_warp_spec and wk != bk):
            tile_cache[cache_key] = None
            return None

        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(8, k_iters))
        mma_type = self._mma_type_str(problem)
        is_a16 = layer.a_dtype.num_bits == 16

        is_moe = self._is_moe(problem)
        is_indexed = problem.gemm_type == GemmType.INDEXED
        use_tma_c = False if (is_moe or is_indexed) else (use_tma and bm >= 32)
        default_chunk_rows = 32 if (use_warp_spec and not is_a16 and bm >= 64 and bn >= 128) else 0
        if not use_warp_spec:
            reuse_order: tuple[str, ...] = ("all_stages",)
        else:
            reuse_order = ("none", "last_stage", "all_stages")

        extra_fields: dict[str, Any] = {}
        if use_warp_spec:
            extra_fields["producer_registers"] = 24 if (is_a16 or ctas >= 2) else 40
        if use_tma and is_indexed:
            extra_fields["use_tma_a"] = False
        if use_tma and layer.is_group_input_scale:
            extra_fields["use_tma_as"] = self._can_use_tma_as(problem, bm)

        for num_stages in range(top_stages, 1, -1):
            for reuse in reuse_order:
                candidate = {
                    "mma_type": mma_type,
                    "block_shape": (bm, bn, bk),
                    "warp_shape": (wm, wn, wk),
                    "num_ctas_per_sm": ctas,
                    "num_stages": num_stages,
                    "output_chunk_rows": default_chunk_rows,
                    "evict_weights_first": False,
                    "raster_group_m": 1,
                    "use_tma": use_tma,
                    "use_tma_c": use_tma_c,
                    "use_warp_spec": use_warp_spec,
                    "smem_reuse_mode": reuse,
                } | extra_fields
                producer_unroll, consumer_unroll = self._stage_unroll_for_config(
                    problem, candidate, num_stages=num_stages, use_stream_k=False
                )
                candidate["producer_stage_unroll"] = producer_unroll
                candidate["consumer_stage_unroll"] = consumer_unroll
                if self._fits_config(problem, candidate):
                    template = candidate | {"raster_group_m": None}
                    tile_cache[cache_key] = template
                    return template
        tile_cache[cache_key] = None
        return None

    @staticmethod
    def _is_bw_starved(device: Any) -> bool:
        return (
            device.num_sms is not None
            and device.memory_bandwidth_gbps > 0.0
            and (device.memory_bandwidth_gbps / device.num_sms) < 7.0
        )

    def _score_sm12x_config(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        eval_ctx: _ProblemEvalContext | None = None,
    ) -> float:
        """Physical SM-cycle latency estimator for SM120/121 MMA/MXMMA (smaller = faster)."""
        if eval_ctx is None:
            eval_ctx = self._make_eval_context(problem)
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        use_sk = bool(config["use_stream_k"])
        lctx = eval_ctx.layer
        ts = eval_ctx.get_tile_static(config)
        bm, bn, bk = ts.bm, ts.bn, ts.bk
        wm, wn = ts.wm, ts.wn
        ctas = ts.ctas
        use_ws = ts.use_ws
        use_tma = ts.use_tma
        mma_type = ts.mma_type
        a_bits, b_bits = lctx.a_bits, lctx.b_bits
        k_scale = lctx.k_scale
        is_moe = lctx.is_moe
        warps_m, warps_k, math_warps = ts.warps_m, ts.warps_k, ts.math_warps
        tiles = eval_ctx.get_tile_geometry(ts)[0]
        shape_n = lctx.shape_n
        use_tma_c = ts.use_tma_c

        k_ratio = bk / (32.0 * k_scale)
        is_native = mma_type == "mxmma" or a_bits == b_bits
        has_partial = self._has_partial_accum(problem)

        active_ctas = ctas if use_sk else min(ctas, max(1, (tiles + device.num_sms - 1) // device.num_sms))
        total_warps = math_warps * active_ctas

        is_bw_starved = self._is_bw_starved(device)
        warp_eff = (
            1.0 if total_warps >= 8 else ((1.10 if is_bw_starved else 1.36) if total_warps >= 4 else 1.70)
        )
        mem_warp_eff = (
            1.0
            if (total_warps >= 8 or (is_bw_starved and total_warps >= 4))
            else (1.12 if total_warps >= 4 else 1.45)
        )
        alu_warp_eff = min(1.0, total_warps / 4.0)
        accum_pressure = 1.15 if (wm * wn >= 4096 and wn >= 64 and not problem.use_f16_accum) else 1.0
        is_int4_a = layer.a_dtype == dtypes.int4
        is_int4_fast_ws = (
            is_moe and a_bits == 4 and bm == 8 and bn >= 128 and ctas >= 2 and self._moe_tpe(problem) <= 12.0
        )
        is_decode_ws = (
            use_ws
            and not is_int4_fast_ws
            and (bm <= 16 or (bn == 64 and math_warps <= 4) or (not is_native and math_warps <= 4))
        )
        if use_ws:
            if is_decode_ws:
                ws_tc_scale = 1.03 if is_native else 1.10
                load_eff = 0.98 if is_native else 1.12
            elif not is_native and bm < 64:
                # WNA16 at small/medium bm has high dequant ALU work; avoid over-rewarding WS.
                ws_tc_scale = 0.98
                load_eff = 0.92
            else:
                ws_tc_scale = 0.94
                load_eff = 0.84
        elif use_tma:
            ws_tc_scale = 1.0
            if is_moe:
                load_eff = 0.90 if is_bw_starved else 0.95
            else:
                load_eff = 0.94 if (is_bw_starved and mma_type == "mxmma") else 1.08
        else:
            ws_tc_scale = 1.0
            load_eff = 1.0

        tc_warp_eff = warp_eff * accum_pressure * ws_tc_scale
        iter_mult = 1.0
        if is_moe and not is_bw_starved:
            if bm >= 192 and bn == 64:
                iter_mult *= 1.40
            elif bm >= 160 and bn <= 128:
                iter_mult *= 1.18

        extra_iter_clk = 0.0
        if k_ratio >= 4.0 and (bm >= 32 or has_partial):
            extra_iter_clk += (45.0 if is_bw_starved else 110.0) * (k_ratio / 4.0)
        scale_group = max(layer.input_scale_group_size, layer.weight_scale_group_size)
        if scale_group > 0 and bk < scale_group:
            scale_penalty = 95.0 if has_partial else 55.0
            extra_iter_clk += scale_penalty * (scale_group / bk - 1.0)
        if is_decode_ws:
            extra_iter_clk += 40.0 if is_native else 95.0
        split_k_epilogue = 0.0
        is_emulated_i4_split_k = is_int4_a and bn == 64
        if is_moe and ((warps_k >= 4 and shape_n > 512) or warps_k >= 8) and not is_emulated_i4_split_k:
            extra_iter_clk += 95.0 * (warps_k - 2)
            split_k_epilogue = 240.0 * (warps_k - 2)

        tma_epilogue = 160.0 if (is_moe and not use_tma_c) else 220.0
        decode_ws_epilogue = 300.0 if is_native else 440.0
        epilogue_base = (
            (decode_ws_epilogue if is_decode_ws else 240.0)
            if use_ws
            else (tma_epilogue if use_tma else 150.0)
        ) + split_k_epilogue
        eff_bm_tc = float(round_up(bm, 16)) if is_int4_a else float(max(bm, 8))
        spill_excess = ts.spill_partial if has_partial else ts.spill_no_partial
        return self._score_physical_cycles(
            problem,
            config,
            mma_type=mma_type,
            eff_bm_tc=eff_bm_tc,
            warps_m_dequant=warps_m,
            tc_warp_eff=tc_warp_eff,
            alu_warp_eff=alu_warp_eff,
            mem_warp_eff=mem_warp_eff,
            load_eff=load_eff,
            mem_lat_clk=420.0,
            loop_overhead_clk=70.0 if use_ws else 115.0,
            extra_iter_clk=extra_iter_clk,
            iter_mult=iter_mult,
            spill_excess=spill_excess,
            math_warps=math_warps,
            sk_drain_mult=1.25,
            sk_barrier_clk=280.0,
            epilogue_base_clk=epilogue_base,
            eval_ctx=eval_ctx,
            tile_static=ts,
        )

    def _iter_plain_warps(
        self, problem: TuningProblem, bm: int, bn: int, bk: int, min_wk: int
    ) -> list[tuple[int, int, int]]:
        is_batch_invariant = problem.use_batch_invariant
        min_bm = self._min_block_m(problem)
        half_k = bk // 2
        can_split_k = not is_batch_invariant and half_k >= min_wk
        warps: list[tuple[int, int, int]] = []
        if bn == 256:
            if bm >= 128 and bm % (2 * min_bm) == 0:
                warps.append((bm // 2, 64, bk))
                if self._is_moe(problem) and bm == 128:
                    warps.append((128, 32, bk))
            else:
                warps.append((bm, 32, bk))
                warps.append((bm, 64, bk))
        elif bn == 128:
            wm = (bm // 2) if (bm >= 128 and bm % (2 * min_bm) == 0) else bm
            warps.append((wm, 32, bk))
            if bm <= 96:
                warps.append((bm, 16, bk))
            if can_split_k and bm <= 32:
                warps.append((bm, 64, half_k))
                warps.append((bm, 32, half_k))
                if bk >= 4 * min_wk:
                    warps.append((bm, 64, bk // 4))
        else:  # bn == 64
            if bm >= 128 and bm % (2 * min_bm) == 0:
                warps.extend([(bm // 2, 32, bk), (bm // 2, 16, bk)])
            else:
                warps.append((bm, 16, bk))
                if bm >= 2 * min_bm and bm % (2 * min_bm) == 0:
                    warps.append((bm // 2, 32, bk))
                warps.append((bm, 32, bk))
                if can_split_k:
                    warps.append((bm, 32, half_k))
                    if bm <= 32:
                        if bk >= 4 * min_wk:
                            warps.append((bm, 32, bk // 4))
                        warps.append((bm, 16, half_k))
                        is_moe_i4_wide_k = (
                            self._is_moe(problem)
                            and problem.layer_config.a_dtype == dtypes.int4
                            and bk >= 4 * min_wk
                        )
                        if is_moe_i4_wide_k:
                            warps.append((bm, 16, min_wk))
        return list(dict.fromkeys(warps))

    def _iter_ws_warps(self, problem: TuningProblem, bm: int, bn: int, bk: int) -> list[tuple[int, int, int]]:
        min_bm = self._min_block_m(problem)
        warps: list[tuple[int, int, int]] = []
        if bn == 256:
            if bm >= 128 and bm % (2 * min_bm) == 0:
                warps.extend([(bm // 2, 64, bk), (bm, 32, bk)])
            else:
                warps.extend([(bm, 32, bk), (bm, 64, bk)])
        elif bn == 128:
            if bm >= 128 and bm % (2 * min_bm) == 0:
                warps.extend([(bm // 2, 32, bk), (bm // 2, 64, bk)])
                if bm == 128:
                    warps.extend([(128, 16, bk), (128, 32, bk)])
            else:
                if bm >= 64 and bm % (2 * min_bm) == 0:
                    warps.append((bm // 2, 32, bk))
                warps.extend([(bm, 32, bk), (bm, 16, bk)])
        else:  # bn == 64
            if bm >= 128 and bm % (2 * min_bm) == 0:
                warps.extend([(bm // 2, 32, bk), (bm // 2, 16, bk)])
            else:
                warps.append((bm, 16, bk))
                if bm >= 2 * min_bm and bm % (2 * min_bm) == 0:
                    warps.append((bm // 2, 32, bk))
        return list(dict.fromkeys(warps))

    def _build_candidate_pool(
        self, problem: TuningProblem, *, eval_ctx: _ProblemEvalContext | None = None
    ) -> list[dict[str, Any]]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        is_moe = self._is_moe(problem)
        is_bw_starved = self._is_bw_starved(device)
        eff_m = self._moe_tpe(problem) if is_moe else float(shape_m)
        k_scale = self._k_scale(problem)
        min_bm = self._min_block_m(problem)
        min_wk_plain = self._min_warp_k(problem, use_warp_spec=False)
        min_wk_ws = self._min_warp_k(problem, use_warp_spec=True)
        has_partial = self._has_partial_accum(problem)

        base_k = 32 * k_scale
        raw_bks = [base_k, 2 * base_k, 4 * base_k]
        if (
            8 * base_k <= 512
            and layer.shape_k >= 4 * (8 * base_k)
            and (is_moe or layer.a_dtype.num_bits == 16)
        ):
            raw_bks.append(8 * base_k)
        bks = [
            bk
            for bk in raw_bks
            if layer.shape_k % bk == 0 and (not is_moe or self._is_depth_aligned_to_scales(problem, bk))
        ]
        if not bks:
            return []

        allow_large_m_mxmma = layer.mxmma_supported and eff_m >= 96
        if allow_large_m_mxmma:
            max_bm = 256
            anchors: tuple[int, ...] = (64, 96, 128, 160, 192, 256)
            clean_steps: tuple[int, ...] = _SM12X_MOE_LARGE_M_STEPS
        else:
            max_bm = 160 if (layer.mxmma_supported and eff_m > 128) else 128
            anchors = (64, 96, 128, 160) if max_bm == 160 else (64, 96, 128)
            clean_steps = _SM12X_CLEAN_M_STEPS

        def align_bm(rows: int) -> int:
            step = 16 if rows >= 16 or min_bm >= 16 else 8
            return min(max_bm, max(min_bm, round_up(rows, step)))

        if eval_ctx is None:
            eval_ctx = self._make_eval_context(problem)
        pool: list[dict[str, Any]] = []
        seen_keys: set[tuple] = set()
        tile_cache = eval_ctx.layer.tile_cache

        max_multi_cta_spill = 8 if is_moe else 0

        def append_if_no_multi_cta_spill(tile: dict[str, Any] | None) -> None:
            if tile is None:
                return
            if tile["num_ctas_per_sm"] >= 2:
                ts = eval_ctx.get_tile_static(tile, cache_id=True)
                spill = ts.spill_partial if has_partial else ts.spill_no_partial
                if spill > max_multi_cta_spill:
                    return
            self._append_scheduled_tile(problem, tile, pool, seen_keys, eval_ctx=eval_ctx)

        for bn in (64, 128, 256):
            if layer.shape_n % bn != 0:
                continue
            if allow_large_m_mxmma:
                cur_max_bm = 256 if bn <= 128 else 128
            else:
                cur_max_bm = 160 if (max_bm == 160 and bn == 128) else 128
            block_ms = self._dynamic_block_m_candidates(
                problem,
                bn,
                min_bm=min_bm,
                max_bm=cur_max_bm,
                align_fn=align_bm,
                ctas_options=(1, 2),
                anchors=anchors,
                clean_steps=clean_steps,
            )
            for bm in block_ms:
                plain_modes = ("plain", "tma") if (bm <= 64 or is_bw_starved) else ("plain",)
                if is_moe:
                    if bm <= 32:
                        plain_ctas: tuple[int, ...] = (4, 3, 2, 1)
                    elif bm <= 48 and bn <= 128:
                        plain_ctas = (3, 2, 1)
                    elif bm <= 96 or bn <= 128:
                        plain_ctas = (2, 1)
                    else:
                        plain_ctas = (1,)
                elif bm <= 32 and bn == 64:
                    plain_ctas = (4, 2, 1)
                elif bm <= 96 or bn <= 128:
                    plain_ctas = (2, 1)
                else:
                    plain_ctas = (1,)
                for bk in bks:
                    if is_moe and bk >= 8 * base_k and bm > 48:
                        continue
                    if bk >= min_wk_plain:
                        for mode in plain_modes:
                            for wm, wn, wk in self._iter_plain_warps(problem, bm, bn, bk, min_wk_plain):
                                for ctas in plain_ctas:
                                    append_if_no_multi_cta_spill(
                                        self._make_tile(
                                            problem,
                                            mode=mode,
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
                    min_ws_bm = 8 if (is_moe and layer.a_dtype == dtypes.int4) else 16
                    if bm >= min_ws_bm and bk >= min_wk_ws:
                        ws_ctas = (2, 1) if (bm <= 128 and (bn <= 128 or bm <= 64)) else (1,)
                        for wm, wn, wk in self._iter_ws_warps(problem, bm, bn, bk):
                            for ctas in ws_ctas:
                                append_if_no_multi_cta_spill(
                                    self._make_tile(
                                        problem,
                                        mode="warp_spec",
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
        return pool

    def propose(self, problem: TuningProblem) -> Iterator[dict[str, Any]]:
        if not self.is_applicable(problem):
            return
        eval_ctx = self._make_eval_context(problem)
        pool = self._build_candidate_pool(problem, eval_ctx=eval_ctx)
        if not pool:
            return
        scored = [(self._score_sm12x_config(problem, cfg, eval_ctx=eval_ctx), cfg) for cfg in pool]

        is_moe = eval_ctx.layer.is_moe

        def get_regime_key(cfg: dict[str, Any]) -> tuple:
            ts = eval_ctx.get_tile_static(cfg)
            if is_moe:
                eff_cta = eval_ctx.effective_ctas(cfg, ts)
                return (cfg["block_shape"], bool(cfg["use_stream_k"]), ts.use_ws, ts.use_tma, eff_cta)
            return (cfg["block_shape"], bool(cfg["use_stream_k"]), ts.use_ws, ts.use_tma)

        use_single_m_axis = not is_moe and 8 < problem.shape_m <= 64
        axis_fn = (
            (
                lambda cfg: (
                    cfg["block_shape"][1],
                    bool(cfg.get("use_warp_spec", False)),
                    bool(cfg.get("use_tma", False)),
                    bool(cfg["use_stream_k"]),
                )
            )
            if is_moe
            else (
                lambda cfg: (
                    cfg["block_shape"][1],
                    bool(cfg["use_stream_k"]),
                    cfg["block_shape"][0] >= problem.shape_m if use_single_m_axis else False,
                )
            )
        )
        selected = self._select_diverse_top_k(
            scored,
            regime_key_fn=get_regime_key,
            axis_fn=axis_fn,
            top_k=self.max_candidates,
            diverse_prefix=4,
            axis_ratio_limit=1.75 if not is_moe else 1.55,
            config_key_fn=eval_ctx.config_key,
        )
        yield from self._finalize_proposed_configs(problem, selected)

    def refine(
        self, problem: TuningProblem, config: dict[str, Any], *, level: int = 1
    ) -> Iterator[dict[str, Any]]:
        if level <= 0 or not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        block_m, block_n, block_k = config["block_shape"]
        _, warp_n, warp_k = config["warp_shape"]
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        m_tiles = math.ceil(problem.shape_m / block_m)
        n_tiles = math.ceil(shape_n / block_n)
        k_iters = math.ceil(shape_k / block_k)
        is_warp_spec = bool(config.get("use_warp_spec", False))
        is_moe = self._is_moe(problem)
        seen = {self._config_key(config)}

        def validate(candidate: dict[str, Any]) -> dict[str, Any] | None:
            key = self._config_key(candidate)
            if key in seen or not self._fits_config(problem, candidate):
                return None
            seen.add(key)
            return candidate

        max_dp_ctas = 4 if is_moe else self._max_useful_dp_ctas(problem, config)
        can_flip_sk = (
            level >= 2 or not (is_moe and not config["use_stream_k"])
        ) and self._can_flip_stream_k_in_refine(problem, config)
        if can_flip_sk:
            next_sk = not config["use_stream_k"]
            flip_base = config
            if not is_moe and not next_sk and config["num_ctas_per_sm"] > max_dp_ctas:
                flip_base = config | {"num_ctas_per_sm": max_dp_ctas}
            flipped = validate(self._apply_schedule(problem, flip_base, next_sk))
            if flipped is not None:
                yield flipped

        max_stages = min(8, max(2, k_iters))
        if level >= 2:
            stage_list = [s for s in range(2, max_stages + 1) if s != config["num_stages"]]
        elif not is_moe:
            stage_list = [
                config["num_stages"] + d for d in (1, -1) if 2 <= config["num_stages"] + d <= max_stages
            ]
        else:
            stage_list = []
        for next_stages in stage_list:
            staged = validate(self._with_num_stages(problem, config, next_stages))
            if staged is not None:
                yield staged

        # Toggle per-SM CTA residency to explore higher or lower occupancy.
        max_ctas = 2 if block_m >= 64 else 4
        if not is_moe and not config["use_stream_k"]:
            max_ctas = min(max_ctas, max_dp_ctas)
        total_tiles = m_tiles * n_tiles
        for delta in (1, -1):
            next_ctas = config["num_ctas_per_sm"] + delta
            if 1 <= next_ctas <= max_ctas:
                next_sk = config["use_stream_k"]
                if not is_moe and next_sk and total_tiles % max(1, device.num_sms * next_ctas) == 0:
                    next_sk = False
                stage_opts = range(config["num_stages"], 1, -1) if delta > 0 else (config["num_stages"],)
                for next_stages in stage_opts:
                    cta_base = config | {
                        "num_ctas_per_sm": next_ctas,
                        "num_stages": next_stages,
                        "raster_group_m": None,
                    }
                    if is_warp_spec and next_ctas >= 2 and (config.get("producer_registers") or 24) > 24:
                        cta_base["producer_registers"] = 24
                    cta_cfg = validate(self._apply_schedule(problem, cta_base, next_sk))
                    if cta_cfg is not None:
                        yield cta_cfg
                        break

        if is_warp_spec:
            use_tma = bool(config.get("use_tma", False))
            uses_cp_async_a = not use_tma or not config.get("use_tma_a", use_tma)
            uses_cp_async_b = not use_tma or not config.get("use_tma_b", use_tma)
            uses_cp_async_as = layer.is_group_input_scale and not config.get("use_tma_as", False)
            uses_cp_async_bs = layer.is_group_weight_scale and not config.get("use_tma_bs", use_tma)
            uses_cp_async_bzp = layer.has_zero_point and not config.get("use_tma_bzp", use_tma)
            has_cp_async_producer_load = (
                uses_cp_async_a
                or uses_cp_async_b
                or uses_cp_async_as
                or uses_cp_async_bs
                or uses_cp_async_bzp
            )
            if level >= 2:
                for prod_regs in (24, 40, 56):
                    if prod_regs != config.get("producer_registers", 40):
                        producer_regs_cfg = validate(config | {"producer_registers": prod_regs})
                        if producer_regs_cfg is not None:
                            yield producer_regs_cfg
            elif not is_moe and has_cp_async_producer_load and config.get("producer_registers", 40) != 56:
                producer_regs_cfg = validate(config | {"producer_registers": 56})
                if producer_regs_cfg is not None:
                    yield producer_regs_cfg

            current_reuse = config.get("smem_reuse_mode", "last_stage")
            if level >= 2:
                alt_reuses: tuple[str, ...] = tuple(
                    mode for mode in ("none", "last_stage", "all_stages") if mode != current_reuse
                )
            elif is_moe:
                alt_reuses = ("none",) if current_reuse != "none" else ()
            elif current_reuse == "last_stage":
                alt_reuses = ("none",)
            elif current_reuse == "all_stages":
                alt_reuses = ("none", "last_stage")
            else:
                alt_reuses = ("last_stage",)
            for alt_reuse in alt_reuses:
                stage_opts = (
                    range(config["num_stages"], 1, -1)
                    if alt_reuse == "none"
                    else (min(max_stages, config["num_stages"] + 1), config["num_stages"])
                )
                for next_stages in dict.fromkeys(stage_opts):
                    reuse_cfg = validate(
                        self._with_num_stages(problem, config | {"smem_reuse_mode": alt_reuse}, next_stages)
                    )
                    if reuse_cfg is not None:
                        yield reuse_cfg
                        break

        is_plain_mxfp8 = (
            not is_warp_spec
            and layer.mxmma_supported
            and layer.is_group_input_scale
            and layer.a_dtype.num_bits == 8
        )
        should_cap_unroll = is_plain_mxfp8 and (warp_k == 64 or warp_n == 64)
        if level >= 2:
            cur_stages = config["num_stages"]
            if is_warp_spec:
                unroll_pairs: tuple[tuple[int, int], ...] = (
                    (1, 1),
                    (1, 2),
                    (1, cur_stages),
                    (2, 2),
                )
            elif not should_cap_unroll:
                unroll_pairs = ((1, 1), (2, 2), (cur_stages, cur_stages))
            else:
                unroll_pairs = ()
            for p_u, c_u in unroll_pairs:
                if p_u > cur_stages or c_u > cur_stages:
                    continue
                unroll_cfg = validate(config | {"producer_stage_unroll": p_u, "consumer_stage_unroll": c_u})
                if unroll_cfg is not None:
                    yield unroll_cfg
        else:
            can_flip_unroll = (
                not is_warp_spec
                and config["num_stages"] >= 3
                and not should_cap_unroll
                and problem.gemm_type != GemmType.GROUPED_MASKED
            )
            if can_flip_unroll:
                current_unroll = config.get("producer_stage_unroll", 1)
                alt_unroll = 1 if current_unroll > 1 else config["num_stages"]
                if alt_unroll != current_unroll or alt_unroll != config.get("consumer_stage_unroll"):
                    unroll_cfg = validate(
                        config
                        | {
                            "producer_stage_unroll": alt_unroll,
                            "consumer_stage_unroll": alt_unroll,
                        }
                    )
                    if unroll_cfg is not None:
                        yield unroll_cfg

        if not is_moe and block_m > 32:
            current_chunk_rows = config.get("output_chunk_rows", 0)
            for alt_chunk_rows in (0, 32):
                if alt_chunk_rows == current_chunk_rows or alt_chunk_rows >= block_m:
                    continue
                chunk_cfg = validate(config | {"output_chunk_rows": alt_chunk_rows})
                if chunk_cfg is not None:
                    yield chunk_cfg

        can_flip_moe_tma_a = (
            is_moe
            and problem.gemm_type != GemmType.INDEXED
            and config.get("use_tma", False)
            and block_m <= 32
        )
        if can_flip_moe_tma_a:
            tma_a_cfg = validate(config | {"use_tma_a": not config.get("use_tma_a", True)})
            if tma_a_cfg is not None:
                yield tma_a_cfg

        cur_warp = tuple(config["warp_shape"])
        min_wk = 32 * self._k_scale(problem)
        raw_alt_warps = (
            self._iter_ws_warps(problem, block_m, block_n, block_k)
            if is_warp_spec
            else self._iter_plain_warps(problem, block_m, block_n, block_k, min_wk)
        )
        alt_warps = [ws for ws in raw_alt_warps if ws != cur_warp]
        if alt_warps:
            eval_ctx = self._make_eval_context(problem)
            seed_score = self._score_sm12x_config(problem, config, eval_ctx=eval_ctx)
            warp_score_limit = seed_score * 1.12
            scored_warps: list[tuple[float, dict[str, Any]]] = []
            for ws in alt_warps:
                warp_cfg = self._apply_schedule(problem, config | {"warp_shape": ws}, config["use_stream_k"])
                if self._fits_config(problem, warp_cfg):
                    warp_score = self._score_sm12x_config(problem, warp_cfg, eval_ctx=eval_ctx)
                    if level >= 2 or warp_score <= warp_score_limit:
                        scored_warps.append((warp_score, warp_cfg))
            scored_warps.sort(key=lambda item: item[0])
            max_alt_warps = len(scored_warps) if level >= 2 else 1
            for _, warp_cfg in scored_warps[:max_alt_warps]:
                valid_warp = validate(warp_cfg)
                if valid_warp is not None:
                    yield valid_warp

        if level >= 2:
            if not is_moe and self._can_flip_evict_weights(
                problem, config, m_tiles=m_tiles, max_m_tiles=4, allow_disable_dense=False
            ):
                evicted = validate(config | {"evict_weights_first": not config["evict_weights_first"]})
                if evicted is not None:
                    yield evicted

            for raster in self._iter_refine_rasters(
                problem,
                config,
                m_groups=m_tiles,
                n_groups=n_tiles,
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
