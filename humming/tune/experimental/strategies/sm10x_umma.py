import math
from collections.abc import Iterator
from typing import Any, ClassVar

from humming import dtypes
from humming.config import GemmType, MmaType
from humming.config.mma import supports_undocumented_fp_dtypes
from humming.tune import can_load_row_major_input_scale_with_tma
from humming.tune.candidate import TuningProblem
from humming.tune.experimental.strategies.base import BaseMmaStrategy, _ProblemEvalContext, _TileStatic
from humming.tune.sm100 import Sm100UmmaHeuristics
from humming.utils.math import round_up

_UMMA_MOE_CLEAN_M_STEPS = tuple(m for m in range(8, 168, 8) if m != 88) + (176, 192, 208, 224, 240, 256)


class Sm10xUmmaStrategy(BaseMmaStrategy):
    """Dense UMMA (mma_type='umma') strategy for Blackwell SM100/103/107/110."""

    name: ClassVar[str] = "sm10x_umma"
    backend: ClassVar[MmaType] = MmaType.UMMA
    architectures: ClassVar[tuple[int, ...]] = (100, 103, 107, 110)
    evict_l2_ratio: ClassVar[float] = 0.30
    update_unroll_on_schedule: ClassVar[bool] = True

    @staticmethod
    def _has_supported_dtypes_and_scales(problem: TuningProblem) -> bool:
        layer = problem.layer_config
        if problem.use_f16_accum or not layer.is_umma_supported:
            return False
        a_dtype, b_dtype = layer.a_dtype, layer.b_dtype
        if b_dtype.num_bits > 8 or b_dtype.num_bits > a_dtype.num_bits:
            return False
        if layer.has_zero_point and layer.is_fp_zero_point and a_dtype.num_bits != 16:
            return False
        if layer.is_block_weight_scale and layer.has_zero_point:
            return False
        has_undoc_fp = dtypes.float8e3m4 in (a_dtype, b_dtype) or dtypes.float4e0m3 in (a_dtype, b_dtype)
        if has_undoc_fp and not supports_undocumented_fp_dtypes(problem.device.sm_version):
            return False
        if layer.shape_n % 128 != 0 or layer.shape_k % (512 // a_dtype.num_bits) != 0:
            return False
        if a_dtype.num_bits == 4 and not layer.use_block_scaled_mma:
            return False
        return True

    def is_applicable(self, problem: TuningProblem) -> bool:
        return self._is_supported_device_match(problem) and self._has_supported_dtypes_and_scales(problem)

    @staticmethod
    def _align_m(problem: TuningProblem, rows: int, cta_group: int = 1) -> int:
        is_int8 = problem.layer_config.a_dtype == dtypes.int8
        alignment = 16 if (cta_group == 2 or (is_int8 and rows > 32)) else 8
        return min(256, max(8, round_up(rows, alignment)))

    @staticmethod
    def _default_dequant_warpgroups(problem: TuningProblem, block_n: int, ctas: int) -> int:
        layer = problem.layer_config
        is_moe = problem.gemm_type != GemmType.DENSE and bool(layer.num_experts)
        if layer.use_raw_weight or layer.use_flat_weight:
            return 1
        if layer.use_native_dequant:
            # FP6 native dequant still pays 6-bit bit-stitching; 1-CTA MoE benefits from 2 dequant WGs.
            if is_moe and layer.b_dtype.num_bits == 6 and ctas == 1:
                return 2
            return 1
        a_dtype, b_dtype = layer.a_dtype, layer.b_dtype
        is_aligned_int = b_dtype.is_integer_type and b_dtype.num_bits in (1, 2, 4, 8)
        fits_mantissa = a_dtype.num_bits == 16 and b_dtype.num_bits <= a_dtype.mantissa_bits
        has_stage_scale = layer.is_group_weight_scale or layer.is_block_weight_scale
        if is_aligned_int and fits_mantissa and not has_stage_scale:
            return 1
        if is_moe and ctas >= 2:
            return 1
        if block_n == 128 and ctas >= 2:
            return 1
        return 2

    def _fits_config(self, problem: TuningProblem, config: dict[str, Any]) -> bool:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        block, warp = config["block_shape"], config["warp_shape"]
        bm, bn, bk = block
        a_bits = layer.a_dtype.num_bits

        if problem.use_batch_invariant:
            if config.get("use_stream_k", False):
                return False
            if not self._is_bi_partial_accum_depth_valid(problem, bk):
                return False

        if warp != (bm, 32, bk):
            return False
        if bm < 8 or bm > 256 or bm % 8 != 0:
            return False
        if layer.a_dtype == dtypes.int8 and bm > 32 and bm % 16 != 0:
            return False
        if bn not in (128, 256, 512) or layer.shape_n % bn != 0:
            return False
        if bk * a_bits < 512 or layer.shape_k % bk != 0:
            return False
        if not self._is_depth_aligned_to_scales(problem, bk):
            return False
        if config["num_stages"] < 2:
            return False

        ctas = config["num_ctas_per_sm"]
        cta_group = config.get("umma_cta_group_size", 1)
        if cta_group not in (1, 2):
            return False
        if cta_group == 2:
            is_valid_2cta = (
                bm % 16 == 0
                and layer.shape_n % (2 * bn) == 0
                and ctas == 1
                and not layer.is_block_weight_scale
                and device.num_sms >= 2
                and bool(config.get("use_tma", False))
            )
            if not is_valid_2cta:
                return False

        if config.get("umma_num_dequant_warpgroups", 1) not in (1, 2):
            return False
        if layer.use_raw_weight and not config.get("use_tma", False):
            return False
        if self._uses_forbidden_indexed_tma(problem, config):
            return False
        if config.get("umma_split_async_loads", False):
            use_tma = bool(config.get("use_tma", False))
            has_valid_split_async = (
                layer.supports_umma_split_async_loads
                and not layer.is_block_weight_scale
                and use_tma
                and not config.get("use_tma_a", use_tma)
                and bool(config.get("use_tma_b", use_tma))
                and (not layer.is_group_weight_scale or bool(config.get("use_tma_bs", use_tma)))
                and (not layer.has_zero_point or bool(config.get("use_tma_bzp", use_tma)))
                and not (layer.has_zero_point and layer.is_fp_zero_point and bn > 256)
            )
            if not has_valid_split_async:
                return False

        tmem_cols = Sm100UmmaHeuristics.get_tmem_columns(layer, block, config["num_stages"], ctas, cta_group)
        if tmem_cols * ctas > 512:
            return False

        return self._fits_tuning_resources(problem, config)

    def _get_schedules(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        eval_ctx: _ProblemEvalContext | None = None,
        tile_static: _TileStatic | None = None,
    ) -> tuple[bool, ...]:
        if self._disallows_stream_k(problem, config):
            return (False,)
        if eval_ctx is None:
            eval_ctx = self._make_eval_context(problem)
        device = problem.device
        assert device.num_sms is not None
        lctx = eval_ctx.layer
        ts = eval_ctx.get_tile_static(config) if tile_static is None else tile_static
        bm, bn = ts.bm, ts.bn
        stages = ts.stages
        ctas = ts.ctas
        cta_group = ts.mc_a
        shape_n, shape_k = lctx.shape_n, lctx.shape_k
        k_iters = ts.k_iters
        block_alignment = ts.sk_block_alignment
        is_moe = lctx.is_moe
        resident_ctas = (device.num_sms // cta_group) * ctas
        if is_moe:
            if resident_ctas <= 0 or shape_k <= 256 or k_iters < max(4, 2 * block_alignment):
                return (False,)
            # On Blackwell UMMA MoE, DP beats Stream-K on >95% of shapes across both TS and SS
            # (warp-spec TMEM fixup and atomic turnstiles outweigh tail-wave savings). Only include
            # Stream-K in propose() for severely underfilled 1-CTA deep-K grids; refine() can still flip.
            if ctas >= 2 or k_iters < 12:
                return (False,)
            exp_dp_waves, exp_sk_work, exp_sk_iters, exp_slices, _ = eval_ctx.get_moe_schedule(ts)
            if exp_sk_iters <= 0 or exp_dp_waves > 1.6:
                return (False,)
            sk_overhead = min(stages, 4) * 2.0 + (3.5 * exp_slices if exp_slices > 1.25 else 0.0)
            dp_work = exp_dp_waves * k_iters
            if exp_sk_work + sk_overhead >= 0.85 * dp_work:
                return (False,)
            return (False, True)

        output_tiles = math.ceil(problem.shape_m / bm) * math.ceil(shape_n / (bn * cta_group))
        if (
            resident_ctas <= 0
            or shape_k < 512
            or output_tiles % resident_ctas == 0
            or k_iters < max(8, 2 * block_alignment)
        ):
            return (False,)

        waves = math.ceil(output_tiles / resident_ctas)
        last_wave = output_tiles % resident_ctas or resident_ctas
        if waves > 10 and last_wave > 0.75 * resident_ctas:
            return (False,)

        # A nearly full single data-parallel wave avoids Stream-K reduction/barrier overhead.
        is_dp_sm_saturated = waves == 1 and output_tiles >= 0.75 * resident_ctas
        tiles = eval_ctx.get_tile_geometry(ts)[0]
        stream_work, sk_iters, slices_per_tile = eval_ctx.get_dense_stream_k(ts, tiles)
        dp_work = waves * k_iters
        if sk_iters <= 0 or stream_work >= dp_work:
            return (False,)
        sk_overhead = min(stages, 4) + (2.0 * slices_per_tile if slices_per_tile > 1.5 else 0.0)
        can_amortize = stream_work + sk_overhead < dp_work
        use_sk = not is_dp_sm_saturated and can_amortize
        return (use_sk, not use_sk)

    def _stage_unroll_for_config(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        num_stages: int,
        use_stream_k: bool,
    ) -> tuple[int, int]:
        del config
        is_raw_weight = problem.layer_config.use_raw_weight
        if use_stream_k and (is_raw_weight or num_stages <= 4):
            prod, cons = 2, 2
        elif is_raw_weight:
            prod, cons = 4, 4
        elif self._is_moe(problem) and not use_stream_k and num_stages >= 5:
            prod, cons = 2, 2
        else:
            prod, cons = 2, 4
        return (min(num_stages, prod), min(num_stages, cons))

    def _make_umma_tile(
        self,
        problem: TuningProblem,
        bm: int,
        bn: int,
        bk: int,
        *,
        cta_group: int = 1,
        ctas: int = 1,
        max_stages: int = 8,
        dequant_warpgroups: int | None = None,
        output_chunk_rows: int | None = None,
        tile_cache: dict[tuple, dict[str, Any] | None] | None = None,
    ) -> dict[str, Any] | None:
        layer = problem.layer_config
        bm = self._align_m(problem, bm, cta_group)
        cache = self._get_layer_tile_cache(problem) if tile_cache is None else tile_cache
        cache_key = (bm, bn, bk, cta_group, ctas, max_stages, dequant_warpgroups, output_chunk_rows)
        if cache_key in cache:
            return cache[cache_key]

        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
            cache[cache_key] = None
            return None
        if cta_group == 2 and (layer.shape_n % (2 * bn) != 0 or layer.is_block_weight_scale):
            cache[cache_key] = None
            return None

        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(max_stages, k_iters))
        resolved_dequant_wgs = (
            self._default_dequant_warpgroups(problem, bn, ctas)
            if dequant_warpgroups is None
            else dequant_warpgroups
        )
        is_moe = self._is_moe(problem)
        if is_moe and layer.use_raw_weight:
            default_chunk_rows = 32 if bm >= 32 else 0
        else:
            default_chunk_rows = 32 if (cta_group == 2 or bm > 32) else 0
        resolved_chunk_rows = default_chunk_rows if output_chunk_rows is None else output_chunk_rows

        is_indexed = problem.gemm_type == GemmType.INDEXED
        # On multi-CTA raw-weight (SS) MoE, disabling TMA-C avoids epilogue SMEM/store contention.
        use_tma_c = not is_indexed and not (is_moe and layer.use_raw_weight and ctas >= 2)
        tma_as_fields: dict[str, Any] = {}
        if layer.is_group_input_scale:
            can_load_rows = can_load_row_major_input_scale_with_tma(
                {"mma_type": "umma", "block_shape": (bm, bn, bk)}, layer
            )
            tma_as_fields["use_tma_as"] = bool(
                not is_indexed and (problem.use_m_major_input_scale or can_load_rows)
            )

        reuse_modes: tuple[str, ...] = ("none", "last_stage", "all_stages")

        for reuse_mode in reuse_modes:
            for num_stages in range(top_stages, 1, -1):
                producer_unroll, consumer_unroll = self._stage_unroll_for_config(
                    problem, {}, num_stages=num_stages, use_stream_k=False
                )
                candidate = {
                    "mma_type": "umma",
                    "block_shape": (bm, bn, bk),
                    "warp_shape": (bm, 32, bk),
                    "num_ctas_per_sm": ctas,
                    "num_stages": num_stages,
                    "producer_stage_unroll": producer_unroll,
                    "consumer_stage_unroll": consumer_unroll,
                    "output_chunk_rows": resolved_chunk_rows,
                    "evict_weights_first": False,
                    "raster_group_m": 1,
                    "smem_reuse_mode": reuse_mode,
                    "use_warp_spec": True,
                    "use_tma": True,
                    "use_tma_a": not is_indexed,
                    "use_tma_c": use_tma_c,
                    "umma_cta_group_size": cta_group,
                    "umma_num_dequant_warpgroups": resolved_dequant_wgs,
                } | tma_as_fields
                if self._fits_config(problem, candidate):
                    template = candidate | {"raster_group_m": None}
                    cache[cache_key] = template
                    return template
        cache[cache_key] = None
        return None

    def _score_umma_config(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        eval_ctx: _ProblemEvalContext | None = None,
    ) -> float:
        """Physical SM-cycle latency estimator for Blackwell SM10x UMMA (smaller = faster)."""
        if eval_ctx is None:
            eval_ctx = self._make_eval_context(problem)
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        lctx = eval_ctx.layer
        ts = eval_ctx.get_tile_static(config)
        bm, bn, bk = ts.bm, ts.bn, ts.bk
        ctas = ts.ctas
        stages = ts.stages
        cta_group = ts.mc_a
        shape_k = lctx.shape_k
        is_moe = lctx.is_moe
        k_iters = ts.k_iters
        a_bits, b_bits = lctx.a_bits, lctx.b_bits
        num_dequant_wgs = config.get("umma_num_dequant_warpgroups", 1)
        is_raw_weight = layer.use_raw_weight

        # Mirror umma.cuh TMEM double-buffering: bn=256 splits 512 cols into 2 output groups (256 cols
        # each), leaving zero/partial spare TMEM cols for large bm so TC stalls during FP32 epilogue.
        output_groups = max(1, bn // 128)
        avail_cols = (512 // max(1, ctas)) // output_groups
        acc_cols = round_up(bm, 32) if (is_raw_weight and cta_group == 2) else bm
        has_overlap_chunk = (not is_moe) or (config.get("output_chunk_rows", 0) == 32)
        can_overlap_tmem = (
            is_raw_weight and config.get("smem_reuse_mode", "none") == "none" and has_overlap_chunk
        )
        spare_cols = max(0, avail_cols - acc_cols) if can_overlap_tmem else 0
        overlap_rows = min(bm, (spare_cols // 32) * 32)
        if is_raw_weight:
            unoverlapped_frac = max(0.0, (bm - overlap_rows) / max(1, bm))
            tmem_epilogue_stall = unoverlapped_frac * (bm * bn * 4.0 / 16.0)
        elif is_moe:
            # TS UMMA has no TMEM accumulator double-buffering, so epilogue latency scales with bm * bn.
            tmem_epilogue_stall = 0.45 * (bm * bn * 4.0 / 16.0)
        else:
            tmem_epilogue_stall = 0.0

        tiles = eval_ctx.get_tile_geometry(ts)[0]
        dp_active_ctas = min(ctas, max(1, (tiles + device.num_sms - 1) // device.num_sms))
        active_ctas = ctas if config["use_stream_k"] else dp_active_ctas
        if is_moe:
            alu_warp_eff = 1.0 if active_ctas * num_dequant_wgs >= 2 else 0.52
        else:
            alu_warp_eff = 1.0 if active_ctas * num_dequant_wgs >= 2 else 0.55

        if cta_group == 2:
            if is_moe and not is_raw_weight:
                cluster_epilogue = (1100.0 if k_iters <= 4 else 850.0) + (1200.0 if bm < 128 else 0.0)
                cta_group_tc_eff = 1.12
            elif is_moe:
                cluster_epilogue = (900.0 if k_iters <= 4 else 160.0) + (600.0 if bm < 32 else 0.0)
                cta_group_tc_eff = 0.86
            else:
                cluster_epilogue = (1100.0 if k_iters <= 4 else 180.0) + (1200.0 if bm < 64 else 0.0)
                cta_group_tc_eff = 0.85
        else:
            cluster_epilogue = 0.0
            cta_group_tc_eff = 1.0

        tc_warp_eff = 1.0
        iter_mult = 1.0
        extra_iter_clk = 0.0
        loop_overhead_clk = 120.0 / active_ctas
        if is_moe:
            # SM103/SM107 FP4 UMMA enables kUseK96 (1.33x TC throughput) when bk >= 256.
            if device.sm_version in (103, 107) and a_bits == 4 and bk >= 256:
                tc_warp_eff = 0.78

            stage_k = 1024 // a_bits
            is_native_fp8_w = layer.use_native_dequant and b_bits == 8
            is_w3_a4_half_k = a_bits == 4 and b_bits == 3 and bk <= 128
            if not is_raw_weight:
                if active_ctas == 1 and cta_group == 1 and not is_native_fp8_w:
                    iter_mult *= 1.16
                if cta_group == 2 and not is_native_fp8_w:
                    iter_mult *= 1.14
                if a_bits == 16 and ctas >= 3 and not layer.use_native_dequant:
                    iter_mult *= 1.12
                if bn >= 256 and shape_k > 256 and not is_w3_a4_half_k:
                    iter_mult *= 1.08
                if a_bits == 4 and bk >= 512:
                    iter_mult *= 1.12
                loop_overhead_clk = 120.0 / active_ctas
                if bk >= 4 * stage_k:
                    extra_iter_clk = 120.0
            else:
                if bm >= 128 and stages <= 3 and k_iters >= 8:
                    iter_mult *= 1.09
                if bn >= 512 and shape_k > 256:
                    iter_mult *= 1.14
            if config["use_stream_k"]:
                iter_mult *= 1.12 if not is_raw_weight else 1.06

            tpe = self._moe_tpe(problem)
            bm_cap = max(64.0, 1.60 * tpe)
            if bm >= 64 and tpe > 0.0 and bm > bm_cap:
                iter_mult *= 1.0 + 0.14 * (bm / bm_cap - 1.0)

        sk_drain_mult = (3.20 if not is_raw_weight else 2.60) if is_moe else 1.35
        sk_barrier_clk = 1400.0 if is_moe else 380.0
        eff_bm_tc = float(max(bm, 64 if is_raw_weight else (32 if is_moe else 48)))

        return self._score_physical_cycles(
            problem,
            config,
            mma_type="umma",
            eff_bm_tc=eff_bm_tc,
            warps_m_dequant=1,
            tc_warp_eff=tc_warp_eff,
            alu_warp_eff=alu_warp_eff,
            mem_warp_eff=1.0,
            load_eff=0.88,
            dequant_parallel_with_tc=True,
            cta_group_tc_eff=cta_group_tc_eff,
            mem_lat_clk=560.0,
            loop_overhead_clk=loop_overhead_clk,
            extra_iter_clk=extra_iter_clk,
            iter_mult=iter_mult,
            sk_drain_mult=sk_drain_mult,
            sk_barrier_clk=sk_barrier_clk,
            epilogue_base_clk=280.0 + cluster_epilogue + tmem_epilogue_stall,
            cold_fill_mult=0.75,
            eval_ctx=eval_ctx,
            tile_static=ts,
        )

    def _build_candidate_pool(
        self, problem: TuningProblem, *, eval_ctx: _ProblemEvalContext | None = None
    ) -> list[dict[str, Any]]:
        layer = problem.layer_config
        is_moe = self._is_moe(problem)
        a_bits = layer.a_dtype.num_bits
        stage_k = 1024 // a_bits
        double_k = 2 * stage_k
        half_k = 512 // a_bits

        is_raw_weight = layer.use_raw_weight
        if is_moe:
            raw_bks = [min(512, 4 * stage_k), double_k, stage_k]
            if (a_bits == 16 and layer.shape_k <= 1024) or (
                a_bits == 4 and not is_raw_weight and layer.b_dtype.num_bits == 3
            ):
                raw_bks.append(half_k)
            preferred_bks = [
                bk
                for bk in dict.fromkeys(raw_bks)
                if layer.shape_k % bk == 0 and self._is_depth_aligned_to_scales(problem, bk)
            ]
        else:
            raw_dense_bks = [double_k, stage_k]
            if layer.shape_k <= 2048 or layer.shape_k % stage_k != 0:
                raw_dense_bks.append(half_k)
            preferred_bks = [
                bk
                for bk in dict.fromkeys(raw_dense_bks)
                if layer.shape_k % bk == 0 and self._is_depth_aligned_to_scales(problem, bk)
            ]

        if eval_ctx is None:
            eval_ctx = self._make_eval_context(problem)
        pool: list[dict[str, Any]] = []
        seen_keys: set[tuple] = set()
        tile_cache = eval_ctx.layer.tile_cache

        for cta_group in (1, 2):
            if cta_group == 2 and layer.is_block_weight_scale:
                continue
            if cta_group == 2:
                min_bm = 16 if (is_moe and is_raw_weight) else (48 if is_moe else 32)
            else:
                min_bm = 8
            allow_bn512 = is_moe and cta_group == 1 and is_raw_weight
            block_ns: tuple[int, ...] = (128, 256, 512) if allow_bn512 else (128, 256)
            for block_n in block_ns:
                if layer.shape_n % (block_n * cta_group) != 0:
                    continue
                ctas_opts = (1, 2) if (cta_group == 1 and (is_moe or block_n == 128)) else (1,)
                block_m_kwargs: dict[str, Any] = {
                    "min_bm": min_bm,
                    "max_bm": 256,
                    "align_fn": lambda rows, _cg=cta_group: self._align_m(problem, rows, _cg),
                    "ctas_options": ctas_opts,
                    "cta_group": cta_group,
                    "anchors": (64, 128, 176, 256),
                }
                if is_moe:
                    block_m_kwargs["clean_steps"] = _UMMA_MOE_CLEAN_M_STEPS
                block_ms = self._dynamic_block_m_candidates(problem, block_n, **block_m_kwargs)
                if is_moe and is_raw_weight and cta_group == 1:
                    # On SS MoE, bm=24..48 avoids hot-expert splitting under heavy skew (CV=1.5)
                    # and enables 32-row TMEM double-buffer overlap without adding output waves.
                    tight_bm = min(256, max(min_bm, self._align_m(problem, problem.shape_m, cta_group)))
                    extra_ss_ms = [
                        m for m in (24, 32, 40, 48) if min_bm <= m <= tight_bm and m not in block_ms
                    ]
                    if extra_ss_ms:
                        block_ms = sorted(set(block_ms) | set(extra_ss_ms))
                for bm in block_ms:
                    for bk in preferred_bks:
                        if is_moe and bk >= 4 * stage_k and bm > 64:
                            continue
                        if problem.use_batch_invariant and not self._is_bi_partial_accum_depth_valid(
                            problem, bk
                        ):
                            continue
                        if cta_group == 2:
                            cur_ctas_opts: tuple[int, ...] = (1,)
                        elif is_moe:
                            if bm <= 16 and block_n == 128:
                                cur_ctas_opts = (1, 2, 3, 4)
                            elif bm <= 48 and block_n == 128:
                                cur_ctas_opts = (1, 2, 3)
                            elif bm <= 160 and (not is_raw_weight or bm <= 128):
                                cur_ctas_opts = (1, 2)
                            else:
                                cur_ctas_opts = (1,)
                        else:
                            cur_ctas_opts = (
                                (1, 2)
                                if ((block_n == 128 and bm <= 128) or (block_n == 256 and bm <= 64))
                                else (1,)
                            )
                        for ctas in cur_ctas_opts:
                            tile = self._make_umma_tile(
                                problem,
                                bm,
                                block_n,
                                bk,
                                cta_group=cta_group,
                                ctas=ctas,
                                max_stages=8,
                                tile_cache=tile_cache,
                            )
                            self._append_scheduled_tile(problem, tile, pool, seen_keys, eval_ctx=eval_ctx)

        # Fallback to half_k if resource constraints excluded all deeper-K candidates.
        if not pool and layer.shape_k % half_k == 0:
            tight_fallback_bm = min(128, max(8, self._align_m(problem, problem.shape_m, 1)))
            fallback_bms = tuple(
                dict.fromkeys(bm for bm in (tight_fallback_bm, 64, 128) if bm <= tight_fallback_bm)
            )
            for block_n in (128, 256):
                if layer.shape_n % block_n != 0:
                    continue
                for bm in fallback_bms:
                    tile = self._make_umma_tile(
                        problem, bm, block_n, half_k, cta_group=1, ctas=1, tile_cache=tile_cache
                    )
                    self._append_scheduled_tile(problem, tile, pool, seen_keys, eval_ctx=eval_ctx)

        return pool

    def propose(self, problem: TuningProblem) -> Iterator[dict[str, Any]]:
        if not self.is_applicable(problem):
            return
        eval_ctx = self._make_eval_context(problem)
        pool = self._build_candidate_pool(problem, eval_ctx=eval_ctx)
        if not pool:
            return
        scored = [(self._score_umma_config(problem, cfg, eval_ctx=eval_ctx), cfg) for cfg in pool]
        is_moe = eval_ctx.layer.is_moe

        def get_regime_key(cfg: dict[str, Any]) -> tuple:
            ts = eval_ctx.get_tile_static(cfg)
            if not is_moe:
                return (
                    cfg["block_shape"],
                    bool(cfg["use_stream_k"]),
                    ts.mc_a,
                    cfg["num_ctas_per_sm"] >= 2,
                )
            return (cfg["block_shape"], bool(cfg["use_stream_k"]), ts.mc_a, eval_ctx.effective_ctas(cfg, ts))

        use_ts_diversity = is_moe and not problem.layer_config.use_raw_weight

        def get_diversity_axis(cfg: dict[str, Any]) -> Any:
            if use_ts_diversity:
                ts = eval_ctx.get_tile_static(cfg)
                return (cfg["block_shape"][1], eval_ctx.effective_ctas(cfg, ts))
            return (
                cfg["block_shape"][1],
                cfg.get("umma_cta_group_size", 1),
                cfg["num_ctas_per_sm"] >= 2,
                bool(cfg["use_stream_k"]),
            )

        axis_ratio_limit = 1.40 if is_moe else 1.45
        selected = self._select_diverse_top_k(
            scored,
            regime_key_fn=get_regime_key,
            axis_fn=get_diversity_axis,
            top_k=self.max_candidates,
            diverse_prefix=4,
            axis_ratio_limit=axis_ratio_limit,
            config_key_fn=eval_ctx.config_key,
        )
        yield from self._finalize_proposed_configs(problem, selected)

    def _refine_cta_group_and_residency(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        validate,
    ) -> Iterator[dict[str, Any]]:
        bm, bn, bk = config["block_shape"]
        cta_group = config.get("umma_cta_group_size", 1)
        target_stages = min(8, max(config["num_stages"], 6))
        dequant_wgs = config.get("umma_num_dequant_warpgroups", 1)

        if cta_group == 1:
            is_moe = self._is_moe(problem)
            if is_moe and bm <= 16 and bn == 128:
                max_ctas = 4
            elif is_moe and bm <= 48 and bn == 128:
                max_ctas = 3
            else:
                max_ctas = 2
            if is_moe:
                next_cta = config["num_ctas_per_sm"] + 1
                cta_choices: tuple[int, ...] = (next_cta,) if next_cta <= max_ctas else ()
            else:
                alt = 2 if config["num_ctas_per_sm"] == 1 else 1
                max_dp_ctas = self._max_useful_dp_ctas(problem, config)
                if not config["use_stream_k"] and alt > max_dp_ctas:
                    cta_choices = ()
                else:
                    cta_choices = (alt,)
            device = problem.device
            assert device.num_sms is not None
            total_tiles = math.ceil(problem.shape_m / bm) * math.ceil(
                (problem.layer_config.shape_n - problem.layer_config.pad_shape_n) / bn
            )
            for alt_cta in cta_choices:
                next_sk = config["use_stream_k"]
                if not is_moe and next_sk and total_tiles % max(1, device.num_sms * alt_cta) == 0:
                    next_sk = False
                stage_opts = (
                    range(config["num_stages"], 1, -1)
                    if alt_cta > config["num_ctas_per_sm"]
                    else (config["num_stages"],)
                )
                for next_stages in stage_opts:
                    cta_base = config | {
                        "num_ctas_per_sm": alt_cta,
                        "num_stages": next_stages,
                        "raster_group_m": None,
                    }
                    cta_cfg = validate(self._apply_schedule(problem, cta_base, next_sk))
                    if cta_cfg is not None:
                        yield cta_cfg
                        break
        else:
            one_cta_tile = self._make_umma_tile(
                problem,
                bm,
                bn,
                bk,
                cta_group=1,
                ctas=1,
                max_stages=target_stages,
                dequant_warpgroups=dequant_wgs,
                output_chunk_rows=32,
            )
            if one_cta_tile is not None:
                evict_weights = self._default_evict_weights(problem, one_cta_tile["block_shape"][0])
                one_cta_cfg = validate(
                    self._apply_schedule(
                        problem,
                        one_cta_tile | {"evict_weights_first": evict_weights},
                        config["use_stream_k"],
                    )
                )
                if one_cta_cfg is not None:
                    yield one_cta_cfg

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
        cta_group = config.get("umma_cta_group_size", 1)
        m_tiles = math.ceil(problem.shape_m / bm)
        n_groups = math.ceil(shape_n / (bn * cta_group))
        k_iters = math.ceil(shape_k / bk)
        is_moe = self._is_moe(problem)
        is_indexed = problem.gemm_type == GemmType.INDEXED
        seen = {self._config_key(config)}

        def validate(candidate: dict[str, Any] | None) -> dict[str, Any] | None:
            if candidate is None:
                return None
            key = self._config_key(candidate)
            if key in seen or not self._fits_config(problem, candidate):
                return None
            seen.add(key)
            return candidate

        allow_moe_sk_flip = problem.gemm_type == GemmType.GROUPED_CONTIGUOUS and not config["use_stream_k"]
        can_flip_sk = (level >= 2 or not is_moe or allow_moe_sk_flip) and self._can_flip_stream_k_in_refine(
            problem, config
        )
        if can_flip_sk:
            next_sk = not config["use_stream_k"]
            flip_base = config
            if not is_moe and not next_sk:
                max_dp_ctas = self._max_useful_dp_ctas(problem, config)
                if config["num_ctas_per_sm"] > max_dp_ctas:
                    flip_base = config | {"num_ctas_per_sm": max_dp_ctas}
            flipped = validate(self._apply_schedule(problem, flip_base, next_sk))
            if flipped is not None:
                yield flipped

        max_stages = min(8, max(2, k_iters))
        if level >= 2:
            stage_list = [s for s in range(2, max_stages + 1) if s != config["num_stages"]]
        else:
            stage_deltas = (1,) if (not is_moe and config["num_stages"] <= 4) else (1, -1)
            stage_list = [
                config["num_stages"] + d for d in stage_deltas if 2 <= config["num_stages"] + d <= max_stages
            ]
        for next_stages in stage_list:
            staged = validate(self._with_num_stages(problem, config, next_stages))
            if staged is not None:
                yield staged

        can_bump_dequant_wgs = (
            not is_moe
            and not layer.use_raw_weight
            and not layer.use_flat_weight
            and config.get("umma_num_dequant_warpgroups", 1) == 1
        )
        if can_bump_dequant_wgs:
            dequant_cfg = validate(config | {"umma_num_dequant_warpgroups": 2})
            if dequant_cfg is not None:
                yield dequant_cfg

        # Explore epilogue output chunk sizes for both 1-CTA and 2-CTA groups.
        current_chunk_rows = config.get("output_chunk_rows", 0)
        if is_moe:
            chunk_choices: tuple[int, ...] = (0,) if current_chunk_rows != 0 else ()
        elif current_chunk_rows == 32:
            chunk_choices = (0, 64)
        elif current_chunk_rows == 0:
            chunk_choices = (32, 64)
        else:
            chunk_choices = (32, 0)
        for alt_chunk_rows in chunk_choices:
            if alt_chunk_rows > bm:
                continue
            chunk_cfg = validate(config | {"output_chunk_rows": alt_chunk_rows})
            if chunk_cfg is not None:
                yield chunk_cfg

        yield from self._refine_cta_group_and_residency(problem, config, validate=validate)

        # Tune producer/consumer unroll and non-TMA A for dequantized or small-M tiles.
        if (not layer.use_raw_weight and is_moe) or level >= 2:
            cur_stages = config["num_stages"]
            unroll_pairs = (
                ((1, 1), (1, 2), (2, 2), (2, 4), (1, cur_stages)) if level >= 2 else ((1, 2), (2, 2), (2, 4))
            )
            for prod_unroll, cons_unroll in unroll_pairs:
                if prod_unroll > cur_stages or cons_unroll > cur_stages:
                    continue
                unroll_cfg = validate(
                    config | {"producer_stage_unroll": prod_unroll, "consumer_stage_unroll": cons_unroll}
                )
                if unroll_cfg is not None:
                    yield unroll_cfg
        if is_moe:
            if not is_indexed:
                tma_c_cfg = validate(config | {"use_tma_c": not config.get("use_tma_c", True)})
                if tma_c_cfg is not None:
                    yield tma_c_cfg
                if bm <= 64:
                    current_tma_a = bool(config.get("use_tma_a", True))
                    tma_a_patch: dict[str, Any] = {"use_tma_a": not current_tma_a}
                    if not current_tma_a:
                        tma_a_patch["umma_split_async_loads"] = False
                    tma_a_cfg = validate(config | tma_a_patch)
                    if tma_a_cfg is not None:
                        yield tma_a_cfg
            if (
                not config.get("use_tma_a", True)
                and layer.supports_umma_split_async_loads
                and not layer.is_block_weight_scale
            ):
                alt_split = not bool(config.get("umma_split_async_loads", False))
                split_cfg = validate(config | {"umma_split_async_loads": alt_split})
                if split_cfg is not None:
                    yield split_cfg
        elif m_tiles == 1 and bm <= 32 and config.get("use_tma_a", False):
            tma_a_cfg = validate(config | {"use_tma_a": False})
            if tma_a_cfg is not None:
                yield tma_a_cfg

        if level >= 2:
            if not is_moe and self._can_flip_evict_weights(
                problem,
                config,
                m_tiles=m_tiles,
                max_m_tiles=4,
                cluster_size=cta_group,
                allow_disable_dense=False,
            ):
                evicted = validate(config | {"evict_weights_first": not config["evict_weights_first"]})
                if evicted is not None:
                    yield evicted

            for raster in self._iter_refine_rasters(
                problem,
                config,
                m_groups=m_tiles,
                n_groups=n_groups,
                multi_cast_a=cta_group,
                multi_cast_b=1,
                max_dense_raster=8,
                allowed_moe_rasters=(1, 4, 8, 16),
            ):
                raster_cfg = validate(config | {"raster_group_m": raster})
                if raster_cfg is not None:
                    yield raster_cfg
        elif config.get("raster_group_m", 1) > 1:
            raster_fallback = validate(config | {"raster_group_m": 1})
            if raster_fallback is not None:
                yield raster_fallback
