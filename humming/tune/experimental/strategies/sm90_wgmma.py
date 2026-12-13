import math
from collections.abc import Iterator
from typing import Any, ClassVar

from humming import dtypes
from humming.config import GemmType, MmaType
from humming.tune.candidate import DeviceProfile, TuningProblem
from humming.tune.experimental.strategies.base import BaseMmaStrategy, _ProblemEvalContext
from humming.utils.math import round_up

_SM90_CLEAN_M_STEPS = (8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256)
_SM90_MOE_CLEAN_M_STEPS = (
    8,
    16,
    24,
    32,
    40,
    48,
    56,
    64,
    80,
    96,
    112,
    128,
    144,
    160,
    176,
    192,
    208,
    224,
    240,
    256,
)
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
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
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
        # Non-WS WGMMA unrolling >=4 fused-E8M0 scale groups per stage causes severe register spills.
        if not is_warp_spec and layer.use_fused_e8m0_scale and bk >= 128:
            return False

        # Guard against severe local-memory spills on dual-accumulator or register-sourced tiles.
        accum_div = 64 if problem.use_f16_accum else 32
        has_partial_a8 = self._has_partial_accum_a8(problem)
        accum_regs = (bm * wn) // accum_div
        total_acc = (accum_regs * 3 // 2) if has_partial_a8 else accum_regs
        non_accum = (
            (28 if (is_same_width and is_warp_spec) else (40 if (is_same_width or is_warp_spec) else 52))
            + (16 if not is_warp_spec else 0)
            + (12 if has_partial_a8 else 0)
        )
        return total_acc + non_accum <= self._math_register_budget(problem, config)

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
        layer = problem.layer_config
        group_sizes = [gs for gs in (layer.input_scale_group_size, layer.weight_scale_group_size) if gs > 0]
        min_scale_group = min(group_sizes, default=0)
        has_multi_scale_subiters = (
            self._has_partial_accum_a8(problem) and min_scale_group > 0 and bk > min_scale_group and bn >= 128
        )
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
        if config.get("use_warp_spec", False):
            _, bn, bk = config["block_shape"]
            consumer_unroll = self._ws_consumer_stage_unroll(problem, bn=bn, bk=bk, num_stages=num_stages)
            return (1, consumer_unroll)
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
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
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
                    producer_unroll = 1 if use_warp_spec else num_stages
                    consumer_unroll = (
                        self._ws_consumer_stage_unroll(problem, bn=bn, bk=bk, num_stages=num_stages)
                        if use_warp_spec
                        else num_stages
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

    def _score_wgmma_config(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        eval_ctx: _ProblemEvalContext | None = None,
    ) -> float:
        """Physical SM-cycle latency estimator for Hopper SM90 WGMMA (smaller = faster)."""
        if eval_ctx is None:
            eval_ctx = self._make_eval_context(problem)
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        use_sk = bool(config["use_stream_k"])
        lctx = eval_ctx.layer
        ts = eval_ctx.get_tile_static(config)
        bm, bn, bk = ts.bm, ts.bn, ts.bk
        wn, wk = ts.wn, ts.wk
        ctas = ts.ctas
        use_ws = ts.use_ws
        use_tma = ts.use_tma
        cluster_size = ts.cluster_size
        k_scale = lctx.k_scale
        is_moe = lctx.is_moe
        a_bits = lctx.a_bits
        tiles = eval_ctx.get_tile_geometry(ts)[0]

        k_ratio = bk / (64.0 * k_scale)
        has_partial_a8 = self._has_partial_accum_a8(problem)

        math_warps = (bn // wn) * (bk // wk)
        num_wgs = max(1, math_warps // 4)
        active_ctas = ctas if use_sk else min(ctas, max(1, (tiles + device.num_sms - 1) // device.num_sms))
        total_wgs = num_wgs * active_ctas

        # Two active math warpgroups per SM saturate Hopper WGMMA; 4 math WGs (2-WG x 2 CTA)
        # further hide short-K prologue/epilogue latency on compact tiles.
        wg_eff = 0.90 if total_wgs >= 4 else (1.0 if total_wgs >= 2 else (1.42 if bm <= 32 else 1.72))
        ws_tc_scale = 0.90 if (use_ws and bm >= 32) else 1.0
        is_non_tma_a_ws = is_moe and use_ws and not config.get("use_tma_a", True) and bm <= 16
        is_tiny_moe_ws = is_moe and use_ws and bm <= 16
        tma_load_eff = 1.0 if is_moe else 0.90
        if is_tiny_moe_ws:
            load_eff = 1.06
        elif use_ws:
            load_eff = 0.94 if is_non_tma_a_ws else 0.78
        else:
            load_eff = tma_load_eff if use_tma else 1.0
        extra_iter_clk = 0.0
        scale_group = max(layer.input_scale_group_size, layer.weight_scale_group_size)
        is_h20 = self.compute_to_bw_scale > 1.5
        if has_partial_a8 and scale_group > 0 and bk < scale_group:
            extra_iter_clk += 100.0
        if k_ratio > 1.0 and bm >= 64:
            extra_iter_clk += 90.0 * (k_ratio - 1.0)
        if is_moe and is_h20 and a_bits == 16 and bm <= 32 and k_ratio > 1.0:
            extra_iter_clk += 160.0 * (k_ratio - 1.0)
        exempt_split_k = (
            (layer.use_packed_k_layout and bm <= 64)
            or (bn == 64 and num_wgs >= 2)
            or (is_moe and not is_h20 and bm <= 16 and (bn >= 256 or (a_bits == 16 and wk == 32)))
        )
        if wk < bk and not exempt_split_k:
            extra_iter_clk += 130.0 if bm >= 64 else 55.0
        if cluster_size > 1:
            extra_iter_clk += 35.0

        # Two 1-WG CTAs fill Hopper's 2 SM WG slots; >=3 large CTAs contend for registers & SMEM.
        iter_mult = 1.15 if (active_ctas >= 3 and bm > 32) else 1.0
        cta_slice_div = math.sqrt(active_ctas) if active_ctas > 1 else 1.0
        if is_tiny_moe_ws:
            mode_epilogue = 460.0
        else:
            mode_epilogue = 280.0 if use_ws else (180.0 if use_tma else 120.0)
        cluster_epilogue = 85.0 if cluster_size > 1 else 0.0
        eff_bm_tc = float(max(bm, 12)) if is_moe else float(max(bm, 24))
        spill_excess = ts.spill_partial if has_partial_a8 else ts.spill_no_partial
        return self._score_physical_cycles(
            problem,
            config,
            mma_type="wgmma",
            eff_bm_tc=eff_bm_tc,
            warps_m_dequant=1,
            tc_warp_eff=wg_eff * ws_tc_scale,
            alu_warp_eff=min(1.0, total_wgs * 0.65),
            mem_warp_eff=math.sqrt(wg_eff),
            load_eff=load_eff,
            compute_to_bw_scale=self.compute_to_bw_scale,
            mem_lat_clk=520.0,
            loop_overhead_clk=50.0,
            extra_iter_clk=extra_iter_clk,
            iter_mult=iter_mult,
            spill_excess=spill_excess,
            math_warps=math_warps,
            sk_drain_mult=1.35,
            sk_barrier_clk=300.0,
            cta_slice_div=cta_slice_div,
            epilogue_base_clk=mode_epilogue + cluster_epilogue,
            eval_ctx=eval_ctx,
            tile_static=ts,
        )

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

        return [
            bk
            for bk in raw_bks
            if layer.shape_k % bk == 0
            and self._is_depth_aligned_to_scales(problem, bk)
            and (not is_batch_invariant or self._is_bi_partial_accum_depth_valid(problem, bk))
        ]

    def _get_max_bm_and_anchors(self, problem: TuningProblem) -> tuple[int, tuple[int, ...]]:
        layer = problem.layer_config
        a_bits = layer.a_dtype.num_bits
        is_same_width = a_bits == layer.b_dtype.num_bits
        is_h20 = self.compute_to_bw_scale > 1.5
        has_partial_a8 = self._has_partial_accum_a8(problem)

        if is_h20:
            return 128, (32, 64, 96, 128)
        if has_partial_a8:
            return 192, (64, 96, 128, 144, 160, 176, 192)
        if a_bits == 16:
            max_bm = 256 if (is_same_width or problem.use_f16_accum) else 192
            anchors = (64, 128, 144, 160, 176, 192, 256) if max_bm == 256 else (64, 128, 144, 160, 176, 192)
            return max_bm, anchors
        if is_same_width:
            return 256, (64, 128, 144, 160, 176, 192, 256)
        max_bm = 256 if problem.use_f16_accum else 192
        anchors = (64, 128, 144, 160, 176, 192, 256) if max_bm == 256 else (64, 128, 144, 160, 176, 192)
        return max_bm, anchors

    @classmethod
    def _get_warp_k_options(cls, problem: TuningProblem, bm: int, bk: int) -> tuple[int, ...]:
        layer = problem.layer_config
        if layer.use_packed_k_layout:
            return (128,)
        if problem.use_batch_invariant:
            return (bk,)
        a_bits = layer.a_dtype.num_bits
        max_wk = 1024 // a_bits
        min_wk = 512 // a_bits
        if bk > max_wk:
            if cls._is_moe(problem) and a_bits == 16 and bk == 128 and bm <= 32:
                return (max_wk, min_wk)
            return (max_wk,)
        half_k = bk // 2
        can_split_k = half_k >= min_wk and (
            a_bits == 16 or bm <= 64 or layer.weight_scale_group_size == half_k
        )
        return (bk, half_k) if can_split_k else (bk,)

    def _build_candidate_pool(
        self, problem: TuningProblem, *, eval_ctx: _ProblemEvalContext | None = None
    ) -> list[dict[str, Any]]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        is_moe = self._is_moe(problem)
        eff_m = self._moe_tpe(problem) if is_moe else float(shape_m)
        shape_n = layer.shape_n - layer.pad_shape_n
        a_bits = layer.a_dtype.num_bits
        is_same_width = a_bits == layer.b_dtype.num_bits
        is_h20 = self.compute_to_bw_scale > 1.5

        bks = self._get_candidate_depths(problem)
        if not bks:
            return []

        max_bm, anchors = self._get_max_bm_and_anchors(problem)
        if is_moe:
            bns: tuple[int, ...] = (128, 256, 512) if a_bits == 16 else (64, 128, 256, 512)
        else:
            bns = (128, 256) if a_bits == 16 else (64, 128, 256)
        clean_steps = _SM90_MOE_CLEAN_M_STEPS if is_moe else _SM90_CLEAN_M_STEPS

        def align_bm(rows: int) -> int:
            step = 16 if (layer.a_dtype == dtypes.int8 and rows > 32) else 8
            return min(max_bm, max(8, round_up(rows, step)))

        if eval_ctx is None:
            eval_ctx = self._make_eval_context(problem)
        pool: list[dict[str, Any]] = []
        seen_keys: set[tuple] = set()
        tile_cache = eval_ctx.layer.tile_cache

        for bn in bns:
            if layer.shape_n % bn != 0:
                continue
            block_ms = self._dynamic_block_m_candidates(
                problem,
                bn,
                min_bm=8,
                max_bm=max_bm,
                align_fn=align_bm,
                ctas_options=(1, 2),
                anchors=anchors,
                clean_steps=clean_steps,
            )
            if bn == 64:
                wns: tuple[int, ...] = (16,)
            elif bn == 128:
                wns = (32,) if a_bits == 16 else ((32, 16) if is_same_width else (16, 32))
            elif bn == 512:
                wns = (64, 32)
            else:
                wns = (32, 64)

            for bm in block_ms:
                n_tiles = math.ceil(shape_n / bn)
                m_tiles = math.ceil(shape_m / bm)
                can_mc = (
                    not is_moe
                    and self.use_multicast
                    and bm >= 64
                    and bn >= 128
                    and m_tiles * n_tiles >= device.num_sms
                )
                mc_options: list[tuple[int, int]] = [(1, 1)]
                if can_mc:
                    if shape_n % (bn * 2) == 0:
                        mc_options.append((2, 1))
                    if m_tiles >= 2:
                        mc_options.append((1, 2))

                for bk in bks:
                    if a_bits == 8 and bk >= 512 and (bm > 32 or bn > 64):
                        continue
                    is_small_large_m_bk64 = (
                        a_bits == 8
                        and bk == 64
                        and len(bks) > 1
                        and eff_m >= 128
                        and bm * bn < 128 * 128
                        and layer.shape_k >= 1024
                    )
                    if is_small_large_m_bk64:
                        continue
                    wks = self._get_warp_k_options(problem, bm, bk)
                    allow_16_warps = (
                        (bm <= 32 and bn == 64 and bk >= 512)
                        or (is_moe and bn == 512 and bm <= 64)
                        or (is_moe and a_bits == 16 and bm <= 32 and bk == 128 and bn <= 256)
                    )
                    max_math_warps = 16 if allow_16_warps else 8
                    for wn in wns:
                        for wk in wks:
                            if (bn // wn) * (bk // wk) > max_math_warps:
                                continue
                            if is_moe and bm <= 48 and bn <= 256:
                                is_light_wg = wn == 64 or (bn <= 128 and wn == 32) or is_h20
                                ws_ctas: tuple[int, ...] = (1, 2, 3, 4) if is_light_wg else (1, 2, 3)
                            elif is_moe and bm <= 64 and bn == 512 and wn == 64:
                                ws_ctas = (1, 2, 3)
                            elif bn == 256 and wn == 32:
                                ws_ctas = (1, 2) if bm <= 64 else (1,)
                            elif bm <= 64 and bn == 128 and is_h20:
                                ws_ctas = (1, 2, 3)
                            elif bm <= 128 and (bn <= 128 or (wn == 64 and bm <= 64)):
                                ws_ctas = (1, 2)
                            else:
                                ws_ctas = (1,)
                            for ctas in ws_ctas:
                                cur_mcs = mc_options if ctas == 1 else [(1, 1)]
                                for multi_cast_a, multi_cast_b in cur_mcs:
                                    tile = self._make_tile(
                                        problem,
                                        mode="warp_spec",
                                        bm=bm,
                                        bn=bn,
                                        bk=bk,
                                        wn=wn,
                                        wk=wk,
                                        ctas=ctas,
                                        multi_cast_a=multi_cast_a,
                                        multi_cast_b=multi_cast_b,
                                        tile_cache=tile_cache,
                                    )
                                    self._append_scheduled_tile(
                                        problem, tile, pool, seen_keys, eval_ctx=eval_ctx
                                    )

                            # Non-WS plain and plain+TMA tiles excel at small-M, short-K, and low-TFLOPS H20.
                            if bm <= 64:
                                if is_moe:
                                    plain_ctas: tuple[int, ...] = (1, 2, 3, 4) if bm <= 48 else (1, 2, 3)
                                else:
                                    plain_ctas = (1, 2, 3) if (bm <= 64 and bn <= 128) else (1, 2)
                                for mode in ("plain", "tma"):
                                    for ctas in plain_ctas:
                                        tile = self._make_tile(
                                            problem,
                                            mode=mode,
                                            bm=bm,
                                            bn=bn,
                                            bk=bk,
                                            wn=wn,
                                            wk=wk,
                                            ctas=ctas,
                                            tile_cache=tile_cache,
                                        )
                                        self._append_scheduled_tile(
                                            problem, tile, pool, seen_keys, eval_ctx=eval_ctx
                                        )
        return pool

    def propose(self, problem: TuningProblem) -> Iterator[dict[str, Any]]:
        if not self.is_applicable(problem):
            return
        eval_ctx = self._make_eval_context(problem)
        pool = self._build_candidate_pool(problem, eval_ctx=eval_ctx)
        if not pool:
            return
        scored = [(self._score_wgmma_config(problem, cfg, eval_ctx=eval_ctx), cfg) for cfg in pool]

        def get_regime_key(cfg: dict[str, Any]) -> tuple:
            ts = eval_ctx.get_tile_static(cfg)
            mode = "warp_spec" if ts.use_ws else ("tma" if ts.use_tma else "plain")
            return (
                mode,
                bool(cfg["use_stream_k"]),
                ts.bm,
                ts.bn,
                ts.bk,
                ts.wn,
                ts.wk,
                eval_ctx.effective_ctas(cfg, ts),
                ts.cluster_size,
            )

        ranked = self._select_diverse_top_k(
            scored,
            regime_key_fn=get_regime_key,
            axis_fn=lambda cfg: (
                cfg["block_shape"][1],
                cfg["block_shape"][0] >= 160,
                bool(cfg.get("use_warp_spec", False)),
                bool(cfg["use_stream_k"]),
            ),
            top_k=self.max_candidates,
            diverse_prefix=4,
            axis_ratio_limit=1.65,
            config_key_fn=eval_ctx.config_key,
        )
        yield from self._finalize_proposed_configs(problem, ranked)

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

            if self._can_flip_evict_weights(
                problem,
                config,
                m_tiles=m_tiles,
                max_m_tiles=4,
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
                allowed_moe_rasters=(1, 4, 8),
            ):
                raster_cfg = validate(config | {"raster_group_m": raster})
                if raster_cfg is not None:
                    yield raster_cfg
        elif config.get("raster_group_m", 1) > 1:
            raster_fallback = validate(config | {"raster_group_m": 1})
            if raster_fallback is not None:
                yield raster_fallback


class Sm90H20WgmmaStrategy(Sm90WgmmaStrategy):
    """Dense WGMMA (mma_type='wgmma') strategy for Hopper H20 (low-TFLOPS SM90)."""

    name: ClassVar[str] = "sm90_h20_wgmma"
    use_multicast: ClassVar[bool] = False
    compute_to_bw_scale: ClassVar[float] = 3.2

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and cls._is_h20_device(device)
