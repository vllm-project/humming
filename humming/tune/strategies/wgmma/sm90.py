import math
from collections.abc import Iterator

from humming import dtypes
from humming.config import MmaType
from humming.tune.candidate import DeviceProfile, TuningProblem
from humming.tune.strategies.mma.base import BaseMmaStrategy
from humming.tune.strategies.mma.sm90 import _is_h20_device
from humming.utils.math import round_up

_SM90_CLEAN_M_STEPS = (8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256)


class Sm90WgmmaStrategy(BaseMmaStrategy):
    """Dense WGMMA (mma_type='wgmma') strategy for Hopper SM90 (H100/H200/H800)."""

    name = "sm90_wgmma"
    backend = MmaType.WGMMA
    architectures: tuple[int, ...] = (90,)
    evict_l2_ratio: float = 0.30
    guard_dp_sm_saturated: bool = True
    use_multicast: bool = True
    compute_to_bw_scale: float = 1.0

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and not _is_h20_device(device)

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

        has_invalid_a8_group = (bool(layer.input_scale_group_size) and layer.input_scale_group_size < 64) or (
            not layer.use_fused_e8m0_scale
            and bool(layer.weight_scale_group_size)
            and layer.weight_scale_group_size < 64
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

    @staticmethod
    def _has_supported_accum(problem: TuningProblem) -> bool:
        if not problem.use_f16_accum:
            return True
        layer = problem.layer_config
        if layer.a_dtype == dtypes.float16:
            return True
        return (
            layer.a_dtype == dtypes.float8e4m3
            and layer.c_dtype == dtypes.float16
            and (layer.b_dtype.is_integer_type or layer.b_dtype.exponent_bits <= 4)
        )

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_dense_device_match(problem, batch_invariant=False)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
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

    def _fits_config(self, problem: TuningProblem, config: dict) -> bool:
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
                and problem.use_m_major_input_scale
            )
            if not can_tma_as:
                return False

        is_ws = bool(config.get("use_warp_spec", False))
        ctas = config["num_ctas_per_sm"]
        is_ss = a_bits == layer.b_dtype.num_bits
        if self._has_partial_accum_a8(problem):
            # Dual partial + outer accumulators double register footprint on group/block-scale A8.
            if wn <= 16:
                max_wm = 128 if layer.is_group_input_scale else 192
            elif wn == 32:
                max_wm = 96
            else:
                max_wm = 48
        elif problem.use_f16_accum:
            max_wm = 256 if wn <= 32 else 128
        elif wn <= 16:
            max_wm = 256 if is_ss else 192
        elif wn == 32:
            max_wm = 192 if (is_ws and ctas == 1) else 128
        else:
            max_wm = 64

        math_warps = (bn // wn) * (bk // wk)
        if math_warps > 8 or ctas >= 3:
            max_wm = min(max_wm, 64)
        if bm > max_wm:
            return False

        mc_a = config.get("multi_cast_size_a", 1)
        mc_b = config.get("multi_cast_size_b", 1)
        if mc_a > 1 and mc_b > 1:
            return False
        if (mc_a > 1 or mc_b > 1) and not self.use_multicast:
            return False
        if mc_a > 1:
            shape_n = layer.shape_n - layer.pad_shape_n
            is_valid_mc_a = (
                is_ws
                and bool(config.get("use_tma", False))
                and layer.shape_n % (bn * mc_a) == 0
                and shape_n % (bn * mc_a) == 0
                and device.num_sms >= mc_a
            )
            if not is_valid_mc_a:
                return False
        if mc_b > 1:
            is_valid_mc_b = (
                is_ws
                and bool(config.get("use_tma", False))
                and math.ceil(problem.shape_m / bm) >= mc_b
                and device.num_sms >= mc_b
            )
            if not is_valid_mc_b:
                return False

        if not self._fits_tuning_resources(problem, config):
            return False
        # Non-WS WGMMA unrolling >=4 fused-E8M0 scale groups per stage causes severe register spills (>10x).
        if not is_ws and layer.use_fused_e8m0_scale and bk >= 128:
            return False
        # Guard against severe local-memory spills on dual-accum/RS tiles (both c=1 and c>=2).
        accum_div = 64 if problem.use_f16_accum else 32
        has_partial_a8 = self._has_partial_accum_a8(problem)
        total_acc = ((bm * wn) // accum_div) * (2 if has_partial_a8 else 1)
        non_accum = (40 if is_ss else 52) + (16 if not is_ws else 0) + (12 if has_partial_a8 else 0)
        if total_acc + non_accum > self._math_register_budget(problem, config):
            return False
        return True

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
        mc_a: int = 1,
        mc_b: int = 1,
        raster: int | None = None,
    ) -> dict | None:
        layer = problem.layer_config
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
            return None

        use_ws = mode == "WS"
        use_tma = mode in ("WS", "TM")
        a_bits = layer.a_dtype.num_bits
        is_ss = a_bits == layer.b_dtype.num_bits
        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        # Multi-CTA A16 RS-WGMMA achieves peak SK overlap at 4 stages (shorter drain & lower SMEM).
        stage_cap = 4 if (a_bits == 16 and not is_ss and ctas >= 2) else 8
        top_stages = max(3, min(stage_cap, k_iters))
        has_multicast = mc_a > 1 or mc_b > 1
        evict_weights = False if has_multicast else self._default_evict_weights(problem, bm)
        check_raster = 1 if raster is None else raster

        can_tma_c = use_tma and (wk == bk or layer.use_packed_k_layout)
        prefer_tma_c = can_tma_c and bm >= 32
        tma_c_order = (prefer_tma_c, not prefer_tma_c) if can_tma_c else (False,)

        if use_ws:
            if a_bits == 16 and bm <= 128 and ctas >= 2:
                reuse_order: tuple[str, ...] = ("all_stages", "last_stage", "none")
            else:
                reuse_order = ("none", "last_stage", "all_stages")
        else:
            reuse_order = ("all_stages",)

        use_tma_as = use_tma and layer.is_group_input_scale and problem.use_m_major_input_scale
        use_late_as = bool(layer.is_group_input_scale and is_ss)
        split_iw = bool(use_ws and a_bits == 8 and not is_ss and bm >= 64)
        extra_fields: dict = {}
        if use_ws:
            extra_fields["producer_registers"] = 24 if a_bits == 16 else 40
        if layer.is_group_input_scale:
            extra_fields["use_tma_as"] = use_tma_as
            extra_fields["wgmma_use_late_as"] = use_late_as

        for cur_tma_c in tma_c_order:
            for cur_reuse in reuse_order:
                for cur_stg in range(top_stages, 2, -1):
                    prod_unroll = (None if cur_reuse == "all_stages" else 1) if use_ws else cur_stg
                    cfg = {
                        "mma_type": "wgmma",
                        "block_shape": (bm, bn, bk),
                        "warp_shape": (bm, wn, wk),
                        "num_ctas_per_sm": ctas,
                        "num_stages": cur_stg,
                        "output_chunk_rows": 0,
                        "evict_weights_first": evict_weights,
                        "raster_group_m": check_raster,
                        "producer_stage_unroll": prod_unroll,
                        "consumer_stage_unroll": cur_stg,
                        "use_tma": use_tma,
                        "use_tma_c": cur_tma_c,
                        "use_warp_spec": use_ws,
                        "smem_reuse_mode": cur_reuse,
                        "wgmma_split_issue_wait": split_iw,
                        "multi_cast_size_a": mc_a,
                        "multi_cast_size_b": mc_b,
                    } | extra_fields
                    if self._fits_config(problem, cfg):
                        return cfg | {"raster_group_m": raster}
        return None

    def _score_wgmma_config(self, problem: TuningProblem, config: dict) -> float:
        """Physical SM-cycle latency estimator for Hopper SM90 WGMMA (smaller = faster)."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        bm, bn, bk = config["block_shape"]
        _, wn, wk = config["warp_shape"]
        ctas = config["num_ctas_per_sm"]
        use_ws = bool(config.get("use_warp_spec", False))
        use_tma = bool(config.get("use_tma", False))
        use_sk = bool(config["use_stream_k"])
        mc_a = config.get("multi_cast_size_a", 1)
        mc_b = config.get("multi_cast_size_b", 1)
        cluster_size = mc_a * mc_b

        k_scale = self._k_scale(problem)
        k_ratio = bk / (64.0 * k_scale)
        has_partial_a8 = self._has_partial_accum_a8(problem)

        math_warps = (bn // wn) * (bk // wk)
        num_wgs = max(1, math_warps // 4)
        tiles, _, _, _ = self._tile_geometry(problem, config)
        active_ctas = ctas if use_sk else min(ctas, max(1, math.ceil(tiles / device.num_sms)))
        total_wgs = num_wgs * active_ctas

        # Two active math warpgroups per SM saturate Hopper WGMMA; 1 WG underutilizes Tensor Cores.
        # Half-width WGMMA (wn <= 16 -> m64n64) incurs extra issue/wait overhead vs m64n128 (wn >= 32).
        wg_eff = 1.0 if total_wgs >= 2 else (1.42 if bm <= 32 else 1.72)
        wgmma_n_eff = 1.18 if (wn <= 16 and bm >= 96 and has_partial_a8) else 1.0
        ws_tc_scale = 0.90 if (use_ws and bm >= 32) else 1.0
        load_eff = 0.78 if use_ws else (0.90 if use_tma else 1.0)
        extra_iter_clk = 0.0
        scale_group = max(layer.input_scale_group_size, layer.weight_scale_group_size)
        if has_partial_a8 and scale_group > 0 and bk < scale_group:
            extra_iter_clk += 100.0
        if k_ratio > 1.0 and bm >= 64:
            extra_iter_clk += 90.0 * (k_ratio - 1.0)
        if wk < bk and not (layer.use_packed_k_layout and bm <= 64) and not (bn == 64 and num_wgs >= 2):
            extra_iter_clk += 130.0 if bm >= 64 else 55.0
        if cluster_size > 1:
            extra_iter_clk += 35.0

        # Two 1-WG CTAs fill Hopper's 2 SM WG slots; >=3 large CTAs contend for registers & SMEM.
        iter_mult = 1.15 if (active_ctas >= 3 and bm > 32) else 1.0
        cta_slice_div = math.sqrt(active_ctas) if active_ctas > 1 else 1.0
        mode_epilogue = 280.0 if use_ws else (180.0 if use_tma else 120.0)
        cluster_epilogue = 85.0 if cluster_size > 1 else 0.0
        return self._score_physical_cycles(
            problem,
            config,
            mma_type="wgmma",
            eff_bm_tc=float(max(bm, 24)),
            warps_m_dequant=1,
            tc_warp_eff=wg_eff * wgmma_n_eff * ws_tc_scale,
            alu_warp_eff=min(1.0, total_wgs * 0.65),
            mem_warp_eff=math.sqrt(wg_eff),
            load_eff=load_eff,
            compute_to_bw_scale=self.compute_to_bw_scale,
            mem_lat_clk=520.0,
            loop_overhead_clk=50.0,
            extra_iter_clk=extra_iter_clk,
            iter_mult=iter_mult,
            spill_excess=self._mma_spill_excess(problem, config, has_partial=has_partial_a8),
            math_warps=math_warps,
            sk_drain_mult=1.35,
            sk_barrier_clk=300.0,
            cta_slice_div=cta_slice_div,
            epilogue_base_clk=mode_epilogue + cluster_epilogue,
        )

    def _build_candidate_pool(self, problem: TuningProblem) -> list[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        a_bits = layer.a_dtype.num_bits
        is_ss = a_bits == layer.b_dtype.num_bits
        is_bi = problem.use_batch_invariant
        is_h20 = self.compute_to_bw_scale > 1.5

        bns: tuple[int, ...] = (128, 256) if a_bits == 16 else (64, 128, 256)
        needs_a8_bk64 = (
            layer.shape_k < 1024
            or shape_m >= 128
            or layer.input_scale_group_size == 64
            or (not layer.use_fused_e8m0_scale and layer.weight_scale_group_size == 64)
        )
        if a_bits == 16:
            raw_bks: tuple[int, ...] = (64, 128, 256)
        elif layer.use_packed_k_layout:
            raw_bks = (128, 256, 512) if shape_m <= 48 else (128, 256)
        elif needs_a8_bk64:
            raw_bks = (64, 128, 256, 512) if shape_m <= 48 else (64, 128, 256)
        else:
            raw_bks = (128, 256, 512) if shape_m <= 48 else (128, 256)

        bks = [
            bk
            for bk in raw_bks
            if layer.shape_k % bk == 0
            and self._is_depth_aligned_to_scales(problem, bk)
            and (not is_bi or self._is_bi_partial_accum_depth_valid(problem, bk))
        ]
        if not bks:
            return []

        has_partial_a8 = self._has_partial_accum_a8(problem)
        max_bm = (
            128 if is_h20 else (192 if has_partial_a8 else (256 if (is_ss or problem.use_f16_accum) else 192))
        )
        if is_h20:
            anchors: tuple[int, ...] = (32, 64, 96, 128)
        elif has_partial_a8:
            anchors = (64, 96, 128, 192)
        elif a_bits == 16:
            anchors = (64, 128, 160, 176, 192)
        elif is_ss:
            anchors = (64, 128, 192, 256)
        else:
            anchors = (64, 128, 176, 192)

        def align_bm(rows: int) -> int:
            step = 16 if (layer.a_dtype == dtypes.int8 and rows > 32) else 8
            return min(max_bm, max(8, round_up(rows, step)))

        pool: list[dict] = []
        seen_keys: set[tuple] = set()

        def push_tile(tile: dict | None) -> None:
            if tile is None:
                return
            for use_sk in self._get_schedules(problem, tile):
                cfg = self._apply_schedule(problem, tile, use_sk)
                key = self._config_key(cfg)
                if key not in seen_keys:
                    seen_keys.add(key)
                    pool.append(cfg)

        for bn in bns:
            if layer.shape_n % bn != 0:
                continue
            if shape_m <= 32 and bn == 256 and math.ceil(shape_n / 128) < device.num_sms:
                continue
            block_ms = self._dynamic_block_m_candidates(
                problem,
                bn,
                min_bm=8,
                max_bm=max_bm,
                align_fn=align_bm,
                ctas_options=(1, 2),
                anchors=anchors,
                clean_steps=_SM90_CLEAN_M_STEPS,
            )
            if bn == 64:
                wns: tuple[int, ...] = (16,)
            elif bn == 128:
                wns = (32,) if a_bits == 16 else ((32, 16) if is_ss else (16, 32))
            else:
                wns = (32, 64)

            for bm in block_ms:
                n_tiles = math.ceil(shape_n / bn)
                m_tiles = math.ceil(shape_m / bm)
                can_mc = self.use_multicast and bm >= 64 and bn >= 128 and m_tiles * n_tiles >= device.num_sms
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
                        and shape_m >= 128
                        and bm * bn < 128 * 128
                        and layer.shape_k >= 1024
                    )
                    if is_small_large_m_bk64:
                        continue
                    if layer.use_packed_k_layout:
                        wks: tuple[int, ...] = (128,)
                    elif is_bi:
                        wks = (bk,)
                    else:
                        max_wk = 1024 // a_bits
                        min_wk = 512 // a_bits
                        half_k = bk // 2
                        if bk > max_wk:
                            wks = (max_wk,)
                        else:
                            can_split_k = half_k >= min_wk and (
                                a_bits == 16 or bm <= 64 or (layer.weight_scale_group_size == half_k)
                            )
                            wks = (bk, half_k) if can_split_k else (bk,)

                    max_math_warps = 16 if (bm <= 32 and bn == 64 and bk >= 512) else 8
                    for wn in wns:
                        for wk in wks:
                            if (bn // wn) * (bk // wk) > max_math_warps:
                                continue
                            # Warp-specialized TMA tiles.
                            if bn == 256 and wn == 32:
                                ws_ctas: tuple[int, ...] = (1,)
                            elif bm <= 64 and bn == 128 and is_h20:
                                ws_ctas = (1, 2, 3)
                            elif bm <= 128 and (bn <= 128 or (wn == 64 and bm <= 64)):
                                ws_ctas = (1, 2)
                            else:
                                ws_ctas = (1,)
                            for ctas in ws_ctas:
                                cur_mcs = mc_options if ctas == 1 else [(1, 1)]
                                for mc_a, mc_b in cur_mcs:
                                    push_tile(
                                        self._make_tile(
                                            problem,
                                            mode="WS",
                                            bm=bm,
                                            bn=bn,
                                            bk=bk,
                                            wn=wn,
                                            wk=wk,
                                            ctas=ctas,
                                            mc_a=mc_a,
                                            mc_b=mc_b,
                                        )
                                    )

                            # Non-WS plain and plain+TMA tiles excel at small-M, short-K, and low-TFLOPS H20.
                            if bm <= 64:
                                plain_ctas: tuple[int, ...] = (
                                    (1, 2, 3) if (bm <= 64 and bn <= 128) else (1, 2)
                                )
                                for mode in ("PL", "TM"):
                                    for ctas in plain_ctas:
                                        push_tile(
                                            self._make_tile(
                                                problem,
                                                mode=mode,
                                                bm=bm,
                                                bn=bn,
                                                bk=bk,
                                                wn=wn,
                                                wk=wk,
                                                ctas=ctas,
                                            )
                                        )
        return pool

    def propose(self, problem: TuningProblem) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        pool = self._build_candidate_pool(problem)
        if not pool:
            return
        scored = [(self._score_wgmma_config(problem, cfg), cfg) for cfg in pool]

        device = problem.device
        assert device.num_sms is not None

        def regime_of(cfg: dict) -> tuple:
            mode = "WS" if cfg.get("use_warp_spec") else ("TM" if cfg.get("use_tma") else "PL")
            bm, bn, bk = cfg["block_shape"]
            tiles, _, _, _ = self._tile_geometry(problem, cfg)
            eff_cta = cfg["num_ctas_per_sm"] if (cfg["use_stream_k"] or tiles > device.num_sms) else 1
            return (mode, bool(cfg["use_stream_k"]), bm, bn, bk, eff_cta)

        ranked = self._select_diverse_top_k(
            scored,
            regime_key_fn=regime_of,
            axis_fn=lambda cfg: (bool(cfg.get("use_warp_spec", False)), bool(cfg["use_stream_k"])),
            top_k=self.max_candidates,
            diverse_prefix=4,
            axis_ratio_limit=1.40,
        )
        yield from ranked

    def refine(self, problem: TuningProblem, config: dict) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        bm, bn, bk = config["block_shape"]
        _, _, wk = config["warp_shape"]
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        mc_a = config.get("multi_cast_size_a", 1)
        mc_b = config.get("multi_cast_size_b", 1)
        cluster_size = mc_a * mc_b
        m_tiles = math.ceil(problem.shape_m / bm)
        m_groups = math.ceil(problem.shape_m / (bm * mc_b))
        n_groups = math.ceil(shape_n / (bn * mc_a))
        k_iters = math.ceil(shape_k / bk)
        is_ws = bool(config.get("use_warp_spec", False))
        seen = {self._config_key(config)}

        def valid(candidate: dict) -> dict | None:
            key = self._config_key(candidate)
            if key in seen or not self._fits_config(problem, candidate):
                return None
            seen.add(key)
            return candidate

        if self._can_flip_stream_k_in_refine(problem, config):
            flipped = valid(self._apply_schedule(problem, config, not config["use_stream_k"]))
            if flipped is not None:
                yield flipped

        # Flip late input-scale loading on group-scaled inputs (+5..14% on H200 W8A8/FP8 block-scale).
        if layer.is_group_input_scale:
            late_as_flipped = valid(
                config | {"wgmma_use_late_as": not config.get("wgmma_use_late_as", False)}
            )
            if late_as_flipped is not None:
                yield late_as_flipped

        # Split issue/wait helps both RS (+10.8% on W4A8_zp_packed) and SS (+2.9% on wide FP8).
        sp_flipped = valid(
            config | {"wgmma_split_issue_wait": not config.get("wgmma_split_issue_wait", False)}
        )
        if sp_flipped is not None:
            yield sp_flipped

        max_stages = min(8, max(3, k_iters))
        for delta in (1, -1):
            next_stg = config["num_stages"] + delta
            if 3 <= next_stg <= max_stages:
                cur_reuse = config.get("smem_reuse_mode", "all_stages")
                prod_unroll = (None if cur_reuse == "all_stages" else 1) if is_ws else next_stg
                staged = valid(
                    config
                    | {
                        "num_stages": next_stg,
                        "producer_stage_unroll": prod_unroll,
                        "consumer_stage_unroll": next_stg,
                    }
                )
                if staged is not None:
                    yield staged

        if not is_ws:
            for delta in (1, -1):
                next_cta = config["num_ctas_per_sm"] + delta
                if 1 <= next_cta <= 3:
                    resized = valid(
                        self._apply_schedule(
                            problem, config | {"num_ctas_per_sm": next_cta}, config["use_stream_k"]
                        )
                    )
                    if resized is not None:
                        yield resized
            cur_tma = bool(config.get("use_tma", False))
            next_tma = not cur_tma
            tma_patch: dict = {
                "use_tma": next_tma,
                "use_tma_c": next_tma and bm >= 32 and (wk == bk or layer.use_packed_k_layout),
            }
            if layer.is_group_input_scale:
                tma_patch["use_tma_as"] = next_tma and problem.use_m_major_input_scale
            tma_flipped = valid(config | tma_patch)
            if tma_flipped is not None:
                yield tma_flipped
        else:
            cur_tma_c = bool(config.get("use_tma_c", False))
            if wk == bk or layer.use_packed_k_layout:
                tma_c_flipped = valid(config | {"use_tma_c": not cur_tma_c})
                if tma_c_flipped is not None:
                    yield tma_c_flipped

            # Producer register partition tuning (+3..7% on H200 W4A8/FP8).
            cur_pr = config.get("producer_registers")
            for next_pr in (24, 32, 48):
                if next_pr != cur_pr:
                    pr_cfg = valid(config | {"producer_registers": next_pr})
                    if pr_cfg is not None:
                        yield pr_cfg

            # Consumer stage unroll = 2 reduces loop/register pressure on deep pipelines (+5.7% on H20).
            if config["num_stages"] >= 4 and config.get("consumer_stage_unroll") != 2:
                cu_cfg = valid(config | {"consumer_stage_unroll": 2})
                if cu_cfg is not None:
                    yield cu_cfg

            cur_reuse = config.get("smem_reuse_mode", "all_stages")
            alt_reuses = ("last_stage", "all_stages") if cur_reuse == "none" else ("none", "last_stage")
            for alt_reuse in alt_reuses:
                if alt_reuse == cur_reuse:
                    continue
                for next_stg in dict.fromkeys(
                    (max_stages, config["num_stages"], max(3, config["num_stages"] - 1))
                ):
                    reused = valid(
                        config
                        | {
                            "smem_reuse_mode": alt_reuse,
                            "num_stages": next_stg,
                            "producer_stage_unroll": None if alt_reuse == "all_stages" else 1,
                            "consumer_stage_unroll": next_stg,
                        }
                    )
                    if reused is not None:
                        yield reused
                        break

            for delta in (1, -1):
                next_cta = config["num_ctas_per_sm"] + delta
                if 1 <= next_cta <= 2 and cluster_size == 1:
                    resized = valid(
                        self._apply_schedule(
                            problem, config | {"num_ctas_per_sm": next_cta}, config["use_stream_k"]
                        )
                    )
                    if resized is not None:
                        yield resized

            can_try_multicast = (
                self.use_multicast
                and config["num_ctas_per_sm"] == 1
                and (
                    cluster_size > 1
                    or (problem.shape_m >= 128 and m_tiles * math.ceil(shape_n / bn) >= device.num_sms)
                )
            )
            if can_try_multicast:
                mc_options: list[tuple[int, int]] = []
                if mc_a == 1 and mc_b == 1:
                    if shape_n % (bn * 2) == 0:
                        mc_options.append((2, 1))
                    if m_tiles >= 2:
                        mc_options.append((1, 2))
                else:
                    mc_options.append((1, 1))
                    if mc_a > 1 and m_tiles >= 2:
                        mc_options.append((1, 2))
                    elif mc_b > 1 and shape_n % (bn * 2) == 0:
                        mc_options.append((2, 1))
                for next_mc_a, next_mc_b in mc_options:
                    mc_base = config | {
                        "multi_cast_size_a": next_mc_a,
                        "multi_cast_size_b": next_mc_b,
                        "raster_group_m": None,
                    }
                    mc_cfg = valid(self._apply_schedule(problem, mc_base, config["use_stream_k"]))
                    if mc_cfg is not None:
                        yield mc_cfg

        l2_bytes = device.l2_cache_size or 0
        weight_bytes = shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
        can_flip_evict = (
            cluster_size == 1
            and m_tiles <= 4
            and (not l2_bytes or weight_bytes > 0.15 * l2_bytes or config["evict_weights_first"])
        )
        if can_flip_evict:
            evicted = valid(config | {"evict_weights_first": not config["evict_weights_first"]})
            if evicted is not None:
                yield evicted

        for raster in self._iter_refine_rasters(
            problem,
            config,
            m_groups=m_groups,
            n_groups=n_groups,
            multi_cast_a=mc_a,
            multi_cast_b=mc_b,
        ):
            raster_cfg = valid(config | {"raster_group_m": raster})
            if raster_cfg is not None:
                yield raster_cfg


class Sm90H20WgmmaStrategy(Sm90WgmmaStrategy):
    """Dense WGMMA (mma_type='wgmma') strategy for Hopper H20 (low-TFLOPS SM90)."""

    name = "sm90_h20_wgmma"
    use_multicast: bool = False
    compute_to_bw_scale: float = 3.2

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and _is_h20_device(device)


class BatchInvariantSm90WgmmaStrategy(Sm90WgmmaStrategy):
    """Batch-invariant Dense WGMMA strategy for Hopper SM90 (H100/H200/H800)."""

    name = "sm90_batch_invariant_wgmma"

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_dense_device_match(problem, batch_invariant=True)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
        )

    def _disallows_stream_k(self, problem: TuningProblem, config: dict) -> bool:
        del problem, config
        return True


class BatchInvariantSm90H20WgmmaStrategy(BatchInvariantSm90WgmmaStrategy):
    """Batch-invariant Dense WGMMA strategy for Hopper H20 (low-TFLOPS SM90)."""

    name = "sm90_h20_batch_invariant_wgmma"
    use_multicast: bool = False
    compute_to_bw_scale: float = 3.2

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and _is_h20_device(device)
