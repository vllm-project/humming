import math
from collections.abc import Iterator

from humming import dtypes
from humming.config import GemmType
from humming.tune.candidate import TuningProblem
from humming.tune.strategies.mma.base import BaseMmaStrategy
from humming.utils.math import round_up

_SM12X_CLEAN_M_STEPS = (8, 16, 24, 32, 48, 64, 80, 96, 128, 160)


class Sm12xMmaStrategy(BaseMmaStrategy):
    """Dense MMA / MXMMA strategy for Blackwell GeForce/Workstation SM120/121."""

    name = "sm12x_mma"
    architectures: tuple[int, ...] = (120, 121)
    evict_l2_ratio: float = 0.20

    @staticmethod
    def _has_supported_dtypes_and_scales(problem: TuningProblem) -> bool:
        layer = problem.layer_config
        if layer.use_packed_k_layout:
            return False

        a_dtype, b_dtype = layer.a_dtype, layer.b_dtype
        is_a16 = a_dtype in (dtypes.float16, dtypes.bfloat16) and b_dtype.num_bits < 16
        if is_a16:
            has_valid_gs = not layer.weight_scale_group_size or layer.weight_scale_group_size >= 16
            return has_valid_gs and not layer.is_block_weight_scale and not layer.is_group_input_scale

        if a_dtype.num_bits not in (4, 8) or b_dtype.num_bits > a_dtype.num_bits:
            return False
        if layer.mxmma_supported:
            return True

        supported_non_mx_a = (dtypes.int8, dtypes.int4, dtypes.float8e4m3, dtypes.float8e5m2)
        if a_dtype not in supported_non_mx_a:
            return False
        if layer.has_zero_point and layer.is_fp_zero_point:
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

    @staticmethod
    def _has_supported_accum(problem: TuningProblem) -> bool:
        if not problem.use_f16_accum:
            return True
        layer = problem.layer_config
        if layer.use_block_scaled_mma:
            return False
        if layer.a_dtype == dtypes.float16:
            return True
        if layer.a_dtype == dtypes.float8e4m3:
            has_valid_b = layer.b_dtype.is_integer_type or layer.b_dtype.exponent_bits <= 4
            return layer.c_dtype == dtypes.float16 and has_valid_b
        return False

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

    def _disallows_stream_k(self, problem: TuningProblem, config: dict) -> bool:
        return config.get("mma_type") == "mxmma" and problem.layer_config.has_zero_point

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_dense_device_match(problem, batch_invariant=False)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
        )

    def _fits_config(self, problem: TuningProblem, config: dict) -> bool:
        layer = problem.layer_config
        block, warp = config["block_shape"], config["warp_shape"]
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
            if (
                warp[0] < min_warp_m
                or warp[0] % min_warp_m != 0
                or warp[1] < 16
                or warp[1] > 64
                or warp[2] < min_warp_k
            ):
                return False
        accum_div = 64 if problem.use_f16_accum else 32
        accum_regs = ((warp[0] * warp[1]) // accum_div) * (2 if self._has_partial_accum(problem) else 1)
        if accum_regs > 128 or (accum_regs >= 128 and config["num_ctas_per_sm"] >= 2):
            return False
        return self._fits_tuning_resources(problem, config)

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
        max_stages: int = 8,
        raster: int | None = None,
    ) -> dict | None:
        layer = problem.layer_config
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
            return None
        if bm % wm != 0 or bn % wn != 0 or bk % wk != 0:
            return None
        if problem.use_batch_invariant and (
            wk != bk or not self._is_bi_partial_accum_depth_valid(problem, bk)
        ):
            return None

        use_ws = mode == "WS"
        use_tma = mode in ("TM", "WS")
        math_warps = (bm // wm) * (bn // wn) * (bk // wk)
        if math_warps not in (4, 8):
            return None
        if use_ws and wk != bk:
            return None

        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(max_stages, k_iters))
        mma_type = self._mma_type_str(problem)
        evict_weights = self._default_evict_weights(problem, bm)
        check_raster = 1 if raster is None else raster
        is_a16 = layer.a_dtype.num_bits == 16
        is_plain_mxfp8 = (
            not use_ws
            and layer.mxmma_supported
            and layer.is_group_input_scale
            and layer.a_dtype.num_bits == 8
        )
        cap_unroll = is_plain_mxfp8 and (wk == 64 or wn == 64)

        use_tma_c = use_tma and problem.gemm_type != GemmType.INDEXED and bm >= 32
        default_oc = 32 if (use_ws and not is_a16 and bm >= 64 and bn >= 128) else 0
        reuse_order = (
            ("last_stage", "all_stages", "none")
            if (use_ws and (layer.is_group_input_scale or layer.mxmma_supported))
            else (("all_stages", "last_stage", "none") if use_ws else ("all_stages",))
        )

        extra_fields: dict = {}
        if use_ws:
            extra_fields["producer_registers"] = 24 if is_a16 else 40
        if use_tma and layer.is_group_input_scale:
            extra_fields["use_tma_as"] = bool(problem.use_m_major_input_scale)

        for reuse in reuse_order:
            for cur_stg in range(top_stages, 1, -1):
                unroll = 1 if cap_unroll else cur_stg
                cfg = {
                    "mma_type": mma_type,
                    "block_shape": (bm, bn, bk),
                    "warp_shape": (wm, wn, wk),
                    "num_ctas_per_sm": ctas,
                    "num_stages": cur_stg,
                    "output_chunk_rows": default_oc,
                    "evict_weights_first": evict_weights,
                    "raster_group_m": check_raster,
                    "producer_stage_unroll": unroll,
                    "consumer_stage_unroll": unroll,
                    "use_tma": use_tma,
                    "use_tma_c": use_tma_c,
                    "use_warp_spec": use_ws,
                    "smem_reuse_mode": reuse,
                } | extra_fields
                if self._fits_config(problem, cfg):
                    return cfg | {"raster_group_m": raster}
        return None

    @staticmethod
    def _has_partial_accum(problem: TuningProblem) -> bool:
        layer = problem.layer_config
        if layer.a_dtype.num_bits >= 16 or layer.use_block_scaled_mma:
            return False
        has_group_weight = (
            layer.is_group_weight_scale or layer.is_block_weight_scale
        ) and not layer.use_fused_e8m0_scale
        return bool(layer.is_group_input_scale or has_group_weight)

    def _score_sm12x_config(self, problem: TuningProblem, config: dict) -> float:
        """Physical SM-cycle latency estimator for SM120/121 MMA/MXMMA (smaller = faster)."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        bm, bn, bk = config["block_shape"]
        wm, wn, wk = config["warp_shape"]
        ctas = config["num_ctas_per_sm"]
        use_ws = bool(config.get("use_warp_spec", False))
        use_tma = bool(config.get("use_tma", False))
        use_sk = bool(config["use_stream_k"])

        a_bits = layer.a_dtype.num_bits
        b_bits = layer.b_dtype.num_bits
        k_scale = self._k_scale(problem)
        k_ratio = bk / (32.0 * k_scale)
        is_native = config["mma_type"] == "mxmma" or a_bits == b_bits
        has_partial = self._has_partial_accum(problem)

        warps_m = bm // wm
        math_warps = warps_m * (bn // wn) * (bk // wk)
        tiles, _, _, _ = self._tile_geometry(problem, config)
        active_ctas = ctas if use_sk else min(ctas, max(1, math.ceil(tiles / device.num_sms)))
        total_warps = math_warps * active_ctas

        warp_eff = 1.0 if total_warps >= 8 else (1.36 if total_warps >= 4 else 1.70)
        mem_warp_eff = 1.0 if total_warps >= 8 else (1.12 if total_warps >= 4 else 1.45)
        alu_warp_eff = min(1.0, total_warps / 4.0)
        accum_pressure = 1.15 if (wm * wn >= 4096 and wn >= 64 and not problem.use_f16_accum) else 1.0
        is_decode_ws = use_ws and (
            bm <= 16 or (bn == 64 and math_warps <= 4) or (not is_native and math_warps <= 4)
        )
        ws_tc_scale = (1.10 if is_decode_ws else 0.92) if use_ws else 1.0
        tc_warp_eff = warp_eff * accum_pressure * ws_tc_scale
        is_bw_starved = (
            device.memory_bandwidth_gbps > 0.0 and (device.memory_bandwidth_gbps / device.num_sms) < 7.0
        )
        if use_ws:
            load_eff = 1.15 if is_decode_ws else 0.80
        elif use_tma:
            load_eff = 0.94 if (is_bw_starved and config["mma_type"] == "mxmma") else 1.16
        else:
            load_eff = 1.0

        extra_iter_clk = 0.0
        if k_ratio >= 4.0 and (bm >= 32 or has_partial):
            extra_iter_clk += 110.0 * (k_ratio / 4.0)
        scale_group = max(layer.input_scale_group_size, layer.weight_scale_group_size)
        if has_partial and scale_group > 0 and bk < scale_group:
            extra_iter_clk += 95.0
        if is_decode_ws:
            extra_iter_clk += 95.0

        epilogue_base = (480.0 if is_decode_ws else 240.0) if use_ws else (220.0 if use_tma else 150.0)
        return self._score_physical_cycles(
            problem,
            config,
            mma_type=config["mma_type"],
            eff_bm_tc=float(max(bm, 16)),
            warps_m_dequant=warps_m,
            tc_warp_eff=tc_warp_eff,
            alu_warp_eff=alu_warp_eff,
            mem_warp_eff=mem_warp_eff,
            load_eff=load_eff,
            mem_lat_clk=420.0,
            loop_overhead_clk=70.0 if use_ws else 115.0,
            extra_iter_clk=extra_iter_clk,
            spill_excess=self._mma_spill_excess(problem, config, has_partial=has_partial),
            math_warps=math_warps,
            sk_drain_mult=1.25,
            sk_barrier_clk=280.0,
            epilogue_base_clk=epilogue_base,
        )

    def _iter_plain_warps(
        self, problem: TuningProblem, bm: int, bn: int, bk: int, min_wk: int
    ) -> list[tuple[int, int, int]]:
        is_bi = problem.use_batch_invariant
        min_bm = self._min_block_m(problem)
        half_k = bk // 2
        can_split_k = not is_bi and half_k >= min_wk
        warps: list[tuple[int, int, int]] = []
        if bn == 256:
            if bm >= 128 and bm % (2 * min_bm) == 0:
                warps.append((bm // 2, 64, bk))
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
                        warps.append((bm, 16, half_k))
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
                warps.extend([(bm, 32, bk), (bm, 16, bk)])
        else:  # bn == 64
            if bm >= 128 and bm % (2 * min_bm) == 0:
                warps.extend([(bm // 2, 32, bk), (bm // 2, 16, bk)])
            else:
                warps.append((bm, 16, bk))
                if bm >= 2 * min_bm and bm % (2 * min_bm) == 0:
                    warps.append((bm // 2, 32, bk))
        return list(dict.fromkeys(warps))

    def _build_candidate_pool(self, problem: TuningProblem) -> list[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        k_scale = self._k_scale(problem)
        min_bm = self._min_block_m(problem)
        min_wk_plain = self._min_warp_k(problem, use_warp_spec=False)
        min_wk_ws = self._min_warp_k(problem, use_warp_spec=True)
        has_partial = self._has_partial_accum(problem)

        base_k = 32 * k_scale
        raw_bks = [base_k, 2 * base_k, 4 * base_k]
        bks = [bk for bk in raw_bks if layer.shape_k % bk == 0]
        if not bks:
            return []

        max_bm = 160 if (layer.mxmma_supported and shape_m > 128) else 128
        anchors: tuple[int, ...] = (64, 96, 128, 160) if max_bm == 160 else (64, 96, 128)

        def align_bm(rows: int) -> int:
            step = 16 if rows >= 16 or min_bm >= 16 else 8
            return min(max_bm, max(min_bm, round_up(rows, step)))

        pool: list[dict] = []
        seen_keys: set[tuple] = set()

        def push_tile(tile: dict | None) -> None:
            if tile is None:
                return
            if (
                tile["num_ctas_per_sm"] >= 2
                and self._mma_spill_excess(problem, tile, has_partial=has_partial) > 0
            ):
                return
            schedules = self._get_schedules(problem, tile)
            for use_sk in schedules:
                cfg = self._apply_schedule(problem, tile, use_sk)
                key = self._config_key(cfg)
                if key not in seen_keys:
                    seen_keys.add(key)
                    pool.append(cfg)

        for bn in (64, 128, 256):
            if layer.shape_n % bn != 0:
                continue
            if shape_m <= 32 and bn == 256 and shape_n < 64 * device.num_sms:
                continue
            cur_max_bm = 160 if (max_bm == 160 and bn == 128) else 128
            block_ms = self._dynamic_block_m_candidates(
                problem,
                bn,
                min_bm=min_bm,
                max_bm=cur_max_bm,
                align_fn=align_bm,
                ctas_options=(1, 2),
                anchors=anchors,
                clean_steps=_SM12X_CLEAN_M_STEPS,
            )
            for bm in block_ms:
                plain_modes = ("PL", "TM") if bm <= 64 else ("PL",)
                plain_ctas = (
                    (4, 2, 1) if (bm <= 32 and bn == 64) else ((2, 1) if (bm <= 96 or bn <= 128) else (1,))
                )
                for bk in bks:
                    if bk >= min_wk_plain:
                        for mode in plain_modes:
                            for wm, wn, wk in self._iter_plain_warps(problem, bm, bn, bk, min_wk_plain):
                                for ctas in plain_ctas:
                                    push_tile(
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
                                        )
                                    )
                    if bm >= 16 and bk >= min_wk_ws:
                        ws_ctas = (2, 1) if (bm <= 128 and (bn <= 128 or bm <= 64)) else (1,)
                        for wm, wn, wk in self._iter_ws_warps(problem, bm, bn, bk):
                            for ctas in ws_ctas:
                                push_tile(
                                    self._make_tile(
                                        problem,
                                        mode="WS",
                                        bm=bm,
                                        bn=bn,
                                        bk=bk,
                                        wm=wm,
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
        scored = [(self._score_sm12x_config(problem, cfg), cfg) for cfg in pool]
        device = problem.device
        assert device.num_sms is not None

        def regime_key(cfg: dict) -> tuple:
            tiles, _, _, _ = self._tile_geometry(problem, cfg)
            eff_cta = cfg["num_ctas_per_sm"] if (cfg["use_stream_k"] or tiles > device.num_sms) else 1
            return (
                cfg["block_shape"],
                bool(cfg["use_stream_k"]),
                bool(cfg.get("use_warp_spec", False)),
                eff_cta,
            )

        selected = self._select_diverse_top_k(
            scored,
            regime_key_fn=regime_key,
            axis_fn=lambda cfg: bool(cfg.get("use_warp_spec", False)),
            top_k=self.max_candidates,
            diverse_prefix=4,
            axis_ratio_limit=1.40,
        )
        yield from selected

    def refine(self, problem: TuningProblem, config: dict) -> Iterator[dict]:
        if not self.is_applicable(problem):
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

        is_plain_mxfp8 = (
            not is_ws and layer.mxmma_supported and layer.is_group_input_scale and layer.a_dtype.num_bits == 8
        )
        cap_unroll = is_plain_mxfp8 and (warp_k == 64 or warp_n == 64)
        max_stages = min(8, max(2, k_iters))
        for delta in (1, -1):
            next_stages = config["num_stages"] + delta
            if 2 <= next_stages <= max_stages:
                next_unroll = 1 if cap_unroll else next_stages
                staged = valid(
                    config
                    | {
                        "num_stages": next_stages,
                        "producer_stage_unroll": next_unroll,
                        "consumer_stage_unroll": next_unroll,
                    }
                )
                if staged is not None:
                    yield staged

        # Residency toggle (catches c=1 <-> c=2 occupancy wins on SM120/121).
        for delta in (1, -1):
            next_cta = config["num_ctas_per_sm"] + delta
            if 1 <= next_cta <= (2 if block_m >= 64 else 4):
                cta_base = config | {"num_ctas_per_sm": next_cta, "raster_group_m": None}
                cta_cfg = valid(self._apply_schedule(problem, cta_base, config["use_stream_k"]))
                if cta_cfg is not None:
                    yield cta_cfg

        if is_ws:
            # Verified WS knobs: producer_registers (+3-11%), smem_reuse_mode (+4-11%), output_chunk (+6%).
            cur_pr = config.get("producer_registers", 40)
            for alt_pr in (24, 32, 56, 40):
                if alt_pr == cur_pr:
                    continue
                pr_cfg = valid(config | {"producer_registers": alt_pr})
                if pr_cfg is not None:
                    yield pr_cfg

            cur_reuse = config.get("smem_reuse_mode", "last_stage")
            for alt_reuse in ("all_stages", "none", "last_stage"):
                if alt_reuse == cur_reuse:
                    continue
                reuse_cfg = valid(config | {"smem_reuse_mode": alt_reuse})
                if reuse_cfg is not None:
                    yield reuse_cfg

        if config["num_stages"] >= 3 and not cap_unroll:
            for alt_pu in (1, 2):
                if alt_pu != config.get("producer_stage_unroll"):
                    pu_cfg = valid(config | {"producer_stage_unroll": alt_pu})
                    if pu_cfg is not None:
                        yield pu_cfg

        if block_m >= 32:
            cur_oc = config.get("output_chunk_rows", 0)
            for alt_oc in (0, 32, 64):
                if alt_oc == cur_oc or alt_oc > block_m:
                    continue
                oc_cfg = valid(config | {"output_chunk_rows": alt_oc})
                if oc_cfg is not None:
                    yield oc_cfg

        l2_bytes = device.l2_cache_size or 0
        weight_bytes = shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
        can_flip_evict = m_tiles <= 4 and (
            not l2_bytes or weight_bytes > 0.15 * l2_bytes or config["evict_weights_first"]
        )
        if can_flip_evict:
            evicted = valid(config | {"evict_weights_first": not config["evict_weights_first"]})
            if evicted is not None:
                yield evicted

        for raster in self._iter_refine_rasters(problem, config, m_groups=m_tiles, n_groups=n_tiles):
            raster_cfg = valid(config | {"raster_group_m": raster})
            if raster_cfg is not None:
                yield raster_cfg


class Sm120MmaStrategy(Sm12xMmaStrategy):
    name = "sm120_mma"
    architectures = (120,)


class Sm121MmaStrategy(Sm12xMmaStrategy):
    name = "sm121_mma"
    architectures = (121,)


class BatchInvariantSm12xMmaStrategy(Sm12xMmaStrategy):
    """Batch-invariant Dense MMA/MXMMA strategy for Blackwell GeForce/Workstation SM120/121."""

    name = "sm12x_batch_invariant_mma"

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_dense_device_match(problem, batch_invariant=True)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
        )

    def _disallows_stream_k(self, problem: TuningProblem, config: dict) -> bool:
        return True

    def _fits_config(self, problem: TuningProblem, config: dict) -> bool:
        block, warp = config["block_shape"], config["warp_shape"]
        if config.get("use_stream_k", False) or warp[2] != block[2]:
            return False
        if not self._is_bi_partial_accum_depth_valid(problem, block[2]):
            return False
        return super()._fits_config(problem, config)
