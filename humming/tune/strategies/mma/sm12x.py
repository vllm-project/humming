import math
from collections.abc import Iterator

from humming import dtypes
from humming.config import GemmType
from humming.tune.candidate import TuningProblem
from humming.tune.strategies.mma.base import BaseMmaStrategy
from humming.utils.math import round_up

_SM12X_CLEAN_M_STEPS = (8, 16, 24, 32, 48, 64, 80, 96, 128)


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
            if warp[0] < min_warp_m or warp[1] < 16 or warp[1] > 64 or warp[2] < min_warp_k:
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

    def _score_sm12x_config(self, problem: TuningProblem, config: dict) -> float:
        """Dimensionless Roofline + SM-wave latency proxy for SM120/121 (smaller = faster)."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        bm, bn, bk = config["block_shape"]
        wm, wn, wk = config["warp_shape"]
        ctas = config["num_ctas_per_sm"]
        stages = config["num_stages"]
        use_ws = bool(config.get("use_warp_spec", False))
        use_tma = bool(config.get("use_tma", False))
        use_sk = bool(config["use_stream_k"])

        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        a_bits = layer.a_dtype.num_bits
        b_bits = layer.b_dtype.num_bits
        k_scale = self._k_scale(problem)
        math_warps = (bm // wm) * (bn // wn) * (bk // wk)

        m_tiles = math.ceil(shape_m / bm)
        n_tiles = math.ceil(shape_n / bn)
        tiles = m_tiles * n_tiles
        grid = device.num_sms * ctas
        waves = math.ceil(tiles / grid)
        k_iters = math.ceil(shape_k / bk)

        if use_sk:
            stream_tiles = tiles if tiles <= grid else (tiles % grid)
            dp_waves = (tiles - stream_tiles) // grid
            slices_per_tile = max(1.0, grid / max(1, stream_tiles))
            sk_iters = math.ceil(stream_tiles * k_iters / grid)
            sk_overhead = 2.0 * stages + (1.8 * slices_per_tile if slices_per_tile > 1.5 else 0.0)
            eff_k_work = dp_waves * k_iters + sk_iters + sk_overhead
        else:
            eff_k_work = float(waves * k_iters)

        # Memory pressure adapts automatically between SM120 (~9.5 GB/s/SM) and SM121 (~5.7 GB/s/SM).
        mem_pressure = self._device_mem_pressure(problem, ref_bw_per_sm=9.5)
        scale_bits = (
            layer.bs_dtype.num_bits / layer.weight_scale_group_size
            if layer.is_group_weight_scale and layer.weight_scale_group_size > 0
            else 0.0
        )
        weight_bits = b_bits + scale_bits
        l2_bytes = device.l2_cache_size or 0
        weight_bytes = shape_n * shape_k * (weight_bits / 8.0)
        base_k = 32 * k_scale
        k_ratio = bk / base_k

        # Compute time per K-iter per CTA: 8 math warps double MMA issue throughput over 4 warps.
        warp_eff = 1.0 if math_warps >= 8 else 1.50
        is_native = config["mma_type"] == "mxmma" or a_bits == b_bits
        # Large per-warp accumulator footprints (wm*wn >= 4096 = 128 fp32 regs/thread) crowd dequant temps.
        accum_pressure = 1.15 if (not is_native and wm * wn >= 4096) else 1.0
        math_time = (
            (bm / 128.0) * (bn / 128.0) * k_ratio * warp_eff * accum_pressure * (0.94 if not use_ws else 1.02)
        )

        dequant_factor = 1.0 if is_native else 1.55
        # Only WarpSpec overlaps TMA with math (or bandwidth-starved MXMMA TM); non-WS TM stalls math warps.
        if use_ws:
            tma_load_factor = 0.85
        elif use_tma:
            tma_load_factor = 0.94 if (mem_pressure > 1.3 and config["mma_type"] == "mxmma") else 1.18
        else:
            tma_load_factor = 1.0
        b_load = (
            (bn / 128.0)
            * k_ratio
            * (weight_bits / 8.0)
            * dequant_factor
            * tma_load_factor
            * mem_pressure
            * 0.44
        )
        a_load = (bm / 128.0) * k_ratio * (a_bits / 8.0) * tma_load_factor * mem_pressure * 0.34

        # In 99 KB SMEM, 2-stage pipelines stall noticeably; >=3 stages hide load latency well.
        stage_stall = 0.30 if stages == 2 else (0.08 if stages == 3 else 0.02)
        # Software partial-accum (non-MXMMA group/block scale on low-bit) prefers bk aligned to group_size.
        has_partial_accum = (
            a_bits < 16
            and not layer.use_block_scaled_mma
            and (
                layer.is_group_input_scale
                or (
                    (layer.is_group_weight_scale or layer.is_block_weight_scale)
                    and not layer.use_fused_e8m0_scale
                )
            )
        )
        # Wide 4x-base K tiles inflate register/smem pressure once M grows past decode or in partial-accum.
        wide_k_penalty = (
            0.35 * (k_ratio / 4.0) if (k_ratio >= 4.0 and (bm >= 32 or has_partial_accum)) else 0.0
        )
        scale_group = max(layer.input_scale_group_size, layer.weight_scale_group_size)
        sub_group_penalty = 0.28 if (has_partial_accum and scale_group > 0 and bk < scale_group) else 0.0
        iter_time = max(math_time, b_load + a_load) + 0.16 + stage_stall + wide_k_penalty + sub_group_penalty

        # Higher CTA residency hides memory latency and improves SM utilization on narrow/medium grids.
        if ctas >= 2:
            residency_scale = 1.62 if mem_pressure > 1.2 else 1.70
            iter_time *= residency_scale * (ctas / 2.0)

        # Global DRAM/L2 B-traffic amplification when M is split across multiple tiles.
        b_l2_miss = min(1.0, max(0.25, weight_bytes / (0.65 * l2_bytes))) if l2_bytes > 0 else 1.0
        b_global = (
            (tiles * (bn / 128.0) * k_iters * k_ratio * (weight_bits / 8.0) / device.num_sms)
            * 0.15
            * mem_pressure
            * b_l2_miss
        )
        epilogue = waves * (0.45 + (0.55 if use_ws else (0.45 if use_tma else 0.18)))
        return eff_k_work * iter_time + b_global + epilogue

    def _iter_plain_warps(
        self, problem: TuningProblem, bm: int, bn: int, bk: int, min_wk: int
    ) -> list[tuple[int, int, int]]:
        is_bi = problem.use_batch_invariant
        half_k = bk // 2
        can_split_k = not is_bi and half_k >= min_wk
        warps: list[tuple[int, int, int]] = []
        if bn == 256:
            if bm == 128:
                warps.append((64, 64, bk))
            else:
                warps.append((bm, 32, bk))
                warps.append((bm, 64, bk))
        elif bn == 128:
            wm = 64 if bm == 128 else bm
            warps.append((wm, 32, bk))
            if bm <= 96:
                warps.append((bm, 16, bk))
            if can_split_k and bm <= 32:
                warps.append((bm, 64, half_k))
                warps.append((bm, 32, half_k))
        else:  # bn == 64
            if bm == 128:
                warps.extend([(64, 32, bk), (64, 16, bk)])
            else:
                warps.append((bm, 16, bk))
                if bm >= 16 and bm % 16 == 0:
                    warps.append((bm // 2, 32, bk))
                warps.append((bm, 32, bk))
                if can_split_k:
                    warps.append((bm, 32, half_k))
                    if bm <= 32:
                        warps.append((bm, 16, half_k))
        return list(dict.fromkeys(warps))

    def _iter_ws_warps(self, bm: int, bn: int, bk: int) -> list[tuple[int, int, int]]:
        warps: list[tuple[int, int, int]] = []
        if bn == 256:
            if bm == 128:
                warps.extend([(64, 64, bk), (128, 32, bk)])
            else:
                warps.extend([(bm, 32, bk), (bm, 64, bk)])
        elif bn == 128:
            if bm == 128:
                warps.extend([(64, 64, bk), (64, 32, bk), (128, 16, bk), (128, 32, bk)])
            else:
                warps.extend([(bm, 32, bk), (bm, 16, bk)])
        else:  # bn == 64
            if bm == 128:
                warps.extend([(64, 32, bk), (64, 16, bk)])
            else:
                warps.append((bm, 16, bk))
                if bm >= 16 and bm % 16 == 0:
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

        base_k = 32 * k_scale
        raw_bks = [base_k, 2 * base_k, 4 * base_k]
        bks = [bk for bk in raw_bks if layer.shape_k % bk == 0]
        if not bks:
            return []

        def align_bm(rows: int) -> int:
            step = 16 if rows >= 16 or min_bm >= 16 else 8
            return min(128, max(min_bm, round_up(rows, step)))

        pool: list[dict] = []
        seen_keys: set[tuple] = set()

        def push_tile(tile: dict | None) -> None:
            if tile is None:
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
            block_ms = self._dynamic_block_m_candidates(
                problem,
                bn,
                min_bm=min_bm,
                max_bm=128,
                align_fn=align_bm,
                ctas_options=(1, 2),
                anchors=(64, 96, 128),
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
                        ws_ctas = (2, 1) if (bn <= 128 or bm <= 64) else (1,)
                        for wm, wn, wk in self._iter_ws_warps(bm, bn, bk):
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
        selected = self._select_diverse_top_k(
            scored,
            regime_key_fn=lambda cfg: (
                cfg["block_shape"][:2],
                bool(cfg.get("use_warp_spec", False)),
                cfg["num_ctas_per_sm"],
            ),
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
