import math
from collections.abc import Iterator

from humming import dtypes
from humming.config import GemmType, TuningConfig
from humming.config.mma import get_register_budget_error
from humming.tune.candidate import TuningProblem
from humming.tune.strategies.mma.base import BaseMmaStrategy
from humming.utils.math import round_up
from humming.utils.smem import estimate_smem_size_layer

_CLEAN_M_STEPS = (8, 16, 32, 48, 64, 80, 96, 112, 128)


class Sm75Sm8xMmaStrategy(BaseMmaStrategy):
    architectures: tuple[int, ...] = (75, 80, 86, 87, 89)

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_dense_device_match(problem, batch_invariant=False)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
        )

    def _has_supported_dtypes_and_scales(self, problem: TuningProblem) -> bool:
        layer, sm = problem.layer_config, problem.device.sm_version
        if layer.use_packed_k_layout or layer.use_block_scaled_mma:
            return False

        a_dtype = layer.a_dtype
        if sm == 75:
            supported_a: tuple[dtypes.DataType, ...] = (dtypes.float16, dtypes.int8, dtypes.int4)
        elif sm == 89:
            supported_a = (
                dtypes.float16,
                dtypes.bfloat16,
                dtypes.int8,
                dtypes.int4,
                dtypes.float8e4m3,
                dtypes.float8e5m2,
            )
        else:
            supported_a = (dtypes.float16, dtypes.bfloat16, dtypes.int8, dtypes.int4)
        if a_dtype not in supported_a:
            return False

        is_a16 = a_dtype.num_bits == 16
        if is_a16:
            has_valid_a16_gs = not layer.weight_scale_group_size or layer.weight_scale_group_size >= 16
            return (
                layer.b_dtype.num_bits < 16
                and has_valid_a16_gs
                and not layer.is_block_weight_scale
                and not layer.is_group_input_scale
            )

        if layer.b_dtype.num_bits > a_dtype.num_bits:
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
    def _has_partial_accum(problem: TuningProblem) -> bool:
        layer = problem.layer_config
        if layer.a_dtype.num_bits >= 16 or layer.use_block_scaled_mma:
            return False
        has_group_weight = (
            layer.is_group_weight_scale or layer.is_block_weight_scale
        ) and not layer.use_fused_e8m0_scale
        return bool(layer.is_group_input_scale or has_group_weight)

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

    @staticmethod
    def _min_block_m(problem: TuningProblem) -> int:
        a_dtype = problem.layer_config.a_dtype
        return 16 if a_dtype.is_floating_point_type and a_dtype.num_bits < 16 else 8

    def _fits_resources(self, problem: TuningProblem, config: dict) -> bool:
        device = problem.device
        block, warp = config["block_shape"], config["warp_shape"]
        warps = math.prod(size // part for size, part in zip(block, warp, strict=True))
        if warps * 32 * config["num_ctas_per_sm"] > device.max_threads_per_sm:
            return False
        shared = estimate_smem_size_layer(
            problem.layer_config,
            block,
            GemmType.DENSE,
            config["num_stages"],
            warp_shape=warp,
            output_chunk_rows=config["output_chunk_rows"],
            mma_accum_bits=16 if problem.use_f16_accum else 32,
        )
        if shared > device.max_smem_size:
            return False
        if config["num_ctas_per_sm"] == 1:
            return shared <= device.resident_smem_size
        resident = (shared + device.reserved_smem_per_block) * config["num_ctas_per_sm"]
        return resident <= device.resident_smem_size

    def _has_register_error(self, problem: TuningProblem, config: dict) -> bool:
        fields = {key: value for key, value in config.items() if key != "num_sms"}
        error = get_register_budget_error(
            problem.layer_config,
            TuningConfig(**fields),
            use_f16_accum=problem.use_f16_accum,
            registers_per_sm=problem.device.max_registers_per_sm,
        )
        return error is not None

    def _make_tile(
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
    ) -> dict | None:
        layer = problem.layer_config
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
            return None
        if bm % wm != 0 or bn % wn != 0 or bk % wk != 0:
            return None
        if not self._is_depth_aligned_to_scales(problem, bk):
            return None

        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(6, k_iters))
        evict_weights = self._default_evict_weights(problem, bm)

        # Prefer the deepest pipeline that fits SMEM, using output_chunk_rows=32 only when needed.
        for cur_stg in range(top_stages, 1, -1):
            for oc in (0, 32):
                cfg = {
                    "mma_type": "mma",
                    "block_shape": (bm, bn, bk),
                    "warp_shape": (wm, wn, wk),
                    "num_ctas_per_sm": ctas,
                    "num_stages": cur_stg,
                    "output_chunk_rows": oc,
                    "evict_weights_first": evict_weights,
                    "raster_group_m": 1,
                    "producer_stage_unroll": cur_stg,
                    "consumer_stage_unroll": cur_stg,
                }
                if self._fits_resources(problem, cfg) and not self._has_register_error(problem, cfg):
                    return cfg | {"raster_group_m": None}
        return None

    def _score_config(self, problem: TuningProblem, config: dict) -> float:
        """Dimensionless Roofline + SM-wave latency proxy for SM75/SM8x MMA (smaller = faster)."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        bm, bn, bk = config["block_shape"]
        wm, wn, wk = config["warp_shape"]
        ctas = config["num_ctas_per_sm"]
        stages = config["num_stages"]
        use_sk = bool(config["use_stream_k"])

        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        a_bits = layer.a_dtype.num_bits
        b_bits = layer.b_dtype.num_bits
        k_scale = self._k_scale(problem)
        math_warps = (bm // wm) * (bn // wn) * (bk // wk)

        tiles, grid, waves, _ = self._tile_geometry(problem, config)
        k_iters = math.ceil(shape_k / bk)

        if use_sk:
            stream_tiles = tiles if tiles <= grid else (tiles % grid)
            dp_waves = (tiles - stream_tiles) // grid
            slices_per_tile = max(1.0, grid / max(1, stream_tiles))
            sk_iters = math.ceil(stream_tiles * k_iters / grid)
            eff_k_work = float(dp_waves * k_iters + sk_iters)
        else:
            slices_per_tile = 1.0
            eff_k_work = float(waves * k_iters)

        # Compute-to-bandwidth ridge normalized to A800 (SM80/87 have 2x TC ops/clk/SM vs SM75/86/89).
        tc_per_clk = 2.0 if device.sm_version in (80, 87) else 1.0
        if device.memory_bandwidth_gbps and device.sm_clock_khz:
            bw_per_sm = device.memory_bandwidth_gbps / device.num_sms
            ridge = (device.sm_clock_khz / 1_000_000.0) * tc_per_clk / max(1e-6, bw_per_sm)
            mem_pressure = min(2.2, max(0.55, ridge / 0.15))
        else:
            mem_pressure = 1.0
        base_k = 32 * k_scale
        k_ratio = bk / base_k

        is_native = a_bits == b_bits
        has_partial = self._has_partial_accum(problem)
        tc_rate = 4.0 if a_bits == 4 else (2.0 if a_bits == 8 else 1.0)
        dequant_compute = 1.0 if is_native else 1.45

        sat_warps = (device.max_threads_per_sm // 32) / 4.0
        occ_ratio = (math_warps * ctas) / max(1.0, sat_warps)
        occ_factor = (
            1.0
            if occ_ratio >= 1.0
            else (1.06 if occ_ratio >= 0.75 else (1.16 if occ_ratio >= 0.50 else 1.40))
        )
        is_fp8_f16_acc = problem.use_f16_accum and a_bits == 8 and layer.a_dtype.is_floating_point_type
        accum_scale = 0.55 if is_fp8_f16_acc else (0.85 if problem.use_f16_accum else 1.0)
        sm_math = (
            ctas
            * (bm / 128.0)
            * (bn / 128.0)
            * k_ratio
            * dequant_compute
            * occ_factor
            * accum_scale
            / tc_rate
        )

        scale_bits = (
            layer.bs_dtype.num_bits / layer.weight_scale_group_size
            if layer.is_group_weight_scale and layer.weight_scale_group_size > 0
            else 0.0
        )
        weight_bits = b_bits + scale_bits
        dequant_load = 1.0 if is_native else 1.32
        b_load = (bn / 128.0) * k_ratio * (weight_bits / 8.0) * dequant_load * mem_pressure * 0.72
        a_load = (bm / 128.0) * k_ratio * (a_bits / 8.0) * mem_pressure * 0.55
        # Concurrent CTAs share L2-cached weights and overlap barrier stalls on dual-accum kernels.
        l2_bytes = device.l2_cache_size or 0
        weight_bytes = shape_n * shape_k * (weight_bits / 8.0)
        b_l2_miss = min(1.0, max(0.20, weight_bytes / (0.65 * l2_bytes))) if l2_bytes > 0 else 1.0
        b_contend = (0.35 + 0.25 * b_l2_miss) if has_partial else 0.78
        sm_mem = ctas * a_load + (1.0 + b_contend * (ctas - 1)) * b_load

        has_multi_cta_work = has_partial and (use_sk or tiles > device.num_sms)
        raw_stage_stall = 0.45 if stages == 2 else (0.18 if stages == 3 else (0.06 if stages == 4 else 0.02))
        stage_stall = raw_stage_stall / (1.0 + 0.65 * (ctas - 1)) if has_multi_cta_work else raw_stage_stall
        cta_stall = (0.22 if ctas == 1 else (0.04 if ctas == 2 else 0.0)) if has_multi_cta_work else 0.0
        sched_stall = 0.30 if (has_partial and (math_warps * ctas) < 4) else 0.0
        # Dual-accum with bk > 128 inflates inner rescaling/register pressure and drops SMEM stages.
        wide_partial_penalty = 0.50 * (bk / 128.0 - 1.0) if (has_partial and bk > 128) else 0.0
        iter_time = max(sm_math, sm_mem) + 0.22 + stage_stall + cta_stall + sched_stall + wide_partial_penalty
        if use_sk:
            # Pipeline drain scales with iter_time; global fixup scales with per-base-K tile cost.
            sk_drain = 1.8 * min(stages, 5) * iter_time
            sk_fixup = (3.6 * min(stages, 5) + (4.2 * slices_per_tile if slices_per_tile > 1.25 else 0.0)) * (
                iter_time / k_ratio
            )
        else:
            sk_drain = 0.0
            sk_fixup = 0.0

        b_global = (
            (tiles * (bn / 128.0) * k_iters * k_ratio * (weight_bits / 8.0) / device.num_sms)
            * 0.16
            * mem_pressure
            * b_l2_miss
        )
        epilogue = waves * (0.35 + 0.12 * (bm * bn) / (128.0 * 128.0))
        return eff_k_work * iter_time + sk_drain + sk_fixup + b_global + epilogue

    def _propose_scheme_c(self, problem: TuningProblem, *, batch_invariant: bool) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        a_bits = layer.a_dtype.num_bits
        b_bits = layer.b_dtype.num_bits
        k_scale = self._k_scale(problem)
        base_min_bm = self._min_block_m(problem)
        min_bm = max(16, base_min_bm) if (batch_invariant and device.sm_version != 75) else base_min_bm
        has_partial = self._has_partial_accum(problem)
        is_native = a_bits == b_bits
        is_large_smem = device.max_smem_size > 128 * 1024

        raw_bks_a16: tuple[int, ...] = (32, 64, 128, 256) if shape_m <= 16 else (32, 64, 128)
        bks = [
            bk_a16 * k_scale
            for bk_a16 in raw_bks_a16
            if layer.shape_k % (bk_a16 * k_scale) == 0
            and self._is_depth_aligned_to_scales(problem, bk_a16 * k_scale)
            and (
                not (batch_invariant and has_partial)
                or BatchInvariantSm75Sm8xMmaStrategy._bi_partial_accum_depth_ok(problem, bk_a16 * k_scale)
            )
        ]
        if not bks:
            return

        def align_bm(rows: int) -> int:
            step = 16 if (rows >= 16 or min_bm >= 16) else 8
            return min(128, max(min_bm, round_up(rows, step)))

        pool: list[dict] = []
        seen_keys: set[tuple] = set()

        def push_tile(tile: dict | None) -> None:
            if tile is None:
                return
            schedules = [False] if batch_invariant else self._get_schedules(problem, tile)
            for use_sk in schedules:
                cfg = self._apply_schedule(problem, tile, use_sk)
                key = self._config_key(cfg)
                if key not in seen_keys:
                    seen_keys.add(key)
                    pool.append(cfg)

        max_accum_regs = 96 if (has_partial and b_bits < 8 and is_large_smem) else 128
        for bn in (64, 128, 256):
            if layer.shape_n % bn != 0:
                continue
            if shape_m <= 16 and bn == 256 and math.ceil(shape_n / 128) < device.num_sms:
                continue
            block_ms = self._dynamic_block_m_candidates(
                problem,
                bn,
                min_bm=min_bm,
                max_bm=128,
                align_fn=align_bm,
                ctas_options=(1, 2),
                anchors=(32, 48, 64, 80, 96, 128),
                clean_steps=_CLEAN_M_STEPS,
            )
            for bm in block_ms:
                wm_main = 64 if bm == 128 else bm
                if bm <= 48 and bn <= 128:
                    cta_opts: tuple[int, ...] = (1, 2, 3, 4)
                elif bm <= 64 and bn <= 128:
                    cta_opts = (1, 2, 3)
                elif bm <= 96 or bn <= 128:
                    cta_opts = (1, 2)
                else:
                    cta_opts = (1,)

                for bk in bks:
                    warps: list[tuple[int, int, int]] = []
                    min_wk = 32 * k_scale
                    half_k = bk // 2
                    can_split_k = not batch_invariant and half_k >= min_wk

                    if bn == 256:
                        warps.append((wm_main, 64, bk))
                        if a_bits < 16 and bm <= 96:
                            warps.append((bm, 32, bk))
                    elif bn == 128:
                        warps.append((wm_main, 32, bk))
                        warps.append((wm_main, 64, bk))
                        if bm <= 96 and a_bits < 16:
                            warps.append((bm, 16, bk))
                        if can_split_k and bk >= 128 * k_scale:
                            warps.append((wm_main, 64, half_k))
                            if a_bits < 16:
                                warps.append((wm_main, 32, half_k))
                    else:  # bn == 64
                        if a_bits < 16:
                            warps.append((wm_main, 16, bk))
                        if can_split_k and bk >= 128 * k_scale:
                            warps.append((bm, 64, min_wk))
                        if bm >= 32 and bm % 32 == 0:
                            warps.append((bm // 2, 32, bk))
                        warps.append((wm_main, 32, bk))
                        if can_split_k:
                            if a_bits < 16 and bm <= 64:
                                warps.append((bm, 16, half_k))
                            warps.append((bm, 32, half_k))
                            warps.append((bm, 64, half_k))

                    for wm, wn, wk in dict.fromkeys(warps):
                        math_warps = (bm // wm) * (bn // wn) * (bk // wk)
                        accum_regs = (wm * wn) // (64 if problem.use_f16_accum else 32)
                        if accum_regs * (2 if has_partial else 1) > max_accum_regs:
                            continue
                        frag_regs = ((wm * a_bits) // 32 + (wn * b_bits) // 16) if has_partial else 0
                        base_overhead = (
                            (32 if is_native else 44) if has_partial else (36 if is_native else 48)
                        )
                        needed_regs = accum_regs * (2 if has_partial else 1) + frag_regs + base_overhead
                        for ctas in cta_opts:
                            # Prevent local-memory register spills from dual accumulators or high residency.
                            avail_regs = min(255, device.max_registers_per_sm // (math_warps * ctas * 32))
                            if needed_regs > avail_regs:
                                continue
                            push_tile(
                                self._make_tile(problem, bm=bm, bn=bn, bk=bk, wm=wm, wn=wn, wk=wk, ctas=ctas)
                            )

        if not pool:
            return
        scored = [(self._score_config(problem, cfg), cfg) for cfg in pool]
        ranked = self._select_diverse_top_k(
            scored,
            regime_key_fn=lambda cfg: (cfg["block_shape"], cfg["num_ctas_per_sm"]),
            axis_fn=lambda cfg: (bool(cfg["use_stream_k"]), cfg["block_shape"][1] >= 128),
            top_k=self.max_candidates,
            diverse_prefix=4,
            axis_ratio_limit=1.40,
        )
        yield from ranked

    def propose(self, problem: TuningProblem) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        yield from self._propose_scheme_c(problem, batch_invariant=False)

    def refine(self, problem: TuningProblem, config: dict) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        block_m, block_n, block_k = config["block_shape"]
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        m_tiles = math.ceil(problem.shape_m / block_m)
        n_tiles = math.ceil(shape_n / block_n)
        k_iters = math.ceil(shape_k / block_k)
        seen = {self._config_key(config)}

        def valid(candidate: dict) -> dict | None:
            key = self._config_key(candidate)
            if key in seen or not self._fits_resources(problem, candidate):
                return None
            if self._has_register_error(problem, candidate):
                return None
            seen.add(key)
            return candidate

        if not problem.use_batch_invariant and self._can_flip_stream_k_in_refine(problem, config):
            flipped = valid(self._apply_schedule(problem, config, not config["use_stream_k"]))
            if flipped is not None:
                yield flipped

        for delta in (1, -1):
            next_stages = config["num_stages"] + delta
            if 2 <= next_stages <= max(2, k_iters):
                staged = valid(
                    config
                    | {
                        "num_stages": next_stages,
                        "producer_stage_unroll": next_stages,
                        "consumer_stage_unroll": next_stages,
                    }
                )
                if staged is not None:
                    yield staged

        l2_bytes = device.l2_cache_size or 0
        weight_bytes = shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
        if m_tiles <= 4 and (not l2_bytes or weight_bytes > 0.15 * l2_bytes or config["evict_weights_first"]):
            evicted = valid(config | {"evict_weights_first": not config["evict_weights_first"]})
            if evicted is not None:
                yield evicted

        for delta in (1, -1):
            next_cta = config["num_ctas_per_sm"] + delta
            if 1 <= next_cta <= (2 if block_m > 64 else 4):
                cta_cfg = valid(
                    self._apply_schedule(
                        problem, config | {"num_ctas_per_sm": next_cta}, config["use_stream_k"]
                    )
                )
                if cta_cfg is not None:
                    yield cta_cfg

        for raster in self._iter_refine_rasters(problem, config, m_groups=m_tiles, n_groups=n_tiles):
            raster_cfg = valid(config | {"raster_group_m": raster})
            if raster_cfg is not None:
                yield raster_cfg


class BatchInvariantSm75Sm8xMmaStrategy(Sm75Sm8xMmaStrategy):
    name = "sm75_sm8x_batch_invariant_mma"
    architectures: tuple[int, ...] = (75, 80, 86, 87, 89)

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_dense_device_match(problem, batch_invariant=True)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
        )

    @classmethod
    def _bi_partial_accum_depth_ok(cls, problem: TuningProblem, block_k: int) -> bool:
        """Keep partial-accum flush cadence identical across M for batch invariance."""
        layer = problem.layer_config
        groups = []
        if layer.is_group_input_scale and layer.input_scale_group_size:
            groups.append(layer.input_scale_group_size)
        has_group_w = (layer.is_group_weight_scale or layer.is_block_weight_scale) and not (
            layer.use_fused_e8m0_scale
        )
        if has_group_w and layer.weight_scale_group_size:
            groups.append(layer.weight_scale_group_size)
        if not groups:
            return True
        max_group = max(groups)
        k_scale = cls._k_scale(problem)
        if problem.device.sm_version in (80, 87) and max_group > 32 * k_scale:
            return block_k == 32 * k_scale
        if max_group <= 128 * k_scale:
            return block_k >= max_group and block_k % max_group == 0
        return block_k == 64 * k_scale

    def propose(self, problem: TuningProblem) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        yield from self._propose_scheme_c(problem, batch_invariant=True)


class Sm75MmaStrategy(Sm75Sm8xMmaStrategy):
    name = "sm75_mma"
    architectures: tuple[int, ...] = (75,)


class Sm8xMmaStrategy(Sm75Sm8xMmaStrategy):
    name = "sm8x_mma"
    architectures: tuple[int, ...] = (80, 86, 87, 89)
