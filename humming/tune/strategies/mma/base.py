import math
from collections.abc import Callable, Iterable, Iterator

from humming import dtypes
from humming.config import ComputeConfig, GemmType, MmaType, TuningConfig
from humming.config.mma import get_register_budget_error
from humming.tune.candidate import DeviceProfile, TuningProblem
from humming.tune.strategies.base import Strategy
from humming.utils.math import round_up
from humming.utils.smem import estimate_smem_size_config

_MAX_SK_SLICES_PER_TILE = 10


class BaseMmaStrategy(Strategy):
    """Shared scheduling, geometry, L2 raster/evict, and resource helpers for Dense MMA strategies."""

    backend = MmaType.MMA
    architectures: tuple[int, ...] = ()
    max_candidates: int = 16
    evict_l2_ratio: float = 0.0
    guard_dp_sm_saturated: bool = False

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version in cls.architectures

    @staticmethod
    def _k_scale(problem: TuningProblem) -> int:
        return 16 // problem.layer_config.a_dtype.num_bits

    @classmethod
    def _effective_k(cls, problem: TuningProblem) -> int:
        layer = problem.layer_config
        return (layer.shape_k - layer.pad_shape_k) // cls._k_scale(problem)

    def _is_dense_device_match(self, problem: TuningProblem, *, batch_invariant: bool = False) -> bool:
        layer, device = problem.layer_config, problem.device
        has_device = (
            device.sm_version == layer.sm_version
            and self._matches_device(device)
            and not device.is_ppu
            and bool(device.num_sms)
        )
        has_dense = problem.gemm_type == GemmType.DENSE and not layer.num_experts
        return has_device and has_dense and problem.use_batch_invariant == batch_invariant

    def _default_evict_weights(self, problem: TuningProblem, rows: int) -> bool:
        if rows < problem.shape_m:
            return False
        l2_bytes = problem.device.l2_cache_size or 0
        if not l2_bytes or self.evict_l2_ratio <= 0.0:
            return True
        layer = problem.layer_config
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        weight_bytes = shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
        return weight_bytes > self.evict_l2_ratio * l2_bytes

    def _fits_tuning_resources(self, problem: TuningProblem, config: dict) -> bool:
        layer, device = problem.layer_config, problem.device
        fields = {key: value for key, value in config.items() if key != "num_sms"}
        try:
            tuning = TuningConfig(**fields)
        except Exception:
            return False
        exceeds_threads = (
            tuning.num_threads > 1024
            or tuning.num_threads * tuning.num_ctas_per_sm > device.max_threads_per_sm
        )
        if exceeds_threads:
            return False
        if tuning.use_warp_spec and (tuning.num_math_threads % 128 != 0 or not tuning.use_tma):
            return False

        reg_err = get_register_budget_error(
            layer,
            tuning,
            use_f16_accum=problem.use_f16_accum,
            registers_per_sm=device.max_registers_per_sm,
        )
        if reg_err is not None:
            return False

        compute = ComputeConfig(
            gemm_type=problem.gemm_type,
            use_f16_accum=problem.use_f16_accum,
            use_batch_invariant=problem.use_batch_invariant,
            use_m_major_input_scale=problem.use_m_major_input_scale,
        )
        shared = estimate_smem_size_config(layer, compute, tuning)
        if shared > device.max_smem_size:
            return False
        if tuning.num_ctas_per_sm == 1:
            return shared <= device.resident_smem_size
        resident = (shared + device.reserved_smem_per_block) * tuning.num_ctas_per_sm
        return resident <= device.resident_smem_size

    @staticmethod
    def _is_depth_aligned_to_scales(problem: TuningProblem, depth: int) -> bool:
        layer = problem.layer_config
        for group_size in (layer.weight_scale_group_size, layer.input_scale_group_size):
            if group_size > 0 and group_size % depth != 0 and depth % group_size != 0:
                return False
        return True

    @staticmethod
    def _tile_geometry(problem: TuningProblem, config: dict) -> tuple[int, int, int, int]:
        assert problem.device.num_sms is not None
        rows, cols, _ = config["block_shape"]
        cta_group = config.get("umma_cta_group_size", 1)
        mc_a = config.get("multi_cast_size_a", 1) * cta_group
        mc_b = config.get("multi_cast_size_b", 1)
        cluster_size = mc_a * mc_b
        shape_n = problem.layer_config.shape_n - problem.layer_config.pad_shape_n
        m_groups = math.ceil(problem.shape_m / (rows * mc_b))
        n_groups = math.ceil(shape_n / (cols * mc_a))
        tiles = m_groups * n_groups * cluster_size
        grid = ((problem.device.num_sms * config["num_ctas_per_sm"]) // cluster_size) * cluster_size
        waves = math.ceil(tiles / max(1, grid))
        padding = round_up(problem.shape_m, rows * mc_b) * round_up(shape_n, cols * mc_a)
        return tiles, grid, waves, padding

    def _get_raster_group(
        self,
        problem: TuningProblem,
        rows: int,
        cols: int,
        *,
        use_stream_k: bool = False,
        multi_cast_a: int = 1,
        multi_cast_b: int = 1,
    ) -> int:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        l2_bytes = device.l2_cache_size or 0
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        m_groups = math.ceil(problem.shape_m / (rows * multi_cast_b))
        n_groups = math.ceil(shape_n / (cols * multi_cast_a))
        if not l2_bytes or m_groups <= 1 or n_groups <= 1:
            return 1

        cluster_size = multi_cast_a * multi_cast_b
        if use_stream_k and m_groups == 2 and m_groups * n_groups * cluster_size <= device.num_sms:
            return 1

        bytes_a = layer.a_dtype.num_bits / 8.0
        bytes_b = layer.b_dtype.num_bits / 8.0
        if shape_n * shape_k * bytes_b <= 0.50 * l2_bytes:
            return 1

        reserve = min(0.5, 0.12 + 0.28 * bytes_b / bytes_a)
        act_budget = (1.0 - reserve) * l2_bytes
        upper_bound = int(act_budget / (rows * multi_cast_b * shape_k * bytes_a))
        # scheduler.cuh clamps kRasterGroupM to m_blocks at runtime, so keep the
        # compile-time template parameter independent of shape_m to avoid
        # compiling a distinct CUBIN for every intermediate M tile count.
        return max(1, min(upper_bound, 4096))

    def _can_flip_stream_k_in_refine(self, problem: TuningProblem, config: dict) -> bool:
        if self._disallows_stream_k(problem, config):
            return False
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        _, _, block_k = config["block_shape"]
        shape_k = layer.shape_k - layer.pad_shape_k
        k_iters = math.ceil(shape_k / block_k)
        if k_iters <= 2 * config["num_stages"]:
            return False
        cta_group = config.get("umma_cta_group_size", 1)
        mc_a = config.get("multi_cast_size_a", 1) * cta_group
        mc_b = config.get("multi_cast_size_b", 1)
        cluster_size = mc_a * mc_b
        cta_groups = (device.num_sms * config["num_ctas_per_sm"]) // cluster_size
        tiles, _, waves, _ = self._tile_geometry(problem, config)
        tile_groups = tiles // cluster_size
        if cta_groups <= 0 or tile_groups % cta_groups == 0:
            return False
        if config["use_stream_k"]:
            return True
        effective_k = self._effective_k(problem)
        is_int4_k_rich = layer.a_dtype == dtypes.int4 and k_iters >= 24
        max_sk_waves = 8 if is_int4_k_rich else (6 if effective_k >= 4096 else 4)
        return effective_k >= 1024 and waves < max_sk_waves

    def _iter_refine_rasters(
        self,
        problem: TuningProblem,
        config: dict,
        *,
        m_groups: int,
        n_groups: int,
        multi_cast_a: int = 1,
        multi_cast_b: int = 1,
    ) -> tuple[int, ...]:
        layer, device = problem.layer_config, problem.device
        if m_groups <= 1 or n_groups <= 1:
            return ()
        cur_raster = config.get("raster_group_m", 1)
        l2_bytes = device.l2_cache_size or 0
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        weight_bytes = shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
        if l2_bytes and weight_bytes <= 0.20 * l2_bytes and cur_raster <= 1:
            return ()

        block_m, block_n, _ = config["block_shape"]
        formula = self._get_raster_group(
            problem,
            block_m,
            block_n,
            use_stream_k=config["use_stream_k"],
            multi_cast_a=multi_cast_a,
            multi_cast_b=multi_cast_b,
        )
        if formula > 1:
            raw: list[int] = [1, 4, 8, max(2, formula // 2), formula, min(4096, formula * 2)]
            if formula // 2 >= m_groups and m_groups > 2:
                # Try one shared power-of-2 split below m_groups without creating
                # M-specific compile-time raster values.
                mid_pow2 = 1 << ((m_groups - 1).bit_length() - 1)
                raw.insert(1, max(2, mid_pow2))
        else:
            raw = [1, 2, 4, 8]

        # scheduler.cuh clamps kRasterGroupM to m_blocks at runtime, so values
        # sharing min(raster, m_groups) execute identically at this M.
        seen_effective = {min(cur_raster, m_groups)}
        selected: list[int] = []
        for raster in dict.fromkeys(raw):
            if raster < 1 or raster == cur_raster:
                continue
            effective = min(raster, m_groups)
            if effective in seen_effective:
                continue
            seen_effective.add(effective)
            selected.append(raster)
        return tuple(selected)

    def _apply_schedule(self, problem: TuningProblem, config: dict, use_stream_k: bool) -> dict:
        assert problem.device.num_sms is not None
        cta_group = config.get("umma_cta_group_size", 1)
        mc_a = config.get("multi_cast_size_a", 1) * cta_group
        mc_b = config.get("multi_cast_size_b", 1)
        cluster_size = mc_a * mc_b
        ctas = config["num_ctas_per_sm"]
        tiles, _, _, _ = self._tile_geometry(problem, config)
        max_sms = (problem.device.num_sms // cluster_size) * cluster_size

        if use_stream_k:
            sms = max_sms
        else:
            needed_sms = math.ceil(tiles / ctas)
            if cluster_size > 1:
                min_sms_unit = cluster_size // math.gcd(cluster_size, ctas)
                needed_sms = round_up(max(min_sms_unit, needed_sms), min_sms_unit)
            sms = min(max_sms, needed_sms)

        updates: dict = {"use_stream_k": use_stream_k, "num_sms": sms}
        if config.get("raster_group_m") is None:
            rows, cols, _ = config["block_shape"]
            updates["raster_group_m"] = self._get_raster_group(
                problem,
                rows,
                cols,
                use_stream_k=use_stream_k,
                multi_cast_a=mc_a,
                multi_cast_b=mc_b,
            )
        return config | updates

    def _disallows_stream_k(self, problem: TuningProblem, config: dict) -> bool:
        return False

    @staticmethod
    def _is_bi_partial_accum_depth_valid(problem: TuningProblem, block_k: int) -> bool:
        """Keep software partial-accum flush cadence identical across M for batch invariance."""
        layer = problem.layer_config
        if layer.a_dtype.num_bits >= 16 or layer.use_block_scaled_mma:
            return True
        scale_groups: list[int] = []
        if layer.is_group_input_scale and layer.input_scale_group_size:
            scale_groups.append(layer.input_scale_group_size)
        has_group_weight = (
            layer.is_group_weight_scale or layer.is_block_weight_scale
        ) and not layer.use_fused_e8m0_scale
        if has_group_weight and layer.weight_scale_group_size:
            scale_groups.append(layer.weight_scale_group_size)
        if not scale_groups:
            return True
        return block_k <= min(scale_groups)

    @staticmethod
    def _device_mem_pressure(problem: TuningProblem, *, ref_bw_per_sm: float) -> float:
        """Return dimensionless memory-bandwidth pressure relative to a reference SM."""
        device = problem.device
        if not device.num_sms or device.memory_bandwidth_gbps <= 0.0:
            return 1.0
        bw_per_sm = device.memory_bandwidth_gbps / device.num_sms
        return max(0.5, min(3.0, ref_bw_per_sm / max(1.0, bw_per_sm)))

    @staticmethod
    def _dynamic_block_m_candidates(
        problem: TuningProblem,
        block_n: int,
        *,
        min_bm: int,
        max_bm: int,
        align_fn: Callable[[int], int],
        ctas_options: Iterable[int] = (1,),
        cta_group: int = 1,
        anchors: Iterable[int] = (64, 128, 256),
        clean_steps: tuple[int, ...] = (8, 16, 24, 32, 48, 64, 80, 96, 128, 192, 256),
    ) -> list[int]:
        """Generate dimensionless M-tile candidates from SM-wave, padding, and steady-state geometry."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        n_groups = max(1, math.ceil(shape_n / (block_n * cta_group)))

        candidates: set[int] = set()

        def add_bm(raw_bm: int) -> None:
            clamped = min(max_bm, max(min_bm, align_fn(raw_bm)))
            candidates.add(clamped)

        # Tight cover and balanced full-M tile (eliminates padding cliffs on non-divisible M).
        full_m_blocks = math.ceil(shape_m / max_bm)
        add_bm(math.ceil(shape_m / full_m_blocks))
        if shape_m <= max_bm:
            add_bm(shape_m)
            for step in clean_steps:
                if min_bm <= step <= max_bm and step >= shape_m:
                    add_bm(step)
                    break

        # Exact 1-wave SM saturation M-tiles for each target CTA residency.
        for ctas in ctas_options:
            resident_groups = max(1, (device.num_sms // cta_group) * ctas)
            max_m_tiles_one_wave = max(1, resident_groups // n_groups)
            ideal_one_wave = math.ceil(shape_m / max_m_tiles_one_wave)
            add_bm(ideal_one_wave)
            upper_neighbor = min(max_bm, max(ideal_one_wave * 2, min_bm * 2))
            for step in clean_steps:
                is_in_window = ideal_one_wave // 2 <= step <= upper_neighbor
                if is_in_window and step <= max(shape_m, min_bm * 2):
                    add_bm(step)

        # Balanced 2-way / 4-way splits and steady-state anchors.
        if shape_m >= min_bm * 2:
            for divisor in (2, 4):
                split_m = math.ceil(shape_m / (full_m_blocks * divisor))
                if split_m >= min_bm:
                    add_bm(split_m)
        for anchor in anchors:
            if min_bm <= anchor <= max_bm and anchor <= max(shape_m, 64):
                add_bm(anchor)

        return sorted(candidates)

    def _select_diverse_top_k(
        self,
        scored_configs: list[tuple[float, dict]],
        *,
        regime_key_fn: Callable[[dict], tuple],
        axis_fn: Callable[[dict], object] | None = None,
        top_k: int | None = None,
        diverse_prefix: int = 4,
        axis_ratio_limit: float = 1.35,
    ) -> list[dict]:
        """Select lowest-cost configs while keeping key paradigm diversity inside the racing prefix."""
        if not scored_configs:
            return []
        limit = self.max_candidates if top_k is None else top_k
        ranked = sorted(scored_configs, key=lambda item: item[0])

        selected: list[dict] = []
        selected_keys: set[tuple] = set()
        used_regimes: set[tuple] = set()

        def try_add(cfg: dict, *, track_regime: bool = True) -> bool:
            cfg_key = self._config_key(cfg)
            if cfg_key in selected_keys:
                return False
            selected_keys.add(cfg_key)
            selected.append(cfg)
            if track_regime:
                used_regimes.add(regime_key_fn(cfg))
            return True

        best_score, best_cfg = ranked[0]
        try_add(best_cfg)

        # Guarantee at least one competing paradigm on the primary axis within the score window.
        if axis_fn is not None and len(selected) < diverse_prefix:
            best_axis = axis_fn(best_cfg)
            for score, cfg in ranked[1:]:
                if axis_fn(cfg) != best_axis and score <= best_score * axis_ratio_limit:
                    try_add(cfg)
                    break

        # Fill the racing prefix with distinct regimes first so Top-4 never wastes slots on near-twins.
        for _, cfg in ranked[1:]:
            if len(selected) >= diverse_prefix:
                break
            if regime_key_fn(cfg) in used_regimes:
                continue
            try_add(cfg)

        # Fill any remaining slots up to limit in pure score order.
        for _, cfg in ranked[1:]:
            if len(selected) >= limit:
                break
            try_add(cfg, track_regime=False)

        return selected[:limit]

    def _get_schedules(
        self, problem: TuningProblem, config: dict, *, prefer_dp: bool = False
    ) -> tuple[bool, ...]:
        if self._disallows_stream_k(problem, config):
            return (False,)
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        _, _, depth = config["block_shape"]
        stages = config["num_stages"]
        tiles, grid, waves, _ = self._tile_geometry(problem, config)
        shape_k = layer.shape_k - layer.pad_shape_k
        effective_k = self._effective_k(problem)
        k_iters = math.ceil(shape_k / depth)

        max_group_size = max(layer.input_scale_group_size, layer.weight_scale_group_size)
        group_blocks = max(1, max_group_size // depth) if max_group_size > 0 else 1
        max_slices = max(1, min(_MAX_SK_SLICES_PER_TILE, k_iters // max(stages, group_blocks)))
        is_int4_k_rich = layer.a_dtype == dtypes.int4 and k_iters >= 24
        max_sk_waves = 8 if is_int4_k_rich else (6 if effective_k >= 4096 else 4)
        has_enough_k = effective_k >= 1024 and k_iters > 3 * stages and max_slices >= 2
        if not has_enough_k or tiles % max(1, grid) == 0 or waves >= max_sk_waves:
            return (False,)

        sk_active = min(grid, tiles * max_slices)
        can_amortize = math.ceil(tiles * k_iters / max(1, sk_active)) + 2 * stages < waves * k_iters
        sk_fill_limit = (
            (0.80 if waves == 1 else 0.85)
            if (effective_k >= 4096 or is_int4_k_rich)
            else (0.60 if waves == 1 else 0.75)
        )
        sm_saturation_target = grid if is_int4_k_rich else device.num_sms
        is_dp_sm_saturated = (
            self.guard_dp_sm_saturated
            and waves == 1
            and tiles >= 0.75 * sm_saturation_target
            and k_iters < 64
        )
        use_sk = not is_dp_sm_saturated and (tiles / (waves * max(1, grid)) < sk_fill_limit) and can_amortize
        if prefer_dp:
            use_sk = False
        return (use_sk, not use_sk)

    @staticmethod
    def _config_key(config: dict) -> tuple:
        return (
            config.get("mma_type", "mma"),
            config["block_shape"],
            config["warp_shape"],
            config["num_ctas_per_sm"],
            config["num_stages"],
            config.get("producer_stage_unroll", config["num_stages"]),
            config.get("consumer_stage_unroll", config["num_stages"]),
            config["use_stream_k"],
            config["num_sms"],
            config["output_chunk_rows"],
            config["evict_weights_first"],
            config["raster_group_m"],
            config.get("use_tma", False),
            config.get("use_tma_a", config.get("use_tma", False)),
            config.get("use_tma_as", False),
            config.get("use_tma_c", False),
            config.get("use_warp_spec", False),
            config.get("producer_registers", 0),
            config.get("smem_reuse_mode", "none"),
            config.get("multi_cast_size_a", 1),
            config.get("multi_cast_size_b", 1),
            config.get("wgmma_split_issue_wait", False),
            config.get("wgmma_use_late_as", False),
            config.get("umma_cta_group_size", 1),
            config.get("umma_num_dequant_warpgroups", 1),
        )


class TmaMmaStrategy(BaseMmaStrategy):
    """Shared TMA + WarpSpec + Multicast MMA base for Hopper (SM90) and Blackwell (SM10x)."""

    evict_l2_ratio: float = 0.30
    guard_dp_sm_saturated: bool = True

    use_multicast: bool = True
    allow_bm8_int8: bool = False
    ws_reuse_order: tuple[str, ...] = ("none", "last_stage", "all_stages")

    @staticmethod
    def _has_supported_dtypes_and_scales(problem: TuningProblem) -> bool:
        layer = problem.layer_config
        if layer.use_packed_k_layout or layer.use_block_scaled_mma:
            return False

        is_a16 = layer.a_dtype in (dtypes.float16, dtypes.bfloat16) and layer.b_dtype.num_bits <= 8
        if is_a16:
            return not layer.is_block_weight_scale and not layer.is_group_input_scale

        if layer.has_zero_point and layer.is_fp_zero_point:
            return False

        if layer.a_dtype == dtypes.int4:
            if not layer.b_dtype.is_integer_type or layer.b_dtype.num_bits > 4:
                return False
            if layer.b_dtype.num_bits == 4 and layer.b_dtype != dtypes.int4:
                return False
            if layer.b_dtype.num_bits < 4 and layer.b_dtype.is_signed:
                return False
            has_invalid_group = (
                bool(layer.input_scale_group_size) and layer.input_scale_group_size < 64
            ) or (bool(layer.weight_scale_group_size) and layer.weight_scale_group_size < 64)
            if has_invalid_group:
                return False
            if layer.is_block_weight_scale:
                has_matching_gs = (
                    not layer.is_group_input_scale
                    or layer.input_scale_group_size == layer.weight_scale_group_size
                )
                return not layer.has_zero_point and layer.weight_scale_group_size_n >= 64 and has_matching_gs
            return layer.shape_n >= 64 or not layer.is_group_weight_scale

        if layer.is_block_weight_scale or layer.is_group_input_scale:
            return False

        is_int8 = layer.a_dtype == dtypes.int8 and layer.b_dtype.num_bits <= 8
        if not is_int8:
            return False
        has_valid_b_fp = (
            not layer.b_dtype.is_floating_point_type
            or layer.b_dtype.exponent_bits == 0
            or bool(layer.use_fused_e8m0_scale)
        )
        return has_valid_b_fp and (not layer.is_group_weight_scale or bool(layer.use_fused_e8m0_scale))

    @staticmethod
    def _has_supported_accum(problem: TuningProblem) -> bool:
        return not problem.use_f16_accum or problem.layer_config.a_dtype == dtypes.float16

    def _min_block_m(self, problem: TuningProblem) -> int:
        is_int8 = problem.layer_config.a_dtype == dtypes.int8
        return 8 if (not is_int8 or self.allow_bm8_int8) else 16

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_dense_device_match(problem, batch_invariant=False)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
        )

    def propose(self, problem: TuningProblem) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        yield from self._propose_scheme_c(problem, batch_invariant=False)

    def _fits_config(self, problem: TuningProblem, config: dict) -> bool:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        block, warp = config["block_shape"], config["warp_shape"]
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
        if warp[0] % 8 != 0 or warp[1] < min_warp_n or warp[1] > 64 or warp[2] < 32 * k_scale:
            return False
        if config["num_stages"] < 2:
            return False

        mc_a = config.get("multi_cast_size_a", 1)
        mc_b = config.get("multi_cast_size_b", 1)
        if mc_a > 1 and mc_b > 1:
            return False
        if mc_a > 1:
            shape_n = layer.shape_n - layer.pad_shape_n
            is_valid_mc_a = (
                bool(config.get("use_warp_spec", False))
                and bool(config.get("use_tma", False))
                and layer.shape_n % (block[1] * mc_a) == 0
                and shape_n % (block[1] * mc_a) == 0
                and device.num_sms >= mc_a
            )
            if not is_valid_mc_a:
                return False
        if mc_b > 1:
            is_valid_mc_b = (
                bool(config.get("use_warp_spec", False))
                and bool(config.get("use_tma", False))
                and math.ceil(problem.shape_m / block[0]) >= mc_b
                and device.num_sms >= mc_b
            )
            if not is_valid_mc_b:
                return False

        return self._fits_tuning_resources(problem, config)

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
    ) -> dict | None:
        layer = problem.layer_config
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
            return None
        if bm % wm != 0 or bn % wn != 0 or bk % wk != 0:
            return None

        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(6, k_iters))
        evict_weights = self._default_evict_weights(problem, bm)
        tma_fields: dict = {}
        if use_tma:
            tma_fields = {"use_tma": True, "use_tma_c": False, "smem_reuse_mode": "all_stages"}
            if layer.is_group_input_scale:
                tma_fields["use_tma_as"] = bool(problem.use_m_major_input_scale)

        for cur_stg in range(top_stages, 1, -1):
            cfg = {
                "mma_type": "mma",
                "block_shape": (bm, bn, bk),
                "warp_shape": (wm, wn, wk),
                "num_ctas_per_sm": ctas,
                "num_stages": cur_stg,
                "output_chunk_rows": 0,
                "evict_weights_first": evict_weights,
                "raster_group_m": 1,
                "producer_stage_unroll": cur_stg,
                "consumer_stage_unroll": cur_stg,
            } | tma_fields
            if self._fits_config(problem, cfg):
                return cfg | {"raster_group_m": None}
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
    ) -> dict | None:
        layer = problem.layer_config
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
            return None
        if bm % wm != 0 or bn % wn != 0 or bk % wk != 0:
            return None

        is_low_bit = layer.a_dtype.num_bits < 16
        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(8, k_iters))
        evict_weights = False if multi_cast_b > 1 else self._default_evict_weights(problem, bm)
        tma_c_order = (True, False) if (wk == bk and bm >= 32) else (False,)
        tma_as_fields = (
            {"use_tma_as": bool(problem.use_m_major_input_scale)} if layer.is_group_input_scale else {}
        )
        producer_regs = 24 if ctas >= 2 else (40 if is_low_bit else 32)
        reuse_order = ("none", "last_stage", "all_stages") if bm >= 192 else self.ws_reuse_order
        overlap_modes = tuple(mode for mode in reuse_order if mode != "all_stages")
        min_overlap_stages = min(top_stages, 3 if bk >= 128 * self._k_scale(problem) else 4)

        def build_ws(cur_tma_c: bool, cur_stg: int, reuse: str, chunk: int) -> dict | None:
            cfg = {
                "mma_type": "mma",
                "block_shape": (bm, bn, bk),
                "warp_shape": (wm, wn, wk),
                "num_ctas_per_sm": ctas,
                "num_stages": cur_stg,
                "output_chunk_rows": chunk,
                "evict_weights_first": evict_weights,
                "raster_group_m": 1,
                "producer_stage_unroll": 1,
                "consumer_stage_unroll": cur_stg,
                "use_tma": True,
                "use_tma_c": cur_tma_c,
                "use_warp_spec": True,
                "producer_registers": producer_regs,
                "smem_reuse_mode": reuse,
                "multi_cast_size_a": 1,
                "multi_cast_size_b": multi_cast_b,
            } | tma_as_fields
            return cfg | {"raster_group_m": None} if self._fits_config(problem, cfg) else None

        for cur_tma_c in tma_c_order:
            for reuse in overlap_modes:
                chunks = (0, 64) if (reuse == "none" and bm >= 128) else (0,)
                for chunk in chunks:
                    for cur_stg in range(top_stages, min_overlap_stages - 1, -1):
                        fitted = build_ws(cur_tma_c, cur_stg, reuse, chunk)
                        if fitted is not None:
                            return fitted
            for reuse in ("all_stages", "last_stage", "none"):
                for cur_stg in range(top_stages, 1, -1):
                    fitted = build_ws(cur_tma_c, cur_stg, reuse, 0)
                    if fitted is not None:
                        return fitted
        return None

    def _score_config(self, problem: TuningProblem, config: dict) -> float:
        """Dimensionless Roofline + SM-wave latency proxy for SM90/SM10x TMA MMA."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        bm, bn, bk = config["block_shape"]
        wm, wn, wk = config["warp_shape"]
        ctas = config["num_ctas_per_sm"]
        stages = config["num_stages"]
        use_ws = bool(config.get("use_warp_spec", False))
        use_tma = bool(config.get("use_tma", False))
        use_sk = bool(config["use_stream_k"])
        mc_b = config.get("multi_cast_size_b", 1)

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

        # Normalized to H200 (~36 GB/s/SM); H20 (~51) and B300 (~54) naturally favor larger compute tiles.
        mem_pressure = self._device_mem_pressure(problem, ref_bw_per_sm=36.0)
        base_k = 32 * k_scale
        k_ratio = bk / base_k
        is_native = a_bits == b_bits
        tc_rate = 4.0 if a_bits == 4 else (2.0 if a_bits == 8 else 1.0)
        active_ctas = ctas if use_sk else min(ctas, max(1, math.ceil(tiles / device.num_sms)))
        total_math_warps = math_warps * active_ctas
        warp_eff = 1.0 if total_math_warps >= 8 else (1.35 if total_math_warps >= 4 else 1.70)
        dequant_compute = 1.0 if is_native else 1.45
        accum_scale = 0.85 if problem.use_f16_accum else 1.0
        # WarpSpec offloads TMA address/load issue to a dedicated producer warpgroup,
        # freeing math warps from cp.async overhead on compute-heavy tiles.
        math_time = (
            active_ctas
            * (bm / 128.0)
            * (bn / 128.0)
            * k_ratio
            * warp_eff
            * dequant_compute
            * accum_scale
            * (0.88 if use_ws else 1.0)
            / tc_rate
        )

        scale_bits = (
            layer.bs_dtype.num_bits / layer.weight_scale_group_size
            if layer.is_group_weight_scale and layer.weight_scale_group_size > 0
            else 0.0
        )
        weight_bits = b_bits + scale_bits
        dequant_load = 1.0 if is_native else 1.32
        tma_load_factor = 0.78 if use_ws else (0.94 if use_tma else 1.0)
        mc_b_relief = 1.0 + 0.35 * (mc_b - 1)
        b_load = (
            (bn / 128.0)
            * k_ratio
            * (weight_bits / 8.0)
            * dequant_load
            * tma_load_factor
            * mem_pressure
            * 0.62
            / mc_b_relief
        )
        a_load = (bm / 128.0) * k_ratio * (a_bits / 8.0) * tma_load_factor * mem_pressure * 0.45
        sm_mem = active_ctas * a_load + (1.0 + 0.60 * (active_ctas - 1)) * b_load

        has_partial = a_bits < 16 and (
            layer.is_group_input_scale
            or (
                (layer.is_group_weight_scale or layer.is_block_weight_scale)
                and not layer.use_fused_e8m0_scale
            )
        )
        wide_partial_penalty = 0.45 * (bk / 128.0 - 1.0) if (has_partial and bk > 128) else 0.0
        # Dual accumulators on wide low-bit per-warp tiles (2*wm*wn/32 + temps) spill to local memory.
        spill_penalty = 0.0
        if has_partial:
            accum_regs = 2 * ((wm * wn) // 32)
            total_threads = (math_warps + (4 if use_ws else 0)) * 32
            avail_regs = min(255, device.max_registers_per_sm // (total_threads * ctas))
            if accum_regs > 96 or accum_regs + 64 > avail_regs:
                spill_penalty = 0.75 * max(0.0, (accum_regs + 64) / max(1, avail_regs) - 1.0) + 0.50
        stage_stall = 0.36 if stages == 2 else (0.14 if stages == 3 else (0.05 if stages == 4 else 0.01))
        iter_time = max(math_time, sm_mem) + 0.16 + stage_stall + wide_partial_penalty + spill_penalty

        if use_sk:
            sk_drain = 1.5 * min(stages, 5) * iter_time
            sk_fixup = (2.2 * min(stages, 5) + (2.6 * slices_per_tile if slices_per_tile > 1.25 else 0.0)) * (
                iter_time / k_ratio
            )
        else:
            sk_drain = 0.0
            sk_fixup = 0.0

        l2_bytes = device.l2_cache_size or 0
        weight_bytes = shape_n * shape_k * (weight_bits / 8.0)
        b_l2_miss = min(1.0, max(0.20, weight_bytes / (0.65 * l2_bytes))) if l2_bytes > 0 else 1.0
        b_global = (
            (tiles * (bn / 128.0) * k_iters * k_ratio * (weight_bits / 8.0) / device.num_sms)
            * 0.15
            * mem_pressure
            * b_l2_miss
            / mc_b_relief
        )
        epilogue = waves * (
            0.20 + (0.65 if use_ws else (0.35 if use_tma else 0.0)) + 0.08 * (bm * bn) / (128.0 * 128.0)
        )
        return eff_k_work * iter_time + sk_drain + sk_fixup + b_global + epilogue

    def _propose_scheme_c(self, problem: TuningProblem, *, batch_invariant: bool) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        a_bits = layer.a_dtype.num_bits
        is_int4 = layer.a_dtype == dtypes.int4
        is_int8 = layer.a_dtype == dtypes.int8
        k_scale = self._k_scale(problem)
        base_k = 32 * k_scale
        min_bm = self._min_block_m(problem)

        if is_int4:
            raw_bks: tuple[int, ...] = (base_k, 2 * base_k)
        elif shape_m <= 32:
            raw_bks = (2 * base_k, 4 * base_k, 8 * base_k)
        else:
            raw_bks = (2 * base_k, 4 * base_k)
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
        if not bks:
            return

        max_bm = 64 if is_int4 else (256 if (shape_m >= 256 or problem.use_f16_accum) else 128)
        anchors: tuple[int, ...] = (
            (16, 32, 48, 64)
            if is_int4
            else ((64, 96, 128, 192, 256) if max_bm == 256 else (32, 48, 64, 96, 128))
        )

        def align_bm(rows: int) -> int:
            if rows > 128:
                return min(max_bm, round_up(rows, 64))
            step = 16 if (rows >= 16 or min_bm >= 16) else 8
            return min(max_bm, max(min_bm, round_up(rows, step)))

        pool: list[dict] = []
        seen_keys: set[tuple] = set()

        def push_tile(tile: dict | None) -> None:
            if tile is None:
                return
            schedules = (False,) if batch_invariant else self._get_schedules(problem, tile)
            for use_sk in schedules:
                cfg = self._apply_schedule(problem, tile, use_sk)
                key = self._config_key(cfg)
                if key not in seen_keys:
                    seen_keys.add(key)
                    pool.append(cfg)

        allow_plain_tma = is_int4 or (is_int8 and bool(layer.use_flat_weight) and shape_n >= 4096)
        for bn in (64, 128, 256):
            if layer.shape_n % bn != 0:
                continue
            if shape_m <= 16 and bn == 256 and math.ceil(shape_n / 128) < int(0.75 * device.num_sms):
                continue
            block_ms = self._dynamic_block_m_candidates(
                problem,
                bn,
                min_bm=min_bm,
                max_bm=max_bm,
                align_fn=align_bm,
                ctas_options=(1, 2),
                anchors=anchors,
                clean_steps=(8, 16, 32, 48, 64, 80, 96, 128, 192, 256),
            )
            for bm in block_ms:
                for bk in bks:
                    half_k = bk // 2
                    can_split_k = not batch_invariant and half_k >= base_k

                    # 1. Plain MMA (and Plain+TMA for flat INT8 / INT4)
                    if bm <= 128:
                        wm_plain = 64 if bm == 128 else bm
                        plain_warps: list[tuple[int, int, int]] = []
                        if bn == 256:
                            plain_warps.append((wm_plain, 64, bk))
                            if is_int4:
                                plain_warps.append((wm_plain, 32, bk))
                        elif bn == 128:
                            plain_warps.extend([(wm_plain, 32, bk), (wm_plain, 64, bk)])
                            if a_bits < 16 and bm <= 64:
                                plain_warps.append((wm_plain, 16, bk))
                            if can_split_k and bm <= 32:
                                plain_warps.extend([(wm_plain, 64, half_k), (wm_plain, 32, half_k)])
                        else:  # bn == 64
                            plain_warps.append((wm_plain, 32, bk))
                            if a_bits < 16:
                                plain_warps.append((wm_plain, 16, bk))
                            if can_split_k:
                                plain_warps.extend(
                                    [(wm_plain, 64, base_k), (wm_plain, 32, half_k), (wm_plain, 64, half_k)]
                                )

                        if bm <= 48 and bn <= 128:
                            plain_ctas: tuple[int, ...] = (1, 2, 3, 4)
                        elif bm <= 64 and bn <= 128:
                            plain_ctas = (1, 2, 3)
                        else:
                            plain_ctas = (1, 2)

                        tma_opts = (False, True) if (allow_plain_tma and bm <= 64) else (False,)
                        for use_tma in tma_opts:
                            for wm, wn, wk in dict.fromkeys(plain_warps):
                                if use_tma and wk != bk:
                                    continue
                                for ctas in plain_ctas:
                                    push_tile(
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
                                        )
                                    )

                    # 2. Warp-Specialized TMA MMA (math_warps must be a multiple of 4)
                    ws_warps: list[tuple[int, int, int]] = []
                    if bn == 256:
                        if bm >= 192:
                            ws_warps.append((bm // 2, 64, bk))
                        elif bm == 128:
                            ws_warps.extend([(64, 64, bk), (128, 32, bk)])
                        else:
                            ws_warps.extend([(bm, 32, bk), (bm, 64, bk)])
                    elif bn == 128:
                        if bm >= 192:
                            ws_warps.append((bm // 2, 32, bk))
                        elif bm == 128:
                            ws_warps.extend([(128, 32, bk), (64, 32, bk)])
                            if a_bits < 16:
                                ws_warps.append((128, 16, bk))
                        else:
                            ws_warps.append((bm, 32, bk))
                            if a_bits < 16:
                                ws_warps.append((bm, 16, bk))
                            if can_split_k and bm <= 32 and bk >= 4 * base_k:
                                ws_warps.append((bm, 32, half_k))
                    else:  # bn == 64
                        if a_bits < 16:
                            ws_warps.append((bm, 16, bk))
                        elif bm >= 64 and bm % 16 == 0:
                            ws_warps.append((bm // 2, 32, bk))

                    ws_ctas: tuple[int, ...] = (1, 2) if (bm <= 128 and (bn <= 128 or is_int4)) else (1,)
                    allow_mc_b = (
                        not batch_invariant
                        and self.use_multicast
                        and bm >= 128
                        and bn >= 128
                        and shape_n >= 4096
                    )
                    for wm, wn, wk in dict.fromkeys(ws_warps):
                        for ctas in ws_ctas:
                            push_tile(
                                self._make_ws_tile(
                                    problem, bm=bm, bn=bn, bk=bk, wm=wm, wn=wn, wk=wk, ctas=ctas
                                )
                            )
                            if allow_mc_b and ctas == 1:
                                push_tile(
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
                                    )
                                )

        if not pool:
            return
        scored = [(self._score_config(problem, cfg), cfg) for cfg in pool]
        axis_fn = (
            (lambda cfg: (bool(cfg.get("use_warp_spec", False)), cfg["block_shape"][1] >= 128))
            if batch_invariant
            else (lambda cfg: (bool(cfg.get("use_warp_spec", False)), bool(cfg["use_stream_k"])))
        )
        ranked = self._select_diverse_top_k(
            scored,
            regime_key_fn=lambda cfg: (
                bool(cfg.get("use_warp_spec", False)),
                bool(cfg.get("use_tma", False)),
                cfg["block_shape"],
                cfg["num_ctas_per_sm"],
            ),
            axis_fn=axis_fn,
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
        block_m, block_n, block_k = config["block_shape"]
        _, _, warp_k = config["warp_shape"]
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        cta_group = config.get("umma_cta_group_size", 1)
        mc_a = config.get("multi_cast_size_a", 1) * cta_group
        mc_b = config.get("multi_cast_size_b", 1)
        cluster_size = mc_a * mc_b
        m_tiles = math.ceil(problem.shape_m / block_m)
        n_tiles = math.ceil(shape_n / block_n)
        m_groups = math.ceil(problem.shape_m / (block_m * mc_b))
        n_groups = math.ceil(shape_n / (block_n * mc_a))
        k_iters = math.ceil(shape_k / block_k)
        is_ws = bool(config.get("use_warp_spec", False))
        seen = {self._config_key(config)}

        def valid(candidate: dict) -> dict | None:
            key = self._config_key(candidate)
            if key in seen or not self._fits_config(problem, candidate):
                return None
            seen.add(key)
            return candidate

        if not problem.use_batch_invariant and self._can_flip_stream_k_in_refine(problem, config):
            flipped = valid(self._apply_schedule(problem, config, not config["use_stream_k"]))
            if flipped is not None:
                yield flipped

        max_stages = min(8, max(2, k_iters))
        for delta in (1, -1):
            next_stages = config["num_stages"] + delta
            if 2 <= next_stages <= max_stages:
                prod_unroll = 1 if is_ws else next_stages
                staged = valid(
                    config
                    | {
                        "num_stages": next_stages,
                        "producer_stage_unroll": prod_unroll,
                        "consumer_stage_unroll": next_stages,
                    }
                )
                if staged is not None:
                    yield staged

        if not is_ws:
            for delta in (1, -1):
                next_ctas = config["num_ctas_per_sm"] + delta
                if 1 <= next_ctas <= 4:
                    resized = valid(
                        self._apply_schedule(
                            problem, config | {"num_ctas_per_sm": next_ctas}, config["use_stream_k"]
                        )
                    )
                    if resized is not None:
                        yield resized
        else:
            cur_tma_c = bool(config.get("use_tma_c", False))
            if warp_k == block_k and (not cur_tma_c or problem.shape_m <= 256):
                tma_c_flipped = valid(config | {"use_tma_c": not cur_tma_c})
                if tma_c_flipped is not None:
                    yield tma_c_flipped

            cur_reuse = config.get("smem_reuse_mode", "all_stages")
            alt_reuse = "last_stage" if cur_reuse == "none" else "none"
            chunk_options = (0, 64) if (alt_reuse == "none" and block_m >= 128) else (0,)
            cur_stg = config["num_stages"]
            stage_options = (
                (cur_stg, cur_stg - 1) if alt_reuse == "none" else (min(max_stages, cur_stg + 1), cur_stg)
            )
            found_reuse = False
            for next_stg in dict.fromkeys(stage_options):
                if next_stg < 3:
                    continue
                for chunk in chunk_options:
                    reused = valid(
                        config
                        | {
                            "smem_reuse_mode": alt_reuse,
                            "output_chunk_rows": chunk,
                            "num_stages": next_stg,
                            "producer_stage_unroll": 1,
                            "consumer_stage_unroll": next_stg,
                        }
                    )
                    if reused is not None:
                        yield reused
                        found_reuse = True
                        break
                if found_reuse:
                    break

            can_try_multicast = (
                not problem.use_batch_invariant
                and self.use_multicast
                and (
                    cluster_size > 1 or (problem.shape_m >= 1024 and m_tiles * n_tiles >= 2 * device.num_sms)
                )
            )
            if can_try_multicast:
                mc_options: list[tuple[int, int]] = []
                if mc_a == 1 and mc_b == 1:
                    if m_tiles >= 2:
                        mc_options.append((1, 2))
                    if shape_n % (block_n * 2) == 0:
                        mc_options.append((2, 1))
                else:
                    mc_options.append((1, 1))
                    if mc_a > 1 and m_tiles >= 2:
                        mc_options.append((1, 2))
                    elif mc_b > 1 and shape_n % (block_n * 2) == 0:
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
            and m_tiles <= 2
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


class BatchInvariantTmaMmaStrategy(TmaMmaStrategy):
    """Shared batch-invariant Dense MMA strategy base for Hopper (SM90) and Blackwell (SM10x)."""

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

    def propose(self, problem: TuningProblem) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        yield from self._propose_scheme_c(problem, batch_invariant=True)
