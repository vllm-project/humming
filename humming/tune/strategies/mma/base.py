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
    interleave_after: int = 3
    alt_batch: int = 3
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

    def _rank_batch_invariant_tiles(
        self,
        problem: TuningProblem,
        raw_tiles: Iterable[dict | None],
        *,
        underfill_ratio: float = 0.75,
    ) -> list[dict]:
        """Order data-parallel batch-invariant tiles by SM saturation, padding, and wave tail."""
        device = problem.device
        assert device.num_sms is not None
        shape_n = problem.layer_config.shape_n - problem.layer_config.pad_shape_n
        fitted = [cfg for cfg in raw_tiles if cfg is not None]
        if not fitted:
            return []

        min_pad = min(self._tile_geometry(problem, cfg)[3] for cfg in fitted)
        underfill_limit = int(underfill_ratio * device.num_sms)

        def priority(cfg: dict) -> tuple[bool, bool, int, bool, bool]:
            count, grid, _, padding = self._tile_geometry(problem, cfg)
            is_too_wide = shape_n <= 512 and cfg["block_shape"][1] == 256
            is_underfill = count < underfill_limit
            underfill_gap = max(0, underfill_limit - count) if is_underfill else 0
            has_padding = padding > 1.15 * min_pad
            sm_capacity = max(1, grid // max(1, cfg["num_ctas_per_sm"]))
            waves_per_sm = math.ceil(count / sm_capacity)
            has_tail = count > grid and 2 <= waves_per_sm < 8 and count < 0.80 * sm_capacity * waves_per_sm
            return is_too_wide, is_underfill, underfill_gap, has_padding, has_tail

        fitted.sort(key=priority)
        return fitted

    def _should_force_dp(self, problem: TuningProblem, tiles: int, effective_k: int) -> bool:
        return False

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
        if prefer_dp or (use_sk and self._should_force_dp(problem, tiles, effective_k)):
            use_sk = False
        return (use_sk, not use_sk)

    def _emit_tiles(
        self,
        problem: TuningProblem,
        raw_tiles: Iterable[dict | None],
        *,
        prefer_dp_fn: Callable[[dict], bool] | None = None,
        interleave_after: int | None = None,
    ) -> Iterator[dict]:
        split_at = self.interleave_after if interleave_after is None else interleave_after
        alt_batch = self.alt_batch
        primaries: list[dict] = []
        alternates: list[dict] = []
        seen_geom: set[tuple] = set()

        for tile in raw_tiles:
            if tile is None:
                continue
            geom = (
                tile.get("mma_type", "mma"),
                tile["block_shape"],
                tile["warp_shape"],
                tile["num_ctas_per_sm"],
                tile["num_stages"],
                tile.get("producer_stage_unroll", tile["num_stages"]),
                tile.get("output_chunk_rows", 0),
                tile.get("evict_weights_first", False),
                tile.get("raster_group_m"),
                tile.get("use_tma", False),
                tile.get("use_tma_a", tile.get("use_tma", False)),
                tile.get("use_tma_c", False),
                tile.get("use_warp_spec", False),
                tile.get("multi_cast_size_a", 1),
                tile.get("multi_cast_size_b", 1),
                tile.get("smem_reuse_mode", "none"),
                tile.get("wgmma_split_issue_wait", False),
                tile.get("wgmma_use_late_as", False),
                tile.get("umma_cta_group_size", 1),
                tile.get("umma_num_dequant_warpgroups", 1),
            )
            if geom in seen_geom:
                continue
            seen_geom.add(geom)
            prefer_dp = prefer_dp_fn(tile) if prefer_dp_fn is not None else False
            schedules = self._get_schedules(problem, tile, prefer_dp=prefer_dp)
            primaries.append(self._apply_schedule(problem, tile, schedules[0]))
            if len(schedules) > 1:
                alternates.append(self._apply_schedule(problem, tile, schedules[1]))

        ordered: list[dict] = []
        seen_keys: set[tuple] = set()

        def push(cfg: dict) -> None:
            key = self._config_key(cfg)
            if key not in seen_keys:
                seen_keys.add(key)
                ordered.append(cfg)

        for cfg in primaries[:split_at]:
            push(cfg)
        for cfg in alternates[:alt_batch]:
            push(cfg)
        for cfg in primaries[split_at:8]:
            push(cfg)
        for cfg in alternates[alt_batch : 2 * alt_batch]:
            push(cfg)
        for cfg in primaries[8:]:
            push(cfg)
        for cfg in alternates[2 * alt_batch :]:
            push(cfg)
        yield from ordered[: self.max_candidates]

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
    interleave_after: int = 4
    alt_batch: int = 2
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
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        if layer.a_dtype == dtypes.int4:
            yield from self._propose_int4(problem)
            return

        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        effective_k = self._effective_k(problem)

        if shape_m <= 64:
            yield from self._propose_small_m(problem)
            return

        tiles_128x128 = math.ceil(shape_m / 128) * math.ceil(shape_n / 128)
        is_large_m = (
            shape_m >= 512 and shape_n >= 512 and effective_k >= 512 and tiles_128x128 >= device.num_sms // 2
        )
        if is_large_m:
            yield from self._propose_large_m(problem)
        else:
            yield from self._propose_medium_m(problem)

    def _propose_int4(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        has_wide_n = math.ceil(shape_n / 128) >= int(0.80 * device.num_sms)

        if shape_m <= 64:
            cover_bm = next(bm for bm in (8, 16, 32, 48, 64) if bm >= shape_m)
            ws_specs: list[tuple] = [
                (cover_bm, 128, 32, 16, 2, 7, True),
                (cover_bm, 128, 32, 16, 1, 7, True),
            ]
            ptma_specs: list[tuple] = [
                (cover_bm, 128, 32, 16, 32, 2, 5),
                (cover_bm, 128, 32, 16, 32, 1, 5),
            ]
            plain_specs: list[tuple] = [
                (cover_bm, 64, 64, 16, 32, 1, 4),
                (cover_bm, 64, 32, 16, 32, 4, 6),
                (cover_bm, 128, 32, 16, 32, 2, 6),
            ]
            if cover_bm >= 32:
                ws_specs.insert(0, (16, 128, 32, 16, 2, 7, True))
                ws_specs.insert(1, (16, 128, 32, 16, 1, 7, True))
                ptma_specs.insert(0, (16, 128, 32, 16, 32, 2, 5))
                plain_specs.insert(0, (16, 128, 32, 16, 32, 1, 6))
                plain_specs.insert(1, (16, 64, 32, 16, 32, 2, 6))
            if has_wide_n:
                ws_specs.insert(0, (cover_bm, 256, 32, 32, 2, 6, True))
                ws_specs.insert(1, (cover_bm, 256, 32, 32, 1, 7, True))
            ws = self._ws_tiles(problem, ws_specs)
            ptma = self._plain_tiles(problem, ptma_specs, use_tma=True)
            plain = self._plain_tiles(problem, plain_specs)
            tiles = [ws[0], ptma[0], plain[0], *ws[1:3], *ptma[1:], *plain[1:], *ws[3:]]
        elif shape_m <= 256:
            ws_specs = [
                (16, 128, 32, 16, 2, 7, True),
                (32, 128, 32, 16, 2, 7, True),
                (16, 256, 32, 32, 2, 6, True),
                (16, 128, 32, 16, 1, 7, True),
                (32, 256, 32, 32, 1, 6, True),
            ]
            ptma_specs = [
                (16, 128, 32, 16, 32, 2, 5),
                (32, 128, 32, 16, 32, 2, 5),
                (16, 256, 32, 32, 32, 2, 5),
            ]
            plain_specs = [
                (16, 128, 32, 16, 32, 2, 6),
                (32, 128, 32, 16, 32, 2, 6),
                (16, 64, 32, 16, 32, 4, 6),
            ]
            ws = self._ws_tiles(problem, ws_specs)
            ptma = self._plain_tiles(problem, ptma_specs, use_tma=True)
            plain = self._plain_tiles(problem, plain_specs)
            tiles = [ws[0], ptma[0], ws[1], ptma[1], ws[2], *plain[:2], *ws[3:], *ptma[2:], *plain[2:]]
        else:
            ws_specs = [
                (32, 128, 32, 16, 2, 7, True),
                (32, 128, 32, 16, 1, 7, True),
                (64, 128, 32, 16, 1, 7, True),
                (48, 128, 32, 16, 2, 7, True),
                (32, 256, 32, 32, 1, 6, True),
            ]
            ptma_specs = [
                (32, 128, 32, 16, 32, 2, 5),
                (32, 128, 32, 16, 32, 1, 5),
                (32, 256, 32, 32, 32, 1, 5),
                (64, 128, 32, 16, 32, 1, 5),
            ]
            plain_specs = [
                (32, 128, 32, 16, 32, 2, 6),
                (64, 128, 32, 16, 32, 2, 6),
                (32, 64, 32, 16, 32, 2, 6),
            ]
            ws = self._ws_tiles(problem, ws_specs)
            ptma = self._plain_tiles(problem, ptma_specs, use_tma=True)
            plain = self._plain_tiles(problem, plain_specs)
            tiles = [
                ws[0],
                ptma[0],
                ws[1],
                ptma[1],
                ptma[2],
                ws[2],
                *plain[:2],
                *ws[3:],
                *ptma[3:],
                *plain[2:],
            ]
        yield from self._emit_tiles(problem, tiles)

    def _propose_small_m(self, problem: TuningProblem) -> Iterator[dict]:
        raise NotImplementedError

    def _propose_medium_m(self, problem: TuningProblem) -> Iterator[dict]:
        raise NotImplementedError

    def _propose_large_m(self, problem: TuningProblem) -> Iterator[dict]:
        raise NotImplementedError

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
        rows: int,
        cols: int,
        depth_a16: int,
        *,
        warp_m: int | None = None,
        warp_n: int | None = None,
        warp_k_a16: int | None = None,
        ctas: int = 2,
        stages: int = 6,
        use_tma: bool = False,
        raster: int | None = None,
    ) -> dict | None:
        layer = problem.layer_config
        k_scale = self._k_scale(problem)
        rows = max(self._min_block_m(problem), rows)
        depth = depth_a16 * k_scale
        if layer.shape_n % cols != 0 or layer.shape_k % depth != 0:
            return None

        resolved_wm = rows if warp_m is None else min(rows, warp_m)
        if warp_n is not None:
            resolved_wn = warp_n
        elif cols == 256:
            resolved_wn = 64
        elif cols == 128:
            resolved_wn = 64 if depth_a16 == 128 else 32
        else:
            resolved_wn = 64 if depth_a16 >= 128 else 32

        if warp_k_a16 is not None:
            resolved_wk = min(depth, warp_k_a16 * k_scale)
        elif cols == 256:
            resolved_wk = depth
        elif cols == 128:
            resolved_wk = (64 if depth_a16 >= 64 else 32) * k_scale
        else:
            resolved_wk = 32 * k_scale

        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / depth)
        max_stg = max(2, min(stages, k_iters))
        evict_weights = self._default_evict_weights(problem, rows)
        check_raster = 1 if raster is None else raster
        tma_fields: dict = {}
        if use_tma:
            tma_fields = {"use_tma": True, "use_tma_c": False, "smem_reuse_mode": "all_stages"}
            if layer.is_group_input_scale:
                tma_fields["use_tma_as"] = bool(problem.use_m_major_input_scale)

        for cur_cta in range(ctas, 0, -1):
            for cur_stg in range(max_stg, 1, -1):
                cfg = {
                    "mma_type": "mma",
                    "block_shape": (rows, cols, depth),
                    "warp_shape": (resolved_wm, resolved_wn, resolved_wk),
                    "num_ctas_per_sm": cur_cta,
                    "num_stages": cur_stg,
                    "output_chunk_rows": 0,
                    "evict_weights_first": evict_weights,
                    "raster_group_m": check_raster,
                    "producer_stage_unroll": cur_stg,
                    "consumer_stage_unroll": cur_stg,
                } | tma_fields
                if self._fits_config(problem, cfg):
                    return cfg | {"raster_group_m": raster}
        return None

    def _make_ws_tile(
        self,
        problem: TuningProblem,
        rows: int,
        cols: int,
        depth_a16: int,
        *,
        warp_m: int | None = None,
        warp_n: int = 32,
        warp_k_a16: int | None = None,
        ctas: int = 1,
        stages: int = 7,
        use_tma_c: bool = True,
        multi_cast_a: int = 1,
        multi_cast_b: int = 1,
        raster: int | None = None,
    ) -> dict | None:
        layer = problem.layer_config
        is_low_bit = layer.a_dtype.num_bits < 16
        k_scale = self._k_scale(problem)
        rows = max(self._min_block_m(problem), rows)
        depth = depth_a16 * k_scale
        if layer.shape_n % cols != 0 or layer.shape_k % depth != 0:
            return None

        resolved_wm = rows if warp_m is None else min(rows, warp_m)
        resolved_wk = depth if warp_k_a16 is None else min(depth, warp_k_a16 * k_scale)
        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / depth)
        max_stg = max(2, min(stages, k_iters))
        has_multicast = multi_cast_a > 1 or multi_cast_b > 1
        evict_weights = False if has_multicast else self._default_evict_weights(problem, rows)
        check_raster = 1 if raster is None else raster
        tma_c_order = (use_tma_c, not use_tma_c) if resolved_wk == depth else (False,)
        tma_as_fields = (
            {"use_tma_as": bool(problem.use_m_major_input_scale)} if layer.is_group_input_scale else {}
        )

        reuse_order = ("none", "last_stage", "all_stages") if rows >= 192 else self.ws_reuse_order
        overlap_modes = tuple(mode for mode in reuse_order if mode != "all_stages")
        min_overlap_stages = min(max_stg, 3 if depth_a16 >= 128 else 4)

        def build_ws(cur_cta: int, cur_tma_c: bool, cur_stg: int, reuse: str, chunk: int) -> dict | None:
            producer_regs = 24 if cur_cta >= 2 else (40 if is_low_bit else 32)
            cfg = {
                "mma_type": "mma",
                "block_shape": (rows, cols, depth),
                "warp_shape": (resolved_wm, warp_n, resolved_wk),
                "num_ctas_per_sm": cur_cta,
                "num_stages": cur_stg,
                "output_chunk_rows": chunk,
                "evict_weights_first": evict_weights,
                "raster_group_m": check_raster,
                "producer_stage_unroll": 1,
                "consumer_stage_unroll": cur_stg,
                "use_tma": True,
                "use_tma_c": cur_tma_c,
                "use_warp_spec": True,
                "producer_registers": producer_regs,
                "smem_reuse_mode": reuse,
                "multi_cast_size_a": multi_cast_a,
                "multi_cast_size_b": multi_cast_b,
            } | tma_as_fields
            return cfg | {"raster_group_m": raster} if self._fits_config(problem, cfg) else None

        for cur_cta in range(ctas, 0, -1):
            for cur_tma_c in tma_c_order:
                for reuse in overlap_modes:
                    chunks = (0, 64) if (reuse == "none" and rows >= 128) else (0,)
                    for chunk in chunks:
                        for cur_stg in range(max_stg, min_overlap_stages - 1, -1):
                            fitted = build_ws(cur_cta, cur_tma_c, cur_stg, reuse, chunk)
                            if fitted is not None:
                                return fitted

                if min_overlap_stages > 3 and max_stg >= 3:
                    for reuse in overlap_modes:
                        chunks = (0, 64) if (reuse == "none" and rows >= 128) else (0,)
                        for chunk in chunks:
                            fitted = build_ws(cur_cta, cur_tma_c, 3, reuse, chunk)
                            if fitted is not None:
                                return fitted

                for reuse in ("all_stages", "last_stage", "none"):
                    for cur_stg in range(max_stg, 1, -1):
                        fitted = build_ws(cur_cta, cur_tma_c, cur_stg, reuse, 0)
                        if fitted is not None:
                            return fitted
        return None

    def _plain_tiles(
        self, problem: TuningProblem, specs: Iterable[tuple], *, use_tma: bool = False
    ) -> list[dict | None]:
        tiles: list[dict | None] = []
        for spec in specs:
            if len(spec) == 7:
                bm, bn, bk, wn, wk, ctas, stages = spec
                wm = None
            else:
                bm, bn, bk, wm, wn, wk, ctas, stages = spec
            tiles.append(
                self._make_plain_tile(
                    problem,
                    bm,
                    bn,
                    bk,
                    warp_m=wm,
                    warp_n=wn,
                    warp_k_a16=wk,
                    ctas=ctas,
                    stages=stages,
                    use_tma=use_tma,
                )
            )
        return tiles

    def _ws_tiles(self, problem: TuningProblem, specs: Iterable[tuple]) -> list[dict | None]:
        tiles: list[dict | None] = []
        for spec in specs:
            if len(spec) == 7:
                bm, bn, bk, wn, ctas, stages, tma_c = spec
                wm = None
            else:
                bm, bn, bk, wm, wn, ctas, stages, tma_c = spec
            tiles.append(
                self._make_ws_tile(
                    problem, bm, bn, bk, warp_m=wm, warp_n=wn, ctas=ctas, stages=stages, use_tma_c=tma_c
                )
            )
        return tiles

    def _rank_medium_ws(self, problem: TuningProblem, ws_raw: list[dict | None]) -> list[dict]:
        device = problem.device
        assert device.num_sms is not None
        shape_n = problem.layer_config.shape_n - problem.layer_config.pad_shape_n
        effective_k = self._effective_k(problem)
        ws_fitted = [cfg for cfg in ws_raw if cfg is not None]
        if not ws_fitted:
            return []
        min_pad = min(self._tile_geometry(problem, cfg)[3] for cfg in ws_fitted)
        underfill_limit = int((0.50 if effective_k >= 2048 else 0.75) * device.num_sms)

        def ws_priority(cfg: dict) -> tuple[bool, bool, bool, bool]:
            count, grid, waves, padding = self._tile_geometry(problem, cfg)
            is_too_wide = shape_n <= 512 and cfg["block_shape"][1] == 256
            is_underfill = count < underfill_limit
            has_padding = padding > 1.15 * min_pad
            has_tail = effective_k < 2048 and 2 <= waves < 8 and count < 0.88 * grid * waves
            return is_too_wide, is_underfill, has_padding, has_tail

        ws_fitted.sort(key=ws_priority)
        return ws_fitted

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

        if self._can_flip_stream_k_in_refine(problem, config):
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

            can_try_multicast = self.use_multicast and (
                cluster_size > 1 or (problem.shape_m >= 1024 and m_tiles * n_tiles >= 2 * device.num_sms)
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

    a16_small_bk: int = 64
    a16_large_ws_bk: int = 64
    prefer_256x128: bool = True
    int8_large_wn: int = 64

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
        return super()._fits_config(problem, config)

    def propose(self, problem: TuningProblem) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        if problem.layer_config.a_dtype == dtypes.int4:
            yield from self._propose_int4_bi(problem)
        elif problem.layer_config.a_dtype == dtypes.int8:
            yield from self._propose_int8(problem)
        else:
            yield from self._propose_a16(problem)

    def _propose_int4_bi(self, problem: TuningProblem) -> Iterator[dict]:
        shape_m = problem.shape_m
        if shape_m <= 64:
            cover_bm = next(bm for bm in (8, 16, 32, 48, 64) if bm >= shape_m)
            ws_specs: list[tuple] = [
                (cover_bm, 128, 32, 16, 2, 7, True),
                (cover_bm, 128, 32, 16, 1, 7, True),
                (cover_bm, 256, 32, 32, 2, 6, True),
            ]
            ptma_specs: list[tuple] = [(cover_bm, 128, 32, 16, 32, 2, 5)]
            plain_specs: list[tuple] = [(cover_bm, 64, 32, 16, 32, 4, 6), (cover_bm, 128, 32, 16, 32, 2, 6)]
            if cover_bm >= 32:
                ws_specs.append((16, 128, 32, 16, 2, 7, True))
                ptma_specs.append((16, 128, 32, 16, 32, 2, 5))
                plain_specs.append((16, 64, 32, 16, 32, 4, 6))
        elif shape_m <= 256:
            ws_specs = [
                (16, 128, 32, 16, 2, 7, True),
                (32, 128, 32, 16, 2, 7, True),
                (16, 256, 32, 32, 2, 6, True),
            ]
            ptma_specs = [(16, 128, 32, 16, 32, 2, 5), (32, 128, 32, 16, 32, 2, 5)]
            plain_specs = [(16, 128, 32, 16, 32, 2, 6), (32, 128, 32, 16, 32, 2, 6)]
        else:
            ws_specs = [
                (32, 128, 32, 16, 2, 7, True),
                (64, 128, 32, 16, 1, 7, True),
                (48, 128, 32, 16, 2, 7, True),
                (32, 256, 32, 32, 1, 6, True),
            ]
            ptma_specs = [(32, 128, 32, 16, 32, 2, 5), (32, 256, 32, 32, 32, 1, 5)]
            plain_specs = [(32, 128, 32, 16, 32, 2, 6), (64, 128, 32, 16, 32, 2, 6)]
        ws = self._ws_tiles(problem, ws_specs)
        ptma = self._plain_tiles(problem, ptma_specs, use_tma=True)
        plain = self._plain_tiles(problem, plain_specs)
        if shape_m <= 16:
            raw = [ws[0], ptma[0], plain[0], ws[2], ws[1], *plain[1:], *ws[3:], *ptma[1:]]
        else:
            raw = [*ws, *ptma, *plain]
        tiles = self._rank_batch_invariant_tiles(problem, raw) if shape_m > 16 else raw
        yield from self._emit_tiles(problem, tiles)

    def _propose_a16(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        num_sms = device.num_sms
        small_bk = self.a16_small_bk
        alt_small_bk = 128 if small_bk == 64 else 64
        large_bk = self.a16_large_ws_bk
        alt_large_bk = 128 if large_bk == 64 else 64

        if shape_m <= 64:
            cover_bm = next(bm for bm in (8, 16, 32, 48, 64) if bm >= shape_m)
            n_tiles_128 = math.ceil(shape_n / 128)
            has_wide_n = n_tiles_128 >= int(0.75 * num_sms)

            plain_specs: list[tuple] = []
            if cover_bm <= 16:
                if has_wide_n:
                    plain_specs = [
                        (cover_bm, 128, small_bk, 32, small_bk, 2, 7),
                        (cover_bm, 128, alt_small_bk, 32, alt_small_bk, 2, 7),
                        (cover_bm, 64, small_bk, 32, small_bk, 4, 7),
                        (cover_bm, 64, alt_small_bk, 32, alt_small_bk, 2, 7),
                    ]
                else:
                    plain_specs = [
                        (cover_bm, 64, small_bk, 32, small_bk, 4, 7),
                        (cover_bm, 128, alt_small_bk, 32, alt_small_bk, 2, 7),
                        (cover_bm, 64, alt_small_bk, 32, alt_small_bk, 2, 7),
                        (cover_bm, 128, small_bk, 32, small_bk, 2, 7),
                    ]
                if cover_bm == 16 and not has_wide_n:
                    plain_specs.insert(0, (8, 64, small_bk, 32, small_bk, 4, 7))
                    plain_specs.insert(1, (8, 128, alt_small_bk, 32, alt_small_bk, 2, 7))
                    plain_specs.insert(2, (8, 64, alt_small_bk, 32, alt_small_bk, 2, 7))
            else:
                bms = list(dict.fromkeys(bm for bm in (cover_bm, 32, 16, 8) if bm <= cover_bm))
                for bm in bms:
                    plain_specs.append((bm, 128, small_bk, 32, small_bk, 2, 7))
                    plain_specs.append((bm, 64, small_bk, 32, small_bk, 4 if bm <= 16 else 2, 7))
                    if bm == 32:
                        plain_specs.append((32, 64, 64, 16, 32, 64, 2, 7))
                    if small_bk != 64:
                        plain_specs.append((bm, 128, 64, 32, 64, 2, 7))
                    elif bm <= 32:
                        plain_specs.append((bm, 128, 128, 32, 128, 2, 7))

            ws_specs: list[tuple] = []
            if cover_bm >= 32:
                ws_specs = [
                    (cover_bm, 128, large_bk, 32, 2, 7, True),
                    (16, 256, 128, 32, 1, 7, True),
                    (32, 256, 64, 32, 1, 7, True),
                ]
            raw = [*self._plain_tiles(problem, plain_specs), *self._ws_tiles(problem, ws_specs)]
            tiles = self._rank_batch_invariant_tiles(problem, raw) if shape_m > 16 else raw
            yield from self._emit_tiles(problem, tiles)
            return

        tiles_64x128 = math.ceil(shape_m / 64) * math.ceil(shape_n / 128)
        tiles_128x256 = math.ceil(shape_m / 128) * math.ceil(shape_n / 256)
        if tiles_64x128 < num_sms:
            plain_specs = [
                (64, 128, 64, 32, 64, 2, 7),
                (32, 128, 64, 32, 64, 2, 7),
                (32, 64, 64, 32, 64, 2, 7),
                (16, 64, 64, 32, 64, 2, 7),
                (16, 128, 64, 32, 64, 2, 7),
                (48, 128, 64, 32, 64, 2, 7),
                (64, 64, 64, 32, 64, 2, 7),
                (64, 128, 32, 32, 32, 2, 7),
            ]
            ws_specs = [
                (64, 128, 128, 32, 2, 7, True),
                (64, 128, 64, 32, 2, 7, True),
                (32, 256, 64, 32, 1, 7, True),
                (32, 128, 64, 32, 1, 7, True),
                (64, 256, 128, 32, 1, 7, True),
            ]
            raw = [*self._plain_tiles(problem, plain_specs), *self._ws_tiles(problem, ws_specs)]
            yield from self._emit_tiles(problem, self._rank_batch_invariant_tiles(problem, raw))
            return

        ws_specs = []
        if self.prefer_256x128:
            ws_specs.extend(
                [
                    (256, 128, large_bk, 128, 32, 1, 6, True),
                    (128, 128, large_bk, 32, 1, 7, True),
                    (128, 128, large_bk, 32, 2, 6, True),
                    (128, 256, large_bk, 32, 1, 6, True),
                    (64, 256, large_bk, 32, 1, 7, True),
                    (96, 256, large_bk, 32, 1, 7, True),
                    (256, 128, alt_large_bk, 128, 32, 1, 6, True),
                    (128, 256, alt_large_bk, 32, 1, 6, True),
                    (64, 128, large_bk, 32, 2, 7, True),
                    (64, 128, alt_large_bk, 32, 2, 7, True),
                ]
            )
        else:
            ws_specs.extend(
                [
                    (128, 256, 64, 32, 1, 7, True),
                    (96, 256, 128, 32, 1, 6, True),
                    (96, 256, 64, 32, 1, 7, True),
                    (128, 256, 128, 32, 1, 6, True),
                    (64, 256, 128, 32, 1, 7, True),
                    (64, 256, 64, 32, 1, 7, True),
                    (64, 128, 64, 32, 2, 7, True),
                    (64, 128, 128, 32, 2, 6, True),
                    (32, 256, 64, 32, 1, 7, True),
                ]
            )
        ws = self._ws_tiles(problem, ws_specs)
        if self.use_multicast and tiles_128x256 >= num_sms and shape_n >= 4096:
            ws.insert(
                3,
                self._make_ws_tile(
                    problem, 128, 256, large_bk, ctas=1, stages=7, use_tma_c=True, multi_cast_b=2
                ),
            )
        if shape_n % 128 != 0:
            ws.extend(self._ws_tiles(problem, [(64, 64, 64, 32, 2, 7, True), (128, 64, 64, 32, 1, 7, True)]))
        plain_specs = [(64, 128, 64, 32, 64, 2, 7), (64, 128, 32, 32, 32, 2, 7)]
        if not self.prefer_256x128:
            plain_specs.insert(1, (32, 128, 64, 32, 64, 2, 7))
        if shape_n % 128 != 0:
            plain_specs.append((64, 64, 64, 32, 64, 2, 7))
        plain = self._plain_tiles(problem, plain_specs)
        raw = [*ws[:4], *plain[:2], *ws[4:], *plain[2:]]
        yield from self._emit_tiles(problem, self._rank_batch_invariant_tiles(problem, raw))

    def _propose_int8(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        num_sms = device.num_sms
        min_bm = self._min_block_m(problem)

        if shape_m <= 64:
            cover_bm = next(bm for bm in (min_bm, 16, 32, 48, 64) if bm >= shape_m)
            ws_bm = max(16, cover_bm)
            plain_specs: list[tuple] = [
                (min_bm, 64, 64, 16, 64, 4, 7),
                (16, 64, 64, 16, 64, 4, 7),
                (16, 128, 64, 32, 64, 2, 7),
                (min_bm, 64, 64, 32, 64, 4, 7),
            ]
            if cover_bm >= 32:
                plain_specs.extend(
                    [
                        (32, 64, 64, 16, 32, 64, 2, 7),
                        (32, 64, 64, 16, 64, 4, 6),
                        (32, 128, 64, 32, 64, 2, 7),
                    ]
                )
            if cover_bm >= 48:
                plain_specs.append((cover_bm, 64, 64, 32, 64, 2, 7))
            ws_specs: list[tuple] = [
                (16, 64, 64, 16, 1, 7, True),
                (ws_bm, 128, 64, 32, 2, 7, True),
                (16, 128, 64, 32, 2, 7, True),
                (16, 256, 64, 32, 1, 7, True),
            ]
            if cover_bm >= 32:
                ws_specs.append((32, 256, 64, 32, 1, 7, True))
            plain = self._plain_tiles(problem, plain_specs)
            ws = self._ws_tiles(problem, ws_specs)
            has_wide_n = math.ceil(shape_n / 128) >= int(0.75 * num_sms)
            if self.int8_large_wn == 64 and has_wide_n:
                raw = [ws[1], plain[0], *ws[2:], ws[0], *plain[1:]]
            else:
                raw = [plain[0], ws[0], *plain[1:], *ws[1:]]
            tiles = self._rank_batch_invariant_tiles(problem, raw) if shape_m > 16 else raw
            yield from self._emit_tiles(problem, tiles)
            return

        tiles_64x128 = math.ceil(shape_m / 64) * math.ceil(shape_n / 128)
        if self.int8_large_wn == 64:
            if tiles_64x128 < num_sms:
                plain = self._plain_tiles(
                    problem,
                    [
                        (32, 128, 64, 32, 64, 2, 7),
                        (32, 64, 64, 32, 64, 2, 7),
                        (16, 64, 64, 16, 64, 4, 7),
                        (64, 64, 64, 32, 64, 2, 7),
                        (16, 128, 64, 32, 64, 2, 7),
                    ],
                )
                ws = self._ws_tiles(
                    problem,
                    [
                        (64, 128, 64, 32, 1, 7, True),
                        (64, 128, 64, 32, 2, 6, True),
                        (64, 256, 128, 32, 1, 5, True),
                        (128, 128, 64, 32, 1, 7, True),
                        (64, 256, 64, 32, 1, 7, True),
                    ],
                )
                raw = [*ws[:2], *plain[:3], *ws[2:], *plain[3:]]
            else:
                ws = self._ws_tiles(
                    problem,
                    [
                        (128, 256, 64, 64, 64, 1, 6, True),
                        (128, 256, 64, 32, 1, 6, True),
                        (256, 128, 64, 128, 32, 1, 5, True),
                        (64, 256, 128, 32, 1, 5, True),
                        (128, 128, 64, 32, 1, 7, True),
                        (64, 128, 64, 32, 1, 7, True),
                        (64, 256, 64, 32, 1, 7, True),
                        (128, 128, 64, 16, 1, 7, True),
                    ],
                )
                plain = self._plain_tiles(
                    problem,
                    [
                        (128, 256, 64, 64, 64, 64, 1, 7),
                        (64, 256, 32, 64, 32, 2, 7),
                        (32, 128, 64, 32, 64, 2, 7),
                    ],
                )
                raw = [*ws[:4], *plain[:2], *ws[4:], *plain[2:]]
            yield from self._emit_tiles(problem, self._rank_batch_invariant_tiles(problem, raw))
            return

        # B300 / H20 INT8: high-residency small/medium plain tiles + wn=16 / wide WS at large M
        if shape_m <= 512:
            plain = self._plain_tiles(
                problem,
                [
                    (16, 64, 64, 16, 64, 4, 7),
                    (16, 128, 64, 32, 64, 2, 7),
                    (32, 128, 64, 32, 64, 2, 7),
                    (32, 64, 64, 16, 64, 4, 6),
                    (64, 128, 32, 32, 32, 2, 7),
                    (64, 256, 32, 64, 32, 2, 7),
                ],
            )
            ws = self._ws_tiles(
                problem,
                [
                    (64, 128, 64, 16, 1, 7, True),
                    (128, 128, 64, 16, 1, 7, True),
                    (128, 128, 64, 32, 2, 6, True),
                    (32, 256, 64, 32, 1, 7, True),
                    (64, 256, 64, 32, 1, 7, True),
                ],
            )
            raw = [*plain[:3], *ws[:3], *plain[3:], *ws[3:]]
        else:
            ws_specs = [
                (64, 128, 64, 16, 1, 7, True),
                (128, 128, 64, 16, 1, 7, True),
                (128, 256, 64, 64, 64, 1, 6, True),
                (96, 256, 64, 32, 1, 6, True),
                (64, 256, 128, 32, 1, 5, True),
                (64, 256, 64, 32, 1, 7, True),
                (64, 128, 128, 16, 1, 6, True),
                (128, 256, 128, 32, 1, 4, True),
                (256, 128, 64, 128, 32, 1, 5, True),
            ]
            if self.int8_large_wn == 32:
                ws_specs = [ws_specs[0], ws_specs[3], ws_specs[2], ws_specs[1], *ws_specs[4:]]
            ws = self._ws_tiles(problem, ws_specs)
            plain = self._plain_tiles(problem, [(64, 128, 32, 32, 32, 2, 7), (16, 128, 64, 32, 64, 2, 7)])
            raw = [*ws[:3], plain[0], *ws[3:], plain[1]]
        yield from self._emit_tiles(problem, self._rank_batch_invariant_tiles(problem, raw))
