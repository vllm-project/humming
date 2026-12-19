import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, ClassVar

from humming import dtypes
from humming.config import ComputeConfig, GemmType, LayerConfig, MmaType, TuningConfig
from humming.config.mma import get_mma_b_dtype, get_register_budget_error
from humming.tune.candidate import DeviceProfile, TuningProblem
from humming.tune.workload import (
    MoeRowProfile,
    analyze_moe_row_quantiles,
    analyze_moe_rows,
    get_moe_distributions,
)
from humming.utils.math import round_up
from humming.utils.smem import estimate_smem_size_config

_MAX_SK_SLICES_PER_TILE = 10


class Strategy(ABC):
    name: ClassVar[str]
    backend: ClassVar[MmaType]

    def candidate_limit(self, problem: TuningProblem, base_limit: int) -> int:
        del problem
        return base_limit

    def select_candidate_indices(
        self,
        problem: TuningProblem,
        configs: list[dict[str, Any]],
        base_limit: int,
    ) -> list[int]:
        limit = self.candidate_limit(problem, base_limit)
        return list(range(min(len(configs), max(0, limit))))

    @abstractmethod
    def is_applicable(self, problem: TuningProblem) -> bool:
        raise NotImplementedError

    @abstractmethod
    def propose(self, problem: TuningProblem) -> Iterable[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def refine(
        self, problem: TuningProblem, config: dict[str, Any], *, level: int = 1
    ) -> Iterable[dict[str, Any]]:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class _TileStatic:
    """M-independent tile attributes and precomputed schedule/roofline constants."""

    base_key: tuple
    template_dp: dict[str, Any]
    template_sk: dict[str, Any]
    bm: int
    bn: int
    bk: int
    wm: int
    wn: int
    wk: int
    ctas: int
    stages: int
    mma_type: str
    use_ws: bool
    use_tma: bool
    use_tma_c: bool
    mc_a: int
    mc_b: int
    cluster_size: int
    n_groups: int
    n_tiles: int
    k_iters: int
    grid: int
    single_cta_grid: int
    sk_block_alignment: int
    merge_mode: int
    b_bytes_cta: float
    a_bytes_cta: float
    c_tile_bytes: float
    warps_m: int
    warps_k: int
    math_warps: int
    spill_no_partial: int
    spill_partial: int


@dataclass(slots=True)
class _LayerEvalCache:
    """M-independent layer constants and tile caches shared across M points."""

    tile_cache: dict[tuple, dict[str, Any] | None] = field(default_factory=dict)
    tile_static_by_id: dict[int, _TileStatic] = field(default_factory=dict)
    tile_static_by_key: dict[tuple, _TileStatic] = field(default_factory=dict)
    hw_specs: dict[tuple[str, float], tuple[float, float, float, float]] = field(default_factory=dict)
    shape_n: int = 0
    shape_k: int = 0
    effective_k: int = 0
    k_scale: int = 1
    a_bits: int = 16
    b_bits: int = 4
    c_bytes: float = 2.0
    is_moe: bool = False
    is_a4: bool = False
    num_experts: int = 0
    num_sms: int = 1
    sm_version: int = 80
    l2_bytes: int = 0
    weight_bits: float = 4.0
    a_scale_bits: float = 0.0
    weight_bytes: float = 0.0
    dense_b_l2_miss: float = 1.0
    dequant_ops: float = 0.0


@dataclass(slots=True)
class _ProblemEvalContext:
    """Per-M scratch cache avoiding redundant schedule and geometry work within one propose()."""

    problem: TuningProblem
    layer: _LayerEvalCache
    shape_m: int
    a_bytes_total: float
    a_l2_miss: float
    moe_profiles: dict[int, MoeRowProfile] = field(default_factory=dict)
    moe_sched: dict[tuple, tuple[float, float, float, float, float]] = field(default_factory=dict)
    dense_geom: dict[tuple[int, int, int, int, int], tuple[int, int, int]] = field(default_factory=dict)
    dense_sk: dict[tuple, tuple[float, float, float]] = field(default_factory=dict)

    def get_tile_static(self, tile: dict[str, Any], *, cache_id: bool = False) -> _TileStatic:
        ts = self.layer.tile_static_by_id.get(id(tile))
        if ts is not None:
            return ts
        return BaseMmaStrategy._register_tile_static(self.problem, self.layer, tile, cache_id=cache_id)

    def get_hw_specs(self, mma_type: str, compute_to_bw_scale: float) -> tuple[float, float, float, float]:
        key = (mma_type, compute_to_bw_scale)
        specs = self.layer.hw_specs.get(key)
        if specs is None:
            specs = BaseMmaStrategy._device_hw_specs(self.problem, mma_type, compute_to_bw_scale)
            self.layer.hw_specs[key] = specs
        return specs

    def get_moe_profile(self, bm: int) -> MoeRowProfile:
        profile = self.moe_profiles.get(bm)
        if profile is None:
            distributions = get_moe_distributions(self.problem.expert_probability_cv)
            profile = analyze_moe_rows(self.shape_m, self.layer.num_experts, bm, distributions)
            self.moe_profiles[bm] = profile
        return profile

    def get_tile_geometry(self, ts: _TileStatic) -> tuple[int, int, int]:
        key = (ts.bm, ts.n_groups, ts.mc_b, ts.cluster_size, ts.grid)
        geom = self.dense_geom.get(key)
        if geom is None:
            if self.layer.is_moe:
                profile = self.get_moe_profile(ts.bm)
                m_groups = max(1, math.ceil(profile.expected_m_blocks))
            else:
                denom = ts.bm * ts.mc_b
                m_groups = (self.shape_m + denom - 1) // denom
            tiles = m_groups * ts.n_groups * ts.cluster_size
            grid = ts.grid if ts.grid > 1 else 1
            waves = (tiles + grid - 1) // grid
            geom = (tiles, ts.grid, waves)
            self.dense_geom[key] = geom
        return geom

    def get_moe_schedule(self, ts: _TileStatic) -> tuple[float, float, float, float, float]:
        key = (ts.bm, ts.n_groups, ts.k_iters, ts.grid, ts.cluster_size, ts.merge_mode, ts.sk_block_alignment)
        sched = self.moe_sched.get(key)
        if sched is None:
            sched = BaseMmaStrategy._simulate_moe_schedule_work_cached(
                self.shape_m,
                self.layer.num_experts,
                ts.bm,
                self.problem.expert_probability_cv,
                ts.n_groups,
                ts.k_iters,
                ts.grid,
                ts.cluster_size,
                ts.merge_mode,
                ts.sk_block_alignment,
            )
            self.moe_sched[key] = sched
        return sched

    def get_dense_stream_k(self, ts: _TileStatic, tiles: int) -> tuple[float, float, float]:
        key = (tiles, ts.grid, ts.k_iters, ts.cluster_size, ts.merge_mode, ts.sk_block_alignment)
        res = self.dense_sk.get(key)
        if res is None:
            res = BaseMmaStrategy._simulate_stream_k(
                tiles=tiles,
                grid=ts.grid,
                k_iters=ts.k_iters,
                cluster_size=ts.cluster_size,
                merge_mode=ts.merge_mode,
                block_alignment=ts.sk_block_alignment,
            )
            self.dense_sk[key] = res
        return res

    def effective_ctas(self, cfg: dict[str, Any], ts: _TileStatic) -> int:
        if cfg["use_stream_k"]:
            return ts.ctas
        tiles = self.get_tile_geometry(ts)[0]
        max_useful_ctas = max(1, math.ceil(tiles / max(1, ts.single_cta_grid)))
        return min(ts.ctas, max_useful_ctas)

    def config_key(self, cfg: dict[str, Any]) -> tuple:
        ts = self.layer.tile_static_by_id.get(id(cfg))
        if ts is not None:
            return (ts.base_key, bool(cfg["use_stream_k"]))
        return BaseMmaStrategy._config_key(cfg)


class BaseMmaStrategy(Strategy):
    """Shared scheduling, geometry, L2 raster/evict, and resource helpers for Dense MMA strategies."""

    backend: ClassVar[MmaType] = MmaType.MMA
    architectures: ClassVar[tuple[int, ...]] = ()
    max_candidates: ClassVar[int] = 16
    evict_l2_ratio: ClassVar[float] = 0.0
    guard_dp_sm_saturated: ClassVar[bool] = False
    update_unroll_on_schedule: ClassVar[bool] = False

    @staticmethod
    def _is_h20_device(device: DeviceProfile) -> bool:
        upper_name = device.name.upper()
        return "H20" in upper_name and "H200" not in upper_name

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
    def _has_supported_f16_accum(problem: TuningProblem) -> bool:
        if not problem.use_f16_accum:
            return True
        layer = problem.layer_config
        if layer.a_dtype == dtypes.float16:
            return True
        if layer.a_dtype == dtypes.float8e4m3:
            has_valid_b = layer.b_dtype.is_integer_type or layer.b_dtype.exponent_bits <= 4
            return layer.c_dtype == dtypes.float16 and has_valid_b
        return False

    @staticmethod
    def _get_cluster_dims(config: dict[str, Any]) -> tuple[int, int, int]:
        cta_group = config.get("umma_cta_group_size", 1)
        multi_cast_a = config.get("multi_cast_size_a", 1) * cta_group
        multi_cast_b = config.get("multi_cast_size_b", 1)
        return multi_cast_a, multi_cast_b, multi_cast_a * multi_cast_b

    @staticmethod
    def _is_supported_fp_int_weight(problem: TuningProblem) -> bool:
        """Mirror HummingKernel.check_dtype() for floating-point A x unsigned-int B."""
        layer = problem.layer_config
        a_dtype, b_dtype = layer.a_dtype, layer.b_dtype
        if not (a_dtype.is_floating_point_type and b_dtype.is_integer_type):
            return True
        if b_dtype.is_signed or b_dtype.num_bits >= a_dtype.num_bits:
            return False
        mma_b = get_mma_b_dtype(a_dtype, b_dtype, layer.has_zero_point, problem.device.sm_version)
        max_bits = mma_b.mantissa_bits + (1 if layer.has_zero_point else 2)
        return b_dtype.num_bits <= max_bits

    @staticmethod
    def _is_moe(problem: TuningProblem) -> bool:
        return problem.gemm_type != GemmType.DENSE and bool(problem.layer_config.num_experts)

    @staticmethod
    def _moe_tpe(problem: TuningProblem) -> float:
        return problem.shape_m / max(1, problem.layer_config.num_experts)

    @staticmethod
    def _min_block_m(problem: TuningProblem) -> int:
        layer = problem.layer_config
        is_fp_low_bit = layer.a_dtype.is_floating_point_type and layer.a_dtype.num_bits < 16
        is_sm12x_mxmma = problem.device.sm_version // 10 == 12 and layer.mxmma_supported
        return 16 if (is_sm12x_mxmma or is_fp_low_bit) else 8

    @staticmethod
    def _is_bw_starved(device: DeviceProfile) -> bool:
        return (
            device.num_sms is not None
            and device.memory_bandwidth_gbps > 0.0
            and (device.memory_bandwidth_gbps / device.num_sms) < 7.0
        )

    @staticmethod
    def _valid_block_ns(
        problem: TuningProblem,
        candidates: tuple[int, ...] = (256, 128, 64),
        *,
        max_n_pad: float = 1.15,
    ) -> list[int]:
        shape_n = problem.layer_config.shape_n
        eff_n = max(1, shape_n - problem.layer_config.pad_shape_n)
        valid: list[int] = []
        for bn in candidates:
            if shape_n % bn == 0:
                valid.append(bn)
            elif max_n_pad > 1.0 and eff_n >= bn:
                n_pad = (math.ceil(eff_n / bn) * bn) / eff_n
                if n_pad <= max_n_pad:
                    valid.append(bn)
        return valid

    def _estimate_tiles(
        self, problem: TuningProblem, bm: int, bn: int, *, eval_ctx: _ProblemEvalContext | None = None
    ) -> int:
        layer = problem.layer_config
        eff_n = max(1, layer.shape_n - layer.pad_shape_n)
        n_tiles = max(1, math.ceil(eff_n / bn))
        if self._is_moe(problem):
            if eval_ctx is not None:
                m_tiles = max(1, math.ceil(eval_ctx.get_moe_profile(bm).expected_m_blocks))
            else:
                m_tiles = max(1, math.ceil(self._moe_profile(problem, bm).expected_m_blocks))
        else:
            m_tiles = max(1, math.ceil(problem.shape_m / bm))
        return m_tiles * n_tiles

    @staticmethod
    def _moe_profile(problem: TuningProblem, block_m: int) -> MoeRowProfile:
        distributions = get_moe_distributions(problem.expert_probability_cv)
        return analyze_moe_rows(problem.shape_m, problem.layer_config.num_experts, block_m, distributions)

    def _is_supported_device_match(self, problem: TuningProblem) -> bool:
        layer, device = problem.layer_config, problem.device
        has_device = (
            device.sm_version == layer.sm_version
            and self._matches_device(device)
            and not device.is_ppu
            and bool(device.num_sms)
        )
        has_dense = problem.gemm_type == GemmType.DENSE and not layer.num_experts
        has_moe = self._is_moe(problem)
        return has_device and (has_dense or has_moe)

    @staticmethod
    def _can_use_tma_as(problem: TuningProblem, block_m: int) -> bool:
        is_indexed = problem.gemm_type == GemmType.INDEXED
        exceeds_masked_rows = problem.gemm_type != GemmType.DENSE and block_m + 4 > 256
        return not is_indexed and bool(problem.use_m_major_input_scale) and not exceeds_masked_rows

    @staticmethod
    def _uses_forbidden_indexed_tma(problem: TuningProblem, config: dict[str, Any]) -> bool:
        if problem.gemm_type != GemmType.INDEXED:
            return False
        return (
            bool(config.get("use_tma_a", config.get("use_tma", False)))
            or bool(config.get("use_tma_c", False))
            or bool(config.get("use_tma_as", False))
        )

    def _default_evict_weights(self, problem: TuningProblem, rows: int) -> bool:
        if self._is_moe(problem):
            if problem.device.sm_version < 80:
                return False
            tpe_ratio = self._moe_tpe(problem) / max(1, rows)
            if tpe_ratio <= 0.60:
                return True
            if tpe_ratio > 1.25:
                return False
            l2_bytes = problem.device.l2_cache_size or 0
            if not l2_bytes:
                return True
            layer = problem.layer_config
            shape_n = layer.shape_n - layer.pad_shape_n
            shape_k = layer.shape_k - layer.pad_shape_k
            profile = self._moe_profile(problem, rows)
            expert_weight_bytes = shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
            active_weight_bytes = profile.expected_active_experts * expert_weight_bytes
            return active_weight_bytes > 0.65 * l2_bytes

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

    @classmethod
    def _can_flip_evict_weights(
        cls,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        m_tiles: int,
        max_m_tiles: int = 4,
        cluster_size: int = 1,
        allow_disable_dense: bool = True,
    ) -> bool:
        if cluster_size != 1:
            return False
        if cls._is_moe(problem):
            bm = config["block_shape"][0]
            tpe_ratio = cls._moe_tpe(problem) / max(1, bm)
            return tpe_ratio <= 1.80 or bool(config["evict_weights_first"])
        if not allow_disable_dense and bool(config["evict_weights_first"]):
            return False
        if m_tiles > max_m_tiles:
            return False
        layer, device = problem.layer_config, problem.device
        l2_bytes = device.l2_cache_size or 0
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        weight_bytes = shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
        return not l2_bytes or weight_bytes > 0.15 * l2_bytes or bool(config["evict_weights_first"])

    @classmethod
    def _fits_multicast_config(
        cls,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        allow_multicast: bool = True,
    ) -> bool:
        device = problem.device
        assert device.num_sms is not None
        block_m = config["block_shape"][0]
        multi_cast_a = config.get("multi_cast_size_a", 1)
        multi_cast_b = config.get("multi_cast_size_b", 1)
        if multi_cast_a > 1 and multi_cast_b > 1:
            return False
        if (multi_cast_a > 1 or multi_cast_b > 1) and (not allow_multicast or cls._is_moe(problem)):
            return False

        is_ws_tma = bool(config.get("use_warp_spec", False)) and bool(config.get("use_tma", False))
        if multi_cast_a > 1:
            is_valid_mc_a = is_ws_tma and device.num_sms >= multi_cast_a
            if not is_valid_mc_a:
                return False
        if multi_cast_b > 1:
            is_valid_mc_b = (
                is_ws_tma
                and math.ceil(problem.shape_m / block_m) >= multi_cast_b
                and device.num_sms >= multi_cast_b
            )
            if not is_valid_mc_b:
                return False
        return True

    def _append_scheduled_tile(
        self,
        problem: TuningProblem,
        tile: dict[str, Any] | None,
        pool: list[dict[str, Any]],
        seen_keys: set[tuple],
        *,
        schedules: Iterable[bool] | None = None,
        eval_ctx: _ProblemEvalContext | None = None,
    ) -> None:
        if tile is None:
            return
        if eval_ctx is None:
            eval_ctx = self._make_eval_context(problem)
        ts = eval_ctx.get_tile_static(tile, cache_id=True)
        active_schedules = (
            self._get_schedules(problem, tile, eval_ctx=eval_ctx, tile_static=ts)
            if schedules is None
            else schedules
        )
        # Transposed MMA (m16n8 -> M=8) halves TC work per CTA, so bm=8 at M>8 only
        # helps SM-underfilled DP; under Stream-K or SM-saturated DP it only doubles B traffic.
        is_dense_bm8_over_m8 = not eval_ctx.layer.is_moe and problem.shape_m > 8 and ts.bm == 8
        is_n_saturated = ts.n_groups * ts.cluster_size >= max(1, ts.single_cta_grid)
        tiles = eval_ctx.get_tile_geometry(ts)[0]
        max_useful_dp_ctas = max(1, math.ceil(tiles / max(1, ts.single_cta_grid)))
        for use_stream_k in active_schedules:
            if is_dense_bm8_over_m8 and (use_stream_k or is_n_saturated):
                continue
            if not use_stream_k and ts.ctas > max_useful_dp_ctas:
                continue
            key = (ts.base_key, use_stream_k)
            if key not in seen_keys:
                seen_keys.add(key)
                pool.append(ts.template_sk if use_stream_k else ts.template_dp)

    def _finalize_proposed_configs(
        self, problem: TuningProblem, configs: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Materialize M-dependent schedule and eviction fields for the selected top-K configs."""
        finalized: list[dict[str, Any]] = []
        for cfg in configs:
            _, _, cluster_size = self._get_cluster_dims(cfg)
            evict_weights = (
                False if cluster_size > 1 else self._default_evict_weights(problem, cfg["block_shape"][0])
            )
            finalized.append(
                self._apply_schedule(
                    problem,
                    cfg | {"evict_weights_first": evict_weights},
                    bool(cfg["use_stream_k"]),
                )
            )
        return finalized

    @staticmethod
    def _normalize_mma_type(raw: Any) -> str:
        if isinstance(raw, MmaType):
            return raw.value
        return str(raw)

    @classmethod
    def _tile_base_key(cls, config: dict[str, Any]) -> tuple:
        num_stages = config["num_stages"]
        producer_unroll = config.get("producer_stage_unroll")
        consumer_unroll = config.get("consumer_stage_unroll")
        return (
            cls._normalize_mma_type(config.get("mma_type", "mma")),
            config["block_shape"],
            config["warp_shape"],
            config["num_ctas_per_sm"],
            num_stages,
            num_stages if producer_unroll is None else producer_unroll,
            num_stages if consumer_unroll is None else consumer_unroll,
            config["output_chunk_rows"],
            config.get("use_tma", False),
            config.get("use_tma_a", config.get("use_tma", False)),
            config.get("use_tma_as", False),
            config.get("use_tma_c", False),
            config.get("use_warp_spec", False),
            config.get("producer_registers") or 0,
            config.get("smem_reuse_mode", "none"),
            config.get("multi_cast_size_a", 1),
            config.get("multi_cast_size_b", 1),
            config.get("wgmma_split_issue_wait", False),
            config.get("wgmma_use_late_as", False),
            config.get("umma_cta_group_size", 1),
            config.get("umma_num_dequant_warpgroups", 1),
            config.get("umma_split_async_loads", False),
        )

    @classmethod
    def _register_tile_static(
        cls,
        problem: TuningProblem,
        lctx: _LayerEvalCache,
        template: dict[str, Any],
        *,
        cache_id: bool = False,
    ) -> _TileStatic:
        base_key = cls._tile_base_key(template)
        existing = lctx.tile_static_by_key.get(base_key)
        if existing is not None:
            if cache_id:
                lctx.tile_static_by_id[id(template)] = existing
            return existing

        bm, bn, bk = template["block_shape"]
        wm, wn, wk = template["warp_shape"]
        ctas = template["num_ctas_per_sm"]
        stages = template["num_stages"]
        mma_type = cls._normalize_mma_type(template.get("mma_type", "mma"))
        use_ws = bool(template.get("use_warp_spec", False))
        use_tma = bool(template.get("use_tma", False))
        use_tma_c = bool(template.get("use_tma_c", False))
        mc_a, mc_b, cluster_size = cls._get_cluster_dims(template)
        n_groups = math.ceil(lctx.shape_n / (bn * mc_a))
        n_tiles = math.ceil(lctx.shape_n / bn)
        k_iters = math.ceil(lctx.shape_k / bk)
        grid = ((lctx.num_sms * ctas) // cluster_size) * cluster_size
        single_cta_grid = (lctx.num_sms // cluster_size) * cluster_size
        sk_align = cls._stream_k_block_alignment(problem, bk)
        sm = lctx.sm_version
        merge_mode = 1 if (sm == 89 and not use_tma_c) else (2 if (100 <= sm < 110 and use_tma_c) else 0)
        a_share = 0.55 if mc_a > 1 else 1.0
        b_share = 0.58 if mc_b > 1 else 1.0
        b_bytes_cta = bn * bk * (lctx.weight_bits / 8.0) * b_share
        a_bytes_cta = float(bm) * bk * ((lctx.a_bits + lctx.a_scale_bits) / 8.0) * a_share
        c_tile_bytes = bm * bn * lctx.c_bytes
        warps_m = bm // wm
        warps_k = bk // wk
        math_warps = warps_m * (bn // wn) * warps_k
        spill_no_partial = cls._mma_spill_excess(problem, template, has_partial=False)
        spill_partial = cls._mma_spill_excess(problem, template, has_partial=True)
        template_dp = template | {"use_stream_k": False}
        template_sk = template | {"use_stream_k": True}
        ts = _TileStatic(
            base_key=base_key,
            template_dp=template_dp,
            template_sk=template_sk,
            bm=bm,
            bn=bn,
            bk=bk,
            wm=wm,
            wn=wn,
            wk=wk,
            ctas=ctas,
            stages=stages,
            mma_type=mma_type,
            use_ws=use_ws,
            use_tma=use_tma,
            use_tma_c=use_tma_c,
            mc_a=mc_a,
            mc_b=mc_b,
            cluster_size=cluster_size,
            n_groups=n_groups,
            n_tiles=n_tiles,
            k_iters=k_iters,
            grid=grid,
            single_cta_grid=single_cta_grid,
            sk_block_alignment=sk_align,
            merge_mode=merge_mode,
            b_bytes_cta=b_bytes_cta,
            a_bytes_cta=a_bytes_cta,
            c_tile_bytes=c_tile_bytes,
            warps_m=warps_m,
            warps_k=warps_k,
            math_warps=math_warps,
            spill_no_partial=spill_no_partial,
            spill_partial=spill_partial,
        )
        lctx.tile_static_by_key[base_key] = ts
        if cache_id:
            lctx.tile_static_by_id[id(template)] = ts
        lctx.tile_static_by_id[id(template_dp)] = ts
        lctx.tile_static_by_id[id(template_sk)] = ts
        return ts

    @staticmethod
    @lru_cache(maxsize=64)
    def _layer_eval_cache_for_key(
        strategy_cls: type,
        layer: LayerConfig,
        device: DeviceProfile,
        gemm_type: GemmType,
        use_f16_accum: bool,
        use_batch_invariant: bool,
        use_m_major_input_scale: bool,
    ) -> _LayerEvalCache:
        del strategy_cls, use_batch_invariant, use_m_major_input_scale
        assert device.num_sms is not None
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        a_bits = layer.a_dtype.num_bits
        b_bits = layer.b_dtype.num_bits
        c_bytes = layer.c_dtype.num_bits / 8.0
        k_scale = 16 // a_bits
        is_moe = gemm_type != GemmType.DENSE and bool(layer.num_experts)
        scale_bits = (
            layer.bs_dtype.num_bits / layer.weight_scale_group_size
            if layer.is_group_weight_scale and layer.weight_scale_group_size > 0
            else 0.0
        )
        zp_bits = (
            b_bits / layer.weight_scale_group_size
            if layer.has_zero_point and layer.is_group_weight_scale and layer.weight_scale_group_size > 0
            else 0.0
        )
        weight_bits = b_bits + scale_bits + zp_bits
        a_scale_bits = (
            layer.as_dtype.num_bits / layer.input_scale_group_size
            if layer.is_group_input_scale and layer.input_scale_group_size > 0
            else 0.0
        )
        l2_bytes = device.l2_cache_size or 0
        weight_bytes = shape_n * shape_k * (weight_bits / 8.0)
        dense_b_l2_miss = (
            min(1.0, max(0.05, (weight_bytes / l2_bytes - 0.45) / 0.50)) if l2_bytes > 0 else 1.0
        )
        dequant_ops = BaseMmaStrategy._estimate_dequant_ops_cached(layer, is_moe)
        return _LayerEvalCache(
            shape_n=shape_n,
            shape_k=shape_k,
            effective_k=shape_k // k_scale,
            k_scale=k_scale,
            a_bits=a_bits,
            b_bits=b_bits,
            c_bytes=c_bytes,
            is_moe=is_moe,
            is_a4=layer.a_dtype.num_bits == 4,
            num_experts=layer.num_experts,
            num_sms=device.num_sms,
            sm_version=device.sm_version,
            l2_bytes=l2_bytes,
            weight_bits=weight_bits,
            a_scale_bits=a_scale_bits,
            weight_bytes=weight_bytes,
            dense_b_l2_miss=dense_b_l2_miss,
            dequant_ops=dequant_ops,
        )

    def _get_layer_eval_cache(self, problem: TuningProblem) -> _LayerEvalCache:
        return self._layer_eval_cache_for_key(
            type(self),
            problem.layer_config,
            problem.device,
            problem.gemm_type,
            problem.use_f16_accum,
            problem.use_batch_invariant,
            problem.use_m_major_input_scale,
        )

    def _get_layer_tile_cache(self, problem: TuningProblem) -> dict[tuple, dict[str, Any] | None]:
        return self._get_layer_eval_cache(problem).tile_cache

    def _make_eval_context(self, problem: TuningProblem) -> _ProblemEvalContext:
        lctx = self._get_layer_eval_cache(problem)
        a_bytes_total = problem.shape_m * lctx.shape_k * ((lctx.a_bits + lctx.a_scale_bits) / 8.0)
        a_l2_miss = (
            min(1.0, max(0.05, (a_bytes_total / lctx.l2_bytes - 0.35) / 0.50)) if lctx.l2_bytes > 0 else 1.0
        )
        return _ProblemEvalContext(
            problem=problem,
            layer=lctx,
            shape_m=problem.shape_m,
            a_bytes_total=a_bytes_total,
            a_l2_miss=a_l2_miss,
        )

    @staticmethod
    @lru_cache(maxsize=16384)
    def _fits_tuning_resources_cached(
        layer: LayerConfig,
        device: DeviceProfile,
        gemm_type: GemmType,
        use_f16_accum: bool,
        use_batch_invariant: bool,
        use_m_major_input_scale: bool,
        config_items: tuple[tuple[str, Any], ...],
    ) -> bool:
        try:
            tuning = TuningConfig(**dict(config_items))
        except Exception:
            return False
        num_threads = tuning.num_threads
        if tuning.mma_type == MmaType.UMMA:
            dequant_threads = 0 if layer.use_raw_weight else 128 * tuning.umma_num_dequant_warpgroups
            num_threads = 256 + dequant_threads
        exceeds_threads = (
            num_threads > 1024 or num_threads * tuning.num_ctas_per_sm > device.max_threads_per_sm
        )
        if exceeds_threads:
            return False
        if tuning.use_warp_spec and (tuning.num_math_threads % 128 != 0 or not tuning.use_tma):
            return False

        register_error = get_register_budget_error(
            layer,
            tuning,
            use_f16_accum=use_f16_accum,
            registers_per_sm=device.max_registers_per_sm,
        )
        if register_error is not None:
            return False

        compute = ComputeConfig(
            gemm_type=gemm_type,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            use_m_major_input_scale=use_m_major_input_scale,
        )
        shared = estimate_smem_size_config(layer, compute, tuning)
        if shared > device.max_smem_size:
            return False
        if tuning.num_ctas_per_sm == 1:
            return shared <= device.resident_smem_size
        resident = (shared + device.reserved_smem_per_block) * tuning.num_ctas_per_sm
        return resident <= device.resident_smem_size

    def _fits_tuning_resources(self, problem: TuningProblem, config: dict[str, Any]) -> bool:
        config_items = tuple(
            sorted(
                (key, tuple(value) if isinstance(value, list) else value)
                for key, value in config.items()
                if key not in ("num_sms", "use_stream_k", "evict_weights_first")
            )
        )
        return self._fits_tuning_resources_cached(
            problem.layer_config,
            problem.device,
            problem.gemm_type,
            problem.use_f16_accum,
            problem.use_batch_invariant,
            problem.use_m_major_input_scale,
            config_items,
        )

    @staticmethod
    def _is_depth_aligned_to_scales(problem: TuningProblem, depth: int) -> bool:
        layer = problem.layer_config
        for group_size in (layer.weight_scale_group_size, layer.input_scale_group_size):
            if group_size > 0 and group_size % depth != 0 and depth % group_size != 0:
                return False
        return True

    @staticmethod
    def _math_register_budget(problem: TuningProblem, config: dict[str, Any]) -> int:
        """Return available registers per math thread on the target device."""
        device = problem.device
        block_shape = config["block_shape"]
        warp_shape = config["warp_shape"]
        ctas = config["num_ctas_per_sm"]
        num_math_threads = math.prod(block_shape) // math.prod(warp_shape) * 32
        if bool(config.get("use_warp_spec", False)):
            num_threads = num_math_threads + 128
            launch_budget = device.max_registers_per_sm // (num_threads * ctas) // 8 * 8
            producer_registers = config.get("producer_registers")
            if producer_registers is None:
                needs_more_load_registers = (ctas == 1 and problem.layer_config.a_dtype.num_bits != 16) or (
                    num_math_threads > 256
                )
                producer_registers = 40 if needs_more_load_registers else 24
            available_registers = launch_budget * num_threads - producer_registers * 128
            consumer_registers = min(248, available_registers // num_math_threads // 8 * 8)
            if producer_registers > launch_budget or consumer_registers < producer_registers:
                return 0
            return consumer_registers
        total_threads = num_math_threads * ctas
        if total_threads <= 0:
            return 0
        return min(255, (device.max_registers_per_sm // total_threads) // 8 * 8)

    @classmethod
    def _mma_spill_excess(cls, problem: TuningProblem, config: dict[str, Any], *, has_partial: bool) -> int:
        """Estimate per-thread register demand above the SM budget to avoid local-memory spills."""
        layer = problem.layer_config
        warp_m, warp_n, _ = config["warp_shape"]
        accum_div = 64 if problem.use_f16_accum else 32
        accum_regs = (warp_m * warp_n) // accum_div
        if has_partial:
            accum_regs = (accum_regs * 3) // 2
        mma_type = config.get("mma_type", "mma")
        is_native = mma_type == "mxmma" or layer.a_dtype.num_bits == layer.b_dtype.num_bits
        is_int4_a = layer.a_dtype.is_integer_type and layer.a_dtype.num_bits == 4
        is_emulated_i4 = problem.device.sm_version >= 90 and is_int4_a
        # wmma.cuh inner-loops over M (double-buffered A: warp_m/2)
        # while streaming N (single-buffered B: warp_n/4).
        operand_regs = warp_m // 2 + warp_n // 4
        if mma_type == "wgmma":
            is_ws = bool(config.get("use_warp_spec", False))
            if cls._is_moe(problem):
                non_accum = (36 if is_native else 48) + (12 if has_partial else 0) + (8 if not is_ws else 0)
            else:
                non_accum = (36 if is_native else (52 if is_ws else 68)) + (16 if has_partial else 0)
        elif layer.use_block_scaled_mma:
            # Block-scaled MXMMA streams operands at (warp_m + warp_n) // 4 (matching mma.py)
            # plus ~48 regs for block scales and loop state.
            non_accum = (warp_m + warp_n) // 4 + 48
        else:
            non_accum = (
                operand_regs
                + (32 if is_native else 40)
                + (48 if is_emulated_i4 else 0)
                + (16 if has_partial else 0)
            )
        available = cls._math_register_budget(problem, config)
        return max(0, accum_regs + non_accum - available)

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
        n_groups = math.ceil(shape_n / (cols * multi_cast_a))
        if self._is_moe(problem):
            profile = self._moe_profile(problem, rows)
            m_groups = max(1, math.ceil(profile.expected_m_blocks))
            tiles_per_expert = profile.expected_m_blocks / profile.expected_active_experts
            if not l2_bytes or m_groups <= 1 or n_groups <= 1 or tiles_per_expert < 1.25:
                return 1
            bytes_a = layer.a_dtype.num_bits / 8.0
            bytes_b = layer.b_dtype.num_bits / 8.0
            expert_weight_bytes = shape_n * shape_k * bytes_b
            if expert_weight_bytes * profile.expected_active_experts <= 0.20 * l2_bytes:
                return 1
            reserve = min(0.5, 0.12 + 0.28 * bytes_b / bytes_a)
            act_budget = (1.0 - reserve) * l2_bytes
            raw_bound = int(act_budget / (rows * shape_k * bytes_a))
            # Snap MoE raster to a small set of power-of-two buckets to avoid CUBIN proliferation.
            target = max(1, min(raw_bound, math.ceil(tiles_per_expert * 2.0), 32))
            for bucket in (32, 16, 8, 4):
                if target >= bucket:
                    return bucket
            return 1

        m_groups = math.ceil(problem.shape_m / (rows * multi_cast_b))
        if not l2_bytes or m_groups <= 1 or n_groups <= 1:
            return 1

        cluster_size = multi_cast_a * multi_cast_b
        if use_stream_k and m_groups == 2 and m_groups * n_groups * cluster_size <= device.num_sms:
            return 1

        bytes_a = layer.a_dtype.num_bits / 8.0
        bytes_b = layer.b_dtype.num_bits / 8.0
        if shape_n * shape_k * bytes_b <= 0.20 * l2_bytes:
            return 1

        reserve = min(0.5, 0.12 + 0.28 * bytes_b / bytes_a)
        act_budget = (1.0 - reserve) * l2_bytes
        upper_bound = int(act_budget / (rows * multi_cast_b * shape_k * bytes_a))
        # scheduler.cuh clamps kRasterGroupM to m_blocks at runtime, so keep the
        # compile-time template parameter independent of shape_m to avoid
        # compiling a distinct CUBIN for every intermediate M tile count.
        return max(1, min(upper_bound, 4096))

    def _max_useful_dp_ctas(self, problem: TuningProblem, config: dict[str, Any]) -> int:
        eval_ctx = self._make_eval_context(problem)
        ts = eval_ctx.get_tile_static(config)
        tiles = eval_ctx.get_tile_geometry(ts)[0]
        # Keep at least 2 CTAs/SM reachable in refine: __launch_bounds__(threads, 2)
        # and SM80's 4-stage unroll can still beat 1 CTA/SM even when tiles <= num_sms.
        return max(2, math.ceil(tiles / max(1, ts.single_cta_grid)))

    def _can_flip_stream_k_in_refine(self, problem: TuningProblem, config: dict[str, Any]) -> bool:
        if self._disallows_stream_k(problem, config):
            return False
        eval_ctx = self._make_eval_context(problem)
        lctx = eval_ctx.layer
        ts = eval_ctx.get_tile_static(config)
        if ts.k_iters < max(4, 2 * ts.sk_block_alignment):
            return False

        if lctx.is_moe:
            # Empirical 9-GPU law: SK win rate is 0-2% when eff_K <= 256 (or <= 128 for A4).
            min_moe_sk_eff_k = 128 if lctx.is_a4 else 256
            if lctx.shape_k <= 256 or lctx.effective_k <= min_moe_sk_eff_k:
                return False
            if config["use_stream_k"]:
                return True
            exp_dp_waves, _, sk_iters, _, _ = eval_ctx.get_moe_schedule(ts)
            max_sk_waves = 10.0 if lctx.shape_k >= 2048 else 6.0
            return ts.grid > 0 and sk_iters > 0 and exp_dp_waves < max_sk_waves

        tiles, grid, waves = eval_ctx.get_tile_geometry(ts)
        tile_groups = tiles // ts.cluster_size
        cta_groups = grid // ts.cluster_size
        if cta_groups <= 0 or tile_groups % cta_groups == 0:
            return False
        if config["use_stream_k"]:
            return True
        min_sk_k = 512 if lctx.is_a4 else 1024
        max_sk_waves = 8 if ((lctx.is_a4 and ts.k_iters >= 16) or lctx.effective_k >= 2048) else 5
        rem_groups = tile_groups % cta_groups
        has_underhalf_tail = lctx.effective_k >= 2048 and waves <= 24 and rem_groups * 2 < cta_groups
        if not (lctx.effective_k >= min_sk_k and (waves < max_sk_waves or has_underhalf_tail)):
            return False
        eff_sk_work, sk_iters, _ = eval_ctx.get_dense_stream_k(ts, tiles)
        return sk_iters > 0 and eff_sk_work < waves * ts.k_iters

    def _iter_refine_rasters(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        m_groups: int,
        n_groups: int,
        multi_cast_a: int = 1,
        multi_cast_b: int = 1,
        max_dense_raster: int | None = None,
        allow_dense_raster_one: bool = True,
        allowed_moe_rasters: tuple[int, ...] | None = None,
    ) -> tuple[int, ...]:
        layer, device = problem.layer_config, problem.device
        block_m, block_n, _ = config["block_shape"]
        if self._is_moe(problem):
            profile = self._moe_profile(problem, block_m)
            m_groups = max(1, math.ceil(profile.expected_m_blocks))
            if m_groups <= 1 or n_groups <= 1:
                return ()
            current_raster = config.get("raster_group_m", 1)
            tiles_per_expert = profile.expected_m_blocks / profile.expected_active_experts
            if tiles_per_expert >= 1.4:
                raw_moe = (1, 4, 8, 16, 32)
            elif m_groups >= 16 and n_groups >= 4:
                raw_moe = (1, 8, 16) if current_raster > 1 else (8,)
            else:
                raw_moe = (1,) if current_raster > 1 else ()
            return tuple(
                r
                for r in raw_moe
                if r != current_raster
                and r <= max(4, m_groups)
                and (allowed_moe_rasters is None or r in allowed_moe_rasters)
            )

        if m_groups <= 1 or n_groups <= 1:
            return ()
        current_raster = config.get("raster_group_m", 1)
        l2_bytes = device.l2_cache_size or 0
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        weight_bytes = shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
        if l2_bytes and weight_bytes <= 0.20 * l2_bytes and current_raster <= 1:
            return ()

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
        seen_effective = {min(current_raster, m_groups)}
        selected: list[int] = []
        for raster in dict.fromkeys(raw):
            if raster < 1 or raster == current_raster:
                continue
            if not allow_dense_raster_one and raster == 1:
                continue
            if max_dense_raster is not None and raster > max_dense_raster:
                continue
            effective = min(raster, m_groups)
            if effective in seen_effective:
                continue
            seen_effective.add(effective)
            selected.append(raster)
        return tuple(selected)

    def _refine_sk_and_stages(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        level: int,
        validate: Any,
        max_dp_ctas: int,
        stage_cap: int,
        k_iters: int,
        moe_stage_deltas: tuple[int, ...] = (),
    ) -> Iterator[dict[str, Any]]:
        is_moe = self._is_moe(problem)
        can_flip_sk = (
            (not is_moe or config["use_stream_k"] or level >= 2)
            and not problem.use_batch_invariant
            and self._can_flip_stream_k_in_refine(problem, config)
        )
        if can_flip_sk:
            next_sk = not config["use_stream_k"]
            flip_base = config
            if not is_moe and not next_sk and config["num_ctas_per_sm"] > max_dp_ctas:
                flip_base = config | {"num_ctas_per_sm": max_dp_ctas}
            flipped = validate(self._apply_schedule(problem, flip_base, next_sk))
            if flipped is not None:
                yield flipped

        max_stages = min(stage_cap, max(2, k_iters))
        if level >= 2:
            stage_list = [s for s in range(2, max_stages + 1) if s != config["num_stages"]]
        else:
            deltas = moe_stage_deltas if is_moe else (1, -1)
            stage_list = [
                config["num_stages"] + d for d in deltas if 2 <= config["num_stages"] + d <= max_stages
            ]
        for next_stages in stage_list:
            staged = validate(self._with_num_stages(problem, config, next_stages))
            if staged is not None:
                yield staged

    def _refine_evict_and_raster(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        level: int,
        validate: Any,
        m_tiles: int,
        n_tiles: int,
        m_groups: int | None = None,
        n_groups: int | None = None,
        cluster_size: int = 1,
        multi_cast_a: int = 1,
        multi_cast_b: int = 1,
        allow_moe_evict: bool = True,
        allow_disable_dense: bool | None = None,
        allow_dense_raster_one: bool = False,
        allowed_moe_rasters: tuple[int, ...] = (1, 4, 8),
    ) -> Iterator[dict[str, Any]]:
        is_moe = self._is_moe(problem)
        if level >= 2:
            can_evict = (allow_moe_evict or not is_moe) and self._can_flip_evict_weights(
                problem,
                config,
                m_tiles=m_tiles,
                max_m_tiles=4,
                cluster_size=cluster_size,
                allow_disable_dense=allow_moe_evict if allow_disable_dense is None else allow_disable_dense,
            )
            if can_evict:
                evicted = validate(config | {"evict_weights_first": not config["evict_weights_first"]})
                if evicted is not None:
                    yield evicted

            for raster in self._iter_refine_rasters(
                problem,
                config,
                m_groups=m_tiles if m_groups is None else m_groups,
                n_groups=n_tiles if n_groups is None else n_groups,
                multi_cast_a=multi_cast_a,
                multi_cast_b=multi_cast_b,
                max_dense_raster=8,
                allow_dense_raster_one=allow_dense_raster_one,
                allowed_moe_rasters=allowed_moe_rasters,
            ):
                raster_cfg = validate(config | {"raster_group_m": raster})
                if raster_cfg is not None:
                    yield raster_cfg
        elif config.get("raster_group_m", 1) > 1:
            raster_fallback = validate(config | {"raster_group_m": 1})
            if raster_fallback is not None:
                yield raster_fallback

    def _stage_unroll_for_config(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        num_stages: int,
        use_stream_k: bool,
    ) -> tuple[int, int] | None:
        return None

    def _with_num_stages(
        self, problem: TuningProblem, config: dict[str, Any], num_stages: int
    ) -> dict[str, Any]:
        unroll = self._stage_unroll_for_config(
            problem,
            config,
            num_stages=num_stages,
            use_stream_k=bool(config["use_stream_k"]),
        )
        if unroll is None:
            return config | {"num_stages": num_stages}
        return config | {
            "num_stages": num_stages,
            "producer_stage_unroll": unroll[0],
            "consumer_stage_unroll": unroll[1],
        }

    def _apply_schedule(
        self, problem: TuningProblem, config: dict[str, Any], use_stream_k: bool
    ) -> dict[str, Any]:
        # Leave num_sms=0 so the C++ launcher resolves device SM count at runtime and
        # clamps data-parallel CTAs to the active tile count for each M without splitting intervals.
        updates: dict[str, Any] = {"use_stream_k": use_stream_k, "num_sms": 0}
        if config.get("raster_group_m") is None:
            multi_cast_a, multi_cast_b, _ = self._get_cluster_dims(config)
            rows, cols, _ = config["block_shape"]
            raster = self._get_raster_group(
                problem,
                rows,
                cols,
                use_stream_k=use_stream_k,
                multi_cast_a=multi_cast_a,
                multi_cast_b=multi_cast_b,
            )
            updates["raster_group_m"] = raster
            result = config | updates
            if self._is_moe(problem) and raster > 1 and not self._fits_tuning_resources(problem, result):
                result = result | {"raster_group_m": 1}
        else:
            result = config | updates

        if self.update_unroll_on_schedule:
            return self._with_num_stages(problem, result, result["num_stages"])
        return result

    def _disallows_stream_k(self, problem: TuningProblem, config: dict[str, Any]) -> bool:
        return problem.use_batch_invariant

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
        min_group = min(scale_groups)
        min_block_k = 512 // layer.a_dtype.num_bits
        if min_group < min_block_k:
            return block_k == min_block_k
        if min_group <= 4 * min_block_k:
            return block_k >= min_group and block_k % min_group == 0
        return block_k == min_block_k

    @staticmethod
    def _device_hw_specs(
        problem: TuningProblem,
        mma_type: str,
        compute_to_bw_scale: float,
    ) -> tuple[float, float, float, float]:
        a_dtype = problem.layer_config.a_dtype
        a_bits = a_dtype.num_bits
        a_is_fp = a_dtype.is_floating_point_type
        a_is_int = a_dtype.is_integer_type
        use_f16_accum = problem.use_f16_accum
        device = problem.device
        assert device.num_sms is not None
        sm = device.sm_version
        num_sms = device.num_sms
        memory_bandwidth_gbps = device.memory_bandwidth_gbps
        sm_clock_khz = device.sm_clock_khz
        if sm >= 120:
            # SM120 / SM121 run FP16/BF16/FP8 FP32-accum at half rate; FP4 MXMMA runs full rate.
            is_half_rate = a_is_fp and a_bits >= 8 and not use_f16_accum
            tc_base = 256.0 if is_half_rate else 512.0
        elif sm >= 100:
            tc_base = 4096.0 if mma_type == "umma" else 1024.0
        elif sm == 90:
            tc_base = (2048.0 if mma_type == "wgmma" else 1024.0) / max(1.0, compute_to_bw_scale)
        elif sm in (80, 87):
            tc_base = 1024.0
        else:
            # SM75 / SM86 / SM89 run float FP32-accum at half rate vs integer / FP16-accum.
            is_half_rate = a_is_fp and not use_f16_accum
            tc_base = 256.0 if is_half_rate else 512.0

        tc_dtype_mult = 16.0 / a_bits
        f16_acc_boost = 1.15 if (use_f16_accum and sm == 90) else 1.0
        # Hopper / Blackwell dropped native INT4 Tensor Cores (ptxas software emulation);
        # SM103 (B300) also runs warp-level INT8 MMA far below tcgen05 UMMA throughput.
        if sm >= 90 and a_is_int and a_bits == 4:
            tc_macs = 100.0
        elif sm == 103 and mma_type != "umma" and a_is_int and a_bits == 8:
            tc_macs = 280.0
        else:
            tc_macs = tc_base * tc_dtype_mult * f16_acc_boost
        # 32-bit SIMD ALU instructions (lop3/prmt/hsub2) unpack 32/a_bits elements per lane.
        alu_ops = 80.0 * (16.0 / a_bits)

        if memory_bandwidth_gbps > 0.0 and sm_clock_khz > 0:
            bw_per_sm = memory_bandwidth_gbps / num_sms
            clock_ghz = sm_clock_khz / 1_000_000.0
            hbm_bw = max(0.5, bw_per_sm / max(0.2, clock_ghz))
        else:
            fallback_bw = {
                75: 5.9,
                80: 13.4,
                86: 6.7,
                87: 12.0,
                89: 3.5,
                90: 26.0 if compute_to_bw_scale > 1.5 else 18.8,
                100: 25.5,
                103: 25.5,
                107: 25.5,
                110: 25.5,
                120: 3.5,
                121: 2.4,
            }
            hbm_bw = fallback_bw.get(sm, 10.0)

        l2_bw = min(64.0, max(32.0, 2.5 * hbm_bw))
        return tc_macs, alu_ops, hbm_bw, l2_bw

    @staticmethod
    @lru_cache(maxsize=2048)
    def _estimate_dequant_ops_cached(layer: LayerConfig, is_moe: bool) -> float:
        a_dtype, b_dtype = layer.a_dtype, layer.b_dtype
        a_bits, b_bits = a_dtype.num_bits, b_dtype.num_bits
        is_native_block_scaled = (
            layer.use_block_scaled_mma
            if not is_moe
            else (
                layer.use_block_scaled_mma
                and layer.mxmma_supported
                and b_dtype.is_floating_point_type
                and b_bits in (4, 6)
            )
        )
        if b_bits >= a_bits or layer.use_raw_weight or is_native_block_scaled:
            return 0.0

        if layer.use_native_dequant:
            # PTX cvt.rn.{f16x2,bf16x2}.{e2m1,e3m2,e2m3,e4m3,e5m2}x2 (FP6 still needs 6-bit unpacking).
            ops = 1.6 if b_bits == 6 else 0.7
        elif layer.use_fused_e8m0_scale:
            # fused_dequant_for_mxfp4: dp4a + 2x/4x prmt + lop3 (+ sign xor for INT8).
            ops = 2.6 if a_dtype.is_integer_type else 1.8
        else:
            # dequant_b3567 (3/5/6/7-bit) requires cross-word bit-stitching via get_quanted_value_group.
            unpack_ops = 0.0 if b_bits in (1, 2, 4, 8) else 1.3
            if b_dtype.is_floating_point_type and a_dtype.is_floating_point_type:
                conv_ops = 1.3
            elif a_dtype.is_integer_type:
                conv_ops = 1.6 if b_dtype.is_floating_point_type else 1.1
            else:
                mantissa_limit = a_dtype.mantissa_bits - (1 if layer.has_zero_point else 0)
                if a_bits == 16 and b_bits <= mantissa_limit:
                    conv_ops = 1.4  # uint_to_f16: lop3 + hsub2
                else:
                    # normalized_uint_to_fp (BF16 W8, FP8 W4A8, etc.): heavier with zero-point.
                    conv_ops = 3.4 if layer.has_zero_point else 2.1
            ops = unpack_ops + conv_ops

        if layer.is_group_weight_scale and not layer.use_fused_e8m0_scale:
            ops += 0.9 if a_bits == 16 else 1.2
            if layer.has_zero_point:
                ops += 0.5
            if 0 < layer.weight_scale_group_size <= 32:
                ops += 0.4
        elif layer.has_zero_point:
            ops += 0.4

        if layer.use_packed_k_layout:
            ops *= 0.80
        return ops

    @staticmethod
    def _stream_k_block_alignment(problem: TuningProblem, block_k: int) -> int:
        """Return Scheduler::kStreamKBlockAlignment (group-scale and block-scaled AS word boundary)."""
        layer = problem.layer_config
        in_group = layer.input_scale_group_size
        max_group = max(in_group, layer.weight_scale_group_size, 1)
        as_blocks = max(1, (4 * in_group) // block_k) if (in_group > 0 and layer.use_block_scaled_mma) else 1
        return max(1, max_group // block_k, as_blocks)

    @staticmethod
    def _simulate_stream_k(
        *,
        tiles: int,
        grid: int,
        k_iters: int,
        cluster_size: int,
        merge_mode: int,
        block_alignment: int,
    ) -> tuple[float, float, float]:
        """Mirror scheduler.cuh Stream-K work: return (eff_k_work, sk_iters, actual_slices)."""
        sk_k_blocks = (
            ((k_iters + block_alignment - 1) // block_alignment) * block_alignment
            if block_alignment > 1
            else k_iters
        )
        tile_groups = tiles // cluster_size
        cta_groups = max(1, grid // cluster_size)

        stream_groups = tile_groups
        if tile_groups > cta_groups:
            stream_groups = tile_groups % cta_groups
            if stream_groups:
                if merge_mode == 1:
                    should_merge = stream_groups * 2 <= cta_groups
                elif merge_mode == 2:
                    should_merge = True
                else:
                    should_merge = stream_groups * 10 <= cta_groups
                if should_merge:
                    stream_groups += cta_groups

        dp_waves = (tile_groups - stream_groups) // cta_groups
        if stream_groups == 0:
            return float(dp_waves * k_iters), 0.0, 1.0

        min_slice = max(min(sk_k_blocks, 2), math.ceil((sk_k_blocks - 1) / (_MAX_SK_SLICES_PER_TILE - 1)))
        sk_iters = max(min_slice, (stream_groups * sk_k_blocks + cta_groups - 1) // cta_groups)
        if block_alignment > 1:
            sk_iters = ((sk_iters + block_alignment - 1) // block_alignment) * block_alignment
        actual_slices = sk_k_blocks / sk_iters if sk_k_blocks > sk_iters else 1.0
        return float(dp_waves * k_iters + sk_iters), float(sk_iters), actual_slices

    @staticmethod
    @lru_cache(maxsize=8192)
    def _simulate_moe_schedule_work_cached(
        shape_m: int,
        num_experts: int,
        block_m: int,
        expert_probability_cv: float,
        n_groups: int,
        k_iters: int,
        grid: int,
        cluster_size: int,
        merge_mode: int,
        block_alignment: int,
    ) -> tuple[float, float, float, float, float]:
        distributions = get_moe_distributions(expert_probability_cv)
        profile = analyze_moe_rows(shape_m, num_experts, block_m, distributions)
        safe_grid = max(1, grid)

        exp_dp_waves = 0.0
        exp_sk_work = 0.0
        exp_sk_iters = 0.0
        exp_slices = 0.0
        exp_tiles = 0.0
        for m_blocks, prob in profile.weighted_m_blocks:
            tiles = max(1, m_blocks) * n_groups * cluster_size
            dp_waves = (tiles + safe_grid - 1) // safe_grid
            sk_work, sk_iters, actual_slices = BaseMmaStrategy._simulate_stream_k(
                tiles=tiles,
                grid=safe_grid,
                k_iters=k_iters,
                cluster_size=cluster_size,
                merge_mode=merge_mode,
                block_alignment=block_alignment,
            )
            exp_dp_waves += prob * dp_waves
            exp_sk_work += prob * sk_work
            exp_sk_iters += prob * sk_iters
            exp_slices += prob * actual_slices
            exp_tiles += prob * tiles
        return exp_dp_waves, exp_sk_work, exp_sk_iters, exp_slices, exp_tiles

    def _score_physical_cycles(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        mma_type: str,
        eff_bm_tc: float,
        warps_m_dequant: int,
        tc_warp_eff: float,
        alu_warp_eff: float,
        mem_warp_eff: float,
        load_eff: float = 1.0,
        dequant_parallel_with_tc: bool = False,
        cta_group_tc_eff: float = 1.0,
        compute_to_bw_scale: float = 1.0,
        mem_lat_clk: float = 420.0,
        loop_overhead_clk: float = 45.0,
        extra_iter_clk: float = 0.0,
        iter_mult: float = 1.0,
        spill_excess: int = 0,
        math_warps: int = 4,
        sk_drain_mult: float = 1.35,
        sk_barrier_clk: float = 320.0,
        cta_slice_div: float = 1.0,
        epilogue_base_clk: float = 180.0,
        cold_fill_mult: float = 0.0,
        eval_ctx: _ProblemEvalContext | None = None,
        tile_static: _TileStatic | None = None,
    ) -> float:
        """Unified SM-clock-cycle Roofline + Dequant-ALU + Stream-K latency estimator."""
        if eval_ctx is None:
            eval_ctx = self._make_eval_context(problem)
        use_sk = bool(config["use_stream_k"])
        lctx = eval_ctx.layer
        ts = eval_ctx.get_tile_static(config) if tile_static is None else tile_static
        bm, bn, bk = ts.bm, ts.bn, ts.bk
        ctas = ts.ctas
        stages = ts.stages
        num_sms = lctx.num_sms
        sm_version = lctx.sm_version
        shape_k = lctx.shape_k
        is_moe = lctx.is_moe
        k_iters = ts.k_iters
        if is_moe:
            exp_dp_waves, exp_sk_work, exp_sk_iters, exp_slices, exp_tiles = eval_ctx.get_moe_schedule(ts)
            waves_f = exp_dp_waves
            tiles_f = exp_tiles
            if use_sk:
                eff_k_work = exp_sk_work
                sk_iters = exp_sk_iters
                actual_slices = exp_slices
            else:
                actual_slices = 1.0
                sk_iters = float(k_iters)
                eff_k_work = exp_dp_waves * k_iters
            active_ctas = ctas if use_sk else min(ctas, max(1, math.ceil(tiles_f / num_sms)))
        else:
            tiles, _, waves = eval_ctx.get_tile_geometry(ts)
            waves_f = float(waves)
            tiles_f = float(tiles)
            if use_sk:
                eff_k_work, sk_iters, actual_slices = eval_ctx.get_dense_stream_k(ts, tiles)
            else:
                actual_slices = 1.0
                sk_iters = float(k_iters)
                eff_k_work = float(waves * k_iters)
            active_ctas = ctas if use_sk else min(ctas, max(1, (tiles + num_sms - 1) // num_sms))
        tc_macs, alu_ops, hbm_bw, l2_bw = eval_ctx.get_hw_specs(mma_type, compute_to_bw_scale)
        dequant_ops = lctx.dequant_ops
        n_tiles = ts.n_tiles
        l2_bytes = lctx.l2_bytes
        weight_bytes = lctx.weight_bytes
        a_bytes_total = eval_ctx.a_bytes_total
        a_l2_miss = eval_ctx.a_l2_miss
        if is_moe:
            profile = eval_ctx.get_moe_profile(bm)
            m_tiles_f = profile.expected_m_blocks
            active_experts = profile.expected_active_experts
            tiles_per_expert = max(1.0, m_tiles_f / active_experts)
            grid_ctas = float(ts.grid if ts.grid > 1 else 1)
            ctas_per_expert = max(1.0, n_tiles * tiles_per_expert)
            concurrent_experts = min(active_experts, max(1.0, grid_ctas / ctas_per_expert))
            total_weight_footprint = concurrent_experts * weight_bytes
            b_l2_miss = (
                min(1.0, max(0.05, (total_weight_footprint / l2_bytes - 0.45) / 0.50))
                if l2_bytes > 0
                else 1.0
            )
            eff_b_miss = (1.0 + (tiles_per_expert - 1.0) * b_l2_miss) / tiles_per_expert
            total_b_hbm = active_experts * weight_bytes * (1.0 + (tiles_per_expert - 1.0) * b_l2_miss)
            has_b_reuse = m_tiles_f / max(1.0, active_experts) >= 2.0
        else:
            m_tiles_f = float((eval_ctx.shape_m + bm - 1) // bm)
            b_l2_miss = lctx.dense_b_l2_miss
            eff_b_miss = (1.0 + (m_tiles_f - 1.0) * b_l2_miss) / max(1.0, m_tiles_f)
            total_b_hbm = weight_bytes * (1.0 + (m_tiles_f - 1.0) * b_l2_miss)
            has_b_reuse = m_tiles_f >= 2
        b_bytes_cta = ts.b_bytes_cta
        a_bytes_cta = ts.a_bytes_cta
        is_ws_or_umma = ts.use_ws or mma_type == "umma"
        c_tile_bytes = ts.c_tile_bytes

        # 1. Tensor Core cycles per K-iteration on one SM.
        t_tc_clk = (active_ctas * eff_bm_tc * bn * bk / tc_macs) * tc_warp_eff * cta_group_tc_eff

        # 2. Weight dequantization CUDA-core ALU cycles (scales with bn*bk, independent of bm).
        # Non-power-of-2 bit-widths (3/5/6/7-bit) straddle 32-bit word boundaries and amortize
        # bit-extraction/unpack overhead better with wider block_n >= 128 and warp_n >= 64.
        non_pow2_dequant_mult = 1.0
        if problem.layer_config.b_dtype.num_bits in (3, 5, 6, 7):
            wn = config["warp_shape"][1]
            if bn < 128:
                non_pow2_dequant_mult *= 1.15
            if wn < 64:
                non_pow2_dequant_mult *= 1.10
        dequant_elems = active_ctas * warps_m_dequant * bn * bk
        t_dequant_clk = (dequant_elems * dequant_ops * non_pow2_dequant_mult) / max(
            1.0, alu_ops * alu_warp_eff
        )

        if dequant_parallel_with_tc:
            t_compute_clk = max(t_tc_clk, t_dequant_clk)
        else:
            t_compute_clk = max(t_tc_clk, t_dequant_clk) + 0.45 * min(t_tc_clk, t_dequant_clk)

        # 3. HBM / L2 / SMEM memory cycles per K-iteration on one SM.
        eff_a_miss = (1.0 + (n_tiles - 1) * a_l2_miss) / max(1, n_tiles)

        # Partial-chip launches gain modest extra per-SM HBM BW up to ~75% SM saturation.
        active_sms = float(num_sms) if use_sk else float(min(num_sms, max(1.0, tiles_f)))
        per_sm_hbm_bw = min(l2_bw, (num_sms * hbm_bw) / max(active_sms, 0.75 * num_sms))

        b_time_per_byte = eff_b_miss / per_sm_hbm_bw + (1.0 - eff_b_miss) / l2_bw
        a_time_per_byte = eff_a_miss / per_sm_hbm_bw + (1.0 - eff_a_miss) / l2_bw
        b_cta_mult = active_ctas * (0.94 if (active_ctas > 1 and has_b_reuse) else 1.0)
        # Non-TMA loaders issue 128-bit (int4) loads across math_warps * 32 threads.
        # Tiny low-bit B tiles (e.g. w1a16/w2a16 bn=64, bk=64) have fewer int4s than
        # load threads, leaving most warps idle and hurting memory-level parallelism.
        b_load_underfill = 1.0
        if not ts.use_tma:
            b_bits = problem.layer_config.b_dtype.num_bits
            b_int4s = (bn * bk * b_bits) / 128.0
            load_threads = float(max(32, math_warps * 32))
            if b_int4s < load_threads:
                b_load_underfill = (load_threads / max(1.0, b_int4s)) ** 0.45
        t_b_clk = b_cta_mult * b_bytes_cta * b_time_per_byte * b_load_underfill
        t_a_clk = active_ctas * a_bytes_cta * a_time_per_byte
        t_smem_clk = active_ctas * (a_bytes_cta + b_bytes_cta) / 128.0
        t_mem_clk = max((t_b_clk + t_a_clk) * load_eff * mem_warp_eff, t_smem_clk)

        # 4. Per-CTA pipeline overlap & latency hiding, register spill, and per-iteration cycles.
        # Plain cp.async (SM80+, non-WS) with stages==2 calls wait_group<0>, serializing load and math;
        # SM75 double buffering and WarpSpec TMA mbarrier overlap 2-stage pipelines cleanly.
        if stages <= 2:
            overlap_loss = 0.0 if sm_version < 80 else (0.12 if is_ws_or_umma else 0.55)
            if is_moe and k_iters <= 1:
                overlap_loss = 0.0
            elif active_ctas >= 2 and (is_moe or sm_version < 90):
                overlap_loss /= active_ctas
        elif stages == 3:
            overlap_loss = 0.0 if sm_version < 80 else (0.04 if is_ws_or_umma else 0.14)
            if active_ctas >= 2 and sm_version < 90:
                overlap_loss /= active_ctas
        else:
            overlap_loss = 0.0
        t_body_clk = max(t_compute_clk, t_mem_clk) + overlap_loss * min(t_compute_clk, t_mem_clk)
        per_cta_body_clk = t_body_clk / active_ctas
        if is_moe and k_iters <= 2:
            stage_stall_clk = 0.0
        elif is_moe and k_iters <= 4 and active_ctas >= 2:
            stage_stall_clk = (
                max(0.0, (mem_lat_clk / active_ctas) - (stages - 1) * per_cta_body_clk) * 0.65 * active_ctas
            )
        else:
            stage_stall_clk = (
                max(0.0, (mem_lat_clk / math.sqrt(active_ctas)) - (stages - 1) * per_cta_body_clk)
                * 0.65
                * active_ctas
            )
        if spill_excess > 0:
            if is_moe and spill_excess <= 16:
                spill_clk = (spill_excess * 128.0 * max(1, math_warps)) / l2_bw + (
                    spill_excess / 16.0
                ) * t_body_clk
            else:
                spill_clk = (spill_excess * 128.0 * max(1, math_warps)) / l2_bw + 3.0 * t_body_clk
        else:
            spill_clk = 0.0
        t_overhead_clk = loop_overhead_clk * active_ctas + stage_stall_clk + spill_clk + extra_iter_clk
        iter_clk = (t_body_clk + t_overhead_clk) * iter_mult

        # 5. Global HBM traffic floor prevents Stream-K from scaling past chip DRAM bandwidth.
        total_a_hbm = a_bytes_total * (1.0 + (n_tiles - 1) * a_l2_miss) / max(1, n_tiles)
        t_hbm_global_clk = (total_b_hbm + total_a_hbm) / (num_sms * hbm_bw)
        main_work_clk = max(eff_k_work * iter_clk, t_hbm_global_clk + eff_k_work * t_overhead_clk)

        # 6. Stream-K pipeline drain + L2 partial-sum fixup & atomic turnstile (same cycle unit).
        if use_sk and sk_iters > 0.0:
            eff_slices = (
                actual_slices
                if active_ctas == 1 or cta_slice_div <= 1.0
                else (1.0 + (actual_slices - 1.0) / cta_slice_div)
            )
            eff_stages = min(float(stages), max(4.0, sk_iters))
            base_iter_clk = iter_clk / active_ctas
            sk_drain_clk = sk_drain_mult * eff_stages * base_iter_clk
            extra_slices = max(0.0, eff_slices - 1.0)
            if extra_slices > 0.0:
                sync_clk = extra_slices * (sk_barrier_clk + 0.5 * mem_lat_clk)
                if ts.use_tma_c:
                    # TMA-C issues parallel hardware L2 reduce-add in c_dtype across slices.
                    fixup_data_clk = (1.0 + 0.25 * extra_slices) * (c_tile_bytes / l2_bw)
                else:
                    fixup_data_clk = extra_slices * (2.0 * c_tile_bytes / l2_bw)
                sk_fixup_clk = sync_clk + fixup_data_clk
            else:
                sk_fixup_clk = 0.0
            if is_moe and (shape_k <= 256 or k_iters < 4):
                sk_drain_clk += 2.0 * mem_lat_clk
        else:
            sk_drain_clk = 0.0
            sk_fixup_clk = 0.0

        # 7. Cold fill, epilogue, and memory-weighted B-reuse tie-breaker.
        cold_fill_clk = cold_fill_mult * (t_b_clk + t_a_clk) / active_ctas
        if is_moe:
            # Each wave pays exposed cold-load latency before the first K-iteration computes;
            # higher CTA residency reduces wave count and hides per-wave fill latency.
            lat_weight = 0.55 if cold_fill_mult == 0.0 else 0.45
            cold_fill_clk += lat_weight * mem_lat_clk / math.sqrt(active_ctas)
        epilogue_waves = max(1.0, tiles_f / max(1.0, float(ts.grid))) if use_sk else waves_f
        epilogue_clk = epilogue_waves * (epilogue_base_clk + c_tile_bytes / l2_bw + cold_fill_clk)
        mem_frac = min(1.0, t_mem_clk / max(1.0, t_body_clk))
        b_amp_clk = 0.14 * mem_frac * (total_b_hbm / (num_sms * hbm_bw))
        return main_work_clk + sk_drain_clk + sk_fixup_clk + epilogue_clk + b_amp_clk

    @classmethod
    def _dynamic_block_m_candidates(
        cls,
        problem: TuningProblem,
        block_n: int,
        *,
        min_bm: int,
        max_bm: int,
        align_fn: Callable[[int], int],
        ctas_options: Iterable[int] = (1,),
        cta_group: int = 1,
        anchors: Iterable[int] = (64, 128, 256),
        clean_steps: tuple[int, ...] = (
            8,
            16,
            24,
            32,
            48,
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
        ),
    ) -> list[int]:
        """Generate dimensionless M-tile candidates from SM-wave, padding, and steady-state geometry."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        n_groups = max(1, math.ceil(shape_n / (block_n * cta_group)))

        candidates: set[int] = set()

        tight_bm = min(max_bm, max(min_bm, align_fn(shape_m)))

        def add_bm(raw_bm: int) -> None:
            clamped = min(max_bm, max(min_bm, align_fn(raw_bm)))
            candidates.add(clamped)

        if cls._is_moe(problem):
            distributions = get_moe_distributions(problem.expert_probability_cv)
            mean_tpe, p75_rows, p95_rows = analyze_moe_row_quantiles(
                shape_m, layer.num_experts, distributions
            )
            # Always include min_bm for sparse decode and skewed-ceiling targets
            # (~1.5x..2.5x tpe / p75 / p95) to avoid the Exact-bm Ceiling Trap.
            add_bm(min_bm)
            for target_rows in (
                math.ceil(mean_tpe),
                math.ceil(mean_tpe * 1.5),
                math.ceil(mean_tpe * 2.2),
                p75_rows,
                p95_rows,
            ):
                add_bm(target_rows)
            # Include clean steps spanning the skewed per-expert row regime up to max_bm.
            upper_bound = min(max_bm, max(min_bm * 2, round_up(p95_rows, 16)))
            for step in clean_steps:
                if min_bm <= step <= upper_bound:
                    add_bm(step)
            # Include wave-balanced bm targets when large tpe / Pure EP enters multi-wave regimes.
            if p95_rows >= 32:
                for ctas in ctas_options:
                    resident_groups = max(1, (device.num_sms // cta_group) * ctas)
                    max_m_tiles_one_wave = max(1, resident_groups // n_groups)
                    ideal_one_wave = math.ceil(shape_m / max_m_tiles_one_wave)
                    if ideal_one_wave <= p95_rows * 2:
                        add_bm(ideal_one_wave)
                for anchor in anchors:
                    if min_bm <= anchor <= max_bm and anchor <= max(p95_rows * 2, 64):
                        add_bm(anchor)
            return sorted(bm for bm in candidates if bm <= tight_bm)

        if shape_m <= min_bm:
            return [min_bm]

        # Tight cover and balanced full-M tile (eliminates padding cliffs on non-divisible M).
        full_m_blocks = math.ceil(shape_m / max_bm)
        add_bm(math.ceil(shape_m / full_m_blocks))
        if shape_m <= max_bm:
            add_bm(shape_m)
            for step in clean_steps:
                if min_bm <= step <= max_bm and step >= shape_m:
                    add_bm(step)
                    break

        # Exact 1-wave and multi-wave SM saturation M-tiles for each target CTA residency.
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
            if ideal_one_wave > max_bm:
                min_waves = max(2, math.ceil((math.ceil(shape_m / max_bm) * n_groups) / resident_groups))
                for target_w in (min_waves, min_waves + 1):
                    max_m_tiles = max(1, (target_w * resident_groups) // n_groups)
                    target_bm = math.ceil(shape_m / max_m_tiles)
                    if min_bm <= target_bm <= max_bm:
                        add_bm(target_bm)
                        for step in clean_steps:
                            if target_bm * 0.75 <= step <= target_bm * 1.25 and min_bm <= step <= max_bm:
                                add_bm(step)

        # Short-K layers cannot rely on Stream-K; retain smaller bm options at large M to reduce tail waves.
        eff_k = max(1, layer.shape_k - layer.pad_shape_k)
        if eff_k <= 1024 and shape_m > max_bm:
            for small_step in (32, 48):
                if min_bm <= small_step <= max_bm:
                    add_bm(small_step)

        # Balanced 2-way / 4-way splits and steady-state anchors.
        if shape_m >= min_bm * 2:
            for divisor in (2, 4):
                split_m = math.ceil(shape_m / (full_m_blocks * divisor))
                if split_m >= min_bm:
                    add_bm(split_m)
        for anchor in anchors:
            if min_bm <= anchor <= max_bm and anchor <= max(shape_m, 64):
                add_bm(anchor)

        return sorted(bm for bm in candidates if bm <= tight_bm)

    def _select_diverse_top_k(
        self,
        scored_configs: list[tuple[float, dict[str, Any]]],
        *,
        regime_key_fn: Callable[[dict[str, Any]], tuple],
        axis_fn: Callable[[dict[str, Any]], object] | None = None,
        top_k: int | None = None,
        diverse_prefix: int = 4,
        axis_ratio_limit: float = 1.35,
        config_key_fn: Callable[[dict[str, Any]], tuple] | None = None,
    ) -> list[dict[str, Any]]:
        """Select lowest-cost configs while keeping key paradigm diversity inside the racing prefix."""
        if not scored_configs:
            return []
        limit = self.max_candidates if top_k is None else top_k
        ranked = sorted(scored_configs, key=lambda item: item[0])
        key_fn = self._config_key if config_key_fn is None else config_key_fn

        selected: list[dict[str, Any]] = []
        selected_keys: set[tuple] = set()
        used_regimes: set[tuple] = set()

        def try_add(cfg: dict[str, Any], *, track_regime: bool = True) -> bool:
            cfg_key = key_fn(cfg)
            if cfg_key in selected_keys:
                return False
            selected_keys.add(cfg_key)
            selected.append(cfg)
            if track_regime:
                used_regimes.add(regime_key_fn(cfg))
            return True

        def get_diversity_tags(cfg: dict[str, Any]) -> tuple[tuple[str, object, float], ...]:
            bm, bn, bk = cfg["block_shape"]
            mode = "warp_spec" if cfg.get("use_warp_spec") else ("tma" if cfg.get("use_tma") else "plain")
            is_multi = cfg["num_ctas_per_sm"] > 1 or cfg.get("umma_cta_group_size", 1) > 1
            tags: list[tuple[str, object, float]] = [
                ("sk", bool(cfg["use_stream_k"]), 0.11),
                ("bk", bk, 0.11),
                ("cta", is_multi, 0.09),
                ("mode", mode, 0.07),
                ("bn", bn, 0.06),
                ("bm", bm, 0.05),
            ]
            if axis_fn is not None:
                tags.append(("axis", axis_fn(cfg), 0.06))
            return tuple(tags)

        feature_counts: dict[tuple[str, object], int] = {}

        def record_features(cfg: dict[str, Any]) -> None:
            for name, val, _ in get_diversity_tags(cfg):
                key = (name, val)
                feature_counts[key] = feature_counts.get(key, 0) + 1

        best_score, best_cfg = ranked[0]
        try_add(best_cfg)
        record_features(best_cfg)

        # Reserve 1 slot in diverse_prefix for the opposite schedule (DP vs Stream-K)
        # only in the ambiguous zone (within 15% of best_score), so clear winners don't
        # waste a top4 slot on a dead schedule.
        best_sk = bool(best_cfg["use_stream_k"])
        prefix_pool = ranked[1 : min(len(ranked), max(64, limit * 4))]
        while len(selected) < diverse_prefix:
            has_opposite_sk = any(bool(cfg["use_stream_k"]) != best_sk for cfg in selected)
            if len(selected) == diverse_prefix - 1 and not has_opposite_sk:
                for score, cfg in ranked[1:]:
                    if score > best_score * 1.15:
                        break
                    if bool(cfg["use_stream_k"]) != best_sk and key_fn(cfg) not in selected_keys:
                        try_add(cfg)
                        record_features(cfg)
                        break
                if len(selected) >= diverse_prefix:
                    break

            slot_scale = 0.70 if len(selected) == 1 else 1.0
            best_choice: tuple[float, dict[str, Any]] | None = None
            for score, cfg in prefix_pool:
                if score > best_score * axis_ratio_limit:
                    break
                if key_fn(cfg) in selected_keys or regime_key_fn(cfg) in used_regimes:
                    continue
                overlap = sum(
                    weight * min(2, feature_counts.get((name, val), 0))
                    for name, val, weight in get_diversity_tags(cfg)
                )
                eff_score = score * (1.0 + slot_scale * overlap)
                if best_choice is None or eff_score < best_choice[0]:
                    best_choice = (eff_score, cfg)
            if best_choice is None:
                break
            try_add(best_choice[1])
            record_features(best_choice[1])

        # Fill remaining slots up to limit with distinct regimes by raw score first,
        # falling back to duplicate regimes only if fewer than limit regimes exist.
        for _, cfg in ranked[1:]:
            if len(selected) >= limit:
                break
            if regime_key_fn(cfg) not in used_regimes:
                try_add(cfg)

        for _, cfg in ranked[1:]:
            if len(selected) >= limit:
                break
            try_add(cfg, track_regime=False)

        return selected[:limit]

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
        lctx = eval_ctx.layer
        ts = eval_ctx.get_tile_static(config) if tile_static is None else tile_static
        stages = ts.stages
        shape_k = lctx.shape_k
        effective_k = lctx.effective_k
        k_iters = ts.k_iters
        block_alignment = ts.sk_block_alignment
        if lctx.is_moe:
            # Empirical 9-GPU law: SK loses on narrow effective_k and shallow K-iters.
            min_moe_sk_eff_k = 128 if lctx.is_a4 else 256
            if shape_k <= 256 or effective_k <= min_moe_sk_eff_k or k_iters < max(4, 2 * block_alignment):
                return (False,)
            exp_dp_waves, exp_sk_work, exp_sk_iters, _, _ = eval_ctx.get_moe_schedule(ts)
            max_sk_waves = 10.0 if shape_k >= 2048 else 6.0
            if exp_sk_iters <= 0 or exp_dp_waves >= max_sk_waves or exp_sk_work >= exp_dp_waves * k_iters:
                return (False,)
            can_amortize = exp_sk_work + min(stages, 4) < exp_dp_waves * k_iters
            return (True, False) if can_amortize else (False, True)

        tiles, grid, waves = eval_ctx.get_tile_geometry(ts)
        is_a4 = lctx.is_a4
        is_a4_k_rich = is_a4 and k_iters >= 16
        min_sk_k = 256 if is_a4 else 512
        max_sk_waves = 8 if (is_a4_k_rich or effective_k >= 2048) else 5
        rem_tiles = tiles % max(1, grid)
        has_tail_wave_waste = waves <= 24 and rem_tiles > 0 and rem_tiles < 0.75 * max(1, grid)
        has_enough_k = effective_k >= min_sk_k and shape_k >= 512 and k_iters >= max(4, 2 * block_alignment)
        if not has_enough_k or rem_tiles == 0 or (waves >= max_sk_waves and not has_tail_wave_waste):
            return (False,)

        eff_sk_work, sk_iters, _ = eval_ctx.get_dense_stream_k(ts, tiles)
        if sk_iters <= 0 or eff_sk_work >= waves * k_iters:
            return (False,)
        return (True, False)

    @classmethod
    def _config_key(cls, config: dict[str, Any]) -> tuple:
        return (
            cls._tile_base_key(config),
            config["use_stream_k"],
            config["num_sms"],
            config["evict_weights_first"],
            config["raster_group_m"],
        )
