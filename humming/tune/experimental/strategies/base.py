import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, ClassVar

from humming import dtypes
from humming.config import ComputeConfig, GemmType, LayerConfig, MmaType, TuningConfig
from humming.config.mma import get_mma_b_dtype, get_register_budget_error
from humming.tune.candidate import DeviceProfile, TuningProblem
from humming.tune.workload import (
    MoeRowProfile,
    analyze_moe_rows,
    get_moe_distributions,
)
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
            # plus block scales, loop state, consumer unroll, and non-TMA-C MoE epilogue regs.
            cons_unroll = int(config.get("consumer_stage_unroll", 1))
            unroll_extra = 16 * max(0, cons_unroll - 1) if accum_regs > 64 else 0
            moe_epilogue_extra = 24 if (cls._is_moe(problem) and not config.get("use_tma_c", True)) else 0
            non_accum = (warp_m + warp_n) // 4 + 64 + unroll_extra + moe_epilogue_extra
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
        a_bits: float = float(layer.a_dtype.num_bits)
        b_bits: float = float(layer.b_dtype.num_bits)
        if layer.is_group_input_scale and layer.as_dtype is not None and layer.input_scale_group_size > 0:
            a_bits += layer.as_dtype.num_bits / layer.input_scale_group_size
        if layer.is_group_weight_scale and layer.bs_dtype is not None and layer.weight_scale_group_size > 0:
            b_bits += layer.bs_dtype.num_bits / layer.weight_scale_group_size
        bytes_a = a_bits / 8.0
        bytes_b = b_bits / 8.0
        if self._is_moe(problem):
            profile = self._moe_profile(problem, rows)
            m_groups = max(1, math.ceil(profile.expected_m_blocks))
            tiles_per_expert = profile.expected_m_blocks / profile.expected_active_experts
            if not l2_bytes or m_groups <= 1 or n_groups <= 1 or tiles_per_expert < 1.25:
                return 1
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

    def _should_lead_dense_stream_k(
        self,
        problem: TuningProblem,
        *,
        tiles: int,
        ctas: int,
        bk: int,
        is_bw_starved: bool = False,
    ) -> bool:
        """CTAs-aware Dense Stream-K lead decision grounded in 6-GPU SK-vs-DP measurements."""
        if problem.use_batch_invariant or self._is_moe(problem):
            return False
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        eff_k = max(1, layer.shape_k - layer.pad_shape_k)
        k_scale = self._k_scale(problem)
        min_k = 1024 if layer.a_dtype.num_bits >= 8 else 512
        if eff_k < min_k or eff_k < 8 * bk:
            return False

        # On bandwidth-starved GPUs (e.g. GB10 LPDDR5X), small-M half-card SMs already saturate DRAM.
        if is_bw_starved and problem.shape_m <= 32 and tiles >= device.num_sms // 2:
            return False

        resident = max(1, device.num_sms * max(1, ctas))
        rem = tiles % resident
        if rem == 0:
            return False

        waves = math.ceil(tiles / resident)
        total_fill = tiles / (waves * resident)
        last_wave_fill = rem / resident
        is_deep_k = eff_k >= 4096 and eff_k >= 16 * bk
        if is_deep_k:
            if waves == 1:
                return total_fill < 0.85
            if waves <= 5:
                return total_fill < 0.88 or last_wave_fill < 0.65
            return eff_k >= 8192 and waves <= 8 and last_wave_fill < 0.40

        if device.sm_version == 80:
            return waves == 1 and total_fill < 0.55 and eff_k >= 16 * max(bk, 64 * k_scale)
        if waves == 1:
            return total_fill < 0.65
        return waves <= 3 and (total_fill < 0.78 or last_wave_fill < 0.45)

    def _pick_tma_stream_k_schedules(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        moe_dp_preferred: bool = False,
        min_sk_overhead: float | None = None,
    ) -> tuple[bool, ...]:
        """Shared Dense & MoE DP vs Stream-K schedule order for SM90/SM10x TMA/WGMMA/UMMA."""
        if self._disallows_stream_k(problem, config):
            return (False,)
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        bm, bn, bk = config["block_shape"]
        stages = config["num_stages"]
        ctas = config["num_ctas_per_sm"]
        group_n, _, cluster_size = self._get_cluster_dims(config)
        eff_n = max(1, layer.shape_n - layer.pad_shape_n)
        eff_k = max(1, layer.shape_k - layer.pad_shape_k)
        k_iters = math.ceil(eff_k / bk)
        resident_ctas = (device.num_sms // cluster_size) * ctas
        if resident_ctas <= 0 or eff_k < 1024 or k_iters < 8:
            return (False,)

        n_groups = max(1, math.ceil(eff_n / (bn * group_n)))
        if self._is_moe(problem):
            expected_tiles = self._moe_profile(problem, bm).expected_m_blocks * n_groups
            if moe_dp_preferred:
                # On Blackwell UMMA MoE, DP dominates even on small-M shapes (warp-spec TMEM
                # fixup and atomic turnstiles outweigh tail-wave savings); only offer Stream-K
                # as a secondary fallback on severely underfilled 1-CTA deep-K grids.
                if ctas >= 2 or k_iters < 16:
                    return (False,)
                if expected_tiles < 0.70 * resident_ctas:
                    return (False, True)
                return (False,)
            min_lead_k_iters = 32 if ctas >= 3 else 20
            if expected_tiles < 0.70 * resident_ctas and k_iters >= min_lead_k_iters:
                return (True, False)
            waves = math.ceil(expected_tiles / resident_ctas)
            wave_eff = (
                (expected_tiles % resident_ctas) / resident_ctas
                if expected_tiles >= resident_ctas
                else (expected_tiles / resident_ctas)
            )
            if (
                waves <= 2
                and wave_eff < 0.65
                and k_iters >= min_lead_k_iters
                and expected_tiles < 1.5 * device.num_sms
            ):
                return (True, False)
            if waves <= 4 and wave_eff < 0.80 and k_iters >= 12:
                return (False, True)
            return (False,)

        output_tiles = math.ceil(problem.shape_m / bm) * n_groups
        return self._pick_dense_stream_k_schedules(
            problem,
            output_tiles=output_tiles,
            resident_ctas=resident_ctas,
            k_iters=k_iters,
            stages=stages,
            min_sk_overhead=min_sk_overhead,
        )

    def _pick_dense_stream_k_schedules(
        self,
        problem: TuningProblem,
        *,
        output_tiles: int,
        resident_ctas: int,
        k_iters: int,
        stages: int,
        min_sk_overhead: float | None = None,
    ) -> tuple[bool, ...]:
        """Shared Dense DP vs Stream-K schedule order for SM90/SM10x TMA/WGMMA/UMMA."""
        if resident_ctas <= 0 or output_tiles % resident_ctas == 0:
            return (False,)
        layer = problem.layer_config
        eff_k = max(1, layer.shape_k - layer.pad_shape_k)
        waves = math.ceil(output_tiles / resident_ctas)
        last_wave = output_tiles % resident_ctas
        wave_eff = last_wave / resident_ctas
        if waves >= 8 and wave_eff > 0.75:
            return (False,)
        single_wave_cap = 0.85 if (eff_k >= 4096 and k_iters >= 32) else 0.75
        if waves == 1 and wave_eff >= single_wave_cap:
            return (False, True)

        slices_per_tile = min(4.0, resident_ctas / max(1, output_tiles))
        base_overhead = float(min(stages, 3)) if min_sk_overhead is None else min_sk_overhead
        sk_overhead = base_overhead + (1.0 * slices_per_tile if output_tiles < resident_ctas else 0.0)
        sk_work = (output_tiles * k_iters) / resident_ctas
        dp_work = waves * k_iters
        if sk_work + sk_overhead < dp_work:
            return (True, False)
        return (False, True)

    def _wave_matched_block_m(
        self,
        problem: TuningProblem,
        *,
        bn: int,
        ctas: int,
        group_n: int,
        max_bm: int,
        min_bm: int,
        step: int,
        align_bm,
        tc_ref_bm: float = 64.0,
    ) -> int:
        """Shared block_m selector balancing wave-fill, M-padding waste, weight reuse, and TC saturation."""
        device = problem.device
        assert device.num_sms is not None
        layer = problem.layer_config
        eff_n = max(1, layer.shape_n - layer.pad_shape_n)
        eff_k = max(1, layer.shape_k - layer.pad_shape_k)
        n_groups = max(1, math.ceil(eff_n / (bn * group_n)))
        resident = max(1, (device.num_sms // group_n) * ctas)
        m = problem.shape_m
        tight = min(max_bm, max(min_bm, align_bm(m)))
        # Keep single M-tile when it already fills >=50% of resident CTAs, or when deep-K Stream-K
        # will balance an underfilled single M-tile without 2x weight HBM traffic.
        if m <= max_bm and (n_groups >= 0.50 * resident or (eff_k >= 4096 and n_groups >= 0.30 * resident)):
            return tight

        is_tiny_l2_mat = eff_n <= 1024 and eff_k <= 1024
        is_narrow_n = n_groups <= 2
        if is_tiny_l2_mat or is_narrow_n:
            eff_min_bm = min(tight, max(min_bm, 16))
        else:
            eff_min_bm = max(min_bm, int(tc_ref_bm)) if m >= 128 else max(min_bm, 32)
            eff_min_bm = min(eff_min_bm, tight)
        start = min(max_bm, max(eff_min_bm, align_bm(min(m, max_bm))))
        base_m_tiles = math.ceil(m / start)
        k_blocks_est = max(1, eff_k // 64)
        best_bm = start
        best_cost = float("inf")
        for cand_bm in range(start, eff_min_bm - 1, -step):
            cand = min(max_bm, max(eff_min_bm, align_bm(cand_bm)))
            m_tiles = math.ceil(m / cand)
            total_tiles = m_tiles * n_groups
            waves = math.ceil(total_tiles / resident)
            wave_waste = (waves * resident - total_tiles) / max(1, total_tiles)
            m_pad_waste = (m_tiles * cand - m) / max(1, m)
            # When deep-K Stream-K has >=16 K-blocks per resident CTA, it absorbs DP wave
            # imbalance; splitting M beyond base_m_tiles mainly multiplies HBM weight reads.
            sk_absorbs_wave = (
                eff_k >= 4096 and not is_tiny_l2_mat and (total_tiles * k_blocks_est) >= 16 * resident
            )
            eff_wave_waste = (0.08 if sk_absorbs_wave else 1.0) * wave_waste
            split_weight = 0.0 if is_tiny_l2_mat else (0.70 if sk_absorbs_wave else 0.25)
            split_penalty = split_weight * max(0.0, (m_tiles / max(1, base_m_tiles)) - 1.0)
            tc_penalty = (0.10 if is_tiny_l2_mat else 0.35) * max(0.0, (tc_ref_bm - cand) / tc_ref_bm)
            cost = eff_wave_waste + 0.60 * m_pad_waste + split_penalty + tc_penalty
            if cost < best_cost - 0.03:
                best_cost = cost
                best_bm = cand
        return best_bm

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

    @classmethod
    def _config_key(cls, config: dict[str, Any]) -> tuple:
        return (
            cls._tile_base_key(config),
            config["use_stream_k"],
            config["num_sms"],
            config["evict_weights_first"],
            config["raster_group_m"],
        )
