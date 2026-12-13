"""Budgeted candidate racing and measured M intervals, independent of timing APIs."""

import dataclasses
import json
import math
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from humming import dtypes
from humming.config import ComputeConfig, GemmType, MmaType, TuningConfig
from humming.config.mma import get_mxmma_scale_config
from humming.kernel.humming import HummingKernel
from humming.tune import can_load_row_major_input_scale_with_tma
from humming.tune.candidate import TuningProblem
from humming.tune.experimental.cache import TuningCache
from humming.tune.experimental.strategies import Strategy, get_default_strategies
from humming.tune.sm100 import Sm100UmmaHeuristics

__all__ = [
    "CandidateRejected",
    "PointResult",
    "SearchOptions",
    "Tuner",
    "build_range_grid",
    "config_from_key",
    "config_key",
    "normalize_config",
]


class _PreflightKernel(HummingKernel):
    """Reuse kernel checks without generating, compiling or loading CUDA."""

    def __new__(cls, *args, **kwargs):
        instance = object.__new__(cls)
        instance.inited = False
        return instance

    def init_kernel(self):
        self.check_shape()
        self.select_mma_dtypes()
        self.check_dtype()
        self.check_scale()
        self.check_config()
        self.select_mma_op_class()


def _apply_layout_constraints(problem: TuningProblem, config: dict) -> dict:
    config = dict(config)
    layer = problem.layer_config
    # The floating zero-point descriptor uses block N as one TMA box dimension.
    if layer.has_zero_point and layer.is_fp_zero_point and config["block_shape"][1] > 256:
        config["use_tma_bzp"] = False
    if problem.gemm_type == GemmType.INDEXED:
        config |= {"use_tma_a": False, "use_tma_c": False, "use_tma_as": False, "use_tma_as2": False}
    elif config.get("use_tma", False) and layer.is_group_input_scale:
        can_load_rows = can_load_row_major_input_scale_with_tma(config, layer)
        config.setdefault("use_tma_as", problem.use_m_major_input_scale or can_load_rows)
    return config


def normalize_config(problem: TuningProblem, config: dict) -> dict:
    """Use the real kernel's defaults/checks before compilation, on the active GPU."""
    from humming.device import current_device

    config = dict(config)
    if config.pop("use_pdl", False):
        raise ValueError("PDL is fixed off and is not a tuning parameter")
    unknown_fields = config.keys() - set(TuningConfig.get_field_names()) - {"num_sms"}
    if unknown_fields:
        raise ValueError(f"strategies may only set tuning fields: {sorted(unknown_fields)}")
    if "mma_type" not in config:
        raise ValueError("strategies must explicitly select an MMA backend")
    if "block_shape" not in config or "warp_shape" not in config:
        raise ValueError("strategies must specify block_shape and warp_shape")

    layer = problem.layer_config
    if layer.has_zero_point and layer.is_fp_zero_point and layer.a_dtype.num_bits != 16:
        raise ValueError("floating zero points require 16-bit activations")
    if config.get("mma_type") in ("wgmma", MmaType.WGMMA):
        block_k_bits = config["block_shape"][2] * layer.a_dtype.num_bits
        swizzle_bits = 1024 if block_k_bits >= 1024 else 512
        if config["warp_shape"][2] * layer.a_dtype.num_bits > swizzle_bits:
            raise ValueError("WGMMA warp K exceeds the shared-memory swizzle width")
    if current_device.sm_version != problem.device.sm_version:
        raise ValueError("tuning problem must describe the active device")

    config = _apply_layout_constraints(problem, config)
    num_sms = config.pop("num_sms", 0)
    if type(num_sms) is not int or num_sms < 0:
        raise ValueError("num_sms must be a nonnegative integer")

    compute = ComputeConfig(
        gemm_type=problem.gemm_type,
        use_f16_accum=problem.use_f16_accum,
        use_batch_invariant=problem.use_batch_invariant,
        use_m_major_input_scale=problem.use_m_major_input_scale,
    )
    kernel = _PreflightKernel(**(layer.to_dict() | compute.to_dict() | config))
    has_e0m3_operand = dtypes.float4e0m3 in (kernel.mma_a_dtype, kernel.mma_b_dtype)
    if kernel.mma_type == MmaType.MXMMA and has_e0m3_operand:
        scale_vectors, _ = get_mxmma_scale_config(layer)
        if scale_vectors != 4:
            raise ValueError("E0M3 MXMMA requires four scale vectors per instruction")

    stages, residency = kernel.num_stages, kernel.num_ctas_per_sm
    if stages < 2 or residency < 1:
        raise ValueError("pipeline stages and residency must be positive")
    if kernel.multi_cast_size_a < 1 or kernel.multi_cast_size_b < 1 or kernel.raster_group_m < 1:
        raise ValueError("multicast sizes and raster_group_m must be positive")
    has_multicast = kernel.multi_cast_size_a > 1 or kernel.multi_cast_size_b > 1
    if has_multicast and not kernel.use_tma:
        raise ValueError("multicast requires TMA")
    if (
        kernel.multi_cast_size_a > 1
        and layer.shape_n % (kernel.block_shape[1] * kernel.multi_cast_size_a) != 0
    ):
        raise ValueError("shape_n must be divisible by block_n * multi_cast_size_a")
    cluster_size = kernel.multi_cast_size_a * kernel.multi_cast_size_b * kernel.umma_cta_group_size
    eff_sms = num_sms if num_sms > 0 else problem.device.num_sms
    if eff_sms and eff_sms * residency < cluster_size:
        raise ValueError("not enough SMs for the requested CTA cluster")
    if kernel.estimated_smem_size > problem.device.max_smem_size:
        raise ValueError("candidate exceeds per-block shared memory")
    smem_per_cta = kernel.estimated_smem_size + problem.device.reserved_smem_per_block
    if residency > 1 and smem_per_cta * residency > problem.device.resident_smem_size:
        raise ValueError("candidate exceeds shared memory at requested residency")
    if kernel.num_threads * residency > problem.device.max_threads_per_sm:
        raise ValueError("candidate exceeds threads at requested residency")
    if kernel.mma_type == MmaType.UMMA:
        tmem_columns = Sm100UmmaHeuristics.get_tmem_columns(
            layer, kernel.block_shape, stages, residency, kernel.umma_cta_group_size
        )
        if tmem_columns * residency > 512:
            raise ValueError("candidate exceeds tensor memory at requested residency")

    normalized = kernel.to_dict(TuningConfig)
    normalized.pop("use_pdl")
    return normalized | {"num_sms": num_sms}


class CandidateRejected(ValueError):
    """A prepared candidate failed correctness or compilation checks."""


@dataclass(frozen=True)
class SearchOptions:
    finalists: int | None = None
    relative_tolerance: float = 0.015
    candidates_per_strategy: int = 4
    min_step: int = 1
    refine_level: int = 1
    adaptive_step: bool = True

    def __post_init__(self):
        if self.finalists is not None and self.finalists < 1:
            raise ValueError("finalists must be positive")
        for name in ("min_step", "candidates_per_strategy"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.refine_level not in (0, 1, 2, 3):
            raise ValueError("refine_level must be 0, 1, 2, or 3")
        if not math.isfinite(self.relative_tolerance) or self.relative_tolerance < 0:
            raise ValueError("relative_tolerance must be finite and nonnegative")

    @property
    def effective_finalists(self) -> int:
        if self.finalists is not None:
            return self.finalists
        return max(2, int(math.log2(max(1, self.candidates_per_strategy)) + 0.5))


_UNBOUNDED_UPPER_M = 1 << 30


def _dp_wave_geometry(problem: TuningProblem, config: dict) -> tuple[int, int, int] | None:
    """Return (m_unit, n_groups, active_clusters) for DP SM-wave math, or None if unavailable."""
    device_sms = problem.device.num_sms
    if not device_sms or "block_shape" not in config:
        return None
    block_m, block_n, _ = config["block_shape"]
    mc_a = int(config.get("multi_cast_size_a", 1))
    mc_b = int(config.get("multi_cast_size_b", 1))
    cta_group = int(config.get("umma_cta_group_size", 1))
    num_sms_override = int(config.get("num_sms", 0))

    num_ctas_dim_n = mc_a * cta_group
    cluster_size = num_ctas_dim_n * mc_b
    eff_sms = num_sms_override if num_sms_override > 0 else device_sms
    # Physical SM-wave cliffs occur at every multiple of (eff_sms // cluster_size),
    # even when num_ctas_per_sm >= 2: going from S to S + 1 CTAs forces some SMs to
    # execute 2 CTAs while the rest execute 1, causing a 1.5x-2.0x latency jump.
    physical_clusters = eff_sms // cluster_size
    if physical_clusters <= 0:
        return None

    eff_n = max(1, problem.layer_config.shape_n - problem.layer_config.pad_shape_n)
    n_groups = max(1, math.ceil(eff_n / (block_n * num_ctas_dim_n)))
    num_experts = problem.layer_config.num_experts or 0
    m_unit = int(block_m) * (num_experts if num_experts > 0 else mc_b)
    if m_unit <= 0:
        return None
    return m_unit, n_groups, physical_clusters


def _config_dp_waves(problem: TuningProblem, config: dict, shape_m: int) -> int | None:
    geom = _dp_wave_geometry(problem, config)
    if geom is None:
        return None
    m_unit, n_groups, active_clusters = geom
    num_experts = problem.layer_config.num_experts or 0
    m_groups = max(1, math.ceil(shape_m / m_unit))
    total_groups = m_groups * n_groups * (num_experts if num_experts > 0 else 1)
    return math.ceil(total_groups / active_clusters)


def _dense_integer_wave_boundary(problem: TuningProblem, config: dict, shape_m: int) -> int | None:
    """Return the exact M ceiling of `config`'s current integer SM wave at `shape_m`."""
    if problem.gemm_type != GemmType.DENSE:
        return None
    geom = _dp_wave_geometry(problem, config)
    if geom is None:
        return None
    m_unit, n_groups, active_clusters = geom
    m_groups = max(1, math.ceil(shape_m / m_unit))
    waves = math.ceil((m_groups * n_groups) / active_clusters)
    max_m_groups = (waves * active_clusters) // n_groups
    return max_m_groups * m_unit


def _config_cliff_points(
    problem: TuningProblem,
    config: dict,
    lower: int,
    upper: int,
    *,
    min_cliff: float = 0.08,
    max_points: int = 3,
) -> list[int]:
    """Return exact interior M points in (lower, upper) where `config` suffers >= min_cliff overhead.

    Covers both tile-padding cliffs (k * m_unit + delta, and lower + 1) and DP SM-wave
    cliffs (M_ceil(w) + 1 for w <= 1 / min_cliff) across Dense and MoE layers.
    """
    if "block_shape" not in config or upper - lower <= 1:
        return []
    block_m = int(config["block_shape"][0])
    num_experts = problem.layer_config.num_experts or 0
    m_unit = block_m * (num_experts if num_experts > 0 else int(config.get("multi_cast_size_b", 1)))
    if m_unit <= 0:
        return []

    scored: dict[int, float] = {}
    max_k = int(1.0 / min_cliff)

    def _record(m_val: int, penalty: float) -> None:
        if lower < m_val < upper and penalty >= min_cliff:
            prev = scored.get(m_val, 0.0)
            if penalty > prev:
                scored[m_val] = penalty

    # 1. Tile-padding cliffs: at lower + 1 and right after interior multiples of m_unit.
    start_m = lower + 1
    padded_start = math.ceil(start_m / m_unit) * m_unit
    _record(start_m, padded_start / start_m - 1.0)

    delta = 1 if num_experts == 0 else max(1, min(num_experts, m_unit // 4))
    first_k = max(1, (lower // m_unit) + 1)
    for k in range(first_k, max_k + 1):
        cliff_m = k * m_unit + delta
        if cliff_m >= upper:
            break
        padded = (k + 1) * m_unit
        _record(cliff_m, padded / cliff_m - 1.0)

    # 2. DP SM-wave cliffs (Dense): at lower + 1 and M_ceil(w) + 1 for w <= max_k.
    if problem.gemm_type == GemmType.DENSE and not config.get("use_stream_k", False):
        geom = _dp_wave_geometry(problem, config)
        if geom is not None:
            _, n_groups, active_clusters = geom
            m_groups_lo = max(1, math.ceil(start_m / m_unit))
            w_lo = math.ceil((m_groups_lo * n_groups) / active_clusters)
            if w_lo <= max_k:
                underfill = (w_lo * active_clusters) / (m_groups_lo * n_groups) - 1.0
                _record(start_m, underfill)
            m_groups_hi = max(1, math.ceil(upper / m_unit))
            w_hi = math.ceil((m_groups_hi * n_groups) / active_clusters)
            for w in range(w_lo, min(w_hi, max_k) + 1):
                m_ceil = ((w * active_clusters) // n_groups) * m_unit
                if lower < m_ceil < upper:
                    _record(m_ceil + 1, 1.0 / w)

    if not scored:
        return []
    top = sorted(scored.items(), key=lambda item: (-item[1], item[0]))[:max_points]
    return sorted(m_val for m_val, _ in top)


def _worst_padding_probe_m(
    problem: TuningProblem,
    config: dict,
    lower: int,
    upper: int,
) -> int | None:
    """Return an interior M near a worst-case block_m padding cliff inside (lower, upper).

    Grid anchors often land on multiples of block_m (e.g. tpe=160 for bm=80), which
    hides tile-padding cliffs right after a multiple (k * m_unit + m_unit // 4).
    """
    if "block_shape" not in config or upper - lower < 32:
        return None
    block_m = int(config["block_shape"][0])
    num_experts = problem.layer_config.num_experts or 0
    if num_experts > 0:
        m_unit = block_m * num_experts
    else:
        m_unit = block_m * int(config.get("multi_cast_size_b", 1))
    if m_unit <= 0:
        return None

    offset = max(1, m_unit // 4)
    if m_unit >= 64:
        offset = max(16, (offset // 16) * 16)

    first_k = max(0, lower // m_unit)
    for k in (first_k, first_k + 1):
        candidate = k * m_unit + offset
        if lower < candidate < upper:
            return candidate
    return None


def _get_adaptive_m_step(current_m: int, base_small_step: int, wave_m: float, k_scale: float) -> int:
    if current_m < (192 if base_small_step == 8 else 64):
        return 8
    if current_m < 512:
        return 16

    effective_waves = (current_m / wave_m) * k_scale
    if effective_waves < 1.5:
        wave_step = 32
    elif effective_waves < 4.0:
        wave_step = 64
    elif effective_waves < 8.0:
        wave_step = 128
    elif effective_waves < 12.0:
        wave_step = 256
    elif effective_waves < 20.0:
        wave_step = 512
    else:
        # Deep steady-state (>= 20 full SM waves, tail-wave impact < 5%): grow geometrically.
        wave_step = max(1024, (current_m // 4 // 256) * 256)

    m_floor_thresholds = (
        (32768, 512),
        (8192, 256),
        (4096, 128),
        (2048, 64),
        (512, 32),
    )
    m_floor = 16
    for threshold, floor_step in m_floor_thresholds:
        if current_m >= threshold:
            m_floor = floor_step
            break
    return max(wave_step, m_floor)


_MOE_SMALL_M_ANCHORS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
_MOE_TPE_ANCHORS = (
    0.125,
    0.25,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
    6.0,
    8.0,
    10.0,
    12.0,
    14.0,
    16.0,
    20.0,
    24.0,
    28.0,
    32.0,
    40.0,
    48.0,
    56.0,
    64.0,
    80.0,
    96.0,
    112.0,
    128.0,
    160.0,
    192.0,
    224.0,
    256.0,
    320.0,
    384.0,
    448.0,
    512.0,
    640.0,
    768.0,
    1024.0,
)


def _add_moe_range_points(points: set[int], min_m: int, max_m: int, num_experts: int) -> None:
    """Populate a tpe-driven (~40-point) MoE sampling grid covering [min_m, max_m]."""
    for small_m in _MOE_SMALL_M_ANCHORS:
        if min_m <= small_m <= max_m:
            points.add(small_m)
    for tpe_anchor in _MOE_TPE_ANCHORS:
        candidate_m = max(1, int(round(num_experts * tpe_anchor)))
        if min_m <= candidate_m <= max_m:
            points.add(candidate_m)
    align_unit = max(16, num_experts)
    current_m = max(1, int(round(num_experts * _MOE_TPE_ANCHORS[-1])))
    while current_m < max_m:
        next_m = max(current_m + align_unit, int(round(current_m * 1.25 / align_unit)) * align_unit)
        if next_m >= max_m:
            break
        if next_m >= min_m:
            points.add(next_m)
        current_m = next_m


def build_range_grid(
    problem: TuningProblem,
    min_m: int,
    max_m: int,
    options: SearchOptions,
    *,
    anchors: Iterable[int] = (),
) -> list[int]:
    """Build an NK/MoE-aware M sampling grid covering [min_m, max_m].

    For MoE layers, performance varies smoothly with tokens-per-expert (tpe = M / E),
    so sampling is driven by tpe anchors (~40 points up to 65536) and sharpened at
    actual config transitions via boundary midpoint probing. For Dense layers, small M
    stays fine to resolve tile padding cliffs while medium and large M relax by SM
    wave height (from N) and K depth.
    """
    points = {min_m, max_m}
    points.update(m for m in anchors if min_m <= m <= max_m)
    if min_m == max_m:
        return [min_m]

    if not options.adaptive_step:
        points.update(range(min_m, max_m + 1, options.min_step))
        return sorted(points)

    layer, device = problem.layer_config, problem.device
    num_experts = layer.num_experts or 0
    if num_experts > 0:
        _add_moe_range_points(points, min_m, max_m, num_experts)
        return sorted(points)

    shape_n = max(1, layer.shape_n - layer.pad_shape_n)
    shape_k = max(1, layer.shape_k - layer.pad_shape_k)
    num_sms = device.num_sms or 128

    ref_block_n = 256 if shape_n >= 1024 else 128
    ref_block_m = 128
    n_tiles = max(1, math.ceil(shape_n / ref_block_n))
    wave_m = ref_block_m * max(1.0, num_sms / n_tiles)

    # Keep M-grid resolution independent of large K; block_m padding cliffs depend on M, not K.
    k_scale = 0.75 if shape_k <= 2048 else 1.0

    if options.min_step <= 8:
        points.update(m for m in (1, 2, 4, 8) if min_m <= m <= max_m)
    if device.sm_version == 90 and min_m <= 336 <= max_m:
        # SM90 WGMMA uses block_m=168 (21*8); step=8 up to 192 covers 1-tile
        # ceilings (136/152/168/184) and 336 covers the 2-tile ceiling (320/352).
        points.add(336)

    base_small_step = 8 if device.sm_version in (90, 100, 103) else 16
    current_m = max(8, options.min_step)
    while current_m < max_m:
        if current_m >= min_m:
            points.add(current_m)
        step = max(_get_adaptive_m_step(current_m, base_small_step, wave_m, k_scale), options.min_step)
        current_m = ((current_m // step) + 1) * step

    return sorted(points)


def config_key(config: dict) -> str:
    config = {key: value.value if isinstance(value, Enum) else value for key, value in config.items()}
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def config_from_key(key: str) -> dict:
    config = json.loads(key)
    for name in ("block_shape", "warp_shape"):
        if name in config:
            config[name] = tuple(config[name])
    return config


def _macro_geometry_key(config: dict) -> tuple:
    """Return geometry/schedule fields that affect padding cliffs or SM-wave boundaries."""
    return (
        tuple(config.get("block_shape", ())),
        bool(config.get("use_stream_k", False)),
        int(config.get("num_ctas_per_sm", 1)),
        int(config.get("multi_cast_size_a", 1)),
        int(config.get("multi_cast_size_b", 1)),
        int(config.get("umma_cta_group_size", 1)),
    )


@dataclass(frozen=True)
class PointResult:
    shape_m: int
    selected: str
    finalists: tuple[str, ...]

    @property
    def config(self) -> dict:
        return config_from_key(self.selected)


class Tuner:
    """One instance per layer/device/workload and measurement environment.

    ``measure(problem, config)`` returns milliseconds after verifying correctness.
    It must raise CandidateRejected for a recoverable candidate failure; CUDA
    execution failures propagate so a poisoned context is never reused silently.
    """

    def __init__(
        self,
        problem: TuningProblem,
        measure: Callable[[TuningProblem, dict], float],
        *,
        strategies: Iterable[Strategy] | None = None,
        options: SearchOptions | None = None,
        cache: TuningCache | str | os.PathLike[str] | bool | None = None,
    ):
        self.problem = problem
        self.measure = measure
        self.strategies = tuple(get_default_strategies() if strategies is None else strategies)
        self._using_default_strategies = strategies is None
        if not self.strategies or len({s.name for s in self.strategies}) != len(self.strategies):
            raise ValueError("strategies must be nonempty and have unique names")
        self._strategies_by_name = {strategy.name: strategy for strategy in self.strategies}
        self.options = options or SearchOptions()
        if isinstance(cache, TuningCache):
            self.cache: TuningCache | None = cache
        elif cache is True:
            self.cache = TuningCache()
        elif cache is None or cache is False:
            self.cache = None
        else:
            self.cache = TuningCache(cache_dir=cache)
        self.timings: dict[tuple[int, str], float] = {}
        self._timing_batches: dict[tuple[int, str], int] = {}
        self._timing_batch_number = 0
        self.sources: dict[str, set[str]] = {}
        self.refinement_sources: dict[str, set[str]] = {}
        self.points: dict[int, PointResult] = {}
        self.measurement_count = 0
        self._normalized_cache: dict[str, str | None] = {}

    def _problem_at(self, shape_m: int) -> TuningProblem:
        return dataclasses.replace(self.problem, shape_m=shape_m)

    def _candidate(self, problem: TuningProblem, config: dict, source: str) -> str | None:
        raw_key = config_key(config)
        if raw_key in self._normalized_cache:
            key = self._normalized_cache[raw_key]
            if key is not None:
                self.sources.setdefault(key, set()).add(source)
            return key
        try:
            key = config_key(normalize_config(problem, config))
        except (AssertionError, ValueError):
            self._normalized_cache[raw_key] = None
            return None
        self._normalized_cache[raw_key] = key
        self._normalized_cache[key] = key
        self.sources.setdefault(key, set()).add(source)
        return key

    def _needs_refresh(self, shape_m: int, keys: tuple[str, ...], *, require_same_batch: bool) -> bool:
        if not require_same_batch or not keys:
            return False
        batches = {self._timing_batches.get((shape_m, key)) for key in keys}
        return None in batches or len(batches) > 1

    def _record_batch_results(
        self, shape_m: int, pending: list[str], results: list[float | CandidateRejected]
    ) -> None:
        if len(results) != len(pending):
            raise ValueError("batch measurement returned the wrong number of results")
        for key, elapsed in zip(pending, results, strict=True):
            is_valid = not isinstance(elapsed, CandidateRejected) and math.isfinite(elapsed) and elapsed > 0
            self.timings[shape_m, key] = elapsed if is_valid else math.inf
        self._timing_batch_number += 1
        for key in pending:
            self._timing_batches[shape_m, key] = self._timing_batch_number

    def _cache_search_key(self) -> dict[str, Any]:
        key: dict[str, Any] = {
            "candidates_per_strategy": self.options.candidates_per_strategy,
            "refine_level": self.options.refine_level,
            "adaptive_step": self.options.adaptive_step,
            "min_step": self.options.min_step,
        }
        if not self._using_default_strategies:
            key["strategies"] = [strategy.name for strategy in self.strategies]
        return key

    def _plan_pending_batches(
        self,
        normalized_requests: list[tuple[int, tuple[str, ...]]],
        *,
        require_same_batch: bool = False,
    ) -> tuple[list[tuple[int, list[str]]], list[tuple[int, tuple[str, ...]]], int]:
        grouped_keys_by_m: dict[int, list[str]] = {}
        for shape_m, keys in normalized_requests:
            if not keys:
                continue
            bucket = grouped_keys_by_m.setdefault(shape_m, [])
            for key in keys:
                if key not in bucket:
                    bucket.append(key)

        pending_by_request: list[tuple[int, list[str]]] = []
        refresh_targets: list[tuple[int, tuple[str, ...]]] = []
        total_pending = 0
        for shape_m, merged_keys in grouped_keys_by_m.items():
            merged_tuple = tuple(merged_keys)
            if self._needs_refresh(shape_m, merged_tuple, require_same_batch=require_same_batch):
                refresh_targets.append((shape_m, merged_tuple))
                pending = list(merged_tuple)
            else:
                pending = [key for key in merged_tuple if (shape_m, key) not in self.timings]
            if not pending:
                continue
            pending_by_request.append((shape_m, pending))
            total_pending += len(pending)
        return pending_by_request, refresh_targets, total_pending

    def _rank_many(
        self,
        requests: list[tuple[int, Iterable[str]]],
        *,
        require_same_batch: bool = False,
    ) -> list[list[str]]:
        normalized_requests = [(shape_m, tuple(dict.fromkeys(keys))) for shape_m, keys in requests]
        pending_by_request, refresh_targets, total_pending = self._plan_pending_batches(
            normalized_requests, require_same_batch=require_same_batch
        )
        if pending_by_request:
            for shape_m, keys in refresh_targets:
                for key in keys:
                    self.timings.pop((shape_m, key), None)
                    self._timing_batches.pop((shape_m, key), None)
            self.measurement_count += total_pending
            measure_many_problems = getattr(self.measure, "measure_many_problems", None)
            measure_many = getattr(self.measure, "measure_many", None)
            if measure_many_problems is not None and len(pending_by_request) > 1:
                problem_requests = [
                    (self._problem_at(shape_m), [config_from_key(key) for key in pending])
                    for shape_m, pending in pending_by_request
                ]
                batch_results = measure_many_problems(problem_requests)
                if len(batch_results) != len(pending_by_request):
                    raise ValueError("batch measurement returned the wrong number of request results")
            elif measure_many is not None:
                batch_results = [
                    measure_many(self._problem_at(shape_m), [config_from_key(key) for key in pending])
                    for shape_m, pending in pending_by_request
                ]
            else:
                batch_results = []
                for shape_m, pending in pending_by_request:
                    problem = self._problem_at(shape_m)
                    results: list[float | CandidateRejected] = []
                    for key in pending:
                        try:
                            results.append(self.measure(problem, config_from_key(key)))
                        except CandidateRejected as error:
                            results.append(error)
                    batch_results.append(results)
            for (shape_m, pending), results in zip(pending_by_request, batch_results, strict=True):
                self._record_batch_results(shape_m, pending, results)

        return [
            sorted(
                (key for key in keys if math.isfinite(self.timings.get((shape_m, key), math.inf))),
                key=lambda key: self.timings.get((shape_m, key), math.inf),
            )
            for shape_m, keys in normalized_requests
        ]

    def _propose_keys(self, shape_m: int) -> tuple[list[str], list[str]]:
        problem = self._problem_at(shape_m)
        keys: list[str] = []
        first_candidates: list[str] = []
        for strategy in self.strategies:
            if not strategy.is_applicable(problem):
                continue
            # A strategy error is a programming error, not a candidate rejection.
            strategy_keys: list[str] = []
            strategy_configs: list[dict[str, Any]] = []
            seen_strategy_keys: set[str] = set()
            for config in strategy.propose(problem):
                key = self._candidate(problem, config, strategy.name)
                if key is not None and key not in seen_strategy_keys:
                    seen_strategy_keys.add(key)
                    strategy_keys.append(key)
                    strategy_configs.append(config)
            selected_indices = strategy.select_candidate_indices(
                problem, strategy_configs, self.options.candidates_per_strategy
            )
            strategy_keys = [strategy_keys[idx] for idx in selected_indices]
            if strategy_keys:
                first_candidates.append(strategy_keys[0])
            keys.extend(strategy_keys)
        return list(dict.fromkeys(keys)), first_candidates

    def _expand_refinement_keys(
        self, problem: TuningProblem, seed_key: str, *, level: int | None = None
    ) -> list[str]:
        eff_level = self.options.refine_level if level is None else level
        if eff_level <= 0:
            return []
        strategy_level = min(eff_level, 2)
        seed_config = config_from_key(seed_key)
        seed_sources = (self.sources.get(seed_key, set()) | self.refinement_sources.get(seed_key, set())) - {
            "refine"
        }
        refinements: list[dict[str, Any]] = []
        for source_name in sorted(seed_sources):
            source_strategy = self._strategies_by_name.get(source_name)
            if source_strategy is not None:
                refinements.extend(source_strategy.refine(problem, seed_config, level=strategy_level))

        refined_keys: list[str] = []
        for config in refinements:
            key = self._candidate(problem, config, "refine")
            if key is not None:
                refined_keys.append(key)
                self.refinement_sources.setdefault(key, set()).update(seed_sources)
        return refined_keys

    def _collect_refinement_keys(
        self,
        shape_m: int,
        ranked: list[str],
        first_candidates: list[str],
        *,
        level: int | None = None,
    ) -> list[str]:
        problem = self._problem_at(shape_m)
        seeds = ranked[: self.options.effective_finalists]
        best_time = self.timings[shape_m, ranked[0]]
        seed_cutoff = best_time * (1 + max(0.15, 3 * self.options.relative_tolerance))
        valid_firsts = [key for key in first_candidates if key in ranked]
        keys = list(dict.fromkeys([*seeds, *valid_firsts]))
        for seed_index, seed in enumerate(seeds):
            if seed_index > 0 and self.timings[shape_m, seed] > seed_cutoff:
                continue
            keys.extend(self._expand_refinement_keys(problem, seed, level=level))
        return list(dict.fromkeys(keys))

    def tune(self, shape_m: int) -> PointResult:
        if shape_m in self.points:
            return self.points[shape_m]
        search_key = self._cache_search_key()
        if self.cache is not None:
            cached = self.cache.load_point(self.problem, shape_m, search_key=search_key)
            if cached is not None:
                selected = config_key(cached["config"])
                raw_finalists = cached["finalists"] or [cached["config"]]
                finalists = tuple(config_key(cfg) for cfg in raw_finalists)
                point = PointResult(shape_m, selected, finalists)
                self.points[shape_m] = point
                return point

        keys, firsts = self._propose_keys(shape_m)
        ranked = self._rank_many([(shape_m, keys)], require_same_batch=True)[0]
        if not ranked:
            raise ValueError(f"no valid measured candidates at M={shape_m}")

        refine_level = self.options.refine_level
        if refine_level > 0:
            pre_refine_winner = ranked[0]
            seeds = ranked[: self.options.effective_finalists]
            refine_keys = self._collect_refinement_keys(shape_m, ranked, firsts, level=refine_level)
            if set(refine_keys) - set(seeds):
                refined = self._rank_many([(shape_m, refine_keys)], require_same_batch=True)[0]
                if refined:
                    ranked = refined
            if refine_level >= 3 and ranked[0] != pre_refine_winner:
                extra_keys = self._expand_refinement_keys(self._problem_at(shape_m), ranked[0], level=2)
                round2_keys = list(dict.fromkeys([ranked[0], *extra_keys]))
                if len(round2_keys) > 1:
                    refined2 = self._rank_many([(shape_m, round2_keys)], require_same_batch=True)[0]
                    if refined2:
                        ranked = refined2

        point = PointResult(shape_m, ranked[0], tuple(ranked[: self.options.effective_finalists]))
        self.points[shape_m] = point
        if self.cache is not None:
            self.cache.save_point(
                self.problem,
                shape_m,
                point.config,
                finalists=[config_from_key(key) for key in point.finalists],
                search_key=search_key,
            )
        return point

    def _discover_pool(self, anchors: list[int]) -> dict[int, list[str]]:
        """Stage 1 (Discover): coarse search + deduplicated refine into a compiled global pool."""
        coarse_requests = [(shape_m, self._propose_keys(shape_m)[0]) for shape_m in anchors]
        coarse_ranked = self._rank_many(coarse_requests, require_same_batch=True)

        pool_by_anchor: dict[int, list[str]] = {}
        coarse_winner_by_anchor: dict[int, str] = {}
        for shape_m, ranked in zip(anchors, coarse_ranked, strict=True):
            if not ranked:
                raise ValueError(f"no valid measured candidates at M={shape_m}")
            coarse_winner_by_anchor[shape_m] = ranked[0]
            pool_by_anchor[shape_m] = list(ranked[:2])

        refine_level = self.options.refine_level
        if refine_level <= 0:
            return pool_by_anchor

        min_gain = 0.01
        num_finalists = self.options.effective_finalists
        seed_cutoff = 1.0 + max(0.04, 2.0 * self.options.relative_tolerance)

        # Deduplicate refine seeds across anchors by (seed_key, is_small_m) so each
        # unique winning config is expanded once per regime rather than per grid point.
        anchors_by_regime: dict[tuple[str, bool], list[int]] = {}
        for shape_m, ranked in zip(anchors, coarse_ranked, strict=True):
            winner_key = ranked[0]
            winner_time = self.timings[shape_m, winner_key]
            seeds = [winner_key]
            seen_macro = {_macro_geometry_key(config_from_key(winner_key))}
            for key in ranked[1:]:
                if len(seeds) >= num_finalists:
                    break
                if self.timings[shape_m, key] > winner_time * seed_cutoff:
                    break
                macro = _macro_geometry_key(config_from_key(key))
                if macro not in seen_macro:
                    seen_macro.add(macro)
                    seeds.append(key)
            for seed_key in seeds:
                anchors_by_regime.setdefault((seed_key, shape_m <= 256), []).append(shape_m)

        expanded_by_regime: dict[tuple[str, bool], list[str]] = {}
        for regime_key, regime_ms in anchors_by_regime.items():
            seed_key, _ = regime_key
            rep_m = regime_ms[len(regime_ms) // 2]
            expanded = self._expand_refinement_keys(self._problem_at(rep_m), seed_key)
            if expanded:
                expanded_by_regime[regime_key] = expanded

        # Evaluate each regime's refinements at up to 3 representative anchors (lo, mid, hi).
        refine_requests: list[tuple[int, list[str]]] = []
        eval_groups: list[tuple[tuple[str, bool], list[int], list[int]]] = []
        for regime_key, expanded in expanded_by_regime.items():
            seed_key, _ = regime_key
            regime_ms = sorted(dict.fromkeys(anchors_by_regime[regime_key]))
            if len(regime_ms) <= 3:
                probe_ms = regime_ms
            else:
                probe_ms = list(dict.fromkeys([regime_ms[0], regime_ms[len(regime_ms) // 2], regime_ms[-1]]))
            eval_groups.append((regime_key, regime_ms, probe_ms))
            for shape_m in probe_ms:
                incumbent = coarse_winner_by_anchor[shape_m]
                keys = list(dict.fromkeys([incumbent, seed_key, *expanded]))
                refine_requests.append((shape_m, keys))

        if refine_requests:
            self._rank_many(refine_requests, require_same_batch=True)

        promoted_macro_by_anchor: dict[int, list[str]] = {}
        for (seed_key, _), regime_ms, probe_ms in eval_groups:
            expanded = expanded_by_regime[(seed_key, regime_ms[0] <= 256)]
            winners_for_regime: list[str] = []
            for shape_m in probe_ms:
                incumbent = coarse_winner_by_anchor[shape_m]
                inc_time = self.timings.get((shape_m, incumbent), math.inf)
                best_ref = min(
                    expanded,
                    key=lambda key: self.timings.get((shape_m, key), math.inf),
                )
                ref_time = self.timings.get((shape_m, best_ref), math.inf)
                if (
                    math.isfinite(inc_time)
                    and math.isfinite(ref_time)
                    and ref_time * (1.0 + min_gain) < inc_time
                ):
                    winners_for_regime.append(best_ref)
                    if _macro_geometry_key(config_from_key(best_ref)) != _macro_geometry_key(
                        config_from_key(incumbent)
                    ):
                        promoted_macro_by_anchor.setdefault(shape_m, []).append(best_ref)
            if winners_for_regime:
                unique_winners = list(dict.fromkeys(winners_for_regime))
                for shape_m in regime_ms:
                    pool_by_anchor[shape_m] = list(dict.fromkeys([*pool_by_anchor[shape_m], *unique_winners]))

        # Round 2 (refine_level >= 3): micro-only polish for newly promoted macro geometries.
        if refine_level >= 3 and promoted_macro_by_anchor:
            micro_requests: list[tuple[int, list[str]]] = []
            micro_groups: list[tuple[int, str, list[str]]] = []
            seen_macro_seeds: dict[tuple[str, bool], list[str]] = {}
            for shape_m, macro_keys in promoted_macro_by_anchor.items():
                for macro_key in dict.fromkeys(macro_keys):
                    regime_key = (macro_key, shape_m <= 256)
                    if regime_key not in seen_macro_seeds:
                        target_macro = _macro_geometry_key(config_from_key(macro_key))
                        all_exp = self._expand_refinement_keys(self._problem_at(shape_m), macro_key, level=2)
                        seen_macro_seeds[regime_key] = [
                            key
                            for key in all_exp
                            if _macro_geometry_key(config_from_key(key)) == target_macro
                        ]
                    micro_keys = seen_macro_seeds[regime_key]
                    if micro_keys:
                        micro_groups.append((shape_m, macro_key, micro_keys))
                        micro_requests.append((shape_m, [macro_key, *micro_keys]))
            if micro_requests:
                self._rank_many(micro_requests, require_same_batch=True)
                for shape_m, macro_key, micro_keys in micro_groups:
                    base_time = self.timings.get((shape_m, macro_key), math.inf)
                    best_micro = min(micro_keys, key=lambda key: self.timings.get((shape_m, key), math.inf))
                    micro_time = self.timings.get((shape_m, best_micro), math.inf)
                    if (
                        math.isfinite(base_time)
                        and math.isfinite(micro_time)
                        and micro_time * (1.0 + min_gain) < base_time
                    ):
                        pool_by_anchor[shape_m] = list(dict.fromkeys([*pool_by_anchor[shape_m], best_micro]))

        return pool_by_anchor

    def _evaluate_pool_on_cliffs(
        self,
        anchors: list[int],
        pool_by_anchor: dict[int, list[str]],
        min_m: int,
        max_m: int,
    ) -> tuple[list[int], dict[int, list[str]]]:
        """Stage 2 (Evaluate): head-to-head same-batch evaluation on anchors + analytical cliffs.

        Every candidate in `pool_by_anchor` is already compiled in Stage 1, so this stage
        triggers zero extra kernel compiles while exposing padding and SM-wave cliffs.
        """
        is_dense = self.problem.gemm_type == GemmType.DENSE
        num_experts = self.problem.layer_config.num_experts or 0
        extra_priority: dict[int, float] = {}

        def _add_extra(m_val: int, priority: float) -> None:
            if min_m < m_val < max_m and m_val not in anchor_set:
                if priority > extra_priority.get(m_val, 0.0):
                    extra_priority[m_val] = priority

        anchor_set = set(anchors)
        for idx in range(len(anchors) - 1):
            a_lo, a_hi = anchors[idx], anchors[idx + 1]
            if a_hi - a_lo >= 32 and a_hi / max(1, a_lo) >= 1.4:
                _add_extra((a_lo + a_hi) // 2, 0.05)

            local_keys = list(dict.fromkeys([*pool_by_anchor[a_lo], *pool_by_anchor[a_hi]]))
            for key in local_keys:
                cfg = config_from_key(key)
                cliffs = _config_cliff_points(self.problem, cfg, a_lo, a_hi, min_cliff=0.08, max_points=2)
                if not cliffs:
                    continue
                block_m = int(cfg.get("block_shape", (0,))[0])
                m_unit = block_m * (num_experts if num_experts > 0 else int(cfg.get("multi_cast_size_b", 1)))
                wave_step = 0
                if is_dense and not cfg.get("use_stream_k", False):
                    geom = _dp_wave_geometry(self.problem, cfg)
                    if geom is not None:
                        w_m_unit, n_groups, active_clusters = geom
                        wave_step = max(w_m_unit, (active_clusters // max(1, n_groups)) * w_m_unit)
                valley_span = max(m_unit, wave_step)
                for cliff_m in cliffs:
                    _add_extra(cliff_m, 0.30)
                    if a_lo < cliff_m - 1 < a_hi:
                        _add_extra(cliff_m - 1, 0.28)
                    if valley_span >= 16:
                        mid_valley = min(a_hi - 1, cliff_m + valley_span // 2)
                        if a_lo < mid_valley < a_hi:
                            _add_extra(mid_valley, 0.20)

        top_extras = [
            m_val for m_val, _ in sorted(extra_priority.items(), key=lambda item: (-item[1], item[0]))[:32]
        ]
        eval_ms = sorted([*anchors, *top_extras])

        # Pre-collect compiled Stream-K keys with their measured M values for Dense wave-cliff backup.
        sk_keys_measured: list[tuple[int, float, str]] = []
        if is_dense:
            for (m_val, key), elapsed in self.timings.items():
                if math.isfinite(elapsed) and config_from_key(key).get("use_stream_k", False):
                    sk_keys_measured.append((m_val, elapsed / max(1, m_val), key))

        active_pool: dict[int, list[str]] = {}
        anchor_idx = 0
        max_pool_per_point = 6
        for shape_m in eval_ms:
            while anchor_idx + 1 < len(anchors) and anchors[anchor_idx + 1] <= shape_m:
                anchor_idx += 1
            left_idx = anchor_idx
            right_idx = min(len(anchors) - 1, anchor_idx + (0 if anchors[anchor_idx] == shape_m else 1))

            candidates: list[str] = []
            for idx in dict.fromkeys(
                [left_idx, right_idx, max(0, left_idx - 1), min(len(anchors) - 1, right_idx + 1)]
            ):
                a_m = anchors[idx]
                if idx not in (left_idx, right_idx) and not (shape_m <= 2 * a_m and a_m <= 2 * shape_m):
                    continue
                candidates.extend(pool_by_anchor[a_m])

            if is_dense and sk_keys_measured:
                has_low_wave_dp = any(
                    not config_from_key(k).get("use_stream_k", False)
                    and (_config_dp_waves(self.problem, config_from_key(k), shape_m) or 99) <= 8
                    for k in candidates
                )
                if has_low_wave_dp:
                    nearby_sk = sorted(
                        (
                            (rate, key)
                            for m_val, rate, key in sk_keys_measured
                            if shape_m // 2 <= m_val <= shape_m * 2
                        ),
                        key=lambda item: item[0],
                    )
                    if nearby_sk:
                        candidates.append(nearby_sk[0][1])

            active_pool[shape_m] = list(dict.fromkeys(candidates))[:max_pool_per_point]

        eval_requests = [
            (shape_m, active_pool[shape_m]) for shape_m in eval_ms if len(active_pool[shape_m]) > 1
        ]
        if eval_requests:
            self._rank_many(eval_requests, require_same_batch=True)
        return eval_ms, active_pool

    def _segment_dp(
        self,
        min_m: int,
        eval_ms: list[int],
        active_pool: dict[int, list[str]],
    ) -> list[tuple[int, int, dict]]:
        """Stage 3 (Segment): exact 1D DP minimizing sum(regret) + num_switches * switch_penalty."""
        n = len(eval_ms)
        is_dense = not self.problem.layer_config.num_experts
        hard_cliff_tol = 0.08
        base_switch = min(0.006, self.options.relative_tolerance)

        best_time = [math.inf] * n
        best_key = [""] * n
        for k, shape_m in enumerate(eval_ms):
            for key in active_pool[shape_m]:
                elapsed = self.timings.get((shape_m, key), math.inf)
                if elapsed < best_time[k]:
                    best_time[k] = elapsed
                    best_key[k] = key

        dp = [math.inf] * n
        choice: list[tuple[int, str]] = [(0, "")] * n

        for j in range(n):
            shape_m_j = eval_ms[j]
            sw_pen = min(0.002, base_switch) if (is_dense and shape_m_j <= 64) else base_switch
            for key in active_pool[shape_m_j]:
                cum_regret = 0.0
                for i in range(j, -1, -1):
                    elapsed = self.timings.get((eval_ms[i], key), math.inf)
                    if not math.isfinite(elapsed) or not math.isfinite(best_time[i]):
                        break
                    regret = elapsed / best_time[i] - 1.0
                    if regret > hard_cliff_tol and not (i == j and key == best_key[j]):
                        break
                    cum_regret += regret
                    prev_cost = dp[i - 1] if i > 0 else 0.0
                    total = prev_cost + cum_regret + sw_pen
                    if total < dp[j]:
                        dp[j] = total
                        choice[j] = (i, key)

        raw_segments: list[tuple[int, int, str]] = []
        j = n - 1
        while j >= 0:
            i, key = choice[j]
            raw_segments.append((i, j, key))
            j = i - 1
        raw_segments.reverse()

        result: list[tuple[int, int, dict]] = []
        for i, j, key in raw_segments:
            lower = min_m - 1 if i == 0 else eval_ms[i - 1]
            upper = eval_ms[j]
            cfg = config_from_key(key)
            if result and result[-1][2] == cfg:
                result[-1] = (result[-1][0], upper, cfg)
            else:
                result.append((lower, upper, cfg))
        return result

    def _extend_tail_safe(
        self,
        intervals: list[tuple[int, int, dict]],
        max_m: int,
    ) -> list[tuple[int, int, dict]]:
        """Extend the final interval to unbounded M without extrapolating low-wave DP cliffs."""
        if not intervals:
            return intervals
        lower, _, final_cfg = intervals[-1]
        num_sms = int(final_cfg.get("num_sms", 0))
        is_sk = bool(final_cfg.get("use_stream_k", False))
        waves = _config_dp_waves(self.problem, final_cfg, max_m)
        is_tail_safe = num_sms == 0 and (
            is_sk or self.problem.use_batch_invariant or waves is None or waves >= 10
        )
        if is_tail_safe:
            return [*intervals[:-1], (lower, _UNBOUNDED_UPPER_M, final_cfg)]

        max_m_keys = {key for m_val, key in self.timings if m_val >= max_m // 2}
        final_key = config_key(final_cfg)
        final_waves = waves or 1
        pool_set: list[str] = []
        if not is_sk and num_sms == 0 and not self.problem.use_batch_invariant:
            sk_flip = self._candidate(self._problem_at(max_m), final_cfg | {"use_stream_k": True}, "tail_sk")
            if sk_flip is not None and sk_flip != final_key:
                pool_set.append(sk_flip)
        for key in max_m_keys:
            if key == final_key:
                continue
            cfg = config_from_key(key)
            if int(cfg.get("num_sms", 0)) != 0:
                continue
            if cfg.get("use_stream_k", False):
                pool_set.append(key)
            else:
                w = _config_dp_waves(self.problem, cfg, max_m) or 0
                if w >= 10 or w >= 2 * final_waves:
                    pool_set.append(key)
        pool_set = list(dict.fromkeys(pool_set))

        if not pool_set:
            return [*intervals[:-1], (lower, _UNBOUNDED_UPPER_M, final_cfg)]

        measure_keys = list(dict.fromkeys([*pool_set, final_key]))
        ranked = self._rank_many([(max_m, measure_keys)], require_same_batch=True)[0]
        tail_key = next((k for k in ranked if k != final_key), None)
        if tail_key is None:
            return [*intervals[:-1], (lower, _UNBOUNDED_UPPER_M, final_cfg)]

        if num_sms == 0:
            t_tail = self.timings.get((max_m, tail_key))
            t_final = self.timings.get((max_m, final_key))
            if t_tail is not None and t_final is not None:
                cliff_factor = (final_waves + 1.0) / final_waves
                if t_tail >= t_final * cliff_factor:
                    return [*intervals[:-1], (lower, _UNBOUNDED_UPPER_M, final_cfg)]

        tail_cfg = config_from_key(tail_key)
        wave_ceil = _dense_integer_wave_boundary(self.problem, final_cfg, max_m)
        m_cap = max(max_m, wave_ceil) if (wave_ceil is not None and num_sms == 0) else max_m
        return [*intervals[:-1], (lower, m_cap, final_cfg), (m_cap, _UNBOUNDED_UPPER_M, tail_cfg)]

    def tune_range(
        self,
        min_m: int,
        max_m: int,
        *,
        anchors: Iterable[int] = (),
        extend_final: bool = False,
    ) -> list[tuple[int, int, dict]]:
        """Return left-open intervals covering [min_m, max_m] (or unbounded when extend_final=True)."""
        if not 1 <= min_m <= max_m:
            raise ValueError("expected 1 <= min_m <= max_m")

        anchor_list = tuple(anchors)
        search_key = self._cache_search_key()
        if self.cache is not None:
            cached_intervals = self.cache.load_range(
                self.problem, min_m, max_m, anchors=anchor_list, search_key=search_key
            )
            if cached_intervals is not None:
                return cached_intervals

        grid_ms = build_range_grid(self.problem, min_m, max_m, self.options, anchors=anchor_list)
        pool_by_anchor = self._discover_pool(grid_ms)
        eval_ms, active_pool = self._evaluate_pool_on_cliffs(grid_ms, pool_by_anchor, min_m, max_m)
        result = self._segment_dp(min_m, eval_ms, active_pool)
        if extend_final:
            result = self._extend_tail_safe(result, max_m)
        if self.cache is not None:
            self.cache.save_range(
                self.problem, min_m, max_m, result, anchors=anchor_list, search_key=search_key
            )
        return result
