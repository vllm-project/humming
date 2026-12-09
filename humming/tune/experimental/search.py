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
    "SearchBudgetExceeded",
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


class SearchBudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class SearchOptions:
    finalists: int | None = None
    relative_tolerance: float = 0.015
    max_measurements: int = 4096
    max_points: int = 512
    candidates_per_strategy: int = 4
    min_step: int = 1
    refine_level: int = 1
    adaptive_step: bool = True

    def __post_init__(self):
        if self.finalists is not None and self.finalists < 1:
            raise ValueError("finalists must be positive")
        for name in ("max_measurements", "max_points", "min_step", "candidates_per_strategy"):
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


def _dense_integer_wave_boundary(problem: TuningProblem, config: dict, shape_m: int) -> int | None:
    """Return the exact M ceiling of `config`'s current integer SM wave at `shape_m`."""
    if problem.gemm_type != GemmType.DENSE:
        return None
    device_sms = problem.device.num_sms
    if not device_sms or "block_shape" not in config:
        return None

    block_m, block_n, _ = config["block_shape"]
    mc_a = config.get("multi_cast_size_a", 1)
    mc_b = config.get("multi_cast_size_b", 1)
    cta_group = config.get("umma_cta_group_size", 1)
    num_ctas_per_sm = config.get("num_ctas_per_sm", 1)
    num_sms_override = config.get("num_sms", 0)

    num_ctas_dim_n = mc_a * cta_group
    num_ctas_dim_m = mc_b
    cluster_size = num_ctas_dim_n * num_ctas_dim_m
    eff_sms = num_sms_override if num_sms_override > 0 else device_sms
    active_clusters = (eff_sms * num_ctas_per_sm) // cluster_size
    if active_clusters <= 0:
        return None

    eff_n = max(1, problem.layer_config.shape_n - problem.layer_config.pad_shape_n)
    n_group_width = block_n * num_ctas_dim_n
    n_groups = max(1, math.ceil(eff_n / n_group_width))
    m_group_height = block_m * num_ctas_dim_m

    m_groups = max(1, math.ceil(shape_m / m_group_height))
    waves = math.ceil((m_groups * n_groups) / active_clusters)
    max_m_groups = (waves * active_clusters) // n_groups
    return max_m_groups * m_group_height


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
        return base_small_step
    if current_m < 256:
        return 16

    effective_waves = (current_m / wave_m) * k_scale
    if effective_waves < 1.5:
        wave_step = 32 if current_m < 512 else 64
    elif effective_waves < 3.0 or current_m < 512:
        wave_step = 64
    elif effective_waves < 6.0:
        wave_step = 128
    elif effective_waves < 12.0:
        wave_step = 256
    else:
        wave_step = 512

    m_floor_thresholds = (
        (32768, 1024),
        (8192, 512),
        (4096, 256),
        (2048, 128),
        (512, 64),
        (256, 32),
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

    base_small_step = 8 if device.sm_version == 90 else 16
    current_m = max(base_small_step, options.min_step)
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
        normalize: Callable[[TuningProblem, dict], dict] = normalize_config,
        refine: Callable[[dict], Iterable[dict]] | None = None,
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
        self.normalize = normalize
        self.refine = refine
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
        self.rejections: list[dict] = []
        self.points: dict[int, PointResult] = {}
        self.measurement_count = 0
        self.probe_ms: set[int] = set()
        self.proposal_counts: dict[tuple[int, str], dict[str, int]] = {}
        self._is_m_independent_normalize = normalize is normalize_config
        self._normalized_cache: dict[str, tuple[str | None, str | None]] = {}

    def _problem_at(self, shape_m: int) -> TuningProblem:
        return dataclasses.replace(self.problem, shape_m=shape_m)

    def _check_point_budget(self, shape_m: int) -> None:
        if len(self.probe_ms | self.points.keys() | {shape_m}) > self.options.max_points:
            raise SearchBudgetExceeded("M-point budget exhausted; no partial interval was published")

    def _candidate(self, problem: TuningProblem, config: dict, source: str) -> str | None:
        raw_key: str | None = None
        if self._is_m_independent_normalize:
            raw_key = config_key(config)
            cached = self._normalized_cache.get(raw_key)
            if cached is not None:
                key, error_reason = cached
                if key is None:
                    self.rejections.append(
                        {"shape_m": problem.shape_m, "source": source, "reason": error_reason}
                    )
                    return None
                self.sources.setdefault(key, set()).add(source)
                return key
        try:
            key = config_key(self.normalize(problem, config))
        except (AssertionError, ValueError) as error:
            reason = str(error)
            if raw_key is not None:
                self._normalized_cache[raw_key] = (None, reason)
            self.rejections.append({"shape_m": problem.shape_m, "source": source, "reason": reason})
            return None
        if raw_key is not None:
            self._normalized_cache[raw_key] = (key, None)
            self._normalized_cache[key] = (key, None)
        self.sources.setdefault(key, set()).add(source)
        return key

    def _validate_interval_key(self, problem: TuningProblem, key: str) -> str | None:
        if self._is_m_independent_normalize and key in self.sources:
            self.sources[key].add("interval")
            return key
        return self._candidate(problem, config_from_key(key), "interval")

    def _measure(self, shape_m: int, key: str) -> float:
        cache_key = shape_m, key
        if cache_key in self.timings:
            return self.timings[cache_key]
        if self.measurement_count >= self.options.max_measurements:
            raise SearchBudgetExceeded("measurement budget exhausted; no partial result was published")
        self.measurement_count += 1
        try:
            time_ms = self.measure(self._problem_at(shape_m), config_from_key(key))
            if not math.isfinite(time_ms) or time_ms <= 0:
                raise CandidateRejected("measurement must be finite and positive")
        except CandidateRejected as error:
            time_ms = math.inf
            self.rejections.append({"shape_m": shape_m, "config": key, "reason": str(error)})
        self.timings[cache_key] = time_ms
        return time_ms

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
            if isinstance(elapsed, CandidateRejected):
                self.rejections.append({"shape_m": shape_m, "config": key, "reason": str(elapsed)})
                recorded_time = math.inf
            elif not math.isfinite(elapsed) or elapsed <= 0:
                self.rejections.append(
                    {"shape_m": shape_m, "config": key, "reason": "measurement must be finite and positive"}
                )
                recorded_time = math.inf
            else:
                recorded_time = elapsed
            self.timings[shape_m, key] = recorded_time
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
            needs_refresh = self._needs_refresh(shape_m, merged_tuple, require_same_batch=require_same_batch)
            if needs_refresh:
                refresh_targets.append((shape_m, merged_tuple))
                pending = list(merged_tuple)
            else:
                pending = [key for key in merged_tuple if (shape_m, key) not in self.timings]
            if not pending:
                continue
            pending_by_request.append((shape_m, pending))
            total_pending += len(pending)
        return pending_by_request, refresh_targets, total_pending

    def _rank(
        self,
        shape_m: int,
        keys: Iterable[str],
        *,
        refresh: bool = False,
        require_same_batch: bool = False,
    ) -> list[str]:
        unique_keys = tuple(dict.fromkeys(keys))
        if self._needs_refresh(shape_m, unique_keys, require_same_batch=require_same_batch):
            refresh = True
        if refresh:
            pending = list(unique_keys)
        else:
            pending = [key for key in unique_keys if (shape_m, key) not in self.timings]
        if pending and self.measurement_count + len(pending) > self.options.max_measurements:
            raise SearchBudgetExceeded("batch exceeds the remaining measurement budget")
        if refresh:
            for key in unique_keys:
                self.timings.pop((shape_m, key), None)
                self._timing_batches.pop((shape_m, key), None)

        measure_many = getattr(self.measure, "measure_many", None)
        if pending and measure_many is not None:
            self.measurement_count += len(pending)
            configs = [config_from_key(key) for key in pending]
            results = measure_many(self._problem_at(shape_m), configs)
            self._record_batch_results(shape_m, pending, results)
        elif pending:
            for key in pending:
                self._measure(shape_m, key)
            self._timing_batch_number += 1
            for key in pending:
                self._timing_batches[shape_m, key] = self._timing_batch_number
        return sorted(
            (key for key in unique_keys if math.isfinite(self.timings.get((shape_m, key), math.inf))),
            key=lambda key: self.timings.get((shape_m, key), math.inf),
        )

    def _rank_many(
        self,
        requests: list[tuple[int, Iterable[str]]],
        *,
        require_same_batch: bool = False,
    ) -> list[list[str]]:
        normalized_requests = [(shape_m, tuple(dict.fromkeys(keys))) for shape_m, keys in requests]
        measure_many_problems = getattr(self.measure, "measure_many_problems", None)
        if measure_many_problems is None or len(normalized_requests) <= 1:
            return [
                self._rank(shape_m, keys, require_same_batch=require_same_batch)
                for shape_m, keys in normalized_requests
            ]

        pending_by_request, refresh_targets, total_pending = self._plan_pending_batches(
            normalized_requests, require_same_batch=require_same_batch
        )
        if pending_by_request:
            if self.measurement_count + total_pending > self.options.max_measurements:
                raise SearchBudgetExceeded("batch exceeds the remaining measurement budget")
            for shape_m, keys in refresh_targets:
                for key in keys:
                    self.timings.pop((shape_m, key), None)
                    self._timing_batches.pop((shape_m, key), None)
            self.measurement_count += total_pending
            problem_requests = [
                (self._problem_at(shape_m), [config_from_key(key) for key in pending])
                for shape_m, pending in pending_by_request
            ]
            batch_results = measure_many_problems(problem_requests)
            if len(batch_results) != len(pending_by_request):
                raise ValueError("batch measurement returned the wrong number of request results")
            for (shape_m, pending), results in zip(pending_by_request, batch_results, strict=True):
                self._record_batch_results(shape_m, pending, results)

        ranked_all: list[list[str]] = []
        for shape_m, keys in normalized_requests:
            ranked_all.append(
                sorted(
                    (key for key in keys if math.isfinite(self.timings.get((shape_m, key), math.inf))),
                    key=lambda key: self.timings.get((shape_m, key), math.inf),
                )
            )
        return ranked_all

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
            generated = 0
            for config in strategy.propose(problem):
                generated += 1
                key = self._candidate(problem, config, strategy.name)
                if key is not None and key not in seen_strategy_keys:
                    seen_strategy_keys.add(key)
                    strategy_keys.append(key)
                    strategy_configs.append(config)
            legal_unique = len(strategy_keys)
            select_fn = getattr(strategy, "select_candidate_indices", None)
            if callable(select_fn):
                selected_indices = select_fn(problem, strategy_configs, self.options.candidates_per_strategy)
                strategy_keys = [strategy_keys[idx] for idx in selected_indices]
            else:
                limit_fn = getattr(strategy, "candidate_limit", None)
                candidate_limit = (
                    limit_fn(problem, self.options.candidates_per_strategy)
                    if callable(limit_fn)
                    else self.options.candidates_per_strategy
                )
                if len(strategy_keys) > candidate_limit:
                    strategy_keys = strategy_keys[:candidate_limit]
            self.proposal_counts[shape_m, strategy.name] = {
                "generated": generated,
                "legal_unique": legal_unique,
                "retained": len(strategy_keys),
            }
            if strategy_keys:
                first_candidates.append(strategy_keys[0])
            keys.extend(strategy_keys)
        unique_keys = list(dict.fromkeys(keys))
        return unique_keys, first_candidates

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
        if self.refine is not None:
            refinements = list(self.refine(seed_config))
        else:
            refinements = []
            for source_name in sorted(seed_sources):
                source_strategy = self._strategies_by_name.get(source_name)
                if source_strategy is not None:
                    try:
                        refinements.extend(source_strategy.refine(problem, seed_config, level=strategy_level))
                    except TypeError:
                        refinements.extend(source_strategy.refine(problem, seed_config))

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
    ) -> list[str]:
        problem = self._problem_at(shape_m)
        seeds = ranked[: self.options.effective_finalists]
        best_time = self.timings[shape_m, ranked[0]]
        # Skip refining runner-up seeds that trail the winner by a wide margin
        # when using geometry-preserving strategy refinement.
        seed_cutoff = best_time * (1 + max(0.15, 3 * self.options.relative_tolerance))
        valid_firsts = [key for key in first_candidates if key in ranked]
        keys = list(dict.fromkeys([*seeds, *valid_firsts]))
        for seed_index, seed in enumerate(seeds):
            if seed_index > 0 and self.refine is None and self.timings[shape_m, seed] > seed_cutoff:
                continue
            keys.extend(self._expand_refinement_keys(problem, seed))
        return list(dict.fromkeys(keys))

    def _tune_many(
        self,
        shape_ms: Iterable[int],
        *,
        refine_level: int | None = None,
        publish_points: bool = True,
    ) -> dict[int, PointResult]:
        eff_refine_level = self.options.refine_level if refine_level is None else refine_level
        use_refine = eff_refine_level > 0
        ordered_ms = list(dict.fromkeys(shape_ms))
        if publish_points:
            pending_ms = [shape_m for shape_m in ordered_ms if shape_m not in self.points]
        else:
            pending_ms = [
                shape_m
                for shape_m in ordered_ms
                if shape_m not in self.points or (shape_m, self.points[shape_m].selected) not in self.timings
            ]
        if not pending_ms:
            return {shape_m: self.points[shape_m] for shape_m in ordered_ms}

        if len(self.probe_ms | self.points.keys() | set(pending_ms)) > self.options.max_points:
            raise SearchBudgetExceeded("M-point budget exhausted; no partial interval was published")

        proposals_by_m: dict[int, list[str]] = {}
        firsts_by_m: dict[int, list[str]] = {}
        for shape_m in pending_ms:
            keys, firsts = self._propose_keys(shape_m)
            proposals_by_m[shape_m] = keys
            firsts_by_m[shape_m] = firsts

        ranked_lists = self._rank_many(
            [(shape_m, proposals_by_m[shape_m]) for shape_m in pending_ms],
            require_same_batch=True,
        )
        ranked_by_m: dict[int, list[str]] = {}
        for shape_m, ranked in zip(pending_ms, ranked_lists, strict=True):
            if not ranked:
                raise ValueError(f"no valid measured candidates at M={shape_m}")
            ranked_by_m[shape_m] = ranked

        if use_refine:
            pre_refine_winners = {shape_m: ranked_by_m[shape_m][0] for shape_m in pending_ms}
            refine_requests: list[tuple[int, list[str]]] = []
            planned_measurements = self.measurement_count
            for shape_m in pending_ms:
                ranked = ranked_by_m[shape_m]
                seeds = ranked[: self.options.effective_finalists]
                refine_keys = self._collect_refinement_keys(shape_m, ranked, firsts_by_m[shape_m])
                if set(refine_keys) - set(seeds):
                    needed = self._estimate_pending_measurements(
                        [(shape_m, refine_keys)], require_same_batch=True
                    )
                    if planned_measurements + needed > self.options.max_measurements:
                        continue
                    planned_measurements += needed
                    refine_requests.append((shape_m, refine_keys))
            if refine_requests:
                refined_lists = self._rank_many(refine_requests, require_same_batch=True)
                for (shape_m, _), refined in zip(refine_requests, refined_lists, strict=True):
                    if refined:
                        ranked_by_m[shape_m] = refined

            if eff_refine_level >= 3:
                round2_requests: list[tuple[int, list[str]]] = []
                planned_measurements = self.measurement_count
                for shape_m in pending_ms:
                    winner = ranked_by_m[shape_m][0]
                    if winner == pre_refine_winners[shape_m]:
                        continue
                    extra_keys = self._expand_refinement_keys(self._problem_at(shape_m), winner, level=2)
                    round2_keys = list(dict.fromkeys([winner, *extra_keys]))
                    if len(round2_keys) > 1:
                        needed = self._estimate_pending_measurements(
                            [(shape_m, round2_keys)], require_same_batch=True
                        )
                        if planned_measurements + needed > self.options.max_measurements:
                            continue
                        planned_measurements += needed
                        round2_requests.append((shape_m, round2_keys))
                if round2_requests:
                    round2_lists = self._rank_many(round2_requests, require_same_batch=True)
                    for (shape_m, _), refined2 in zip(round2_requests, round2_lists, strict=True):
                        if refined2:
                            ranked_by_m[shape_m] = refined2

        results: dict[int, PointResult] = {
            shape_m: self.points[shape_m] for shape_m in ordered_ms if shape_m in self.points
        }
        for shape_m in pending_ms:
            ranked = ranked_by_m[shape_m]
            finalists = tuple(ranked[: self.options.effective_finalists])
            point = PointResult(shape_m, ranked[0], finalists)
            results[shape_m] = point
            if publish_points:
                self.points[shape_m] = point
        return {shape_m: results[shape_m] for shape_m in ordered_ms}

    def tune(self, shape_m: int) -> PointResult:
        if shape_m in self.points:
            return self.points[shape_m]
        self._check_point_budget(shape_m)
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
        point = self._tune_many([shape_m])[shape_m]
        if self.cache is not None:
            self.cache.save_point(
                self.problem,
                shape_m,
                point.config,
                finalists=[config_from_key(key) for key in point.finalists],
                search_key=search_key,
            )
        return point

    def _estimate_pending_measurements(
        self,
        requests: list[tuple[int, Iterable[str]]],
        *,
        require_same_batch: bool = False,
    ) -> int:
        normalized_requests = [(shape_m, tuple(dict.fromkeys(keys))) for shape_m, keys in requests]
        _, _, total_pending = self._plan_pending_batches(
            normalized_requests, require_same_batch=require_same_batch
        )
        return total_pending

    @staticmethod
    def _config_m_unit(key: str) -> int:
        cfg = config_from_key(key)
        block_shape = cfg.get("block_shape")
        if not block_shape:
            return 0
        return int(block_shape[0]) * int(cfg.get("multi_cast_size_b", 1))

    def _coalesce_point_assignments(self, grid_ms: list[int], selected_by_m: dict[int, str]) -> None:
        is_dense = not self.problem.layer_config.num_experts
        prev_key: str | None = None
        for shape_m in grid_ms:
            cur_key = selected_by_m[shape_m]
            if is_dense and shape_m <= 64:
                prev_key = cur_key
                continue
            if prev_key is not None and prev_key != cur_key:
                prev_m_unit = self._config_m_unit(prev_key)
                cur_m_unit = self._config_m_unit(cur_key)
                if is_dense and shape_m <= 512 and prev_m_unit > cur_m_unit:
                    prev_key = cur_key
                    continue
                prev_batch = self._timing_batches.get((shape_m, prev_key))
                cur_batch = self._timing_batches.get((shape_m, cur_key))
                same_batch = prev_batch is not None and prev_batch == cur_batch
                if same_batch:
                    prev_time = self.timings.get((shape_m, prev_key), math.inf)
                    cur_time = self.timings.get((shape_m, cur_key), math.inf)
                    within_tol = (
                        math.isfinite(prev_time)
                        and math.isfinite(cur_time)
                        and prev_time / cur_time - 1.0 <= self.options.relative_tolerance
                    )
                    if within_tol:
                        selected_by_m[shape_m] = prev_key
                        continue
            prev_key = selected_by_m[shape_m]

    @staticmethod
    def _intervals_from_points(
        min_m: int,
        grid_ms: list[int],
        selected_by_m: dict[int, str],
    ) -> list[tuple[int, int, str, list[int]]]:
        intervals: list[tuple[int, int, str, list[int]]] = []
        lower = min_m - 1
        for shape_m in grid_ms:
            key = selected_by_m[shape_m]
            if intervals and intervals[-1][2] == key:
                prev_lo, _, _, prev_ms = intervals[-1]
                prev_ms.append(shape_m)
                intervals[-1] = (prev_lo, shape_m, key, prev_ms)
            else:
                intervals.append((lower, shape_m, key, [shape_m]))
            lower = shape_m
        return intervals

    def _cross_evaluate_boundaries(
        self,
        min_m: int,
        grid_ms: list[int],
        selected_by_m: dict[int, str],
        *,
        max_passes: int,
    ) -> None:
        for _ in range(max_passes):
            intervals = self._intervals_from_points(min_m, grid_ms, selected_by_m)
            if len(intervals) <= 1:
                break

            neighbor_keys_by_m: dict[int, list[str]] = {}
            interval_size_by_m: dict[int, int] = {}
            for idx in range(len(intervals) - 1):
                _, _, left_key, left_ms = intervals[idx]
                _, _, right_key, right_ms = intervals[idx + 1]
                left_edge = left_ms[-1]
                right_edge = right_ms[0]
                interval_size_by_m[left_edge] = len(left_ms)
                interval_size_by_m[right_edge] = len(right_ms)

                if self._validate_interval_key(self._problem_at(left_edge), right_key) is not None:
                    neighbor_keys_by_m.setdefault(left_edge, []).append(right_key)
                if self._validate_interval_key(self._problem_at(right_edge), left_key) is not None:
                    neighbor_keys_by_m.setdefault(right_edge, []).append(left_key)

            swap_requests: list[tuple[int, list[str]]] = []
            planned_measurements = self.measurement_count
            for shape_m in sorted(neighbor_keys_by_m):
                cur_key = selected_by_m[shape_m]
                keys = list(dict.fromkeys([cur_key, *neighbor_keys_by_m[shape_m]]))
                if len(keys) > 1:
                    needed = self._estimate_pending_measurements([(shape_m, keys)], require_same_batch=True)
                    if planned_measurements + needed > self.options.max_measurements:
                        continue
                    planned_measurements += needed
                    swap_requests.append((shape_m, keys))

            if not swap_requests:
                break

            ranked_lists = self._rank_many(swap_requests, require_same_batch=True)
            index_by_m = {shape_m: idx for idx, shape_m in enumerate(grid_ms)}
            updated_ms: set[int] = set()
            for (shape_m, _), ranked in zip(swap_requests, ranked_lists, strict=True):
                if not ranked:
                    continue
                cur_key = selected_by_m[shape_m]
                best_key = ranked[0]
                best_time = self.timings[shape_m, best_key]
                cur_time = self.timings.get((shape_m, cur_key), math.inf)

                # Avoid simultaneous ping-pong when the immediately preceding grid
                # point just switched into cur_key earlier in this same pass.
                m_idx = index_by_m[shape_m]
                prev_m = grid_ms[m_idx - 1] if m_idx > 0 else None
                prev_switched_into_cur = (
                    prev_m is not None and prev_m in updated_ms and selected_by_m[prev_m] == cur_key
                )

                is_dense = not self.problem.layer_config.num_experts
                is_dense_small_m = is_dense and shape_m <= 64
                if interval_size_by_m[shape_m] == 1 and not prev_switched_into_cur and not is_dense_small_m:
                    neighbors = set(neighbor_keys_by_m[shape_m])
                    ranked_neighbors = [key for key in ranked if key in neighbors]
                    if ranked_neighbors:
                        best_neighbor = ranked_neighbors[0]
                        grows_bm_cliff = (
                            is_dense
                            and shape_m <= 512
                            and self._config_m_unit(best_neighbor) > self._config_m_unit(cur_key)
                        )
                        neighbor_time = self.timings[shape_m, best_neighbor]
                        within_tol = neighbor_time / best_time - 1.0 <= self.options.relative_tolerance
                        if not grows_bm_cliff and within_tol:
                            selected_by_m[shape_m] = best_neighbor
                            updated_ms.add(shape_m)
                            continue

                is_meaningfully_faster = not math.isfinite(cur_time) or cur_time / best_time - 1.0 > 0.005
                if best_key != cur_key and is_meaningfully_faster and not prev_switched_into_cur:
                    selected_by_m[shape_m] = best_key
                    updated_ms.add(shape_m)

            if not updated_ms:
                break

    def _absorb_short_intervals(
        self,
        min_m: int,
        grid_ms: list[int],
        selected_by_m: dict[int, str],
        *,
        max_len: int = 2,
    ) -> None:
        """Absorb short noisy islands (len <= max_len) into an adjacent winner within tolerance."""
        intervals = self._intervals_from_points(min_m, grid_ms, selected_by_m)
        if len(intervals) <= 1:
            return

        is_dense = not self.problem.layer_config.num_experts
        short_specs: list[tuple[int, str, list[int], list[str]]] = []
        eval_requests: list[tuple[int, list[str]]] = []
        planned_measurements = self.measurement_count
        for idx, (_, upper, cur_key, interval_ms) in enumerate(intervals):
            if len(interval_ms) > max_len or (is_dense and upper <= 64):
                continue
            neighbors: list[str] = []
            cur_m_unit = self._config_m_unit(cur_key) if (is_dense and upper <= 512) else 0
            if idx > 0:
                left_key = intervals[idx - 1][2]
                if not cur_m_unit or self._config_m_unit(left_key) <= cur_m_unit:
                    neighbors.append(left_key)
            if idx + 1 < len(intervals):
                right_key = intervals[idx + 1][2]
                if not cur_m_unit or self._config_m_unit(right_key) <= cur_m_unit:
                    neighbors.append(right_key)
            neighbors = [key for key in dict.fromkeys(neighbors) if key != cur_key]
            valid_neighbors: list[str] = []
            for neighbor_key in neighbors:
                is_valid_everywhere = all(
                    self._validate_interval_key(self._problem_at(shape_m), neighbor_key) is not None
                    for shape_m in interval_ms
                )
                if is_valid_everywhere:
                    valid_neighbors.append(neighbor_key)
            if not valid_neighbors:
                continue
            keys = [cur_key, *valid_neighbors]
            interval_eval_reqs = [(shape_m, keys) for shape_m in interval_ms]
            needed = self._estimate_pending_measurements(interval_eval_reqs, require_same_batch=True)
            if planned_measurements + needed > self.options.max_measurements:
                continue
            planned_measurements += needed
            short_specs.append((idx, cur_key, interval_ms, valid_neighbors))
            eval_requests.extend(interval_eval_reqs)

        if not eval_requests:
            return

        self._rank_many(eval_requests, require_same_batch=True)
        absorbed_indices: set[int] = set()
        for idx, cur_key, interval_ms, valid_neighbors in short_specs:
            # Avoid chaining absorption into a neighbor that was itself absorbed in this pass.
            eligible_neighbors: list[str] = []
            if idx > 0 and (idx - 1) not in absorbed_indices and intervals[idx - 1][2] in valid_neighbors:
                eligible_neighbors.append(intervals[idx - 1][2])
            if (
                idx + 1 < len(intervals)
                and (idx + 1) not in absorbed_indices
                and intervals[idx + 1][2] in valid_neighbors
            ):
                eligible_neighbors.append(intervals[idx + 1][2])
            eligible_neighbors = list(dict.fromkeys(eligible_neighbors))
            if not eligible_neighbors:
                continue

            best_neighbor: str | None = None
            best_worst_loss = math.inf
            for neighbor_key in eligible_neighbors:
                worst_loss = 0.0
                for shape_m in interval_ms:
                    all_times = [
                        self.timings.get((shape_m, key), math.inf) for key in (cur_key, *valid_neighbors)
                    ]
                    best_time = min(all_times)
                    neighbor_time = self.timings.get((shape_m, neighbor_key), math.inf)
                    if not math.isfinite(best_time) or not math.isfinite(neighbor_time):
                        worst_loss = math.inf
                        break
                    worst_loss = max(worst_loss, neighbor_time / best_time - 1.0)
                if worst_loss < best_worst_loss:
                    best_worst_loss = worst_loss
                    best_neighbor = neighbor_key

            if best_neighbor is not None and best_worst_loss <= self.options.relative_tolerance:
                for shape_m in interval_ms:
                    selected_by_m[shape_m] = best_neighbor
                absorbed_indices.add(idx)

    def _select_boundary_probe_m(
        self,
        left_key: str,
        right_key: str,
        left_edge: int,
        right_edge: int,
    ) -> int | None:
        if right_edge - left_edge <= 1:
            return None

        is_wide_gap = right_edge - left_edge >= 32 and right_edge / left_edge >= 1.12
        if self.problem.gemm_type == GemmType.DENSE:
            left_cfg = config_from_key(left_key)
            right_cfg = config_from_key(right_key)
            left_bm = left_cfg["block_shape"][0]
            right_bm = right_cfg["block_shape"][0]
            has_wave_geom_change = (
                left_bm != right_bm
                or left_cfg["block_shape"][1] != right_cfg["block_shape"][1]
                or left_cfg.get("use_stream_k", False) != right_cfg.get("use_stream_k", False)
                or left_cfg.get("num_ctas_per_sm", 1) != right_cfg.get("num_ctas_per_sm", 1)
                or left_cfg.get("multi_cast_size_a", 1) != right_cfg.get("multi_cast_size_a", 1)
                or left_cfg.get("multi_cast_size_b", 1) != right_cfg.get("multi_cast_size_b", 1)
                or left_cfg.get("umma_cta_group_size", 1) != right_cfg.get("umma_cta_group_size", 1)
            )
            left_is_non_sk = not left_cfg.get("use_stream_k", False)
            if has_wave_geom_change and left_is_non_sk:
                wave_cliff = _dense_integer_wave_boundary(self.problem, left_cfg, left_edge)
                if wave_cliff is not None:
                    if left_edge < wave_cliff < right_edge:
                        return wave_cliff
                    if wave_cliff == left_edge and left_bm != right_bm:
                        return None

            if left_bm != right_bm and (is_wide_gap or (left_edge < 512 and right_edge - left_edge >= 16)):
                m_group_height = left_bm * left_cfg.get("multi_cast_size_b", 1)
                first_mult = ((left_edge // m_group_height) + 1) * m_group_height
                last_mult = ((right_edge - 1) // m_group_height) * m_group_height
                if first_mult <= last_mult:
                    raw_mid = (left_edge + right_edge) // 2
                    nearest = round(raw_mid / m_group_height) * m_group_height
                    return max(first_mult, min(last_mult, nearest))

        if not is_wide_gap:
            return None
        raw_mid = (left_edge + right_edge) // 2
        snapped = ((raw_mid + 8) // 16) * 16
        return snapped if left_edge < snapped < right_edge else raw_mid

    def _probe_wide_boundary_gaps(
        self,
        min_m: int,
        grid_ms: list[int],
        selected_by_m: dict[int, str],
    ) -> list[int]:
        intervals = self._intervals_from_points(min_m, grid_ms, selected_by_m)
        mid_requests: list[tuple[int, list[str]]] = []
        used_points = set(self.probe_ms | self.points.keys() | set(grid_ms))
        planned_measurements = self.measurement_count

        def _queue_probe(probe_m: int, left_k: str, right_k: str) -> None:
            nonlocal planned_measurements
            if probe_m in selected_by_m or probe_m in used_points:
                return
            if len(used_points) + 1 > self.options.max_points:
                return
            problem = self._problem_at(probe_m)
            valid_left = self._validate_interval_key(problem, left_k)
            valid_right = self._validate_interval_key(problem, right_k)
            if valid_left is None or valid_right is None or valid_left == valid_right:
                return
            pair = [valid_left, valid_right]
            needed = self._estimate_pending_measurements([(probe_m, pair)], require_same_batch=True)
            if planned_measurements + needed > self.options.max_measurements:
                return
            used_points.add(probe_m)
            planned_measurements += needed
            mid_requests.append((probe_m, pair))

        for idx in range(len(intervals) - 1):
            _, _, left_key, left_ms = intervals[idx]
            right_lower, right_upper, right_key, right_ms = intervals[idx + 1]
            left_edge = left_ms[-1]
            right_edge = right_ms[0]
            mid_m = self._select_boundary_probe_m(left_key, right_key, left_edge, right_edge)
            if mid_m is not None:
                _queue_probe(mid_m, left_key, right_key)
            if right_upper / max(1, right_lower) >= 1.5:
                right_cfg = config_from_key(right_key)
                left_cfg = config_from_key(left_key)
                if left_cfg.get("block_shape", (0,))[0] != right_cfg.get("block_shape", (0,))[0]:
                    pad_m = _worst_padding_probe_m(self.problem, right_cfg, right_lower, right_upper)
                    if pad_m is not None:
                        _queue_probe(pad_m, left_key, right_key)

        if not mid_requests:
            return grid_ms

        for mid_m, _ in mid_requests:
            self.probe_ms.add(mid_m)
        ranked_mids = self._rank_many(mid_requests, require_same_batch=True)
        added_ms: list[int] = []
        for (mid_m, pair), ranked in zip(mid_requests, ranked_mids, strict=True):
            if not ranked:
                continue
            left_key, right_key = pair
            left_time = self.timings.get((mid_m, left_key), math.inf)
            right_time = self.timings.get((mid_m, right_key), math.inf)
            selected_by_m[mid_m] = left_key if left_time <= right_time else right_key
            added_ms.append(mid_m)

        return sorted([*grid_ms, *added_ms]) if added_ms else grid_ms

    def _swap_boundary_configs(
        self,
        min_m: int,
        grid_ms: list[int],
        selected_by_m: dict[int, str],
        *,
        max_passes: int = 2,
        refine_wide_gaps: bool = False,
    ) -> list[int]:
        """Cross-evaluate neighbor winners across interval transitions.

        At each boundary between adjacent intervals, test both configs on both
        adjacent grid points in one batch (zero extra compiles). This recovers
        winning configs not proposed at a neighbor M, absorbs noisy single-point
        islands, and optionally sharpens wide transitions at their midpoint.
        """
        self._cross_evaluate_boundaries(min_m, grid_ms, selected_by_m, max_passes=max_passes)
        if not refine_wide_gaps:
            return grid_ms
        # Run up to two midpoint bisection rounds so DP<->SK wave cliffs (e.g. gap 64 -> 32 -> 16)
        # are localized without extra kernel compiles.
        for _ in range(2):
            next_grid_ms = self._probe_wide_boundary_gaps(min_m, grid_ms, selected_by_m)
            if len(next_grid_ms) == len(grid_ms):
                break
            grid_ms = next_grid_ms
        return grid_ms

    def _refine_intervals(
        self,
        intervals: list[tuple[int, int, str, list[int]]],
    ) -> list[tuple[int, int, str, list[int]]]:
        interval_evals: list[tuple[int, list[int], list[str]]] = []
        rank_requests: list[tuple[int, list[str]]] = []
        seen_requests: set[tuple[int, tuple[str, ...]]] = set()
        planned_measurements = self.measurement_count

        # Deduplicate refinement expansion for identical seeds in the same M regime
        # (small vs mid/large) by expanding once at the widest interval owning that seed.
        num_finalists = self.options.effective_finalists
        seed_cutoff_ratio = 1.0 + max(0.04, 2.0 * self.options.relative_tolerance)
        interval_seeds: list[list[str]] = []
        representative_m_by_seed: dict[tuple[str, bool], tuple[int, int]] = {}
        for lower, upper, winner_key, interval_ms in intervals:
            rep_m = interval_ms[len(interval_ms) // 2]
            span = upper - lower
            seeds = [winner_key]
            if num_finalists > 1 and self.refine is None:
                measured_at_rep = sorted(
                    (
                        (elapsed, key)
                        for (m_val, key), elapsed in self.timings.items()
                        if m_val == rep_m and math.isfinite(elapsed)
                    ),
                    key=lambda item: item[0],
                )
                winner_time = self.timings.get((rep_m, winner_key), math.inf)
                if measured_at_rep:
                    ref_time = min(winner_time, measured_at_rep[0][0])
                    cutoff = ref_time * seed_cutoff_ratio
                    winner_cfg = config_from_key(winner_key)
                    seen_macro = {(tuple(winner_cfg["block_shape"]), bool(winner_cfg["use_stream_k"]))}
                    for elapsed, key in measured_at_rep:
                        if len(seeds) >= num_finalists or elapsed > cutoff:
                            break
                        if key == winner_key:
                            continue
                        cfg = config_from_key(key)
                        macro = (tuple(cfg["block_shape"]), bool(cfg["use_stream_k"]))
                        if macro in seen_macro:
                            continue
                        seen_macro.add(macro)
                        seeds.append(key)
            interval_seeds.append(seeds)
            for seed_key in seeds:
                regime_key = (seed_key, upper <= 256)
                prev = representative_m_by_seed.get(regime_key)
                if prev is None or span > prev[0]:
                    representative_m_by_seed[regime_key] = (span, rep_m)

        expanded_cache: dict[tuple[str, bool], list[str]] = {}
        for regime_key, (_, rep_m) in representative_m_by_seed.items():
            seed_key, _ = regime_key
            expanded_cache[regime_key] = list(
                dict.fromkeys([seed_key, *self._expand_refinement_keys(self._problem_at(rep_m), seed_key)])
            )

        for interval_index, (lower, upper, _winner_key, interval_ms) in enumerate(intervals):
            span_ratio = interval_ms[-1] / interval_ms[0]
            if len(interval_ms) <= 1:
                rep_ms = [upper]
            elif span_ratio < 1.5:
                rep_ms = [interval_ms[len(interval_ms) // 2]]
            elif len(interval_ms) >= 3 and span_ratio >= 2.5:
                rep_ms = [interval_ms[0], interval_ms[len(interval_ms) // 2], interval_ms[-1]]
            else:
                rep_ms = [interval_ms[0], interval_ms[-1]]

            candidate_keys: list[str] = []
            for seed_key in interval_seeds[interval_index]:
                candidate_keys.extend(expanded_cache[(seed_key, upper <= 256)])
            candidate_keys = list(dict.fromkeys(candidate_keys))
            if upper - lower >= 32 and (
                not self.problem.layer_config.num_experts or (len(interval_ms) >= 2 and span_ratio >= 1.5)
            ):
                # Probe the worst padding cliff across the largest-block_m seed so a runner-up
                # with a larger block_m cannot steal the interval on an aligned endpoint.
                largest_seed = max(interval_seeds[interval_index], key=self._config_m_unit)
                pad_m = _worst_padding_probe_m(self.problem, config_from_key(largest_seed), lower, upper)
                if pad_m is not None:
                    rep_ms.append(pad_m)

            # Guard against DP (non-Stream-K) wave cliffs inside narrow intervals:
            # if any DP candidate crosses a wave boundary between rep_ms[0] and upper,
            # evaluate at upper as well so a mid-interval 1->2 wave cliff cannot win.
            if len(interval_ms) >= 2 and upper not in rep_ms and not self.problem.layer_config.num_experts:
                num_sms = self.problem.device.num_sms or 0
                shape_n = self.problem.layer_config.shape_n - self.problem.layer_config.pad_shape_n
                if num_sms > 0:
                    probe_m = rep_ms[0]
                    for key in candidate_keys:
                        cfg = config_from_key(key)
                        if cfg.get("use_stream_k", False):
                            continue
                        bm, bn, _ = cfg["block_shape"]
                        ctas = max(1, int(cfg.get("num_ctas_per_sm", 1)))
                        grid = num_sms * ctas
                        n_tiles = max(1, math.ceil(shape_n / bn))
                        waves_probe = math.ceil((math.ceil(probe_m / bm) * n_tiles) / grid)
                        waves_upper = math.ceil((math.ceil(upper / bm) * n_tiles) / grid)
                        if waves_probe <= 4 and waves_upper > waves_probe:
                            rep_ms.append(upper)
                            break

            rep_ms = list(dict.fromkeys(rep_ms))
            if len(candidate_keys) <= 1:
                continue

            interval_requests: list[tuple[int, list[str]]] = []
            interval_dedup_keys: list[tuple[int, tuple[str, ...]]] = []
            for shape_m in rep_ms:
                problem = self._problem_at(shape_m)
                valid_keys = [
                    valid_key
                    for key in candidate_keys
                    if (valid_key := self._validate_interval_key(problem, key)) is not None
                ]
                dedup_key = (shape_m, tuple(valid_keys))
                if valid_keys and dedup_key not in seen_requests:
                    interval_dedup_keys.append(dedup_key)
                    interval_requests.append((shape_m, valid_keys))

            needed = self._estimate_pending_measurements(interval_requests, require_same_batch=True)
            if planned_measurements + needed > self.options.max_measurements:
                continue

            planned_measurements += needed
            seen_requests.update(interval_dedup_keys)
            rank_requests.extend(interval_requests)
            interval_evals.append((interval_index, rep_ms, candidate_keys))

        if not rank_requests:
            return intervals

        self._rank_many(rank_requests, require_same_batch=True)
        updated = list(intervals)
        min_refine_gain = 0.005
        for interval_index, rep_ms, candidate_keys in interval_evals:
            lower, upper, winner_key, interval_ms = updated[interval_index]
            losses = dict.fromkeys(candidate_keys, 0.0)
            for shape_m in rep_ms:
                valid_times = [self.timings.get((shape_m, key), math.inf) for key in candidate_keys]
                best = min(valid_times)
                if not math.isfinite(best):
                    continue
                for key, elapsed in zip(candidate_keys, valid_times, strict=True):
                    losses[key] = max(losses[key], elapsed / best - 1)
            best_key = min(candidate_keys, key=losses.__getitem__)
            if losses[winner_key] <= losses[best_key] + min_refine_gain:
                best_key = winner_key
            updated[interval_index] = (lower, upper, best_key, interval_ms)
        return updated

    def _split_padding_intervals(
        self,
        intervals: list[tuple[int, int, str, list[int]]],
    ) -> list[tuple[int, int, str, list[int]]]:
        """Split dense intervals where an already-measured config avoids a block_m padding cliff.

        When a winner ``bm_w`` steps up to ``k`` M-tiles right after ``lower``, an
        already-compiled candidate ``alt`` with ``m_cap = ceil((lower+1)/bm_alt)*bm_alt``
        falling strictly inside ``(lower, upper)`` can save >=10% padded rows on
        ``(lower, m_cap]`` (either via a larger ``bm`` needing ``k-1`` tiles or a tighter
        smaller ``bm``). Only already-measured keys are probed so zero new compiles occur.
        """
        if self.problem.layer_config.num_experts or not intervals:
            return intervals

        measured_by_key: dict[str, list[tuple[int, float]]] = {}
        for (shape_m, key), elapsed in self.timings.items():
            if math.isfinite(elapsed):
                measured_by_key.setdefault(key, []).append((shape_m, elapsed))
        if len(measured_by_key) <= 1:
            return intervals

        key_m_unit: dict[str, int] = {}
        for key in measured_by_key:
            cfg = config_from_key(key)
            block_shape = cfg.get("block_shape")
            if not block_shape:
                continue
            m_unit = int(block_shape[0]) * int(cfg.get("multi_cast_size_b", 1))
            if m_unit > 0:
                key_m_unit[key] = m_unit

        # Each plan item: (interval_index, cliff_lo, cliff_hi, [(m_cap, valid_keys), ...])
        split_plans: list[tuple[int, list[tuple[int, int, list[tuple[int, list[str]]]]]]] = []
        rank_requests: list[tuple[int, list[str]]] = []
        seen_requests: set[tuple[int, tuple[str, ...]]] = set()
        used_points = set(self.probe_ms | self.points.keys())
        planned_measurements = self.measurement_count

        for interval_index, (lower, upper, winner_key, _) in enumerate(intervals):
            if upper - lower < 16 or winner_key not in key_m_unit:
                continue
            winner_unit = key_m_unit[winner_key]
            # Check both the interval start and every interior k * winner_unit cliff (k <= 7).
            cliff_starts = [lower]
            first_k = (lower // winner_unit) + 1
            for k in range(max(1, first_k), 8):
                boundary = k * winner_unit
                if lower < boundary < upper:
                    cliff_starts.append(boundary)

            nearby_lo = max(1, lower // 2)
            nearby_hi = upper * 2
            cliff_plans: list[tuple[int, int, list[tuple[int, list[str]]]]] = []
            for idx, cliff_lo in enumerate(cliff_starts):
                cliff_hi = cliff_starts[idx + 1] if idx + 1 < len(cliff_starts) else upper
                if cliff_hi - cliff_lo < 16:
                    continue
                winner_tiles = math.ceil((cliff_lo + 1) / winner_unit)
                if winner_tiles > 8:
                    continue
                winner_padded = winner_tiles * winner_unit

                best_alt_by_cap: dict[int, tuple[float, str]] = {}
                for alt_key, alt_unit in key_m_unit.items():
                    if alt_key == winner_key or alt_unit == winner_unit:
                        continue
                    alt_tiles = math.ceil((cliff_lo + 1) / alt_unit)
                    m_cap = alt_tiles * alt_unit
                    if not (cliff_lo < m_cap < cliff_hi) or m_cap > 0.94 * winner_padded:
                        continue
                    nearby_rates = [
                        elapsed / m_val
                        for m_val, elapsed in measured_by_key[alt_key]
                        if nearby_lo <= m_val <= nearby_hi and m_val > 0
                    ]
                    if not nearby_rates:
                        continue
                    ref_rate = min(nearby_rates)
                    prev = best_alt_by_cap.get(m_cap)
                    if prev is None or ref_rate < prev[0]:
                        best_alt_by_cap[m_cap] = (ref_rate, alt_key)

                if not best_alt_by_cap:
                    continue
                # Prefer up to 3 split points per cliff with the fastest per-row throughput,
                # so slow tiny-bm configs cannot evict viable medium-bm cliff-covering tiles.
                chosen_caps = sorted(best_alt_by_cap.items(), key=lambda item: item[1][0])[:3]
                cliff_probes: list[tuple[int, list[str]]] = []
                for m_cap, (_, alt_key) in chosen_caps:
                    if m_cap not in used_points and len(used_points) + 1 > self.options.max_points:
                        continue
                    problem = self._problem_at(m_cap)
                    valid_keys = [
                        valid_key
                        for key in (winner_key, alt_key)
                        if (valid_key := self._validate_interval_key(problem, key)) is not None
                    ]
                    if len(valid_keys) < 2:
                        continue
                    dedup_key = (m_cap, tuple(valid_keys))
                    if dedup_key not in seen_requests:
                        needed = self._estimate_pending_measurements(
                            [(m_cap, valid_keys)], require_same_batch=True
                        )
                        if planned_measurements + needed > self.options.max_measurements:
                            continue
                        planned_measurements += needed
                        seen_requests.add(dedup_key)
                        rank_requests.append((m_cap, valid_keys))
                    used_points.add(m_cap)
                    cliff_probes.append((m_cap, valid_keys))
                if cliff_probes:
                    cliff_plans.append((cliff_lo, cliff_hi, cliff_probes))
            if cliff_plans:
                split_plans.append((interval_index, cliff_plans))

        if not rank_requests:
            return intervals

        self._rank_many(rank_requests, require_same_batch=True)
        plan_by_index = dict(split_plans)
        min_split_gain = max(0.03, self.options.relative_tolerance)
        split_result: list[tuple[int, int, str, list[int]]] = []
        for interval_index, interval in enumerate(intervals):
            cliff_plans = plan_by_index.get(interval_index)
            if not cliff_plans:
                split_result.append(interval)
                continue
            lower, upper, winner_key, _ = interval
            cursor = lower
            for cliff_lo, _, probes in cliff_plans:
                best_split: tuple[int, str, float] | None = None
                for m_cap, valid_keys in probes:
                    winner_time = self.timings.get((m_cap, winner_key), math.inf)
                    if not math.isfinite(winner_time) or winner_time <= 0.0:
                        continue
                    for alt_key in valid_keys:
                        if alt_key == winner_key:
                            continue
                        alt_time = self.timings.get((m_cap, alt_key), math.inf)
                        if not math.isfinite(alt_time) or alt_time <= 0.0:
                            continue
                        gain = winner_time / alt_time - 1.0
                        if gain > min_split_gain and (best_split is None or gain > best_split[2]):
                            best_split = (m_cap, alt_key, gain)
                if best_split is None:
                    continue
                m_cap, alt_key, _ = best_split
                if len(self.probe_ms) >= self.options.max_points and m_cap not in self.probe_ms:
                    continue
                if cliff_lo > cursor:
                    split_result.append((cursor, cliff_lo, winner_key, [cliff_lo]))
                self.probe_ms.add(m_cap)
                split_result.append((cliff_lo, m_cap, alt_key, [m_cap]))
                cursor = m_cap
            if cursor < upper:
                split_result.append((cursor, upper, winner_key, [upper]))
        return split_result

    def tune_range(
        self,
        min_m: int,
        max_m: int,
        *,
        anchors: Iterable[int] = (),
    ) -> list[tuple[int, int, dict]]:
        """Return left-open intervals covering exactly [min_m, max_m].

        Samples an NK-aware M grid in one coarse batch, merges adjacent points
        within tolerance, cross-evaluates configs across interval transitions,
        and batch-refines surviving intervals followed by a final boundary swap.
        Budget exhaustion raises instead of publishing a partial schedule.
        """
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
        coarse = self._tune_many(grid_ms, refine_level=0, publish_points=False)
        selected_by_m = {shape_m: coarse[shape_m].selected for shape_m in grid_ms}

        self._coalesce_point_assignments(grid_ms, selected_by_m)
        grid_ms = self._swap_boundary_configs(
            min_m, grid_ms, selected_by_m, max_passes=2, refine_wide_gaps=False
        )
        self._absorb_short_intervals(min_m, grid_ms, selected_by_m, max_len=2)

        refine_level = self.options.refine_level
        if refine_level > 0:
            intervals = self._intervals_from_points(min_m, grid_ms, selected_by_m)
            refined = self._refine_intervals(intervals)
            if refine_level >= 3:
                changed_indices = [
                    idx
                    for idx, (old_iv, new_iv) in enumerate(zip(intervals, refined, strict=True))
                    if new_iv[2] != old_iv[2]
                ]
                if changed_indices:
                    changed_intervals = [refined[idx] for idx in changed_indices]
                    refined_round2 = self._refine_intervals(changed_intervals)
                    for idx, new_iv in zip(changed_indices, refined_round2, strict=True):
                        refined[idx] = new_iv
            for _, _, best_key, interval_ms in refined:
                for shape_m in interval_ms:
                    selected_by_m[shape_m] = best_key
            grid_ms = self._swap_boundary_configs(
                min_m, grid_ms, selected_by_m, max_passes=2, refine_wide_gaps=True
            )
            self._absorb_short_intervals(min_m, grid_ms, selected_by_m, max_len=1)
        else:
            grid_ms = self._swap_boundary_configs(
                min_m, grid_ms, selected_by_m, max_passes=1, refine_wide_gaps=True
            )

        self.probe_ms.update(grid_ms)
        final_intervals = self._intervals_from_points(min_m, grid_ms, selected_by_m)
        final_intervals = self._split_padding_intervals(final_intervals)
        result = [(lower, upper, config_from_key(key)) for lower, upper, key, _ in final_intervals]
        if self.cache is not None:
            self.cache.save_range(
                self.problem, min_m, max_m, result, anchors=anchor_list, search_key=search_key
            )
        return result
