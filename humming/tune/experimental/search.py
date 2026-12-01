"""Budgeted candidate racing and measured M intervals, independent of timing APIs."""

import dataclasses
import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum

from humming import dtypes
from humming.config import ComputeConfig, GemmType, MmaType, TuningConfig
from humming.config.mma import get_mxmma_scale_config
from humming.kernel.humming import HummingKernel
from humming.tune.candidate import TuningProblem
from humming.tune.sm100 import Sm100UmmaHeuristics
from humming.tune.strategies import Strategy, get_default_strategies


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
        scale_word_k = 4 * layer.input_scale_group_size
        has_aligned_words = config["block_shape"][2] % scale_word_k == 0
        has_aligned_rows = math.ceil((layer.shape_k - layer.pad_shape_k) / scale_word_k) % 4 == 0
        can_load_rows = config["mma_type"] == "umma" and has_aligned_words and has_aligned_rows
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
    if "mma_type" not in config:
        raise ValueError("strategies must explicitly select an MMA backend")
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
    if kernel.estimated_smem_size > problem.device.max_smem_size:
        raise ValueError("candidate exceeds per-block shared memory")
    if kernel.estimated_smem_size * residency > problem.device.resident_smem_size:
        raise ValueError("candidate exceeds shared memory at requested residency")
    if kernel.num_threads * residency > problem.device.max_threads_per_sm:
        raise ValueError("candidate exceeds threads at requested residency")
    if kernel.mma_type == MmaType.UMMA:
        tmem_columns = Sm100UmmaHeuristics._get_tmem_columns(
            layer, kernel.block_shape, stages, residency, kernel.umma_cta_group_size
        )
        if tmem_columns * residency > 512:
            raise ValueError("candidate exceeds tensor memory at requested residency")
    normalized = kernel.to_dict(TuningConfig)
    normalized.pop("use_pdl")
    return normalized | {"num_sms": num_sms}


def refine_config(config: dict) -> Iterable[dict]:
    """Small fallback changes around measured seeds; each one is normalized and validated."""
    if config.get("mma_type") in ("umma", MmaType.UMMA):
        return
    for stages in (config["num_stages"] - 1, config["num_stages"] + 1):
        if 2 <= stages <= 8:
            yield config | {"num_stages": stages}
    ctas = config["num_ctas_per_sm"]
    for residency in (ctas - 1, ctas + 1):
        if 1 <= residency <= 4:
            yield config | {"num_ctas_per_sm": residency}
    yield config | {"evict_weights_first": not config.get("evict_weights_first", False)}
    if config.get("mma_type") == "wgmma":
        yield config | {"wgmma_split_issue_wait": not config.get("wgmma_split_issue_wait", False)}


class CandidateRejected(ValueError):
    """A prepared candidate failed correctness or compilation checks."""


class SearchBudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class SearchOptions:
    finalists: int = 2
    relative_tolerance: float = 0.03
    max_measurements: int = 4096
    max_points: int = 512
    candidates_per_strategy: int = 4
    min_step: int = 1
    refine: bool = True
    adaptive_step: bool = True

    def __post_init__(self):
        if self.finalists not in (1, 2):
            raise ValueError("finalists must be 1 or 2")
        for name in ("max_measurements", "max_points", "min_step", "candidates_per_strategy"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not math.isfinite(self.relative_tolerance) or self.relative_tolerance < 0:
            raise ValueError("relative_tolerance must be finite and nonnegative")


def build_range_grid(
    problem: TuningProblem,
    min_m: int,
    max_m: int,
    options: SearchOptions,
    *,
    anchors: Iterable[int] = (),
) -> list[int]:
    """Build an NK-aware M sampling grid covering [min_m, max_m].

    Small M stays fine to resolve tile padding cliffs; medium and large M relax
    their step according to SM wave height (from N) and K depth, since large N
    and deep K reach multi-wave steady state much earlier than small N/K.
    """
    points = {min_m, max_m}
    points.update(m for m in anchors if min_m <= m <= max_m)
    if min_m == max_m:
        return [min_m]

    if not options.adaptive_step:
        points.update(range(min_m, max_m + 1, options.min_step))
        return sorted(points)

    layer, device = problem.layer_config, problem.device
    shape_n = max(1, layer.shape_n - layer.pad_shape_n)
    shape_k = max(1, layer.shape_k - layer.pad_shape_k)
    num_sms = device.num_sms or 128
    num_experts = layer.num_experts or 0

    ref_block_n = 256 if shape_n >= 1024 else 128
    ref_block_m = 128
    n_tiles = max(1, math.ceil(shape_n / ref_block_n))
    wave_m = ref_block_m * max(1.0, num_sms / n_tiles)
    if num_experts > 0:
        wave_m = max(wave_m, 64.0 * num_experts)

    if shape_k >= 8192:
        k_scale = 2.0
    elif shape_k <= 2048:
        k_scale = 0.75
    else:
        k_scale = 1.0

    if options.min_step <= 8:
        points.update(m for m in (1, 2, 4, 8) if min_m <= m <= max_m)

    base_small_step = 8 if device.sm_version == 90 else 16
    current_m = max(base_small_step, options.min_step)
    while current_m < max_m:
        if current_m >= min_m:
            points.add(current_m)

        if current_m < 64:
            step = base_small_step
        elif current_m < 256:
            step = 16
        else:
            effective_waves = (current_m / wave_m) * k_scale
            if effective_waves < 1.5:
                wave_step = 16 if current_m < 512 else 32
            elif effective_waves < 3.0:
                wave_step = 64
            elif effective_waves < 6.0:
                wave_step = 128
            elif effective_waves < 12.0:
                wave_step = 256
            else:
                wave_step = 512

            if current_m >= 32768:
                m_floor = 1024
            elif current_m >= 16384:
                m_floor = 512
            elif current_m >= 8192:
                m_floor = 256
            elif current_m >= 4096:
                m_floor = 128
            elif current_m >= 2048:
                m_floor = 64
            elif current_m >= 512:
                m_floor = 32
            else:
                m_floor = 16
            step = max(wave_step, m_floor)

        step = max(step, options.min_step)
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
    ):
        self.problem = problem
        self.measure = measure
        self.strategies = tuple(get_default_strategies() if strategies is None else strategies)
        if not self.strategies or len({s.name for s in self.strategies}) != len(self.strategies):
            raise ValueError("strategies must be nonempty and have unique names")
        self._strategies_by_name = {strategy.name: strategy for strategy in self.strategies}
        self.options = options or SearchOptions()
        self.normalize = normalize
        self.refine = refine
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
        self._proposed_keys_by_m: dict[int, tuple[str, ...]] = {}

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
            invalid_time = not isinstance(elapsed, CandidateRejected)
            invalid_time = invalid_time and (not math.isfinite(elapsed) or elapsed <= 0)
            if invalid_time:
                elapsed = CandidateRejected("measurement must be finite and positive")
            if isinstance(elapsed, CandidateRejected):
                self.rejections.append({"shape_m": shape_m, "config": key, "reason": str(elapsed)})
                elapsed = math.inf
            self.timings[shape_m, key] = elapsed
        self._timing_batch_number += 1
        for key in pending:
            self._timing_batches[shape_m, key] = self._timing_batch_number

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
            for key in unique_keys:
                self.timings.pop((shape_m, key), None)
                self._timing_batches.pop((shape_m, key), None)
        pending = [key for key in unique_keys if (shape_m, key) not in self.timings]
        measure_many = getattr(self.measure, "measure_many", None)
        if pending and measure_many is not None:
            if self.measurement_count + len(pending) > self.options.max_measurements:
                raise SearchBudgetExceeded("batch exceeds the remaining measurement budget")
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
            (key for key in unique_keys if math.isfinite(self.timings[shape_m, key])),
            key=lambda key: self.timings[shape_m, key],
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

        pending_by_request: list[tuple[int, list[str]]] = []
        seen_pending: set[tuple[int, tuple[str, ...]]] = set()
        total_pending = 0
        for shape_m, keys in normalized_requests:
            if not keys:
                continue
            needs_refresh = self._needs_refresh(shape_m, keys, require_same_batch=require_same_batch)
            if needs_refresh:
                for key in keys:
                    self.timings.pop((shape_m, key), None)
                    self._timing_batches.pop((shape_m, key), None)
            pending = [key for key in keys if (shape_m, key) not in self.timings]
            if not pending:
                continue
            dedup_key = (shape_m, tuple(pending))
            if dedup_key in seen_pending:
                continue
            seen_pending.add(dedup_key)
            pending_by_request.append((shape_m, pending))
            total_pending += len(pending)

        if pending_by_request:
            if self.measurement_count + total_pending > self.options.max_measurements:
                raise SearchBudgetExceeded("batch exceeds the remaining measurement budget")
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
                    (key for key in keys if math.isfinite(self.timings[shape_m, key])),
                    key=lambda key: self.timings[shape_m, key],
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
            generated = 0
            for config in strategy.propose(problem):
                generated += 1
                key = self._candidate(problem, config, strategy.name)
                if key is not None:
                    strategy_keys.append(key)
            strategy_keys = list(dict.fromkeys(strategy_keys))
            legal_unique = len(strategy_keys)
            if len(strategy_keys) > self.options.candidates_per_strategy:
                strategy_keys = strategy_keys[: self.options.candidates_per_strategy]
            self.proposal_counts[shape_m, strategy.name] = {
                "generated": generated,
                "legal_unique": legal_unique,
                "retained": len(strategy_keys),
            }
            if strategy_keys:
                first_candidates.append(strategy_keys[0])
            keys.extend(strategy_keys)
        unique_keys = list(dict.fromkeys(keys))
        self._proposed_keys_by_m[shape_m] = tuple(unique_keys)
        return unique_keys, first_candidates

    def _collect_refinement_keys(
        self,
        shape_m: int,
        ranked: list[str],
        first_candidates: list[str],
    ) -> list[str]:
        problem = self._problem_at(shape_m)
        seeds = ranked[: self.options.finalists]
        best_time = self.timings[shape_m, ranked[0]]
        # Skip refining runner-up seeds that trail the winner by a wide margin
        # when using geometry-preserving strategy refinement.
        seed_cutoff = best_time * (1 + max(0.15, 3 * self.options.relative_tolerance))
        valid_firsts = [key for key in first_candidates if key in ranked]
        keys = list(dict.fromkeys([*seeds, *valid_firsts]))
        for seed_index, seed in enumerate(seeds):
            if seed_index > 0 and self.refine is None and self.timings[shape_m, seed] > seed_cutoff:
                continue
            seed_config = config_from_key(seed)
            if self.refine is not None:
                refinements = list(self.refine(seed_config))
            else:
                refinements = []
                source_names = sorted(self.sources.get(seed, set()) - {"refine"})
                for source_name in source_names:
                    source_strategy = self._strategies_by_name.get(source_name)
                    if source_strategy is not None:
                        refinements.extend(source_strategy.refine(problem, seed_config))
            for config in refinements:
                key = self._candidate(problem, config, "refine")
                if key is not None:
                    keys.append(key)
                    sources = self.sources[seed] - {"refine"}
                    self.refinement_sources.setdefault(key, set()).update(sources)
        return list(dict.fromkeys(keys))

    def _tune_many(self, shape_ms: Iterable[int], *, refine: bool | None = None) -> dict[int, PointResult]:
        use_refine = self.options.refine if refine is None else refine
        ordered_ms = list(dict.fromkeys(shape_ms))
        pending_ms = [shape_m for shape_m in ordered_ms if shape_m not in self.points]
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
            refine_requests: list[tuple[int, list[str]]] = []
            for shape_m in pending_ms:
                ranked = ranked_by_m[shape_m]
                seeds = ranked[: self.options.finalists]
                refine_keys = self._collect_refinement_keys(shape_m, ranked, firsts_by_m[shape_m])
                has_extra_keys = len(refine_keys) > len(seeds) or any(key not in seeds for key in refine_keys)
                if has_extra_keys:
                    refine_requests.append((shape_m, refine_keys))
            if refine_requests:
                refined_lists = self._rank_many(refine_requests, require_same_batch=True)
                for (shape_m, _), refined in zip(refine_requests, refined_lists, strict=True):
                    if not refined:
                        raise ValueError(f"no valid measured candidates after refinement at M={shape_m}")
                    ranked_by_m[shape_m] = refined

        for shape_m in pending_ms:
            ranked = ranked_by_m[shape_m]
            finalists = tuple(ranked[: self.options.finalists])
            self.points[shape_m] = PointResult(shape_m, ranked[0], finalists)
        return {shape_m: self.points[shape_m] for shape_m in ordered_ms}

    def tune(self, shape_m: int) -> PointResult:
        if shape_m in self.points:
            return self.points[shape_m]
        self._check_point_budget(shape_m)
        return self._tune_many([shape_m])[shape_m]

    def _probe(self, shape_m: int, keys: Iterable[str]) -> PointResult:
        """Check existing finalists at an intermediate M without expanding strategies."""
        if shape_m in self.points:
            return self.points[shape_m]
        self._check_point_budget(shape_m)
        self.probe_ms.add(shape_m)
        problem = self._problem_at(shape_m)
        valid = [self._validate_interval_key(problem, key) for key in keys]
        ranked = self._rank(shape_m, (key for key in valid if key is not None), require_same_batch=True)
        if not ranked:
            return self.tune(shape_m)
        finalists = tuple(ranked[: self.options.finalists])
        return PointResult(shape_m, ranked[0], finalists)

    def _estimate_pending_measurements(
        self,
        requests: list[tuple[int, Iterable[str]]],
        *,
        require_same_batch: bool = False,
    ) -> int:
        seen_pending: set[tuple[int, tuple[str, ...]]] = set()
        total_pending = 0
        for shape_m, keys in requests:
            unique_keys = tuple(dict.fromkeys(keys))
            if not unique_keys:
                continue
            needs_refresh = self._needs_refresh(shape_m, unique_keys, require_same_batch=require_same_batch)
            pending = (
                list(unique_keys)
                if needs_refresh
                else [key for key in unique_keys if (shape_m, key) not in self.timings]
            )
            if not pending:
                continue
            dedup_key = (shape_m, tuple(pending))
            if dedup_key not in seen_pending:
                seen_pending.add(dedup_key)
                total_pending += len(pending)
        return total_pending

    def _coalesce_point_assignments(self, grid_ms: list[int], selected_by_m: dict[int, str]) -> None:
        prev_key: str | None = None
        for shape_m in grid_ms:
            cur_key = selected_by_m[shape_m]
            if prev_key is not None and prev_key != cur_key:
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
            for shape_m in sorted(neighbor_keys_by_m):
                cur_key = selected_by_m[shape_m]
                keys = list(dict.fromkeys([cur_key, *neighbor_keys_by_m[shape_m]]))
                if len(keys) > 1:
                    swap_requests.append((shape_m, keys))

            if not swap_requests:
                break
            pending_needed = self._estimate_pending_measurements(swap_requests, require_same_batch=True)
            if self.measurement_count + pending_needed > self.options.max_measurements:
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

                if interval_size_by_m[shape_m] == 1 and not prev_switched_into_cur:
                    neighbors = set(neighbor_keys_by_m[shape_m])
                    ranked_neighbors = [key for key in ranked if key in neighbors]
                    if ranked_neighbors:
                        best_neighbor = ranked_neighbors[0]
                        neighbor_time = self.timings[shape_m, best_neighbor]
                        if neighbor_time / best_time - 1.0 <= self.options.relative_tolerance:
                            selected_by_m[shape_m] = best_neighbor
                            updated_ms.add(shape_m)
                            continue

                is_meaningfully_faster = not math.isfinite(cur_time) or cur_time / best_time - 1.0 > 0.005
                if best_key != cur_key and is_meaningfully_faster and not prev_switched_into_cur:
                    selected_by_m[shape_m] = best_key
                    updated_ms.add(shape_m)

            if not updated_ms:
                break

        if not refine_wide_gaps:
            return grid_ms

        intervals = self._intervals_from_points(min_m, grid_ms, selected_by_m)
        mid_requests: list[tuple[int, list[str]]] = []
        used_points = set(self.probe_ms | self.points.keys())
        planned_measurements = self.measurement_count
        for idx in range(len(intervals) - 1):
            _, _, left_key, left_ms = intervals[idx]
            _, _, right_key, right_ms = intervals[idx + 1]
            left_edge = left_ms[-1]
            right_edge = right_ms[0]
            if right_edge - left_edge < 32:
                continue

            raw_mid = (left_edge + right_edge) // 2
            snapped = ((raw_mid + 8) // 16) * 16
            mid_m = snapped if left_edge < snapped < right_edge else raw_mid
            if mid_m in selected_by_m or mid_m in used_points:
                continue
            if len(used_points) + 1 > self.options.max_points:
                break

            problem = self._problem_at(mid_m)
            valid_left = self._validate_interval_key(problem, left_key)
            valid_right = self._validate_interval_key(problem, right_key)
            if valid_left is None or valid_right is None or valid_left == valid_right:
                continue

            pair = [valid_left, valid_right]
            needed = self._estimate_pending_measurements([(mid_m, pair)], require_same_batch=True)
            if planned_measurements + needed > self.options.max_measurements:
                break
            used_points.add(mid_m)
            planned_measurements += needed
            mid_requests.append((mid_m, pair))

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

    def _refine_intervals(
        self,
        intervals: list[tuple[int, int, str, list[int]]],
    ) -> list[tuple[int, int, str, list[int]]]:
        interval_evals: list[tuple[int, list[int], list[str]]] = []
        rank_requests: list[tuple[int, list[str]]] = []
        seen_requests: set[tuple[int, tuple[str, ...]]] = set()

        for interval_index, (_, upper, winner_key, interval_ms) in enumerate(intervals):
            if len(interval_ms) <= 1:
                rep_ms = [upper]
            elif len(interval_ms) >= 5 and interval_ms[-1] >= 2 * interval_ms[0]:
                rep_ms = [interval_ms[0], interval_ms[len(interval_ms) // 2], interval_ms[-1]]
            else:
                rep_ms = [interval_ms[0], interval_ms[-1]]
            rep_ms = list(dict.fromkeys(rep_ms))

            rep_problem = self._problem_at(upper)
            seed_config = config_from_key(winner_key)
            if self.refine is not None:
                refinements = list(self.refine(seed_config))
            else:
                refinements = []
                source_names = sorted(self.sources.get(winner_key, set()) - {"refine"})
                for source_name in source_names:
                    source_strategy = self._strategies_by_name.get(source_name)
                    if source_strategy is not None:
                        refinements.extend(source_strategy.refine(rep_problem, seed_config))

            candidate_keys = [winner_key]
            for config in refinements:
                key = self._candidate(rep_problem, config, "refine")
                if key is not None:
                    candidate_keys.append(key)
                    sources = self.sources[winner_key] - {"refine"}
                    self.refinement_sources.setdefault(key, set()).update(sources)
            candidate_keys = list(dict.fromkeys(candidate_keys))
            if len(candidate_keys) <= 1:
                continue

            interval_evals.append((interval_index, rep_ms, candidate_keys))
            for shape_m in rep_ms:
                problem = self._problem_at(shape_m)
                valid_keys = [
                    valid_key
                    for key in candidate_keys
                    if (valid_key := self._validate_interval_key(problem, key)) is not None
                ]
                dedup_key = (shape_m, tuple(valid_keys))
                if valid_keys and dedup_key not in seen_requests:
                    seen_requests.add(dedup_key)
                    rank_requests.append((shape_m, valid_keys))

        if not rank_requests:
            return intervals

        self._rank_many(rank_requests, require_same_batch=True)
        updated = list(intervals)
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
            if losses[winner_key] <= losses[best_key] + 1e-12:
                best_key = winner_key
            updated[interval_index] = (lower, upper, best_key, interval_ms)
        return updated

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

        grid_ms = build_range_grid(self.problem, min_m, max_m, self.options, anchors=anchors)
        coarse = self._tune_many(grid_ms, refine=False)
        selected_by_m = {shape_m: coarse[shape_m].selected for shape_m in grid_ms}

        self._coalesce_point_assignments(grid_ms, selected_by_m)
        grid_ms = self._swap_boundary_configs(
            min_m, grid_ms, selected_by_m, max_passes=2, refine_wide_gaps=False
        )

        if self.options.refine:
            intervals = self._intervals_from_points(min_m, grid_ms, selected_by_m)
            refined = self._refine_intervals(intervals)
            for _, _, best_key, interval_ms in refined:
                for shape_m in interval_ms:
                    selected_by_m[shape_m] = best_key
            grid_ms = self._swap_boundary_configs(
                min_m, grid_ms, selected_by_m, max_passes=2, refine_wide_gaps=True
            )
        else:
            grid_ms = self._swap_boundary_configs(
                min_m, grid_ms, selected_by_m, max_passes=1, refine_wide_gaps=True
            )

        final_intervals = self._intervals_from_points(min_m, grid_ms, selected_by_m)
        return [(lower, upper, config_from_key(key)) for lower, upper, key, _ in final_intervals]
