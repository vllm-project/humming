import bisect
import json
import math
import os
import statistics
import tempfile
import time
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from enum import Enum
from pathlib import Path
from typing import Any

import torch

from humming.device import current_device
from humming.kernel.humming import HummingKernel
from humming.tune.candidate import TuningProblem
from humming.tune.experimental.search import CandidateRejected
from humming.utils.cpu import get_parallel_build_workers

__all__ = ["CuptiBenchmark"]

BenchmarkCallable = Callable[[], Any]
WeightedScenario = tuple[float, BenchmarkCallable]
PreparedBenchmark = BenchmarkCallable | Sequence[WeightedScenario]


def _normalize_prepared_scenarios(prepared: PreparedBenchmark) -> tuple[WeightedScenario, ...]:
    if callable(prepared):
        return ((1.0, prepared),)
    if not isinstance(prepared, Sequence) or isinstance(prepared, (str, bytes)) or not prepared:
        raise ValueError("prepare must return a callable or a nonempty sequence of (weight, callable) pairs")

    scenarios: list[WeightedScenario] = []
    for item in prepared:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("each benchmark scenario must be a (weight, callable) pair")
        weight, runner = item
        if not isinstance(weight, (int, float)) or isinstance(weight, bool):
            raise ValueError("scenario weight must be a finite positive number")
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("scenario weight must be a finite positive number")
        if not callable(runner):
            raise ValueError("scenario runner must be callable")
        scenarios.append((float(weight), runner))
    return tuple(scenarios)


def _correlate_range_kernel_times(
    ranges_by_thread: dict[Any, list[tuple[int | float, int | float, str]]],
    launches: list[tuple[Any, int | float, int, str]],
    kernels: list[tuple[int, float]],
) -> dict[str, float]:
    timings: dict[str, float] = {}
    start_indices: dict[Any, list[int | float]] = {}
    for thread_key, ranges in ranges_by_thread.items():
        ranges.sort(key=lambda item: item[0])
        start_indices[thread_key] = [item[0] for item in ranges]
        for _, _, region_name in ranges:
            timings[region_name] = 0.0

    correlations: dict[int, str] = {}
    expected: dict[str, set[int]] = defaultdict(set)
    for thread_key, timestamp, correlation, event_name in launches:
        thread_starts = start_indices.get(thread_key)
        if thread_starts is None:
            continue
        index = bisect.bisect_right(thread_starts, timestamp) - 1
        if index < 0:
            continue
        _, region_end, region_name = ranges_by_thread[thread_key][index]
        if timestamp >= region_end:
            continue
        correlations[correlation] = region_name
        if "Launch" in event_name and "Kernel" in event_name:
            expected[region_name].add(correlation)

    recorded: set[int] = set()
    for correlation, duration_ms in kernels:
        region_name = correlations.get(correlation)
        if region_name is not None:
            timings[region_name] += duration_ms
            recorded.add(correlation)

    for region_name, identifiers in expected.items():
        if not identifiers.issubset(recorded):
            timings[region_name] = 0.0
    return timings


def _collect_range_kernel_times(trace: dict, prefix: str) -> dict[str, float]:
    ranges_by_thread: dict[tuple[Any, Any], list[tuple[int | float, int | float, str]]] = defaultdict(list)
    launches: list[tuple[tuple[Any, Any], int | float, int, str]] = []
    kernels: list[tuple[int, float]] = []
    for event in trace["traceEvents"]:
        category = event.get("cat")
        if category == "user_annotation" and event["name"].startswith(prefix):
            thread_key = (event.get("pid"), event.get("tid"))
            start = event["ts"]
            ranges_by_thread[thread_key].append((start, start + event["dur"], event["name"]))
        elif category in ("cuda_runtime", "cuda_driver"):
            correlation = event.get("args", {}).get("correlation")
            if correlation is not None:
                thread_key = (event.get("pid"), event.get("tid"))
                launches.append((thread_key, event["ts"], correlation, event["name"]))
        elif category == "kernel":
            correlation = event.get("args", {}).get("correlation")
            if correlation is not None:
                kernels.append((correlation, event["dur"] / 1000))
    return _correlate_range_kernel_times(ranges_by_thread, launches, kernels)


def _get_kineto_events(profiler) -> list | None:
    inner = getattr(profiler, "profiler", None)
    kineto_results = getattr(inner, "kineto_results", None)
    if kineto_results is None:
        return None
    events = kineto_results.events()
    if not events or not hasattr(events[0], "activity_type"):
        return None
    return events


def _collect_kineto_range_kernel_times(events: list, prefix: str) -> dict[str, float]:
    ranges_by_thread: dict[int, list[tuple[int | float, int | float, str]]] = defaultdict(list)
    launches: list[tuple[int, int | float, int, str]] = []
    kernels: list[tuple[int, float]] = []
    for event in events:
        activity = event.activity_type()
        if activity == "user_annotation":
            name = event.name()
            if name.startswith(prefix):
                ranges_by_thread[event.start_thread_id()].append((event.start_ns(), event.end_ns(), name))
        elif activity in ("cuda_runtime", "cuda_driver"):
            correlation = event.correlation_id()
            if correlation:
                launches.append((event.start_thread_id(), event.start_ns(), correlation, event.name()))
        elif activity == "kernel":
            correlation = event.correlation_id()
            if correlation:
                kernels.append((correlation, event.duration_ns() / 1_000_000))
    return _correlate_range_kernel_times(ranges_by_thread, launches, kernels)


def _aggregate_sample_times(values: Sequence[float]) -> float:
    """Drop the slowest outlier (when >= 3 samples) and return the median."""
    sorted_values = sorted(values)
    if len(sorted_values) >= 3:
        sorted_values = sorted_values[:-1]
    return statistics.median(sorted_values)


def _aggregate_drift_normalized(
    config_indices: Sequence[int],
    values_by_config: dict[int, list[float]],
    minimum_samples: int,
    sleep_by_config: dict[int, list[float]] | None = None,
) -> dict[int, float]:
    """Cancel common GPU clock drift across samples by per-sample geomean normalization."""
    if len(config_indices) < 2:
        return {
            cfg_idx: _aggregate_sample_times([v for v in values_by_config[cfg_idx] if v > 0])
            for cfg_idx in config_indices
        }

    num_samples = len(values_by_config[config_indices[0]])
    shared_samples = [
        sample
        for sample in range(num_samples)
        if all(values_by_config[cfg_idx][sample] > 0 for cfg_idx in config_indices)
    ]
    if len(shared_samples) < max(2, minimum_samples):
        return {
            cfg_idx: _aggregate_sample_times([v for v in values_by_config[cfg_idx] if v > 0])
            for cfg_idx in config_indices
        }

    # Drop samples where GPU SM clock stepped >5% mid-sample across configs
    # (detected via the pre-kernel sleep probe), keeping at least 2 samples.
    if sleep_by_config is not None and len(shared_samples) > 2:
        spread_by_sample: list[tuple[float, int]] = []
        for sample in shared_samples:
            sleeps = [sleep_by_config[cfg_idx][sample] for cfg_idx in config_indices]
            if all(val > 0 for val in sleeps):
                spread = max(sleeps) / min(sleeps)
            else:
                spread = 1.0
            spread_by_sample.append((spread, sample))
        stable_samples = [sample for spread, sample in spread_by_sample if spread <= 1.05]
        if len(stable_samples) >= 2:
            shared_samples = stable_samples
        else:
            spread_by_sample.sort()
            keep_count = max(2, len(spread_by_sample) // 2)
            shared_samples = [sample for _, sample in spread_by_sample[:keep_count]]

    scales: dict[int, float] = {}
    for sample in shared_samples:
        log_sum = sum(math.log(values_by_config[cfg_idx][sample]) for cfg_idx in config_indices)
        scales[sample] = math.exp(log_sum / len(config_indices))

    baseline_scale = statistics.median(scales.values())
    results: dict[int, float] = {}
    for cfg_idx in config_indices:
        normalized = [values_by_config[cfg_idx][sample] / scales[sample] for sample in shared_samples]
        results[cfg_idx] = _aggregate_sample_times(normalized) * baseline_scale
    return results


class CuptiBenchmark:
    _learned_startup_delay: float = 0.01

    def __init__(
        self,
        prepare: Callable[[TuningProblem, dict], PreparedBenchmark],
        check: Callable[[TuningProblem, dict, object], None] | None = None,
        *,
        samples: int | None = None,
        sleep_cycles: int | None = None,
        eviction_bytes: int | None = None,
        prepare_many: Callable[[TuningProblem, list[dict]], None] | None = None,
        max_jobs_per_session: int = 256,
        overlap_compile: bool | None = None,
    ):
        # B300 cold-cache UMMA validation showed repeatable power-cap throttling
        # without a longer gap; other GPUs still need a brief ~10-15us drain gap
        # after L2 eviction so writebacks do not collide with sub-25us GEMMs.
        if sleep_cycles is None:
            sleep_cycles = 500_000 if "B300" in current_device.name else 25_000
        if overlap_compile is None:
            # Integrated unified-memory GPUs (e.g. GB10 / Orin) share DRAM bandwidth
            # between CPU nvcc/ptxas workers and GPU GEMMs, so compile overlap injects
            # memory-contention spikes into kernel timings.
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            overlap_compile = not bool(getattr(props, "is_integrated", False))
        if (samples is not None and samples < 1) or sleep_cycles < 0 or max_jobs_per_session < 1:
            raise ValueError("samples and max_jobs_per_session must be positive and sleep_cycles nonnegative")
        minimum_bytes = max(64 * 1024 * 1024, (5 * current_device.l2_cache_size + 3) // 4)
        if eviction_bytes is not None and eviction_bytes < minimum_bytes:
            raise ValueError(f"eviction buffer must be at least {minimum_bytes} bytes")
        count = ((eviction_bytes or minimum_bytes) + 3) // 4
        self.eviction_buffer = torch.empty(count, dtype=torch.int32, device="cuda")
        self.prepare = prepare
        self.prepare_many = prepare_many
        self.check = check
        self._explicit_samples = samples
        self.samples = 5 if samples is None else samples
        self.sleep_cycles = sleep_cycles
        self.max_jobs_per_session = max_jobs_per_session
        self.overlap_compile = overlap_compile
        self.last_samples_ms: dict[int, tuple[float, ...]] = {}
        self.last_scenario_medians_ms: dict[int, tuple[float, ...]] = {}
        self.last_estimated_clocks_mhz: dict[int, tuple[float | None, ...]] = {}
        self.missing_sample_count = 0
        self._startup_delay = CuptiBenchmark._learned_startup_delay

    def __call__(self, problem: TuningProblem, config: dict) -> float:
        result = self.measure_many(problem, [config])[0]
        if isinstance(result, CandidateRejected):
            raise result
        return result

    def measure_many(self, problem: TuningProblem, configs: list[dict]) -> list[float | CandidateRejected]:
        return self.measure_many_problems([(problem, configs)])[0]

    @staticmethod
    def _compile_group_key(problem: TuningProblem) -> tuple:
        return (
            problem.layer_config,
            problem.gemm_type,
            problem.use_f16_accum,
            problem.use_batch_invariant,
            problem.use_m_major_input_scale,
        )

    @staticmethod
    def _compile_config_signature(config: dict) -> str:
        # num_sms is a runtime launch parameter and does not affect the compiled CUBIN.
        compile_config = {
            key: value.value if isinstance(value, Enum) else value
            for key, value in config.items()
            if key != "num_sms"
        }
        return json.dumps(compile_config, sort_keys=True, separators=(",", ":"))

    def _compile_requests(self, requests: list[tuple[TuningProblem, list[dict]]]) -> None:
        if self.prepare_many is None:
            return
        grouped_problems: dict[tuple, TuningProblem] = {}
        grouped_configs: dict[tuple, list[dict]] = defaultdict(list)
        seen_configs: dict[tuple, set[str]] = defaultdict(set)
        for problem, configs in requests:
            group_key = self._compile_group_key(problem)
            grouped_problems.setdefault(group_key, problem)
            for config in configs:
                signature = self._compile_config_signature(config)
                if signature not in seen_configs[group_key]:
                    seen_configs[group_key].add(signature)
                    grouped_configs[group_key].append(config)
        for group_key, configs in grouped_configs.items():
            if configs:
                problem = grouped_problems[group_key]
                layer_dict = problem.layer_config.to_dict()
                ordered_configs = sorted(
                    configs,
                    key=lambda config: HummingKernel.estimate_compile_cost(layer_dict | config),
                    reverse=True,
                )
                self.prepare_many(problem, ordered_configs)

    @staticmethod
    def _order_compile_keys_for_overlap(
        compile_items: dict[tuple[tuple, str], tuple[TuningProblem, dict, float]],
        request_dependencies: dict[int, set[tuple[tuple, str]]],
        max_workers: int,
    ) -> list[tuple[tuple, str]]:
        """Schedule heaviest stragglers at t=0 alongside a few fast early-unlock CUBINs."""
        fast_slots = min(6, max(1, max_workers // 3), len(compile_items) // 2)
        request_order = sorted(
            request_dependencies.keys(),
            key=lambda idx: max(compile_items[key][2] for key in request_dependencies[idx]),
        )
        fast_keys: list[tuple[tuple, str]] = []
        fast_key_set: set[tuple[tuple, str]] = set()
        for request_index in request_order:
            ordered_deps = sorted(request_dependencies[request_index], key=lambda key: compile_items[key][2])
            for compile_key in ordered_deps:
                if compile_key not in fast_key_set:
                    fast_key_set.add(compile_key)
                    fast_keys.append(compile_key)
                    if len(fast_keys) >= fast_slots:
                        break
            if len(fast_keys) >= fast_slots:
                break

        heavy_keys = sorted(
            (key for key in compile_items if key not in fast_key_set),
            key=lambda key: compile_items[key][2],
            reverse=True,
        )
        straggler_slots = max(1, max_workers - len(fast_keys))
        return [*heavy_keys[:straggler_slots], *fast_keys, *heavy_keys[straggler_slots:]]

    def _prepare_request_jobs(
        self,
        request_index: int,
        problem: TuningProblem,
        configs: list[dict],
        all_results: list[list[float | CandidateRejected]],
        compile_errors: dict[tuple[tuple, str], CandidateRejected] | None = None,
    ) -> list[tuple[int, tuple[WeightedScenario, ...]]]:
        group_key = self._compile_group_key(problem) if compile_errors else None
        jobs: list[tuple[int, tuple[WeightedScenario, ...]]] = []
        for config_index, config in enumerate(configs):
            if compile_errors and group_key is not None:
                compile_key = (group_key, self._compile_config_signature(config))
                compile_error = compile_errors.get(compile_key)
                if compile_error is not None:
                    all_results[request_index][config_index] = compile_error
                    continue
            try:
                scenarios = _normalize_prepared_scenarios(self.prepare(problem, config))
                output = scenarios[0][1]()
                try:
                    if self.check is not None:
                        self.check(problem, config, output)
                except AssertionError as error:
                    raise CandidateRejected(f"correctness check failed: {error}") from error
            except CandidateRejected as error:
                all_results[request_index][config_index] = error
            else:
                jobs.append((config_index, scenarios))
        return jobs

    def _extract_session_timings(
        self,
        profiler,
        *,
        record_last_samples: bool,
    ) -> tuple[dict[str, float], dict[str, float], dict | None]:
        should_collect_clocks = record_last_samples and bool(self.sleep_cycles)
        kineto_events = _get_kineto_events(profiler)
        if kineto_events is not None:
            measured = _collect_kineto_range_kernel_times(kineto_events, "humming_tune/")
            sleep_times = (
                _collect_kineto_range_kernel_times(kineto_events, "humming_clock/")
                if should_collect_clocks
                else {}
            )
            return measured, sleep_times, None

        with tempfile.TemporaryDirectory(prefix="humming-cupti-") as directory:
            path = Path(directory) / "trace.json"
            profiler.export_chrome_trace(str(path))
            trace = json.loads(path.read_text())
        measured = _collect_range_kernel_times(trace, "humming_tune/")
        sleep_times = _collect_range_kernel_times(trace, "humming_clock/") if should_collect_clocks else {}
        return measured, sleep_times, trace

    @staticmethod
    def _save_diagnostic_trace(profiler, trace: dict | None) -> str:
        with tempfile.NamedTemporaryFile(
            mode="w", prefix="humming-cupti-error-", suffix=".json", delete=False
        ) as file:
            error_path = file.name
        if trace is not None:
            Path(error_path).write_text(json.dumps(trace))
        else:
            profiler.export_chrome_trace(error_path)
        return error_path

    @staticmethod
    def _estimate_min_kernel_us(problem: TuningProblem) -> float:
        """Lower-bound kernel duration in microseconds from DRAM traffic and Tensor Core FLOPs."""
        layer = problem.layer_config
        device = problem.device
        shape_n = max(1, layer.shape_n - layer.pad_shape_n)
        shape_k = max(1, layer.shape_k - layer.pad_shape_k)
        bw_gbps = device.memory_bandwidth_gbps if device.memory_bandwidth_gbps > 0.0 else 1000.0
        num_experts = layer.num_experts or 0
        active_experts = min(num_experts, max(1, problem.shape_m)) if num_experts > 0 else 1
        weight_bytes = active_experts * shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
        est_mem_us = weight_bytes / (bw_gbps * 1_000.0)

        num_sms = device.num_sms or 64
        a_bits = layer.a_dtype.num_bits
        # Rough per-SM Tensor Core throughput (TFLOPs) for sub-25us gating only.
        per_sm_tflops = (2.0 if device.sm_version < 90 else 7.5) * (16.0 / a_bits)
        flops = 2.0 * problem.shape_m * shape_n * shape_k
        est_compute_us = flops / (num_sms * per_sm_tflops * 1_000_000.0)
        return max(est_mem_us, est_compute_us)

    def _samples_for_request(
        self,
        problem: TuningProblem | None,
        jobs: list[tuple[int, tuple[WeightedScenario, ...]]],
    ) -> int:
        if self._explicit_samples is not None:
            return self._explicit_samples
        has_multi_scenario = any(len(scenarios) > 1 for _, scenarios in jobs)
        is_ultra_short = problem is not None and self._estimate_min_kernel_us(problem) < 25.0
        if has_multi_scenario:
            return 6 if is_ultra_short else 4
        return 9 if is_ultra_short else 5

    def _measure_session_chunk(
        self,
        chunk: list[tuple[int, list[tuple[int, tuple[WeightedScenario, ...]]]]],
        all_results: list[list[float | CandidateRejected]],
        *,
        record_last_samples: bool,
        requests: list[tuple[TuningProblem, list[dict]]] | None = None,
    ) -> None:
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        samples_by_request: dict[int, int] = {}
        min_samples_by_request: dict[int, int] = {}
        for request_index, jobs in chunk:
            problem = requests[request_index][0] if requests is not None else None
            req_samples = self._samples_for_request(problem, jobs)
            samples_by_request[request_index] = req_samples
            min_samples_by_request[request_index] = (
                max(1, req_samples - 1) if req_samples <= 3 else max(1, req_samples - 2)
            )
        max_attempts = 3

        sleep_times: dict[str, float] = {}
        scenario_timings: dict[tuple[int, int, int], list[float]] = {}

        for attempt in range(max_attempts):
            self.eviction_buffer.zero_()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=activities) as profiler:
                # Prime CUPTI and instruction/descriptor caches once per (request, config)
                # without repeating warmup across every routing scenario or paying L2 eviction.
                for request_index, jobs in chunk:
                    for config_index, scenarios in jobs:
                        _, run = scenarios[0]
                        if self.sleep_cycles:
                            torch.cuda._sleep(self.sleep_cycles)
                        tag_prefix = f"humming_tune/{request_index}/{config_index}/0"
                        with torch.profiler.record_function(f"{tag_prefix}/warmup"):
                            run()
                torch.cuda.synchronize()
                # Let activity collection settle after the first GPU work, before
                # issuing the samples that must have complete timestamps.
                time.sleep(self._startup_delay)
                for request_index, jobs in chunk:
                    req_samples = samples_by_request[request_index]
                    for sample in range(req_samples):
                        offset = sample % len(jobs)
                        for config_index, scenarios in jobs[offset:] + jobs[:offset]:
                            for scenario_index, (_, run) in enumerate(scenarios):
                                self.eviction_buffer.zero_()
                                tag_suffix = f"{request_index}/{config_index}/{scenario_index}/{sample}"
                                if self.sleep_cycles:
                                    with torch.profiler.record_function(f"humming_clock/{tag_suffix}"):
                                        torch.cuda._sleep(self.sleep_cycles)
                                with torch.profiler.record_function(f"humming_tune/{tag_suffix}"):
                                    run()
                torch.cuda.synchronize()

            measured, sleep_times, trace = self._extract_session_timings(
                profiler, record_last_samples=record_last_samples
            )
            scenario_timings = {}
            for request_index, jobs in chunk:
                req_samples = samples_by_request[request_index]
                for config_index, scenarios in jobs:
                    for scenario_index in range(len(scenarios)):
                        tag_prefix = f"humming_tune/{request_index}/{config_index}/{scenario_index}"
                        scenario_timings[(request_index, config_index, scenario_index)] = [
                            measured.get(f"{tag_prefix}/{sample}", 0.0) for sample in range(req_samples)
                        ]
            if any(value <= 0 for values in scenario_timings.values() for value in values):
                self._startup_delay = min(0.1, max(0.03, 2 * self._startup_delay))
                CuptiBenchmark._learned_startup_delay = max(
                    CuptiBenchmark._learned_startup_delay, self._startup_delay
                )

            has_sufficient_samples = all(
                sum(1 for value in values if value > 0) >= min_samples_by_request[req_idx]
                for (req_idx, _, _), values in scenario_timings.items()
            )
            if has_sufficient_samples:
                break
            if attempt + 1 == max_attempts:
                error_path = self._save_diagnostic_trace(profiler, trace)
                raise RuntimeError(
                    f"CUPTI trace lacks correlated GPU timestamps; diagnostic trace: {error_path}"
                )

        for request_index, jobs in chunk:
            req_samples = samples_by_request[request_index]
            req_min_samples = min_samples_by_request[request_index]
            config_indices = [config_index for config_index, _ in jobs]
            num_scenarios = len(jobs[0][1]) if jobs else 0
            all_same_scenario_count = all(len(scenarios) == num_scenarios for _, scenarios in jobs)

            scenario_medians_by_config: dict[int, list[float]] = {cfg_idx: [] for cfg_idx in config_indices}
            if all_same_scenario_count and num_scenarios > 0:
                for scenario_index in range(num_scenarios):
                    values_by_config = {
                        cfg_idx: scenario_timings[(request_index, cfg_idx, scenario_index)]
                        for cfg_idx in config_indices
                    }
                    sleep_by_config = (
                        {
                            cfg_idx: [
                                sleep_times.get(
                                    f"humming_clock/{request_index}/{cfg_idx}/{scenario_index}/{sample}",
                                    0.0,
                                )
                                for sample in range(req_samples)
                            ]
                            for cfg_idx in config_indices
                        }
                        if self.sleep_cycles
                        else None
                    )
                    agg = _aggregate_drift_normalized(
                        config_indices,
                        values_by_config,
                        req_min_samples,
                        sleep_by_config=sleep_by_config,
                    )
                    for cfg_idx in config_indices:
                        scenario_medians_by_config[cfg_idx].append(agg[cfg_idx])

            for config_index, scenarios in jobs:
                total_weight = sum(weight for weight, _ in scenarios)
                weighted_sum = 0.0
                medians: list[float] = []
                for scenario_index, (weight, _) in enumerate(scenarios):
                    values = scenario_timings[(request_index, config_index, scenario_index)]
                    # Some CUPTI versions truncate the start of a trace even after
                    # priming. Discard incomplete invocations, never count them as
                    # zero latency or sum only part of a multi-kernel invocation.
                    complete_indices = [sample for sample, value in enumerate(values) if value > 0]
                    complete_values = [values[sample] for sample in complete_indices]
                    self.missing_sample_count += req_samples - len(complete_values)
                    if all_same_scenario_count and scenario_index < len(
                        scenario_medians_by_config[config_index]
                    ):
                        scenario_median = scenario_medians_by_config[config_index][scenario_index]
                    else:
                        scenario_median = _aggregate_sample_times(complete_values)
                    medians.append(scenario_median)
                    weighted_sum += weight * scenario_median
                    if record_last_samples and scenario_index == 0:
                        self.last_samples_ms[config_index] = tuple(complete_values)
                        clocks = []
                        for sample in complete_indices:
                            clock_key = (
                                f"humming_clock/{request_index}/{config_index}/{scenario_index}/{sample}"
                            )
                            elapsed = sleep_times.get(clock_key, 0.0)
                            clocks.append(self.sleep_cycles / (elapsed * 1000) if elapsed > 0 else None)
                        self.last_estimated_clocks_mhz[config_index] = tuple(clocks)
                if record_last_samples:
                    self.last_scenario_medians_ms[config_index] = tuple(medians)
                all_results[request_index][config_index] = weighted_sum / total_weight

    def _build_overlap_compile_plan(
        self,
        requests: list[tuple[TuningProblem, list[dict]]],
    ) -> tuple[
        dict[tuple[tuple, str], tuple[TuningProblem, dict, float]],
        dict[int, set[tuple[tuple, str]]],
        dict[tuple[tuple, str], list[int]],
    ]:
        compile_items: dict[tuple[tuple, str], tuple[TuningProblem, dict, float]] = {}
        request_dependencies: dict[int, set[tuple[tuple, str]]] = {}
        waiters_by_compile_key: dict[tuple[tuple, str], list[int]] = defaultdict(list)
        layer_dicts: dict[tuple, dict] = {}

        for request_index, (problem, configs) in enumerate(requests):
            if not configs:
                continue
            group_key = self._compile_group_key(problem)
            layer_dict = layer_dicts.setdefault(group_key, problem.layer_config.to_dict())
            dependencies: set[tuple[tuple, str]] = set()
            for config in configs:
                compile_key = (group_key, self._compile_config_signature(config))
                if compile_key not in compile_items:
                    estimated_cost = float(HummingKernel.estimate_compile_cost(layer_dict | config))
                    compile_items[compile_key] = (problem, config, estimated_cost)
                dependencies.add(compile_key)
            request_dependencies[request_index] = dependencies
            for compile_key in dependencies:
                waiters_by_compile_key[compile_key].append(request_index)
        return compile_items, request_dependencies, waiters_by_compile_key

    def _max_scenarios_per_session(self) -> int:
        """Pack multi-scenario workloads (e.g. MoE CVs) into full job chunks without bloating traces."""
        return max(self.max_jobs_per_session, min(self.max_jobs_per_session * 4, 512))

    def _measure_with_overlapped_compile(
        self,
        requests: list[tuple[TuningProblem, list[dict]]],
        all_results: list[list[float | CandidateRejected]],
    ) -> bool:
        """Stream GPU measurement chunks as background CPU compilations finish.

        Returns False when there is too little compilation work to overlap,
        allowing the caller to use the synchronous path.
        """
        assert self.prepare_many is not None
        compile_items, request_dependencies, waiters_by_compile_key = self._build_overlap_compile_plan(
            requests
        )
        if len(compile_items) <= 1 or not request_dependencies:
            return False

        build_workers = get_parallel_build_workers()
        cpu_count = os.cpu_count() or 1
        if cpu_count > 2:
            build_workers = min(build_workers, cpu_count - 1)
        max_workers = max(1, min(len(compile_items), build_workers))
        ordered_keys = self._order_compile_keys_for_overlap(compile_items, request_dependencies, max_workers)

        prepare_many = self.prepare_many
        device_index = torch.cuda.current_device()

        def compile_one(compile_key: tuple[tuple, str]) -> None:
            problem_rep, config_rep, _ = compile_items[compile_key]
            with torch.cuda.device(device_index):
                prepare_many(problem_rep, [config_rep])

        compile_errors: dict[tuple[tuple, str], CandidateRejected] = {}
        remaining_dependencies = {
            request_index: set(dependencies) for request_index, dependencies in request_dependencies.items()
        }
        ready_queue: deque[int] = deque()

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            in_flight: dict[Future, tuple[tuple, str]] = {
                executor.submit(compile_one, compile_key): compile_key for compile_key in ordered_keys
            }

            def drain_completed(wait_timeout: float | None) -> int:
                if not in_flight:
                    return 0
                if wait_timeout is None:
                    wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                elif wait_timeout > 0:
                    wait(in_flight.keys(), timeout=wait_timeout, return_when=FIRST_COMPLETED)

                done_futures = [future for future in in_flight if future.done()]
                newly_ready: list[int] = []
                for future in done_futures:
                    compile_key = in_flight.pop(future)
                    try:
                        future.result()
                    except CandidateRejected as error:
                        compile_errors[compile_key] = error
                    for request_index in waiters_by_compile_key[compile_key]:
                        remaining_dependencies[request_index].discard(compile_key)
                        if not remaining_dependencies[request_index]:
                            newly_ready.append(request_index)
                newly_ready.sort()
                ready_queue.extend(newly_ready)
                return len(done_futures)

            max_scenarios_per_session = self._max_scenarios_per_session()
            try:
                while in_flight or ready_queue:
                    drain_completed(wait_timeout=0.0)
                    if not ready_queue:
                        drain_completed(wait_timeout=None)
                        continue

                    # Wait up to 20ms to coalesce fast warm-cache completions into
                    # full CUPTI chunks without stalling cold-cache GPU overlap.
                    ready_jobs = sum(len(requests[request_index][1]) for request_index in ready_queue)
                    if in_flight and ready_jobs < self.max_jobs_per_session:
                        deadline = time.monotonic() + 0.02
                        while in_flight and ready_jobs < self.max_jobs_per_session:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0 or drain_completed(wait_timeout=remaining) == 0:
                                break
                            ready_jobs = sum(len(requests[request_index][1]) for request_index in ready_queue)

                    chunk: list[tuple[int, list[tuple[int, tuple[WeightedScenario, ...]]]]] = []
                    chunk_job_count = 0
                    chunk_scenario_count = 0
                    while ready_queue:
                        next_index = ready_queue[0]
                        next_job_count = len(requests[next_index][1])
                        scenarios_per_job = (
                            max(1, chunk_scenario_count // chunk_job_count) if chunk_job_count else 1
                        )
                        estimated_next_scenarios = next_job_count * scenarios_per_job
                        exceeds_jobs = chunk_job_count + next_job_count > self.max_jobs_per_session
                        exceeds_scenarios = (
                            chunk_scenario_count + estimated_next_scenarios > max_scenarios_per_session
                        )
                        if chunk and (exceeds_jobs or exceeds_scenarios):
                            break
                        request_index = ready_queue.popleft()
                        problem, configs = requests[request_index]
                        jobs = self._prepare_request_jobs(
                            request_index, problem, configs, all_results, compile_errors=compile_errors
                        )
                        if jobs:
                            chunk.append((request_index, jobs))
                            chunk_job_count += len(jobs)
                            chunk_scenario_count += sum(len(scenarios) for _, scenarios in jobs)

                    if chunk:
                        self._measure_session_chunk(
                            chunk, all_results, record_last_samples=False, requests=requests
                        )
            except BaseException:
                for pending_future in in_flight:
                    pending_future.cancel()
                raise

        return True

    def measure_many_problems(
        self, requests: list[tuple[TuningProblem, list[dict]]]
    ) -> list[list[float | CandidateRejected]]:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("autotuning must run outside CUDA graph capture")
        if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
            raise RuntimeError("CUPTI/Kineto CUDA profiling is unavailable; no timing fallback is used")

        all_results: list[list[float | CandidateRejected]] = [
            [CandidateRejected("not measured") for _ in configs] for _, configs in requests
        ]
        self.last_samples_ms = {}
        self.last_scenario_medians_ms = {}
        self.last_estimated_clocks_mhz = {}

        can_overlap = self.overlap_compile and self.prepare_many is not None and len(requests) > 1
        if can_overlap and self._measure_with_overlapped_compile(requests, all_results):
            return all_results

        self._compile_requests(requests)

        prepared_requests: list[tuple[int, list[tuple[int, tuple[WeightedScenario, ...]]]]] = []
        for request_index, (problem, configs) in enumerate(requests):
            jobs = self._prepare_request_jobs(request_index, problem, configs, all_results)
            if jobs:
                prepared_requests.append((request_index, jobs))

        if not prepared_requests:
            return all_results

        max_scenarios_per_session = self._max_scenarios_per_session()
        chunks: list[list[tuple[int, list[tuple[int, tuple[WeightedScenario, ...]]]]]] = []
        current_chunk: list[tuple[int, list[tuple[int, tuple[WeightedScenario, ...]]]]] = []
        current_job_count = 0
        current_scenario_count = 0
        for item in prepared_requests:
            job_count = len(item[1])
            scenario_count = sum(len(scenarios) for _, scenarios in item[1])
            exceeds_jobs = current_job_count + job_count > self.max_jobs_per_session
            exceeds_scenarios = current_scenario_count + scenario_count > max_scenarios_per_session
            if current_chunk and (exceeds_jobs or exceeds_scenarios):
                chunks.append(current_chunk)
                current_chunk = []
                current_job_count = 0
                current_scenario_count = 0
            current_chunk.append(item)
            current_job_count += job_count
            current_scenario_count += scenario_count
        if current_chunk:
            chunks.append(current_chunk)

        record_last_samples = len(requests) == 1
        for chunk in chunks:
            self._measure_session_chunk(
                chunk, all_results, record_last_samples=record_last_samples, requests=requests
            )
        return all_results
