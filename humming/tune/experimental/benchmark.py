import json
import math
import os
import statistics
import time
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from enum import Enum
from typing import Any

import torch

from humming.device import current_device
from humming.kernel.humming import HummingKernel
from humming.tune.candidate import TuningProblem
from humming.tune.experimental.search import CandidateRejected
from humming.utils.benchmark import CuptiSession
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
        is_valid_weight = (
            isinstance(weight, (int, float))
            and not isinstance(weight, bool)
            and math.isfinite(weight)
            and weight > 0
        )
        if not is_valid_weight:
            raise ValueError("scenario weight must be a finite positive number")
        if not callable(runner):
            raise ValueError("scenario runner must be callable")
        scenarios.append((float(weight), runner))
    return tuple(scenarios)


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
    num_samples = len(values_by_config[config_indices[0]]) if config_indices else 0
    shared_samples = (
        [
            sample
            for sample in range(num_samples)
            if all(values_by_config[cfg_idx][sample] > 0 for cfg_idx in config_indices)
        ]
        if len(config_indices) >= 2
        else []
    )
    if len(shared_samples) < max(2, minimum_samples):
        return {
            cfg_idx: _aggregate_sample_times([v for v in values_by_config[cfg_idx] if v > 0])
            for cfg_idx in config_indices
        }

    # Drop samples where GPU SM clock stepped >5% mid-sample across configs
    # (detected via the pre-kernel sleep probe), keeping at least 2 samples.
    if sleep_by_config is not None and len(shared_samples) > 2:
        spread_by_sample: list[tuple[float, int]] = []
        complete_probe_count = 0
        for sample in shared_samples:
            sleeps = [sleep_by_config[cfg_idx][sample] for cfg_idx in config_indices]
            if all(val > 0 for val in sleeps):
                spread = max(sleeps) / min(sleeps)
                complete_probe_count += 1
            else:
                spread = math.inf
            spread_by_sample.append((spread, sample))
        if complete_probe_count >= 2:
            stable_samples = [sample for spread, sample in spread_by_sample if spread <= 1.05]
            if len(stable_samples) >= 2:
                shared_samples = stable_samples
            else:
                spread_by_sample.sort()
                keep_count = max(2, len(spread_by_sample) // 2)
                shared_samples = [sample for _, sample in spread_by_sample[:keep_count]]

    scales = {
        sample: math.exp(
            sum(math.log(values_by_config[cfg_idx][sample]) for cfg_idx in config_indices)
            / len(config_indices)
        )
        for sample in shared_samples
    }
    baseline_scale = statistics.median(scales.values())
    return {
        cfg_idx: _aggregate_sample_times(
            [
                values_by_config[cfg_idx][sample] * (baseline_scale / scales[sample])
                for sample in shared_samples
            ]
        )
        for cfg_idx in config_indices
    }


class CuptiBenchmark:
    """Measure compiled kernel configurations with CUPTI hardware timestamps."""

    def __init__(
        self,
        prepare: Callable[[TuningProblem, dict], PreparedBenchmark],
        *,
        prepare_many: Callable[[TuningProblem, list[dict]], Any] | None = None,
        check: Callable[[TuningProblem, dict, Any], None] | None = None,
        samples: int | None = None,
        eviction_bytes: int | None = None,
        sleep_cycles: int | None = None,
        max_jobs_per_session: int = 128,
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
        self.device = self.eviction_buffer.device
        self.prepare = prepare
        self.prepare_many = prepare_many
        self.check = check
        self._explicit_samples = samples
        self.sleep_cycles = sleep_cycles
        self.max_jobs_per_session = max_jobs_per_session
        self.overlap_compile = overlap_compile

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

    def _build_compile_plan(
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
                    cost = float(HummingKernel.estimate_compile_cost(layer_dict | config))
                    compile_items[compile_key] = (problem, config, cost)
                dependencies.add(compile_key)
            request_dependencies[request_index] = dependencies
            for compile_key in dependencies:
                waiters_by_compile_key[compile_key].append(request_index)
        return compile_items, request_dependencies, waiters_by_compile_key

    def _compile_requests(
        self, requests: list[tuple[TuningProblem, list[dict]]]
    ) -> dict[tuple[tuple, str], CandidateRejected]:
        compile_errors: dict[tuple[tuple, str], CandidateRejected] = {}
        if self.prepare_many is None:
            return compile_errors
        compile_items, _, _ = self._build_compile_plan(requests)
        grouped: dict[tuple, list[tuple[tuple[tuple, str], TuningProblem, dict, float]]] = defaultdict(list)
        for compile_key, (problem, config, cost) in compile_items.items():
            grouped[compile_key[0]].append((compile_key, problem, config, cost))
        for items in grouped.values():
            items.sort(key=lambda item: item[3], reverse=True)
            problem = items[0][1]
            ordered_configs = [item[2] for item in items]
            try:
                self.prepare_many(problem, ordered_configs)
            except CandidateRejected as error:
                for compile_key, _, _, _ in items:
                    compile_errors[compile_key] = error
        return compile_errors

    @staticmethod
    def _order_compile_keys_for_overlap(
        compile_items: dict[tuple[tuple, str], tuple[TuningProblem, dict, float]],
        request_dependencies: dict[int, set[tuple[tuple, str]]],
        max_workers: int,
    ) -> list[tuple[tuple, str]]:
        """Schedule heaviest stragglers at t=0 alongside a few fast early-unlock CUBINs."""
        fast_slots = min(6, max(1, max_workers // 3), len(compile_items) // 2)
        request_order = sorted(
            request_dependencies,
            key=lambda idx: max(compile_items[key][2] for key in request_dependencies[idx]),
        )
        fast_keys: list[tuple[tuple, str]] = []
        fast_key_set: set[tuple[tuple, str]] = set()
        for request_index in request_order:
            for compile_key in sorted(
                request_dependencies[request_index], key=lambda key: compile_items[key][2]
            ):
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
                compile_error = compile_errors.get((group_key, self._compile_config_signature(config)))
                if compile_error is not None:
                    all_results[request_index][config_index] = compile_error
                    continue
            try:
                scenarios = _normalize_prepared_scenarios(self.prepare(problem, config))
                if self.check is not None:
                    output = scenarios[0][1]()
                    try:
                        self.check(problem, config, output)
                    except AssertionError as error:
                        raise CandidateRejected(f"correctness check failed: {error}") from error
            except CandidateRejected as error:
                all_results[request_index][config_index] = error
            else:
                jobs.append((config_index, scenarios))
        return jobs

    @staticmethod
    def _estimate_min_kernel_us(problem: TuningProblem) -> float:
        """Lower-bound kernel duration in microseconds from DRAM traffic and Tensor Core FLOPs."""
        layer, device = problem.layer_config, problem.device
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
        problem: TuningProblem,
        jobs: list[tuple[int, tuple[WeightedScenario, ...]]],
    ) -> int:
        if self._explicit_samples is not None:
            return self._explicit_samples
        has_multi_scenario = any(len(scenarios) > 1 for _, scenarios in jobs)
        est_us = self._estimate_min_kernel_us(problem)
        if has_multi_scenario:
            if est_us < 25.0:
                return 6
            if est_us >= 8_000.0:
                return 2
            return 3 if est_us >= 1000.0 else 4
        if est_us < 25.0:
            return 9
        if est_us >= 8_000.0:
            return 2
        return 3 if est_us >= 1000.0 else 5

    def _measure_session_chunk(
        self,
        chunk: list[tuple[int, list[tuple[int, tuple[WeightedScenario, ...]]]]],
        all_results: list[list[float | CandidateRejected]],
        *,
        session: CuptiSession,
        requests: list[tuple[TuningProblem, list[dict]]],
    ) -> None:
        samples_by_request: dict[int, int] = {}
        min_samples_by_request: dict[int, int] = {}
        for request_index, jobs in chunk:
            req_samples = self._samples_for_request(requests[request_index][0], jobs)
            samples_by_request[request_index] = req_samples
            min_samples_by_request[request_index] = (
                max(1, req_samples - 1) if req_samples <= 3 else max(1, req_samples - 2)
            )

        self.eviction_buffer.zero_()
        # Prime instruction/descriptor caches once per (request, config) outside tags.
        est_prime_us = 0.0
        heaviest_est_us = 0.0
        heaviest_run = None
        for request_index, jobs in chunk:
            req_est_us = self._estimate_min_kernel_us(requests[request_index][0])
            for _, scenarios in jobs:
                if self.sleep_cycles:
                    torch.cuda._sleep(self.sleep_cycles)
                scenarios[0][1]()
                est_prime_us += req_est_us
                if req_est_us > heaviest_est_us:
                    heaviest_est_us = req_est_us
                    heaviest_run = scenarios[0][1]

        # Pre-condition heavy chunks (~60ms) so consumer GPUs settle to steady-state power clocks.
        steady_state_target_us = 60_000.0
        if heaviest_run is not None and heaviest_est_us >= 2_000.0 and est_prime_us < steady_state_target_us:
            extra_iters = min(16, math.ceil((steady_state_target_us - est_prime_us) / heaviest_est_us))
            for _ in range(extra_iters):
                heaviest_run()
        torch.cuda.synchronize(self.device)
        session.flush()

        next_tag_id = 1
        kernel_tags: dict[tuple[int, int, int, int], int] = {}
        clock_tags: dict[tuple[int, int, int, int], int] = {}
        for request_index, jobs in chunk:
            req_samples = samples_by_request[request_index]
            for sample in range(req_samples):
                offset = (sample // 2) % len(jobs)
                rotated = jobs[offset:] + jobs[:offset]
                ordered_jobs = rotated if sample % 2 == 0 else list(reversed(rotated))
                for config_index, scenarios in ordered_jobs:
                    for scenario_index, (_, run) in enumerate(scenarios):
                        self.eviction_buffer.zero_()
                        key = (request_index, config_index, scenario_index, sample)
                        if self.sleep_cycles:
                            clock_tags[key] = next_tag_id
                            session.push_tag(next_tag_id)
                            next_tag_id += 1
                            try:
                                torch.cuda._sleep(self.sleep_cycles)
                            finally:
                                session.pop_tag()
                        kernel_tags[key] = next_tag_id
                        session.push_tag(next_tag_id)
                        next_tag_id += 1
                        try:
                            run()
                        finally:
                            session.pop_tag()
        torch.cuda.synchronize(self.device)
        measured = session.flush()

        for request_index, jobs in chunk:
            req_samples = samples_by_request[request_index]
            req_min_samples = min_samples_by_request[request_index]
            max_scenarios = max((len(scenarios) for _, scenarios in jobs), default=0)
            weighted_sums = {cfg_idx: 0.0 for cfg_idx, _ in jobs}
            total_weights = {cfg_idx: sum(w for w, _ in scenarios) for cfg_idx, scenarios in jobs}

            for scenario_index in range(max_scenarios):
                active_jobs = [
                    (cfg_idx, s[scenario_index][0]) for cfg_idx, s in jobs if scenario_index < len(s)
                ]
                active_cfgs = [cfg_idx for cfg_idx, _ in active_jobs]
                values_by_config = {
                    cfg_idx: [
                        measured.get(kernel_tags[(request_index, cfg_idx, scenario_index, sample)], 0.0)
                        for sample in range(req_samples)
                    ]
                    for cfg_idx in active_cfgs
                }
                has_sufficient = all(
                    sum(1 for v in vals if v > 0) >= req_min_samples for vals in values_by_config.values()
                )
                if not has_sufficient:
                    raise RuntimeError(
                        "CUPTI session did not record correlated GPU timestamps for all benchmarked kernels"
                    )
                sleep_by_config = (
                    {
                        cfg_idx: [
                            measured.get(clock_tags[(request_index, cfg_idx, scenario_index, sample)], 0.0)
                            for sample in range(req_samples)
                        ]
                        for cfg_idx in active_cfgs
                    }
                    if self.sleep_cycles
                    else None
                )
                agg = _aggregate_drift_normalized(
                    active_cfgs, values_by_config, req_min_samples, sleep_by_config=sleep_by_config
                )
                for cfg_idx, weight in active_jobs:
                    weighted_sums[cfg_idx] += weight * agg[cfg_idx]

            for cfg_idx, _ in jobs:
                all_results[request_index][cfg_idx] = weighted_sums[cfg_idx] / total_weights[cfg_idx]

    def _measure_ready_queue(
        self,
        ready_queue: deque[int],
        requests: list[tuple[TuningProblem, list[dict]]],
        all_results: list[list[float | CandidateRejected]],
        *,
        session: CuptiSession,
        compile_errors: dict[tuple[tuple, str], CandidateRejected] | None = None,
        drain_all: bool = False,
    ) -> None:
        max_scenarios = max(self.max_jobs_per_session, min(self.max_jobs_per_session * 4, 512))
        max_chunk_est_us = 150_000.0
        while ready_queue:
            chunk: list[tuple[int, list[tuple[int, tuple[WeightedScenario, ...]]]]] = []
            chunk_jobs = 0
            chunk_scenarios = 0
            chunk_est_us = 0.0
            while ready_queue:
                next_problem, next_configs = requests[ready_queue[0]]
                next_jobs = len(next_configs)
                scenarios_per_job = max(1, chunk_scenarios // chunk_jobs) if chunk_jobs else 1
                next_est_us = self._estimate_min_kernel_us(next_problem) * next_jobs * scenarios_per_job * 5.0
                exceeds_jobs = chunk_jobs + next_jobs > self.max_jobs_per_session
                exceeds_scenarios = chunk_scenarios + next_jobs * scenarios_per_job > max_scenarios
                exceeds_duration = chunk_est_us + next_est_us > max_chunk_est_us
                if chunk and (exceeds_jobs or exceeds_scenarios or exceeds_duration):
                    break
                request_index = ready_queue.popleft()
                problem, configs = requests[request_index]
                jobs = self._prepare_request_jobs(
                    request_index, problem, configs, all_results, compile_errors=compile_errors
                )
                if jobs:
                    chunk.append((request_index, jobs))
                    chunk_jobs += len(jobs)
                    added_scenarios = sum(len(scenarios) for _, scenarios in jobs)
                    chunk_scenarios += added_scenarios
                    req_samples = self._samples_for_request(problem, jobs)
                    chunk_est_us += self._estimate_min_kernel_us(problem) * added_scenarios * req_samples
            if chunk:
                self._measure_session_chunk(chunk, all_results, session=session, requests=requests)
            if not drain_all:
                break

    def _measure_with_overlapped_compile(
        self,
        requests: list[tuple[TuningProblem, list[dict]]],
        all_results: list[list[float | CandidateRejected]],
        session: CuptiSession,
    ) -> bool:
        """Stream GPU measurement chunks as background CPU compilations finish."""
        assert self.prepare_many is not None
        compile_items, remaining_deps, waiters_by_compile_key = self._build_compile_plan(requests)
        if len(compile_items) <= 1 or not remaining_deps:
            return False

        build_workers = get_parallel_build_workers()
        cpu_count = os.cpu_count() or 1
        if cpu_count > 2:
            build_workers = min(build_workers, cpu_count - 1)
        max_workers = max(1, min(len(compile_items), build_workers))
        ordered_keys = self._order_compile_keys_for_overlap(compile_items, remaining_deps, max_workers)

        prepare_many = self.prepare_many
        device_index = self.device.index

        def compile_one(compile_key: tuple[tuple, str]) -> None:
            problem_rep, config_rep, _ = compile_items[compile_key]
            with torch.cuda.device(device_index):
                prepare_many(problem_rep, [config_rep])

        compile_errors: dict[tuple[tuple, str], CandidateRejected] = {}
        ready_queue: deque[int] = deque()

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            in_flight: dict[Future, tuple[tuple, str]] = {
                executor.submit(compile_one, compile_key): compile_key for compile_key in ordered_keys
            }

            def drain_completed(wait_timeout: float | None) -> int:
                if not in_flight:
                    return 0
                done_futures, _ = wait(in_flight, timeout=wait_timeout, return_when=FIRST_COMPLETED)
                newly_ready: list[int] = []
                for future in done_futures:
                    compile_key = in_flight.pop(future)
                    try:
                        future.result()
                    except CandidateRejected as error:
                        compile_errors[compile_key] = error
                    for request_index in waiters_by_compile_key[compile_key]:
                        remaining_deps[request_index].discard(compile_key)
                        if not remaining_deps[request_index]:
                            newly_ready.append(request_index)
                newly_ready.sort()
                ready_queue.extend(newly_ready)
                return len(done_futures)

            try:
                while in_flight or ready_queue:
                    drain_completed(wait_timeout=0.0)
                    if not ready_queue:
                        drain_completed(wait_timeout=None)
                        continue

                    # Wait up to 20ms to coalesce fast warm-cache completions into
                    # full CUPTI chunks without stalling cold-cache GPU overlap.
                    ready_jobs = sum(len(requests[idx][1]) for idx in ready_queue)
                    if in_flight and ready_jobs < self.max_jobs_per_session:
                        deadline = time.monotonic() + 0.02
                        while in_flight and ready_jobs < self.max_jobs_per_session:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0 or drain_completed(wait_timeout=remaining) == 0:
                                break
                            ready_jobs = sum(len(requests[idx][1]) for idx in ready_queue)

                    self._measure_ready_queue(
                        ready_queue,
                        requests,
                        all_results,
                        session=session,
                        compile_errors=compile_errors,
                        drain_all=False,
                    )
            except BaseException:
                for pending_future in in_flight:
                    pending_future.cancel()
                raise

        return True

    def measure_many_problems(
        self, requests: list[tuple[TuningProblem, list[dict]]]
    ) -> list[list[float | CandidateRejected]]:
        all_results: list[list[float | CandidateRejected]] = [
            [CandidateRejected("not measured") for _ in configs] for _, configs in requests
        ]
        with torch.cuda.device(self.device), CuptiSession() as session:
            can_overlap = self.overlap_compile and self.prepare_many is not None and len(requests) > 1
            if can_overlap and self._measure_with_overlapped_compile(requests, all_results, session):
                return all_results

            compile_errors = self._compile_requests(requests)
            ready_queue = deque(range(len(requests)))
            self._measure_ready_queue(
                ready_queue,
                requests,
                all_results,
                session=session,
                compile_errors=compile_errors,
                drain_all=True,
            )
        return all_results
