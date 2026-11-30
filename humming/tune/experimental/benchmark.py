import bisect
import json
import statistics
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import torch

from humming.device import current_device
from humming.kernel.humming import HummingKernel
from humming.tune.candidate import TuningProblem
from humming.tune.experimental.search import CandidateRejected


def _collect_range_kernel_times(trace: dict, prefix: str) -> dict[str, float]:
    by_thread = defaultdict(list)
    timings = {}
    expected = defaultdict(set)
    for event in trace["traceEvents"]:
        if event.get("cat") == "user_annotation" and event["name"].startswith(prefix):
            by_thread[event.get("pid"), event.get("tid")].append(event)
            timings[event["name"]] = 0.0
    indices = {}
    for key, ranges in by_thread.items():
        ranges.sort(key=lambda value: value["ts"])
        indices[key] = [value["ts"] for value in ranges]
    correlations = {}
    for event in trace["traceEvents"]:
        if event.get("cat") not in ("cuda_runtime", "cuda_driver"):
            continue
        key = event.get("pid"), event.get("tid")
        if key not in indices:
            continue
        correlation = event.get("args", {}).get("correlation")
        if correlation is None:
            continue
        index = bisect.bisect_right(indices[key], event["ts"]) - 1
        if index < 0:
            continue
        region = by_thread[key][index]
        if event["ts"] >= region["ts"] + region["dur"]:
            continue
        correlations[correlation] = region["name"]
        if "Launch" in event["name"] and "Kernel" in event["name"]:
            expected[region["name"]].add(correlation)
    recorded = set()
    for event in trace["traceEvents"]:
        if event.get("cat") != "kernel":
            continue
        correlation = event.get("args", {}).get("correlation")
        if correlation in correlations:
            timings[correlations[correlation]] += event["dur"] / 1000
            recorded.add(correlation)
    for name, identifiers in expected.items():
        if not identifiers.issubset(recorded):
            timings[name] = 0.0
    return timings


def _collect_kernel_times(trace: dict) -> dict[str, float]:
    return _collect_range_kernel_times(trace, "humming_tune/")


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
    by_thread: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    timings: dict[str, float] = {}
    expected: dict[str, set[int]] = defaultdict(set)
    for event in events:
        if event.activity_type() == "user_annotation":
            name = event.name()
            if name.startswith(prefix):
                by_thread[event.start_thread_id()].append((event.start_ns(), event.end_ns(), name))
                timings[name] = 0.0

    indices: dict[int, list[int]] = {}
    for thread_id, ranges in by_thread.items():
        ranges.sort(key=lambda value: value[0])
        indices[thread_id] = [value[0] for value in ranges]

    correlations: dict[int, str] = {}
    for event in events:
        if event.activity_type() not in ("cuda_runtime", "cuda_driver"):
            continue
        thread_id = event.start_thread_id()
        if thread_id not in indices:
            continue
        correlation = event.correlation_id()
        if not correlation:
            continue
        timestamp = event.start_ns()
        index = bisect.bisect_right(indices[thread_id], timestamp) - 1
        if index < 0:
            continue
        _, region_end, region_name = by_thread[thread_id][index]
        if timestamp >= region_end:
            continue
        correlations[correlation] = region_name
        name = event.name()
        if "Launch" in name and "Kernel" in name:
            expected[region_name].add(correlation)

    recorded: set[int] = set()
    for event in events:
        if event.activity_type() != "kernel":
            continue
        correlation = event.correlation_id()
        if correlation in correlations:
            timings[correlations[correlation]] += event.duration_ns() / 1_000_000
            recorded.add(correlation)

    for name, identifiers in expected.items():
        if not identifiers.issubset(recorded):
            timings[name] = 0.0
    return timings


class CuptiBenchmark:
    def __init__(
        self,
        prepare: Callable[[TuningProblem, dict], Callable],
        check: Callable[[TuningProblem, dict, object], None] | None = None,
        *,
        samples: int = 5,
        sleep_cycles: int | None = None,
        eviction_bytes: int | None = None,
        prepare_many: Callable[[TuningProblem, list[dict]], None] | None = None,
        max_jobs_per_session: int = 96,
    ):
        # B300 cold-cache UMMA validation showed repeatable power-cap throttling
        # without a gap. Keep the measured starting point explicit/overridable.
        if sleep_cycles is None:
            sleep_cycles = 500_000 if "B300" in current_device.name else 0
        if samples < 1 or sleep_cycles < 0 or max_jobs_per_session < 1:
            raise ValueError("samples and max_jobs_per_session must be positive and sleep_cycles nonnegative")
        minimum_bytes = max(64 * 1024 * 1024, 2 * current_device.l2_cache_size)
        if eviction_bytes is not None and eviction_bytes < minimum_bytes:
            raise ValueError(f"eviction buffer must be at least {minimum_bytes} bytes")
        # Read and write nonuniform data, rather than relying on a memset's
        # cache policy or compressible all-zero lines to displace the operands.
        count = ((eviction_bytes or minimum_bytes) + 3) // 4
        self.eviction_buffer = torch.empty(count, dtype=torch.int32, device="cuda").random_(0, 1 << 30)
        self.prepare = prepare
        self.prepare_many = prepare_many
        self.check = check
        self.samples = samples
        self.sleep_cycles = sleep_cycles
        self.max_jobs_per_session = max_jobs_per_session
        self.last_samples_ms: dict[int, tuple[float, ...]] = {}
        self.last_estimated_clocks_mhz: dict[int, tuple[float | None, ...]] = {}
        self.missing_sample_count = 0
        self._startup_delay = 0.01

    def __call__(self, problem: TuningProblem, config: dict) -> float:
        result = self.measure_many(problem, [config])[0]
        if isinstance(result, CandidateRejected):
            raise result
        return result

    def measure_many(self, problem: TuningProblem, configs: list[dict]) -> list[float | CandidateRejected]:
        return self.measure_many_problems([(problem, configs)])[0]

    def _compile_requests(self, requests: list[tuple[TuningProblem, list[dict]]]) -> None:
        if self.prepare_many is None:
            return
        grouped_problems: dict[tuple, TuningProblem] = {}
        grouped_configs: dict[tuple, list[dict]] = defaultdict(list)
        seen_configs: dict[tuple, set[str]] = defaultdict(set)
        for problem, configs in requests:
            group_key = (
                problem.layer_config,
                problem.gemm_type,
                problem.use_f16_accum,
                problem.use_batch_invariant,
                problem.use_m_major_input_scale,
            )
            grouped_problems.setdefault(group_key, problem)
            for config in configs:
                signature = json.dumps(config, sort_keys=True, default=str)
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

    def _measure_session_chunk(
        self,
        chunk: list[tuple[int, list[tuple[int, Callable]]]],
        all_results: list[list[float | CandidateRejected]],
        *,
        record_last_samples: bool,
    ) -> None:
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        self.eviction_buffer.add_(1)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=activities) as profiler:
            # Prime CUPTI and instruction/descriptor caches once per job without
            # paying full L2 eviction traffic during warmup.
            for request_index, jobs in chunk:
                for config_index, run in jobs:
                    if self.sleep_cycles:
                        torch.cuda._sleep(self.sleep_cycles)
                    warmup_tag = f"humming_tune/{request_index}/{config_index}/warmup"
                    with torch.profiler.record_function(warmup_tag):
                        run()
            torch.cuda.synchronize()
            # Let activity collection settle after the first GPU work, before
            # issuing the samples that must have complete timestamps.
            time.sleep(self._startup_delay)
            for sample in range(self.samples):
                for request_index, jobs in chunk:
                    offset = sample % len(jobs)
                    for config_index, run in jobs[offset:] + jobs[:offset]:
                        self.eviction_buffer.add_(1)
                        if self.sleep_cycles:
                            clock_tag = f"humming_clock/{request_index}/{config_index}/{sample}"
                            with torch.profiler.record_function(clock_tag):
                                torch.cuda._sleep(self.sleep_cycles)
                        tune_tag = f"humming_tune/{request_index}/{config_index}/{sample}"
                        with torch.profiler.record_function(tune_tag):
                            run()
            torch.cuda.synchronize()

        kineto_events = _get_kineto_events(profiler)
        trace: dict | None = None
        if kineto_events is not None:
            measured = _collect_kineto_range_kernel_times(kineto_events, "humming_tune/")
            sleep_times = (
                _collect_kineto_range_kernel_times(kineto_events, "humming_clock/")
                if self.sleep_cycles
                else {}
            )
        else:
            with tempfile.TemporaryDirectory(prefix="humming-cupti-") as directory:
                path = Path(directory) / "trace.json"
                profiler.export_chrome_trace(str(path))
                trace = json.loads(path.read_text())
            measured = _collect_kernel_times(trace)
            sleep_times = _collect_range_kernel_times(trace, "humming_clock/") if self.sleep_cycles else {}

        timings: dict[tuple[int, int], list[float]] = {
            (request_index, config_index): [
                measured.get(f"humming_tune/{request_index}/{config_index}/{sample}", 0.0)
                for sample in range(self.samples)
            ]
            for request_index, jobs in chunk
            for config_index, _ in jobs
        }
        if any(value <= 0 for values in timings.values() for value in values):
            self._startup_delay = min(0.1, max(0.03, 2 * self._startup_delay))

        for (request_index, config_index), values in timings.items():
            # Some CUPTI versions truncate the start of a trace even after
            # priming. Discard incomplete invocations, never count them as zero
            # latency or sum only part of a multi-kernel invocation.
            complete_indices = [sample for sample, value in enumerate(values) if value > 0]
            complete_values = [values[sample] for sample in complete_indices]
            self.missing_sample_count += self.samples - len(complete_values)
            minimum_samples = max(1, self.samples - 2)
            if len(complete_values) < minimum_samples:
                with tempfile.NamedTemporaryFile(
                    mode="w", prefix="humming-cupti-error-", suffix=".json", delete=False
                ) as file:
                    error_path = file.name
                if trace is not None:
                    Path(error_path).write_text(json.dumps(trace))
                else:
                    profiler.export_chrome_trace(error_path)
                raise RuntimeError(
                    f"CUPTI trace lacks correlated GPU timestamps; diagnostic trace: {error_path}"
                )
            if record_last_samples:
                self.last_samples_ms[config_index] = tuple(complete_values)
                clocks = []
                for sample in complete_indices:
                    elapsed = sleep_times.get(f"humming_clock/{request_index}/{config_index}/{sample}", 0.0)
                    clocks.append(self.sleep_cycles / (elapsed * 1000) if elapsed > 0 else None)
                self.last_estimated_clocks_mhz[config_index] = tuple(clocks)
            all_results[request_index][config_index] = statistics.median(complete_values)

    def measure_many_problems(
        self, requests: list[tuple[TuningProblem, list[dict]]]
    ) -> list[list[float | CandidateRejected]]:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("autotuning must run outside CUDA graph capture")
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        if activities[1] not in torch.profiler.supported_activities():
            raise RuntimeError("CUPTI/Kineto CUDA profiling is unavailable; no timing fallback is used")

        all_results: list[list[float | CandidateRejected]] = [
            [CandidateRejected("not measured") for _ in configs] for _, configs in requests
        ]
        self._compile_requests(requests)

        prepared_requests: list[tuple[int, list[tuple[int, Callable]]]] = []
        for request_index, (problem, configs) in enumerate(requests):
            jobs: list[tuple[int, Callable]] = []
            for config_index, config in enumerate(configs):
                try:
                    run = self.prepare(problem, config)
                    output = run()
                    try:
                        if self.check is not None:
                            self.check(problem, config, output)
                    except AssertionError as error:
                        raise CandidateRejected(f"correctness check failed: {error}") from error
                except CandidateRejected as error:
                    all_results[request_index][config_index] = error
                else:
                    jobs.append((config_index, run))
            if jobs:
                prepared_requests.append((request_index, jobs))

        self.last_samples_ms = {}
        self.last_estimated_clocks_mhz = {}
        if not prepared_requests:
            return all_results

        chunks: list[list[tuple[int, list[tuple[int, Callable]]]]] = []
        current_chunk: list[tuple[int, list[tuple[int, Callable]]]] = []
        current_job_count = 0
        for item in prepared_requests:
            job_count = len(item[1])
            exceeds_chunk = current_chunk and current_job_count + job_count > self.max_jobs_per_session
            if exceeds_chunk:
                chunks.append(current_chunk)
                current_chunk = []
                current_job_count = 0
            current_chunk.append(item)
            current_job_count += job_count
        if current_chunk:
            chunks.append(current_chunk)

        record_last_samples = len(requests) == 1
        for chunk in chunks:
            self._measure_session_chunk(chunk, all_results, record_last_samples=record_last_samples)
        return all_results
