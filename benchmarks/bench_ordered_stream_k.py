"""Compare the dense SM120 BF16/NVFP4 default with its explicit opt-out.

Run from a fresh build with python -m benchmarks.bench_ordered_stream_k.
Each JSON line records a fixed M, N, K and schedule. A timing block is
ABBA or BAAB with a CUDA event around each group of graph replays.
"""

import argparse
import json
import statistics

import torch

from humming import dtypes, ops
from humming.config import ComputeConfig, GemmType, LayerConfig, WeightScale2Type
from humming.device import current_device
from humming.kernel import HummingKernel
from humming.testing import KernelTestCase, KernelTestRunner
from humming.tune import get_heuristics_config

# Include small output grids, long reductions and wide projections.
SHAPES_NK = (
    (1024, 8192),
    (4608, 6656),
    (6656, 4096),
    (4096, 6656),
    (6144, 6656),
    (6656, 19968),
    (39936, 6656),
    (256, 4096),
    (512, 8192),
    (1024, 16384),
    (2048, 8192),
    (4096, 4096),
    (8192, 4096),
    (14336, 4096),
    (4096, 14336),
    (8192, 8192),
)
HEURISTIC_ROWS = (1, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 192, 256, 512, 1024)
FIXED_ROWS = (1, 16, 32, 64, 96, 128, 256, 512)


def schedules(layer):
    intervals = get_heuristics_config(layer, gemm_type=GemmType.DENSE)
    for rows in HEURISTIC_ROWS:
        tuning = next(config for lo, hi, config in intervals if lo < rows <= hi)
        if not tuning.get("use_stream_k", True):
            print(json.dumps({"skip": "no_stream_k", "m": rows, "n": layer.shape_n, "k": layer.shape_k}))
            continue
        yield "heuristic", rows, tuning
    for use_tma in (False, True):
        tuning = dict(
            mma_type="mma",
            block_shape=(64, 64, 128) if use_tma else (16, 64, 128),
            warp_shape=(32, 32, 128) if use_tma else (16, 32, 64),
            use_tma=use_tma,
            use_warp_spec=use_tma,
            use_stream_k=True,
            num_stages=3,
            num_sms=current_device.sm_count,
        )
        for rows in FIXED_ROWS:
            yield "fixed_tma" if use_tma else "fixed_legacy", rows, tuning


def measure_pair(runner, configs, inputs, reference, rounds, group_size, reverse):
    output = torch.empty_like(reference)
    locks = torch.zeros(ops.get_stream_k_locks_numel(runner.device), dtype=torch.int32, device=runner.device)
    arguments = dict(inputs=inputs, outputs=output, locks=locks, **runner.kernel_tensors)
    stream = torch.cuda.current_stream()
    graphs = []
    changes = []
    for ordered, config in enumerate(configs):
        kernel = HummingKernel._id2kernel[int(config[2])]
        assert kernel.use_stream_k and kernel.use_ordered_stream_k == bool(ordered)
        for _ in range(5):
            ops.launch_kernel(configs=config, **arguments)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            ops.launch_kernel(configs=config, **arguments)
        graph.replay()
        first = output.clone()
        torch.testing.assert_close(first, reference, rtol=runner.test_case.rtol, atol=runner.test_case.atol)
        flags = []
        for _ in range(32):
            graph.replay()
            flags.append((output.view(torch.int16) != first.view(torch.int16)).any())
        changes.append(int(torch.stack(flags).sum()))
        if locks.any():
            raise RuntimeError("Stream-K lock was not reset")
        graphs.append(graph)

    # Keep graph capture, checks and host synchronizations out of the samples.
    times = [[], []]
    for graph in graphs:
        for _ in range(20):
            graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for index in range(rounds):
        first_policy = (index + reverse) % 2
        for policy in (first_policy, 1 - first_policy, 1 - first_policy, first_policy):
            replay = graphs[policy].replay
            start.record()
            for _ in range(group_size):
                replay()
            end.record()
            end.synchronize()
            times[policy].append(start.elapsed_time(end) * 1000 / group_size)
    if locks.any():
        raise RuntimeError("Stream-K lock was not reset after timing")
    ordinary, ordered = times
    return {
        "ordinary_changed": changes[0],
        "ordered_changed": changes[1],
        "ordinary_us": statistics.median(ordinary),
        "ordered_us": statistics.median(ordered),
        "samples_us": times,
    }


def sweep(shape_n, shape_k, args):
    layer = LayerConfig(
        shape_n=shape_n,
        shape_k=shape_k,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.float4e2m1,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.float8e4m3,
        weight_scale_group_size=16,
        weight_scale_2_type=WeightScale2Type.TENSOR,
    )
    compute = ComputeConfig(gemm_type=GemmType.DENSE)
    entries = list(schedules(layer))
    if args.reverse:
        entries.reverse()
    tuning = [
        (0, 1 << 30, variant)
        for _, _, cfg in entries
        for variant in (dict(cfg, use_ordered_stream_k=False), cfg)
    ]
    configs = HummingKernel.prepare_kernels(layer.to_str(), compute.to_str(), tuning).reshape(-1, 2, 4)
    case = KernelTestCase(name="ordered-stream-k", layer_config=layer, compute_config=compute, seed=args.seed)
    runner = KernelTestRunner(case)
    generator = torch.Generator(device=runner.device).manual_seed(args.seed)
    values = torch.randn((max(HEURISTIC_ROWS), shape_k), generator=generator, device=runner.device) * 0.0625
    inputs_ref, inputs, _, _ = runner.prepare_inputs(values)
    reference = runner.make_reference(inputs_ref, None, torch.arange(inputs.shape[0], device=runner.device))

    for (source, rows, _), pair in zip(entries, configs, strict=True):
        kernel = HummingKernel._id2kernel[int(pair[0, 2])]
        result = measure_pair(
            runner, pair, inputs[:rows], reference[:rows], args.rounds, args.group_size, args.reverse
        )
        result.update(
            m=rows,
            n=shape_n,
            k=shape_k,
            schedule=source,
            block=kernel.block_shape,
            warp=kernel.warp_shape,
            stages=kernel.num_stages,
            tma=kernel.use_tma_c,
            warp_spec=kernel.use_warp_spec,
            ctas=kernel.num_ctas_per_sm,
            num_sms=int(pair[0, 3]),
            seed=args.seed,
        )
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--reverse", action="store_true", help="Reverse both the sweep and initial A/B order")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--group-size", type=int, default=32)
    args = parser.parse_args()
    if args.rounds < 1 or args.group_size < 1:
        parser.error("rounds and group size must be positive")
    if current_device.sm_version != 120:
        raise RuntimeError("Requires SM120")
    torch.set_float32_matmul_precision("highest")
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "sms": current_device.sm_count,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                **vars(args),
            }
        ),
        flush=True,
    )
    shapes = SHAPES_NK[::-1] if args.reverse else SHAPES_NK
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for shape_n, shape_k in shapes:
            sweep(shape_n, shape_k, args)


if __name__ == "__main__":
    main()
