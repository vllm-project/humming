"""Out-of-the-box experimental autotuning entry points mirroring get_heuristics_config."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from humming import dtypes, ops
from humming.config import ComputeConfig, GemmType, LayerConfig, ProcessInputProblemConfig
from humming.device import DeviceInfo, get_device_index
from humming.kernel.humming import HummingKernel
from humming.schema import HummingWeightSchema
from humming.transform import prepare_fp16_e8m0_scale, transform_humming_tensors
from humming.tune.candidate import DeviceProfile, TuningProblem
from humming.tune.experimental.benchmark import CuptiBenchmark
from humming.tune.experimental.cache import TuningCache
from humming.tune.experimental.search import CandidateRejected, SearchOptions, Tuner
from humming.tune.workload import get_moe_distributions
from humming.utils.math import ceil_div, round_up

__all__ = [
    "create_layer_benchmark",
    "get_device_profile",
    "get_tuned_config",
]

_UNBOUNDED_UPPER_M = 1 << 30


def get_device_profile(device: int | torch.device | None = None) -> DeviceProfile:
    """Build a DeviceProfile for the requested CUDA device."""
    device_index = get_device_index(device)
    info = DeviceInfo(device_index)
    reserved_smem = 1024 if info.sm_version >= 80 else 0
    return DeviceProfile(
        name=info.name,
        sm_version=info.sm_version,
        num_sms=info.sm_count,
        max_smem_size=info.max_smem_size,
        max_smem_per_sm=info.max_smem_size + reserved_smem,
        max_threads_per_sm=info.max_threads_per_sm,
        max_registers_per_sm=info.max_registers_per_sm,
        l2_cache_size=info.l2_cache_size,
        is_ppu=info.is_ppu,
        reserved_smem_per_block=reserved_smem,
        memory_bandwidth_gbps=info.memory_bandwidth_gbps,
        sm_clock_khz=info.sm_clock_khz,
    )


def _sample_skewed_expert_counts(
    routed_m: int,
    num_experts: int,
    probability_cv: float,
    seed: int,
) -> np.ndarray:
    """Sample per-expert token counts on CPU with zero GPU synchronization."""
    if probability_cv <= 0.0:
        quotient, remainder = divmod(routed_m, num_experts)
        counts = np.full(num_experts, quotient, dtype=np.int64)
        if remainder > 0:
            counts[:remainder] += 1
        return counts

    rng = np.random.RandomState(seed)
    weights = rng.gamma(1.0 / (probability_cv * probability_cv), size=num_experts)
    probabilities = weights / weights.sum()
    return rng.multinomial(routed_m, probabilities).astype(np.int64)


def _build_indexed_tensors_cpu(
    counts_np: np.ndarray,
    perm_np: np.ndarray,
    block_m: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct INDEXED MoE routing tensors on CPU and copy once to GPU."""
    total_tokens = int(perm_np.shape[0])
    num_blocks = (counts_np + block_m - 1) // block_m
    padded_per_expert = num_blocks * block_m
    total_padded = int(padded_per_expert.sum())

    sorted_ids_np = np.full(total_padded, total_tokens, dtype=np.int32)
    if total_tokens > 0:
        pad_starts = np.cumsum(padded_per_expert) - padded_per_expert
        raw_starts = np.cumsum(counts_np) - counts_np
        for expert_id in np.flatnonzero(counts_np):
            count = int(counts_np[expert_id])
            pad_start = int(pad_starts[expert_id])
            raw_start = int(raw_starts[expert_id])
            sorted_ids_np[pad_start : pad_start + count] = perm_np[raw_start : raw_start + count]

    expert_ids_np = np.repeat(np.arange(counts_np.shape[0], dtype=np.int32), num_blocks)
    sorted_ids = torch.from_numpy(sorted_ids_np).to(device, non_blocking=True)
    expert_ids = torch.from_numpy(expert_ids_np).to(device, non_blocking=True)
    num_tokens_padded = torch.tensor(total_padded, dtype=torch.int32, device=device)
    return sorted_ids, expert_ids, num_tokens_padded


def _make_synthetic_quantized_inputs(
    layer: LayerConfig,
    num_rows: int,
    use_m_major_input_scale: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Allocate layout-exact synthetic quantized inputs without JIT-compiling process_input."""
    eff_k = layer.shape_k - layer.pad_shape_k
    if layer.a_dtype.num_bits == 16:
        dtype = dtypes.torch_dtype_map[layer.a_dtype]
        inputs = torch.randn((num_rows, eff_k), device=device, dtype=dtype) * 0.5
        return inputs, None, None

    config = ProcessInputProblemConfig(
        input_dtype=dtypes.DataType.from_torch_dtype(layer.param_dtype),
        hidden_size=eff_k,
        quant_mode=layer.input_quant_mode.value,
        quant_dtype=str(layer.a_dtype),
        quant_group_size=layer.input_scale_group_size or None,
        group_scale_dtype=str(layer.as_dtype) if layer.as_dtype is not None else None,
        use_m_major_input_scale=use_m_major_input_scale,
    )

    out_dtype = config.output_torch_dtype
    if out_dtype in (torch.uint8, torch.int8):
        # Values in [0, 120) keep packed FP4/INT4/INT8 finite and non-NaN.
        inputs = torch.randint(0, 120, (num_rows, config.output_row_size), dtype=out_dtype, device=device)
    elif out_dtype in (torch.float16, torch.bfloat16, torch.float32):
        inputs = torch.randn((num_rows, config.output_row_size), dtype=out_dtype, device=device) * 0.5
    else:
        raw_fp32 = torch.randn((num_rows, config.output_row_size), dtype=torch.float32, device=device) * 0.5
        inputs = raw_fp32.to(out_dtype)

    group_scale = None
    if config.quant_mode.has_group_scale:
        gs_shape = config.get_group_scale_shape(num_rows)
        gs_dtype = config.group_scale_torch_dtype
        if gs_dtype == torch.int32 and config.group_scale_dtype == dtypes.float8e8m0:
            # Four packed E8M0 0x7f bytes represent 1.0.
            group_scale = torch.full(gs_shape, 0x7F7F7F7F, dtype=torch.int32, device=device)
        elif gs_dtype == torch.int32 and config.group_scale_dtype == dtypes.float8e4m3:
            # Four packed E4M3 0x38 bytes represent 1.0.
            group_scale = torch.full(gs_shape, 0x38383838, dtype=torch.int32, device=device)
        elif gs_dtype == torch.uint8:
            group_scale = torch.full(gs_shape, 0x7F, dtype=torch.uint8, device=device)
        else:
            group_scale = torch.ones(gs_shape, dtype=gs_dtype, device=device)

    token_scale = None
    if config.quant_mode.has_token_scale:
        storage = torch.ones((round_up(num_rows, 4),), dtype=torch.float32, device=device)
        ts_shape = (1, num_rows) if config.use_m_major_input_scale else (num_rows, 1)
        token_scale = storage[:num_rows].view(ts_shape)

    static_scale = None
    if layer.input_quant_mode.has_tensor_scale:
        static_scale = torch.ones((1,), dtype=torch.float32, device=device)

    input_scale = group_scale if group_scale is not None else token_scale
    input_scale_2 = token_scale if layer.input_quant_mode.has_secondary_scale else None
    if layer.input_quant_mode.has_tensor_scale:
        if layer.input_quant_mode.has_secondary_scale:
            input_scale_2 = static_scale
        else:
            input_scale = static_scale

    return inputs, input_scale, input_scale_2


def _prepare_synthetic_weights(
    layer: LayerConfig,
    device: torch.device,
) -> tuple[LayerConfig, dict[str, torch.Tensor]]:
    """Synthesize and transform valid weight tensors for autotuning."""
    shape_n = layer.shape_n - layer.pad_shape_n
    shape_k = layer.shape_k - layer.pad_shape_k
    num_experts = layer.num_experts or 0
    param_dtype = layer.param_dtype
    scale_factor = 0.5 / (shape_k**0.25)

    schema = HummingWeightSchema(
        b_dtype=layer.b_dtype,
        bs_dtype=layer.bs_dtype,
        weight_scale_group_size=layer.weight_scale_group_size,
        weight_scale_group_size_n=layer.weight_scale_group_size_n,
        weight_scale_type=layer.weight_scale_type,
        weight_scale_2_type=layer.weight_scale_2_type,
        has_zero_point=layer.has_zero_point,
        is_fp_zero_point=layer.is_fp_zero_point,
    )
    uses_unsigned = layer.use_block_scaled_mma and layer.is_group_weight_scale
    allow_negative = not uses_unsigned

    if num_experts == 0:
        weights = torch.randn((shape_n, shape_k), dtype=param_dtype, device=device) * scale_factor
        quantized = schema.quant_tensor(weights, schema, param_dtype, allow_negative_scale=allow_negative)
        del weights
        tensors = {key: value for key, value in quantized.items() if value is not None}
    else:
        bytes_per_expert = shape_n * shape_k * 2
        chunk_experts = max(1, min(num_experts, max(1, (256 * 1024 * 1024) // max(1, bytes_per_expert))))
        collected: dict[str, list[torch.Tensor]] = {}
        for start in range(0, num_experts, chunk_experts):
            end = min(num_experts, start + chunk_experts)
            weight_chunk = (
                torch.randn((end - start, shape_n, shape_k), dtype=param_dtype, device=device) * scale_factor
            )
            quant_chunk = schema.quant_tensor(
                weight_chunk, schema, param_dtype, allow_negative_scale=allow_negative
            )
            del weight_chunk
            for key, tensor in quant_chunk.items():
                if tensor is not None:
                    collected.setdefault(key, []).append(tensor)

        tensors = {}
        for key, parts in collected.items():
            is_shared_scalar = parts[0].ndim == 0
            if len(parts) == 1 or is_shared_scalar:
                tensors[key] = parts[0]
            else:
                tensors[key] = torch.cat(parts, dim=0).contiguous()
            parts.clear()

    if layer.has_bias:
        bias_shape = (num_experts, shape_n) if num_experts else (shape_n,)
        tensors["bias"] = torch.zeros(bias_shape, dtype=param_dtype, device=device)

    layer, tensors = prepare_fp16_e8m0_scale(layer, tensors)
    kernel_tensors = transform_humming_tensors(layer, tensors)
    del tensors
    return layer, kernel_tensors


def _resolve_tuning_cache(
    cache: str | os.PathLike[str] | bool | None,
) -> TuningCache | None:
    if cache is True:
        return TuningCache()
    if cache is None or cache is False:
        return None
    return TuningCache(cache_dir=cache)


def create_layer_benchmark(
    layer_config: LayerConfig,
    compute_config: ComputeConfig,
    *,
    max_m: int,
    device: int | torch.device | None = None,
    top_k: int = 1,
    expert_probability_cv: float = 0.0,
    weight_tensors: Mapping[str, torch.Tensor] | None = None,
    samples: int | None = None,
    sleep_cycles: int | None = None,
    overlap_compile: bool = True,
) -> CuptiBenchmark:
    """Create a ready-to-use CuptiBenchmark for a layer using zero-sync synthetic tensors."""
    device_index = get_device_index(device)
    torch_device = torch.device("cuda", device_index)
    with torch.cuda.device(device_index):
        if weight_tensors is None:
            layer, kernel_tensors = _prepare_synthetic_weights(layer_config, torch_device)
        else:
            layer = layer_config
            kernel_tensors = dict(weight_tensors)

        layer_str = layer.to_str()
        compute_str = compute_config.to_str()
        eff_n = layer.shape_n - layer.pad_shape_n
        out_dtype = dtypes.torch_dtype_map[layer.c_dtype]
        is_moe = compute_config.gemm_type != GemmType.DENSE

        num_locks = max(4096, DeviceInfo(device_index).sm_count * 64)
        locks = torch.zeros((num_locks,), dtype=torch.int32, device=torch_device)
        shared_out_holder = [torch.empty((max(max_m, 1024), eff_n), device=torch_device, dtype=out_dtype)]
        input_pool_holder: list[tuple[int, torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None] = [
            None
        ]
        max_runtime_cache_entries = 16
        dense_cache: dict[int, tuple[dict[str, Any], torch.Tensor]] = {}
        moe_cache: dict[tuple[int, float], dict[str, Any]] = {}
        distributions = get_moe_distributions(expert_probability_cv) if is_moe else ()

        def get_shared_out(rows: int) -> torch.Tensor:
            if rows > shared_out_holder[0].shape[0]:
                shared_out_holder[0] = torch.empty((rows, eff_n), device=torch_device, dtype=out_dtype)
            return shared_out_holder[0][:rows]

        def get_inputs(
            rows: int, use_m_major: bool
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
            pool = input_pool_holder[0]
            if pool is None or rows > pool[0]:
                alloc_rows = max(rows, max_m)
                inp_p, asc_p, asc2_p = _make_synthetic_quantized_inputs(
                    layer, alloc_rows, False, torch_device
                )
                pool = (alloc_rows, inp_p, asc_p, asc2_p)
                input_pool_holder[0] = pool
            alloc_rows, inp_p, asc_p, asc2_p = pool
            inp = inp_p[:rows]
            if use_m_major:
                _, asc, asc2 = _make_synthetic_quantized_inputs(layer, rows, True, torch_device)
                return inp, asc, asc2
            asc = (
                asc_p[:rows]
                if (asc_p is not None and asc_p.ndim >= 2 and asc_p.shape[0] == alloc_rows)
                else asc_p
            )
            asc2 = (
                asc2_p[:rows]
                if (asc2_p is not None and asc2_p.ndim >= 2 and asc2_p.shape[0] == alloc_rows)
                else asc2_p
            )
            return inp, asc, asc2

        def get_dense_runtime(shape_m: int) -> tuple[dict[str, Any], torch.Tensor]:
            cached = dense_cache.get(shape_m)
            if cached is not None:
                return cached
            inp, asc, asc2 = get_inputs(shape_m, compute_config.use_m_major_input_scale)
            tensors = {"inputs": inp, "input_scale": asc, "input_scale_2": asc2}
            out = get_shared_out(shape_m)
            if len(dense_cache) >= max_runtime_cache_entries:
                dense_cache.pop(next(iter(dense_cache)))
            dense_cache[shape_m] = (tensors, out)
            return tensors, out

        def get_moe_runtime(routed_m: int, cv: float) -> dict[str, Any]:
            cache_key = (routed_m, cv)
            cached = moe_cache.get(cache_key)
            if cached is not None:
                return cached

            num_experts = layer.num_experts or 1
            eff_top_k = math.gcd(routed_m, top_k) if routed_m >= top_k else 1
            batch_tokens = max(1, routed_m // eff_top_k)
            total_routed = batch_tokens * eff_top_k
            seed = int(routed_m * 31 + round(cv * 100))
            counts_np = _sample_skewed_expert_counts(total_routed, num_experts, cv, seed)

            if compute_config.gemm_type == GemmType.INDEXED:
                inp, asc, asc2 = get_inputs(batch_tokens, False)
                perm_np = np.random.RandomState(seed + 1).permutation(total_routed).astype(np.int32)
                runtime: dict[str, Any] = {
                    "eff_top_k": eff_top_k,
                    "counts_np": counts_np,
                    "perm_np": perm_np,
                    "inputs": inp,
                    "input_scale": asc,
                    "input_scale_2": asc2,
                    "expert_layout": None,
                    "indexed_by_bm": {},
                    "output_rows": total_routed,
                    "valid_shape_m": 0,
                }
            elif compute_config.gemm_type == GemmType.GROUPED_CONTIGUOUS:
                offsets_np = np.empty(num_experts + 1, dtype=np.int64)
                offsets_np[0] = 0
                np.cumsum(counts_np, out=offsets_np[1:])
                expert_layout = torch.from_numpy(offsets_np).to(torch_device, non_blocking=True)
                inp, asc, asc2 = get_inputs(total_routed, compute_config.use_m_major_input_scale)
                runtime = {
                    "eff_top_k": eff_top_k,
                    "inputs": inp,
                    "input_scale": asc,
                    "input_scale_2": asc2,
                    "expert_layout": expert_layout,
                    "indexed_by_bm": {},
                    "output_rows": total_routed,
                    "valid_shape_m": 0,
                }
            else:
                max_expert_tokens = int(counts_np.max()) if counts_np.size else 0
                expert_max = max(64, round_up(max(max_expert_tokens, ceil_div(routed_m, num_experts)), 32))
                expert_layout = torch.from_numpy(counts_np.astype(np.int32)).to(
                    torch_device, non_blocking=True
                )
                grouped_rows = num_experts * expert_max
                inp, asc, asc2 = get_inputs(grouped_rows, compute_config.use_m_major_input_scale)
                runtime = {
                    "eff_top_k": eff_top_k,
                    "inputs": inp,
                    "input_scale": asc,
                    "input_scale_2": asc2,
                    "expert_layout": expert_layout,
                    "indexed_by_bm": {},
                    "output_rows": grouped_rows,
                    "valid_shape_m": total_routed,
                }

            if len(moe_cache) >= max_runtime_cache_entries:
                moe_cache.pop(next(iter(moe_cache)))
            moe_cache[cache_key] = runtime
            return runtime

        def prepare_many(_problem: TuningProblem, configs: list[dict]) -> None:
            try:
                HummingKernel.prepare_kernels(
                    layer_str,
                    compute_str,
                    [(0, _UNBOUNDED_UPPER_M, cfg) for cfg in configs],
                    device=device_index,
                )
            except Exception as exc:
                if len(configs) == 1:
                    raise CandidateRejected(str(exc)) from exc
                for cfg in configs:
                    try:
                        HummingKernel.prepare_kernels(
                            layer_str,
                            compute_str,
                            [(0, _UNBOUNDED_UPPER_M, cfg)],
                            device=device_index,
                        )
                    except Exception:
                        pass

        def prepare(problem: TuningProblem, config: dict):
            try:
                cfg_list = HummingKernel.prepare_kernels(
                    layer_str,
                    compute_str,
                    [(0, _UNBOUNDED_UPPER_M, config)],
                    device=device_index,
                )
            except Exception as exc:
                raise CandidateRejected(str(exc)) from exc

            if not is_moe:
                tensors, out = get_dense_runtime(problem.shape_m)

                def run_dense():
                    ops.launch_kernel(
                        configs=cfg_list,
                        outputs=out,
                        locks=locks,
                        top_k=1,
                        **tensors,
                        **kernel_tensors,
                    )
                    return out

                return run_dense

            scenarios = []
            block_m = config["block_shape"][0]
            for cv, weight in distributions:
                runtime = get_moe_runtime(problem.shape_m, cv)
                out = get_shared_out(runtime["output_rows"])
                if compute_config.gemm_type == GemmType.INDEXED:
                    idx_tensors = runtime["indexed_by_bm"].get(block_m)
                    if idx_tensors is None:
                        idx_tensors = _build_indexed_tensors_cpu(
                            runtime["counts_np"], runtime["perm_np"], block_m, torch_device
                        )
                        runtime["indexed_by_bm"][block_m] = idx_tensors
                    sorted_ids, expert_ids, num_tokens_padded = idx_tensors
                    expert_layout = None
                else:
                    sorted_ids = expert_ids = num_tokens_padded = None
                    expert_layout = runtime["expert_layout"]

                def make_moe_runner(
                    _rt=runtime,
                    _out=out,
                    _sids=sorted_ids,
                    _eids=expert_ids,
                    _ntp=num_tokens_padded,
                    _el=expert_layout,
                ):
                    def run_moe():
                        ops.launch_kernel(
                            configs=cfg_list,
                            outputs=_out,
                            locks=locks,
                            top_k=_rt["eff_top_k"],
                            inputs=_rt["inputs"],
                            input_scale=_rt["input_scale"],
                            input_scale_2=_rt["input_scale_2"],
                            sorted_ids=_sids,
                            expert_ids=_eids,
                            num_tokens_padded=_ntp,
                            expert_layout=_el,
                            valid_shape_m=_rt["valid_shape_m"],
                            **kernel_tensors,
                        )
                        return _out

                    return run_moe

                scenarios.append((weight, make_moe_runner()))
            return scenarios

        return CuptiBenchmark(
            prepare,
            prepare_many=prepare_many,
            samples=samples,
            sleep_cycles=sleep_cycles,
            overlap_compile=overlap_compile,
        )


def get_tuned_config(
    layer_config: LayerConfig | dict,
    shape_m: int | None = None,
    use_f16_accum: bool = False,
    use_batch_invariant: bool = False,
    use_m_major_input_scale: bool = False,
    gemm_type: str | GemmType | None = "dense",
    device: int | torch.device | None = None,
    *,
    num_candidates: int = 4,
    refine_level: int = 1,
    cache: bool | str | os.PathLike[str] = True,
) -> dict[str, Any] | list[tuple[int, int, dict[str, Any]]]:
    """Autotune a single shape_m or full M-range, mirroring get_heuristics_config."""
    candidate_scale = max(1, (num_candidates + 3) // 4)
    refine_scale = 1 + max(0, refine_level - 1)
    max_measurements = 4096 * candidate_scale * refine_scale
    options = SearchOptions(
        candidates_per_strategy=num_candidates,
        refine_level=refine_level,
        max_measurements=max_measurements,
    )
    device_index = get_device_index(device)
    with torch.cuda.device(device_index):
        if isinstance(layer_config, dict):
            layer_config = LayerConfig(**layer_config)
        layer_config.check_device(device_index)

        if gemm_type is None:
            if layer_config.num_experts:
                raise ValueError("gemm_type must be specified for MoE GEMM")
            gemm_type = GemmType.DENSE
        if isinstance(gemm_type, str):
            gemm_type = GemmType(gemm_type)

        if use_f16_accum and layer_config.use_block_scaled_mma:
            raise ValueError("block-scaled layers require FP32 accumulation")

        min_m = 1
        max_m = 65536 if layer_config.num_experts else 8192

        profile = get_device_profile(device_index)
        probe_m = shape_m if isinstance(shape_m, int) else min_m
        problem = TuningProblem(
            layer_config=layer_config,
            shape_m=probe_m,
            gemm_type=gemm_type,
            device=profile,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            use_m_major_input_scale=use_m_major_input_scale,
        )

        # Fast path: return cached results without allocating GPU weights or buffers.
        tuning_cache = _resolve_tuning_cache(cache)
        search_key = {
            "candidates_per_strategy": options.candidates_per_strategy,
            "refine_level": options.refine_level,
            "adaptive_step": options.adaptive_step,
            "min_step": options.min_step,
        }
        if tuning_cache is not None:
            if isinstance(shape_m, int):
                cached_point = tuning_cache.load_point(problem, shape_m, search_key=search_key)
                if cached_point is not None:
                    return cached_point["config"]
            else:
                cached_intervals = tuning_cache.load_range(problem, min_m, max_m, search_key=search_key)
                if cached_intervals is not None:
                    return _extend_final_interval(cached_intervals)

        compute_config = ComputeConfig(
            gemm_type=gemm_type,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            use_m_major_input_scale=use_m_major_input_scale,
        )
        benchmark_max_m = shape_m if isinstance(shape_m, int) else max_m
        benchmark = create_layer_benchmark(
            layer_config,
            compute_config,
            max_m=benchmark_max_m,
            device=device_index,
        )
        tuner = Tuner(problem, benchmark, options=options, cache=tuning_cache)
        if isinstance(shape_m, int):
            return tuner.tune(shape_m).config

        intervals = tuner.tune_range(min_m, max_m)
        return _extend_final_interval(intervals)


def _extend_final_interval(
    intervals: list[tuple[int, int, dict[str, Any]]],
) -> list[tuple[int, int, dict[str, Any]]]:
    if not intervals:
        return intervals
    lower, _, config = intervals[-1]
    return [*intervals[:-1], (lower, _UNBOUNDED_UPPER_M, config)]
