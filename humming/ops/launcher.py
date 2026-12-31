import torch

from humming.device import DeviceInfo
from humming.ops.utils import _prepare_output_arg, init_humming_launcher


def get_stream_k_locks_numel(
    device: torch.device | int | None = None, num_partial_words_per_sm: int = 0
) -> int:
    """Return an int32 lock count that covers every Stream-K kernel on `device`.

    Kernels reset their locks before exiting, so kernels that run in order on
    one stream can share a zeroed buffer of this size.

    Kernels with `use_fp32_stream_k_reduction` also keep their FP32 partial tiles
    in this buffer. For them, pass the largest
    `num_ctas_per_sm * block_m * block_n * (block_k / warp_k)` of the tuning configs.
    """
    info = DeviceInfo(device)
    # Stream-K CTAs are all resident and hold at most one lock per warp, and a
    # merged tail adds less than one more wave.
    num_locks = 2 * info.sm_count * (info.max_threads_per_sm // 32)
    if num_partial_words_per_sm == 0:
        return num_locks
    # A directory of 10 slices per lock and two partial tiles per CTA.
    return num_locks * 11 + 2 * info.sm_count * num_partial_words_per_sm


def register_kernel(cubin_path: str) -> tuple[int, str]:
    init_humming_launcher()
    return torch.ops.humming.register_kernel(cubin_path)


def register_process_input_kernel(cubin_path: str) -> tuple[int, str]:
    init_humming_launcher()
    return torch.ops.humming.register_process_input_kernel(cubin_path)


def get_kernel_smem_size(kernel_id: int) -> int:
    init_humming_launcher()
    return torch.ops.humming.get_kernel_smem_size(kernel_id)


def launch_kernel(
    *,
    configs: torch.Tensor | list[int],
    inputs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    input_scale_2: torch.Tensor | None = None,
    zero_point: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    outputs: torch.Tensor | None = None,
    sorted_ids: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    num_tokens_padded: torch.Tensor | None = None,
    expert_layout: torch.Tensor | None = None,
    locks: torch.Tensor | None = None,
    top_k: int = 1,
    valid_shape_m: int = 0,
) -> torch.Tensor:
    assert weight_scale is not None, "weight_scale is required (a lone scale also rides this slot)"
    if outputs is not None and outputs.nelement() == 0:
        return outputs
    if isinstance(configs, list):
        configs = torch.tensor(configs, dtype=torch.int64, device="cpu")

    outputs = _prepare_output_arg(inputs, outputs, inputs.dtype)
    if outputs.nelement() > 0 and locks is None:
        locks = inputs.new_empty((0,), dtype=torch.int32)
    launch_args = (
        configs,
        inputs,
        weight,
        weight_scale,
        weight_scale_2,
        input_scale,
        input_scale_2,
        zero_point,
        bias,
        outputs if outputs.nelement() > 0 else None,
        sorted_ids,
        expert_ids,
        num_tokens_padded,
        expert_layout,
        locks,
        top_k,
        valid_shape_m,
    )
    if outputs.nelement() == 0:
        return torch.ops.humming.launch_kernel.default(*launch_args)
    torch.ops.humming.launch_kernel.out(*launch_args)
    return outputs
