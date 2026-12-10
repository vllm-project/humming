import torch
import torch.nn.functional as F

from humming.config import GemmType
from humming.utils.math import ceil_div


def generate_random_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    std_scale: float = 1.0,
    group_size: int = 0,
    device: torch.device | str | int = "cuda:0",
) -> torch.Tensor:
    assert shape, "shape must not be empty"

    shape_k = shape[-1]
    assert std_scale > 0, "std_scale must be positive"

    group_size = group_size or shape_k
    assert group_size > 0

    # A partial last group is generated whole and trimmed below.
    num_groups = ceil_div(shape_k, group_size)
    grouped_shape = (*shape[:-1], num_groups, group_size)
    stat_shape = (*shape[:-1], num_groups, 1)

    values = torch.randn(grouped_shape, dtype=dtype, device=device)
    val = 256 / max(group_size, 256)
    group_mean = torch.empty(stat_shape, dtype=dtype, device=values.device).uniform_(-val, val)
    group_std = torch.empty(stat_shape, dtype=dtype, device=values.device).uniform_(0.9, 1.1)
    values = ((values + group_mean) * group_std).flatten(-2)[..., :shape_k].contiguous()

    target_std_center = std_scale / (shape_k**0.25)
    target_std = torch.empty((*shape[:-1], 1), dtype=dtype, device=values.device)
    target_std = target_std.uniform_(0.9 * target_std_center, 1.1 * target_std_center)
    values *= target_std / values.std(dim=-1, keepdim=True, correction=0)
    return values


_moe_tensors_type = tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]


def generate_random_topk_ids(
    shape_m: int,
    num_experts: int,
    top_k: int,
    balanced: bool = False,
    device: torch.device | str | int = "cuda:0",
) -> torch.Tensor:
    if balanced:
        quotient, remainder = divmod(shape_m * top_k, num_experts)
        remaining = [quotient + (expert_id < remainder) for expert_id in range(num_experts)]
        rows = []
        for token_id in range(shape_m):
            order = sorted(
                range(num_experts),
                key=lambda expert_id: (-remaining[expert_id], (expert_id - token_id) % num_experts),
            )
            row = [expert_id for expert_id in order[:top_k] if remaining[expert_id] > 0]
            assert len(row) == top_k
            for expert_id in row:
                remaining[expert_id] -= 1
            rows.append(row)
        assert not any(remaining)
        return torch.tensor(rows, dtype=torch.int32, device=device)

    scores = torch.randn((shape_m, num_experts), dtype=torch.float32, device=device)
    return scores.topk(top_k, 1).indices.int()


def generate_moe_tensors(
    topk_ids: torch.Tensor,
    num_experts: int,
    gemm_type: GemmType | str,
    block_size_config: int | list[int] | None = None,
    expert_max_tokens: int | None = None,
    expert_alignment: int = 1,
) -> _moe_tensors_type:
    if isinstance(gemm_type, str):
        gemm_type = GemmType(gemm_type)
    assert gemm_type != GemmType.DENSE

    shape_m, _ = topk_ids.shape

    if gemm_type in [GemmType.GROUPED_CONTIGUOUS, GemmType.GROUPED_MASKED]:
        expert_num_tokens = topk_ids.reshape(-1).bincount(minlength=num_experts)
        if gemm_type == GemmType.GROUPED_MASKED:
            assert expert_max_tokens is not None
            assert (expert_num_tokens <= expert_max_tokens).all(), "expert_max_tokens"
            expert_layout = expert_num_tokens.int()
        else:
            expert_num_tokens = (
                (expert_num_tokens + expert_alignment - 1) // expert_alignment * expert_alignment
            )
            expert_first_token_offset = expert_num_tokens.cumsum(0)
            expert_first_token_offset = F.pad(expert_first_token_offset, pad=(1, 0), value=0)
            expert_layout = expert_first_token_offset.long()
        return topk_ids, expert_layout, None, None, None

    assert gemm_type == GemmType.INDEXED
    if isinstance(block_size_config, int):
        block_size = block_size_config
    else:
        assert isinstance(block_size_config, list)
        for i in range(len(block_size_config) // 3):
            if shape_m > block_size_config[i * 3] and shape_m <= block_size_config[i * 3 + 1]:
                block_size = block_size_config[i * 3 + 2]
                break

    flat_topk_ids = topk_ids.reshape(-1)
    total_tokens = flat_topk_ids.numel()
    device = topk_ids.device

    if total_tokens == 0 or num_experts == 0:
        empty = torch.empty((0,), dtype=torch.int32, device=device)
        zero = torch.zeros((), dtype=torch.int32, device=device)
        return topk_ids, None, empty, empty.clone(), zero

    sorted_expert_ids, token_order = torch.sort(flat_topk_ids, stable=True)
    expert_counts = torch.bincount(flat_topk_ids, minlength=num_experts)
    num_blocks_per_expert = (expert_counts + block_size - 1) // block_size
    padded_tokens_per_expert = num_blocks_per_expert * block_size

    padded_ends = padded_tokens_per_expert.cumsum(0)
    num_tokens_padded = padded_ends[-1].to(torch.int32)
    total_padded = int(num_tokens_padded.item())

    raw_starts = expert_counts.cumsum(0) - expert_counts
    padded_starts = padded_ends - padded_tokens_per_expert
    expert_shift = padded_starts - raw_starts
    expert_index = (
        sorted_expert_ids
        if sorted_expert_ids.dtype in (torch.int32, torch.int64)
        else sorted_expert_ids.long()
    )
    destination_indices = torch.arange(total_tokens, device=device) + expert_shift.index_select(
        0, expert_index
    )

    sorted_token_ids = torch.full((total_padded,), total_tokens, dtype=torch.int32, device=device)
    sorted_token_ids.index_copy_(0, destination_indices, token_order.to(torch.int32))
    expert_ids = torch.repeat_interleave(
        torch.arange(num_experts, dtype=torch.int32, device=device),
        num_blocks_per_expert,
        output_size=total_padded // block_size,
    )

    return topk_ids, None, sorted_token_ids, expert_ids, num_tokens_padded


def generate_random_moe_tensors(
    shape_m: int,
    num_experts: int,
    top_k: int,
    gemm_type: GemmType | str = "indexed",
    balanced: bool = False,
    block_size_config: int | list[int] | None = None,
    expert_max_tokens: int | None = None,
    expert_alignment: int = 1,
) -> _moe_tensors_type:
    if isinstance(gemm_type, str):
        gemm_type = GemmType(gemm_type)
    if gemm_type == GemmType.DENSE:
        return (None,) * 5

    topk_ids = generate_random_topk_ids(shape_m, num_experts, top_k, balanced=balanced)
    return generate_moe_tensors(
        topk_ids,
        num_experts,
        gemm_type,
        block_size_config,
        expert_max_tokens,
        expert_alignment,
    )


def random_fill_tensor(tensor: torch.Tensor) -> None:
    if tensor.dtype == torch.int32:
        min_value = 2**31 * -1
        max_value = 2**31 - 1
        tensor.random_(min_value, max_value)
    elif tensor.dtype in [torch.float16, torch.bfloat16, torch.float32]:
        tensor.normal_(std=0.01)
    else:
        tensor.copy_(tensor.float().random_().to(tensor.dtype))
