"""Tensor preparation for gathered-K grouped MoE GEMM (``ComputeConfig.use_gathered_k``).

Gathered K reads only listed K rows of each expert's weight. The weight is stored row by
row so a single K row can be loaded. For K row k and output chunk c of 64 columns, 16-bit
element g (g = 0..7) of the chunk's 16-byte half h holds the four E2M1 values at
n = 64c + g + 8(4h + r), r = 0..3, in four bit slots (``_SLOT_BITS``) chosen so that a
transposed ldmatrix over gathered rows lets each lane build its BF16 MMA operand with a
shift and a mask per value (slot 3, holding the leftover bits, takes three).
"""

import torch

# Bit position, inside the 16-bit element, of each E2M1 code bit (m, e0, e1, s) per slot r.
# Slots 0-2 put the magnitude (e1 e0 m) three bits below a BF16 exponent's low bits and the
# sign seven above, shifted left by 0 / 3 / 6; slot 3 takes the four remaining bits.
_SLOT_BITS = ((6, 7, 8, 15), (3, 4, 5, 12), (0, 1, 2, 9), (10, 11, 13, 14))

# BF16 weights decode as value * 2^-126 (E2M1 exponent bits land on the low BF16 exponent
# bits). The gathered scale table carries 2^124 of that (Humming's mainloop share,
# kExpOffset.x); the epilogue applies the other 2^2.
GATHERED_SCALE_EXP_OFFSET = 124


def pack_gathered_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pack canonical MXFP4 weights for gathered K.

    Args:
        weight: uint8 ``[E, N, K / 2]``, two K values per byte, low nibble first.

    Returns:
        int32 ``[E, K / 16, N * 2]``: the shape of Humming's packed MXFP4 weight, holding
        the row-addressable gathered layout.
    """
    num_experts, shape_n, half_k = weight.shape
    shape_k = half_k * 2
    assert weight.dtype == torch.uint8 and shape_n % 64 == 0 and shape_k % 16 == 0

    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2).to(torch.int32)  # [E, N, K]
    codes = codes.transpose(1, 2).reshape(num_experts, shape_k, shape_n // 64, 2, 4, 8)  # [.., h, r, g]
    element = torch.zeros(codes.shape[:-3] + (2, 8), dtype=torch.int32, device=weight.device)
    for r, bits in enumerate(_SLOT_BITS):
        for code_bit, position in enumerate(bits):
            element |= ((codes[..., r, :] >> code_bit) & 1) << position
    element = element - ((element >> 15) << 16)  # as signed 16-bit
    packed = element.to(torch.int16).contiguous().view(num_experts, shape_k, shape_n // 4)
    return packed.view(torch.int32).view(num_experts, shape_k // 16, shape_n * 2)


def pack_gathered_weight_scale(weight_scale: torch.Tensor) -> torch.Tensor:
    """Canonical E8M0 scales ``[E, N, K / 32]`` -> BF16 ``[E, K / 32, N]`` in Humming's order.

    Gathered K reads each row's scales as BF16; converting once here (exact: powers of
    two) saves every tile a conversion and folds in the weights' mainloop exponent
    offset (``GATHERED_SCALE_EXP_OFFSET``). Within each 64-column chunk the order is
    8x8-transposed like Humming's scale layout.
    """
    num_experts, shape_n, num_groups = weight_scale.shape
    assert shape_n % 64 == 0
    scales = weight_scale.view(torch.uint8).transpose(1, 2).contiguous()
    scales = scales.view(num_experts, num_groups, shape_n // 64, 8, 8).transpose(-1, -2)
    scales = scales.contiguous().view(num_experts, num_groups, shape_n)
    # Folding 2^124 in keeps the table exact while every scale is at most 2^3.
    assert int(scales.max()) <= 130, "E8M0 scale above 2^3 overflows the folded BF16 table"
    return torch.exp2(scales.float() - 127 + GATHERED_SCALE_EXP_OFFSET).bfloat16()


def pair_align_rows(rows: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Pair-align a strictly ascending K row list (``ComputeConfig.use_gathered_pair_aligned``).

    Every scale group with an odd number of listed rows repeats its last row once, so the
    rows of each MMA row pair (2t, 2t + 1) share a scale group. The repeat must take input 0
    (``compact_inputs_reference`` zeroes a row equal to its predecessor). The result is at
    most K rows long.
    """
    if rows.numel() == 0:
        return rows
    _, group_counts = torch.unique_consecutive(rows.long() // group_size, return_counts=True)
    group_ends = torch.cumsum(group_counts, 0)
    repeats = torch.zeros_like(rows, dtype=torch.long)
    repeats[group_ends[group_counts % 2 == 1] - 1] = 1
    return torch.repeat_interleave(rows, 1 + repeats)


def compact_inputs_reference(
    inputs: torch.Tensor, expert_offsets: torch.Tensor, rows: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """Reference compaction: each expert's input rows keep only its listed K columns.

    Args:
        inputs: ``[M, K]`` grouped-contiguous inputs.
        expert_offsets: ``[E + 1]`` row offsets.
        rows: ``[E, K]`` 16-bit listed K rows per expert (ascending, then padding). A row
            equal to the one before it is a pair-alignment repeat and takes input 0.
        counts: ``[E]`` number of listed rows per expert.

    Returns:
        ``[M, K]`` inputs whose first ``counts[e]`` columns hold the listed columns and
        the rest are zero.
    """
    compact = torch.zeros_like(inputs)
    offsets = expert_offsets.tolist()
    for expert in range(len(offsets) - 1):
        start, end = offsets[expert], offsets[expert + 1]
        count = int(counts[expert])
        if end > start and count:
            columns = rows[expert, :count].long()
            compact[start:end, :count] = inputs[start:end][:, columns]
            repeated = torch.nonzero(columns[1:] == columns[:-1]).flatten() + 1
            compact[start:end, repeated] = 0
    return compact


def gathered_prep_workspace_size(num_experts: int, shape_k: int) -> int:
    """int32 elements of the ``prepare_gathered_relu2_inputs`` workspace (zero it once)."""
    return num_experts * (shape_k // 32 + 2)


def prepare_gathered_relu2_inputs(
    inputs: torch.Tensor,
    expert_offsets: torch.Tensor,
    block_k: int,
    rows: torch.Tensor,
    counts: torch.Tensor,
    compact: torch.Tensor,
    workspace: torch.Tensor,
    use_pdl: bool = True,
) -> None:
    """Gathered-K inputs of a ReLU^2 GEMM2 from the grouped-contiguous GEMM1 output, in one
    launch (pair-aligned lists: ``ComputeConfig.use_gathered_pair_aligned``).

    Args:
        inputs: ``[M, K]`` BF16 pre-activations, K a multiple of 512 up to 16384.
        expert_offsets: ``[E + 1]`` int64 row offsets.
        block_k: the gathered kernel's block K; lists are padded to a multiple of it.
        rows: ``[E, K]`` int16 output, listed K rows per expert then padding.
        counts: ``[E]`` int32 output, listed rows per expert.
        compact: ``[M, K]`` BF16 output, ``relu(inputs) ** 2`` at the listed columns.
        workspace: ``gathered_prep_workspace_size(E, K)`` int32, zero before the first
            call; every call leaves it zero.
    """
    from humming.kernel.gathered_prep import COOP_MIN_ROWS, GatheredPrepKernel

    num_experts, shape_k = expert_offsets.numel() - 1, inputs.size(1)
    assert inputs.dtype == compact.dtype == torch.bfloat16 and inputs.is_contiguous()
    assert shape_k % 512 == 0 and shape_k <= 16384
    assert expert_offsets.dtype == torch.int64 and counts.dtype == torch.int32
    assert rows.dtype == torch.int16 and rows.shape == (num_experts, shape_k)
    assert compact.shape == inputs.shape and compact.is_contiguous()
    assert workspace.numel() >= gathered_prep_workspace_size(num_experts, shape_k)
    kernel = GatheredPrepKernel(shape_k=shape_k, coop=inputs.size(0) >= COOP_MIN_ROWS)
    kernel(inputs, expert_offsets, block_k, rows, counts, compact, workspace, use_pdl)
