"""Losslessly compressed byte weight scales, expanded right before each GEMM.

A compressed scale is one flat uint8 tensor holding, per expert, a base byte per column,
`code_bits`-bit offsets from it packed little-endian along the columns, and the bytes outside
a column's window as exact exceptions `byte << 24 | (row * num_cols + col)`, grouped per
(expert, tile) by int32 offsets. Its layout follows from the layer config and `code_bits`.
"""

import math

import torch
import triton
import triton.language as tl

from humming import dtypes
from humming.config import LayerConfig

BLOCK_N = 256
MAX_BLOCK_ROWS = 16
SUPPORTED_CODE_BITS = (1, 2, 4)
# Bounds the per-column histograms built while choosing the bases.
HISTOGRAM_BYTES = 1 << 28


def _dense_shape(config: LayerConfig) -> tuple[int, ...]:
    num_groups = triton.cdiv(config.shape_k, config.weight_scale_group_size)
    return (*((config.num_experts,) if config.num_experts else ()), num_groups, config.shape_n)


def _geometry(config: LayerConfig) -> tuple[int, int, int, int, int]:
    """Experts, rows, columns, rows per tile and tiles per expert of the dense scale."""
    *experts, num_rows, num_cols = _dense_shape(config)
    block_rows = min(MAX_BLOCK_ROWS, triton.next_power_of_2(num_rows))
    num_tiles = triton.cdiv(num_rows, block_rows) * triton.cdiv(num_cols, BLOCK_N)
    return experts[0] if experts else 1, num_rows, num_cols, block_rows, num_tiles


def can_compress_weight_scale(config: LayerConfig, weight_scale: torch.Tensor) -> bool:
    """Whether `weight_scale` is a transformed byte group scale this module can compress."""
    return (
        config.is_group_weight_scale
        and not config.use_block_scaled_mma
        and weight_scale.element_size() == 1
        and tuple(weight_scale.shape) == _dense_shape(config)
        and config.shape_n % BLOCK_N == 0
        and math.prod(weight_scale.shape[-2:]) < 1 << 24
    )


def _choose_bases(scales: torch.Tensor, window: int) -> torch.Tensor:
    """Per expert and column, the base whose window holds the most bytes."""
    num_experts, num_rows, num_cols = scales.shape
    bases = torch.empty(num_experts, num_cols, dtype=torch.long, device=scales.device)
    histogram_bytes = num_cols * (256 + window) * 4
    chunk = max(1, HISTOGRAM_BYTES // histogram_bytes)
    for start in range(0, num_experts, chunk):
        values = scales[start : start + chunk].long().transpose(1, 2)
        counts = torch.zeros(*values.shape[:2], 256 + window, dtype=torch.int32, device=scales.device)
        counts.scatter_add_(2, values, torch.ones_like(values, dtype=torch.int32))
        cumulative = torch.nn.functional.pad(counts.cumsum(2), (1, 0))
        held = cumulative[..., window:257] - cumulative[..., : 257 - window]
        bases[start : start + chunk] = held.argmax(2)
    return bases


def _compress(config: LayerConfig, scales: torch.Tensor, code_bits: int) -> torch.Tensor:
    num_experts, num_rows, num_cols, block_rows, num_tiles = _geometry(config)
    num_valid_rows = triton.cdiv(config.shape_k - config.pad_shape_k, config.weight_scale_group_size)
    window = 1 << code_bits
    codes_per_byte = 8 // code_bits
    bases = _choose_bases(scales[:, :num_valid_rows], window)

    offsets = scales.long() - bases[:, None, :]
    is_in_window = (offsets >= 0) & (offsets < window)
    codes = torch.where(is_in_window, offsets, 0).to(torch.uint8)
    shifts = torch.arange(codes_per_byte, dtype=torch.uint8, device=scales.device) * code_bits
    codes = codes.view(num_experts, num_rows, num_cols // codes_per_byte, codes_per_byte) << shifts
    packed_codes = codes.sum(-1, dtype=torch.int32).to(torch.uint8)

    # Rows past the valid K groups only scale K padding, whose weights are zero.
    is_in_window[:, num_valid_rows:] = True
    num_col_blocks = triton.cdiv(num_cols, BLOCK_N)
    experts, rows, cols = (~is_in_window).nonzero(as_tuple=True)
    tiles = experts * num_tiles + rows // block_rows * num_col_blocks + cols // BLOCK_N
    exceptions = (scales[experts, rows, cols].int() << 24) | (rows * num_cols + cols).int()
    exceptions = exceptions[torch.argsort(tiles, stable=True)]
    exception_offsets = torch.zeros(num_experts * num_tiles + 1, dtype=torch.int32, device=scales.device)
    exception_offsets[1:] = torch.bincount(tiles, minlength=num_experts * num_tiles).cumsum(0)
    sections = (bases.to(torch.uint8), packed_codes, exception_offsets, exceptions)
    return torch.cat([section.reshape(-1).view(torch.uint8) for section in sections])


def compress_weight_scale(
    config: LayerConfig, weight_scale: torch.Tensor, code_bits: int | None = None
) -> tuple[int, torch.Tensor]:
    """Losslessly compress a transformed weight scale, by default with the smallest of 1, 2
    and 4 bits.

    Returns the code bits and the flat compressed tensor. Rows past the valid K groups (K
    padding) may expand to any byte.
    """
    assert can_compress_weight_scale(config, weight_scale)
    scales = weight_scale.contiguous().view(torch.uint8).view(-1, *weight_scale.shape[-2:])
    bits_options = SUPPORTED_CODE_BITS if code_bits is None else (code_bits,)
    candidates = [(bits, _compress(config, scales, bits)) for bits in bits_options]
    return min(candidates, key=lambda candidate: candidate[1].numel())


@triton.jit
def _expand_weight_scale_kernel(
    expert_ids,
    compressed,
    outputs,
    NUM_EXPERTS: tl.constexpr,
    NUM_ROWS: tl.constexpr,
    NUM_COLS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    CODE_BITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_ALL_EXPERTS: tl.constexpr,
):
    CODES_PER_BYTE: tl.constexpr = 8 // CODE_BITS
    PACKED_COLS: tl.constexpr = NUM_COLS // CODES_PER_BYTE
    NUM_COL_BLOCKS: tl.constexpr = NUM_COLS // BLOCK_N
    CODES_START: tl.constexpr = NUM_EXPERTS * NUM_COLS
    OFFSETS_START: tl.constexpr = CODES_START + NUM_EXPERTS * NUM_ROWS * PACKED_COLS
    EXCEPTIONS_START: tl.constexpr = OFFSETS_START + (NUM_EXPERTS * NUM_TILES + 1) * 4
    exception_offsets = (compressed + OFFSETS_START).to(tl.pointer_type(tl.int32))
    exceptions = (compressed + EXCEPTIONS_START).to(tl.pointer_type(tl.int32))

    slot = tl.program_id(0)
    tile = tl.program_id(1)
    if USE_ALL_EXPERTS:
        expert = slot.to(tl.int64)
    else:
        # Ids are grouped by expert, so only the first slot of each run expands it.
        expert = tl.load(expert_ids + slot).to(tl.int64)
        previous = tl.load(expert_ids + slot - 1, mask=slot > 0, other=-1)
        if (expert == previous) | (expert < 0) | (expert >= NUM_EXPERTS):
            return

    PACKED_BLOCK_N: tl.constexpr = BLOCK_N // CODES_PER_BYTE
    col_block = tile % NUM_COL_BLOCKS
    rows = tile // NUM_COL_BLOCKS * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    packed_cols = col_block * PACKED_BLOCK_N + tl.arange(0, PACKED_BLOCK_N)
    row_mask = (rows < NUM_ROWS)[:, None]
    global_rows = expert * NUM_ROWS + rows
    col_base = tl.load(compressed + expert * NUM_COLS + cols).to(tl.int32)
    code_ptrs = compressed + CODES_START + global_rows[:, None] * PACKED_COLS + packed_cols[None, :]
    packed = tl.load(code_ptrs, mask=row_mask)
    shifts = tl.arange(0, CODES_PER_BYTE) * CODE_BITS
    code_mask = (1 << CODE_BITS) - 1
    unpacked = (packed.to(tl.int32)[:, :, None] >> shifts[None, None, :]) & code_mask
    values = tl.reshape(unpacked, (BLOCK_ROWS, BLOCK_N)) + col_base[None, :]
    tl.store(outputs + global_rows[:, None] * NUM_COLS + cols[None, :], values.to(tl.uint8), mask=row_mask)

    begin = tl.load(exception_offsets + expert * NUM_TILES + tile)
    end = tl.load(exception_offsets + expert * NUM_TILES + tile + 1)
    if end > begin:
        tl.debug_barrier()
        for start in range(begin, end, 128):
            index = start + tl.arange(0, 128)
            words = tl.load(exceptions + index, mask=index < end)
            positions = expert * NUM_ROWS * NUM_COLS + (words & 0xFFFFFF)
            tl.store(outputs + positions, ((words >> 24) & 0xFF).to(tl.uint8), mask=index < end)


# Each expansion is consumed by the GEMM launched right after it on the same stream, so one
# buffer per shape serves every layer.
_expanded_buffers: dict[tuple, torch.Tensor] = {}


def expand_weight_scale(
    config: LayerConfig, compressed: torch.Tensor, expert_ids: torch.Tensor | None = None
) -> torch.Tensor:
    """Expand the experts in `expert_ids` (every expert if None) into a dense buffer shared by
    every scale of the same shape, and return it.

    `expert_ids` must hold each expert's occurrences next to each other, as the per-block
    expert ids of an indexed MoE GEMM do; negative ids are skipped. Other experts keep
    whatever the buffer last held.
    """
    shape, dtype = _dense_shape(config), dtypes.torch_dtype_map[config.bs_dtype]
    key = (shape, dtype, compressed.device)
    if key not in _expanded_buffers:
        _expanded_buffers[key] = torch.empty(shape, dtype=dtype, device=compressed.device)
    outputs = _expanded_buffers[key]
    num_experts, num_rows, num_cols, block_rows, num_tiles = _geometry(config)
    num_slots = num_experts if expert_ids is None else expert_ids.numel()
    if num_slots == 0:
        return outputs
    _expand_weight_scale_kernel[(num_slots, num_tiles)](
        compressed if expert_ids is None else expert_ids,
        compressed,
        outputs.view(torch.uint8),
        NUM_EXPERTS=num_experts,
        NUM_ROWS=num_rows,
        NUM_COLS=num_cols,
        BLOCK_ROWS=block_rows,
        NUM_TILES=num_tiles,
        CODE_BITS=config.weight_scale_code_bits,
        BLOCK_N=BLOCK_N,
        USE_ALL_EXPERTS=expert_ids is None,
        num_warps=2,
    )
    return outputs
