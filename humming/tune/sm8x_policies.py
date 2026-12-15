"""SM8x integer MMA tile selection.

Warp K controls when the mainloop converts partial sums and applies scales.
Choose the reduction geometry first, then fit the pipeline to the available
resources. Keep all device-specific limits in the shared tuning problem.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from humming.config import GemmType, LayerConfig, MmaType
from humming.tune.candidate import (
    CandidateAnalysis,
    ScheduleCandidate,
    TuningDecision,
    TuningProblem,
    analyze_candidate,
)
from humming.utils.math import ceil_div, round_up

_TARGET_WARPS_PER_SM = 8
_MAX_STAGES = 5
_SHORT_K = 1024
# Amortize padding over at least two full 128-row tiles per expert.
LARGE_M_ROWS_PER_EXPERT = 2 * 128


def select_sm8x_int_block_m(problem: TuningProblem, max_block_m: int) -> int:
    """Choose an aligned M tile, accounting for padding at each expert boundary."""
    experts = problem.layer_config.num_experts
    if problem.gemm_type == GemmType.DENSE or not experts:
        blocks = ceil_div(problem.shape_m, max_block_m)
        return round_up(ceil_div(problem.shape_m, blocks), 16)

    if problem.shape_m <= 16 * experts:
        return 16
    sizes = [size for size in (16, 32, 48, 64) if size < max_block_m]
    sizes.append(max_block_m)

    def tile_cost(size: int) -> int:
        tiles = problem.estimate_num_blocks_m(size)
        # With balanced routing, one extra row per expert needs a second
        # tile on every expert. Uniform sampling can smooth out this step.
        extra_rows = problem.shape_m - size * experts
        if problem.expert_probability_cv == 0 and extra_rows > 0:
            tiles = max(tiles, experts + min(extra_rows, experts))
        # As in select_sm90_block_m, charge 32 rows of fixed work per tile.
        return tiles * (size + 32)

    return min(sizes, key=tile_cost)


def _is_nested(tile: int, group: int) -> bool:
    return not group or tile % group == 0 or group % tile == 0


def _has_dual_scales(layer: LayerConfig) -> bool:
    return layer.input_scale_group_size > 0 and layer.weight_scale_group_size > 0


def _align_geometry(problem: TuningProblem, candidate: ScheduleCandidate) -> ScheduleCandidate | None:
    layer = problem.layer_config
    block_m, block_n, block_k = candidate.block_shape
    warp_m, warp_n, warp_k = candidate.warp_shape
    min_warp_k = 512 // layer.a_dtype.num_bits

    # The block-scale loaders compute the CTA base and the warp offset
    # independently. Their integer divisions compose only for nested tiles.
    group_n = layer.weight_scale_group_size_n if layer.is_block_weight_scale else 0
    while layer.shape_n % block_n or not _is_nested(block_n, group_n):
        if block_n <= 64:
            return None
        block_n //= 2
        if warp_n > layer.a_dtype.num_bits * 4:
            warp_n //= 2
    # The block-scale S2R loader requires groups of at least 64 columns.
    if group_n and (group_n < 64 or group_n % warp_n):
        return None

    groups = (layer.input_scale_group_size, layer.weight_scale_group_size)
    while layer.shape_k % block_k or not all(_is_nested(block_k, group) for group in groups):
        if block_k <= min_warp_k:
            return None
        block_k //= 2
    warp_k = block_k if problem.use_batch_invariant else min(warp_k, block_k)

    # MMA converts the weight scale at a weight-group or warp boundary.
    # A finer input group flushes the accumulator earlier and would use
    # an uninitialized scale. End each warp before that can happen.
    input_group, weight_group = groups
    if layer.is_group_weight_scale and 0 < input_group < weight_group:
        if input_group < min_warp_k:
            raise ValueError(
                f"input scale group {input_group} is smaller than the minimum warp K "
                f"{min_warp_k} required for weight scale group {weight_group}"
            )
        warp_k = min(warp_k, input_group)
        if problem.use_batch_invariant:
            block_k = warp_k

    # Shrinking N or K can leave only two warps in the CTA. Split M first
    # to restore load parallelism without adding another K reduction.
    warps = (block_m // warp_m) * (block_n // warp_n) * (block_k // warp_k)
    if warps < 4:
        if warp_m % 32 == 0:
            warp_m //= 2
        elif warp_n >= 32:
            warp_n //= 2

    block = block_m, block_n, block_k
    warp = warp_m, warp_n, warp_k
    if block == candidate.block_shape and warp == candidate.warp_shape:
        return candidate
    return replace(candidate, block_shape=block, warp_shape=warp)


def _pipeline_limit(problem: TuningProblem, candidate: ScheduleCandidate) -> int:
    layer = problem.layer_config
    warp_m, _, warp_k = candidate.warp_shape
    stages = min(_MAX_STAGES, max(2, layer.shape_k // candidate.block_shape[2]))
    group_k = layer.input_scale_group_size or layer.weight_scale_group_size
    if not group_k:
        # Limit the live input fragments of tall warps. An aligned
        # half-width K tile can still prefetch across iterations.
        if warp_m > 64 and warp_k * layer.a_dtype.num_bits > 512:
            return 2
        if warp_m >= 128 and not candidate.use_stream_k:
            return min(stages, 3)
        return stages

    dual_scales = _has_dual_scales(layer)
    wide_input = warp_k * layer.a_dtype.num_bits >= 1024
    full_width = layer.a_dtype.num_bits == layer.b_dtype.num_bits
    simple_unpack = not (wide_input or full_width or layer.use_ldmatrix_dequant)
    # Two scale streams compete with the live accumulator. A narrow
    # unpack can still afford one prefetch stage.
    if warp_m >= 64 and dual_scales and (candidate.use_stream_k or warp_k > group_k):
        return min(stages, 3) if simple_unpack else 2
    # Multiple promotions per warp keep partial sums live across the
    # unrolled direct loop.
    if problem.use_batch_invariant and group_k < warp_k:
        return 2
    if candidate.use_stream_k:
        # Tall, narrow tiles split short K slices across many CTAs.
        return min(stages, 3) if candidate.block_shape[0] > candidate.block_shape[1] else stages

    # Small fragments leave space to prefetch even on short, direct K loops.
    if warp_m < 64 and not problem.use_batch_invariant and not dual_scales:
        return stages

    if warp_m >= 64 and wide_input and (problem.use_batch_invariant or full_width):
        return 2
    if problem.use_batch_invariant and simple_unpack and not dual_scales and group_k == warp_k:
        return stages
    return min(stages, 3)


def fit_sm8x_int_candidate(problem: TuningProblem, candidate: ScheduleCandidate) -> CandidateAnalysis | None:
    """Fit an aligned tile, preferring eight resident warps over deeper pipelines."""
    warps = math.prod(candidate.block_shape) // math.prod(candidate.warp_shape)
    target_ctas = 2 if warps < _TARGET_WARPS_PER_SM else 1
    stages = _pipeline_limit(problem, candidate)
    layer, device = problem.layer_config, problem.device
    block_m, block_n, block_k = candidate.block_shape

    # A sparse decode grid may not have enough work for a full pipeline
    # on every SM. Bound prefetch by the average Stream-K slice length.
    slice_iters = None
    if block_m == 16 and problem.gemm_type == GemmType.DENSE and device.num_sms:
        tiles = ceil_div(problem.shape_m, block_m) * (layer.shape_n // block_n)
        if tiles < device.num_sms:
            if candidate.use_stream_k:
                slice_iters = tiles * (layer.shape_k // block_k) // device.num_sms
                stages = min(stages, max(2, slice_iters))
            else:
                target_ctas = 1

    # Skip depths that cannot fit even the raw operands. StageStorage
    # starts on a 1 KiB boundary, so even one extra byte of group scales
    # requires the next aligned size. The analyzer checks the full layout.
    stage_bytes = block_k * (block_m * layer.a_dtype.num_bits + block_n * layer.b_dtype.num_bits) // 8
    if layer.input_scale_group_size or layer.weight_scale_group_size:
        stage_bytes = round_up(stage_bytes + 1, 1024)
    for ctas in range(target_ctas, 0, -1):
        available = min(device.max_smem_size, device.resident_smem_size // ctas)
        for depth in range(min(stages, available // stage_bytes), 1, -1):
            trial = replace(candidate, num_ctas_per_sm=ctas, num_stages=depth)
            analysis = analyze_candidate(problem, trial)
            if not analysis.legal:
                continue
            if ctas > 1 and slice_iters is not None and slice_iters < ctas * depth:
                break
            return analysis
    return None


class _IntMmaTiles:
    """Generate legal tiles using the same hardware limits for each proposal."""

    def __init__(self, problem: TuningProblem) -> None:
        self.problem = problem
        self.fitted: dict[tuple[tuple[int, ...], tuple[int, ...], bool], CandidateAnalysis] = {}
        self.layer = problem.layer_config
        num_sms = problem.device.num_sms
        if num_sms is None:
            raise ValueError("SM8x integer scheduling requires the SM count")
        self.num_sms = num_sms
        self.is_dense = problem.gemm_type == GemmType.DENSE
        self.a_bits = self.layer.a_dtype.num_bits
        self.b_bits = self.layer.b_dtype.num_bits
        self.has_same_width = self.a_bits == self.b_bits
        self.needs_unpack = not self.has_same_width and not self.layer.use_ldmatrix_dequant
        self.group_k = self.layer.input_scale_group_size or self.layer.weight_scale_group_size
        self.min_k = 512 // self.a_bits
        self.wide_k = 2 * self.min_k
        self.has_groups = self.group_k > 0
        self.fixed_k = self.wide_k if self.group_k >= self.wide_k else self.min_k
        # Warp K controls accumulation boundaries, even for split-K CTAs.
        self.group_tile_k = self.min_k if self.group_k <= self.min_k else 128
        self.narrow_warp_n = self.a_bits * 4
        self.block_m = select_sm8x_int_block_m(self.problem, 64)
        self.tiles_n128 = self.problem.estimate_num_blocks_m(self.block_m) * (self.layer.shape_n // 128)
        self.use_stream_k = self.layer.shape_k > _SHORT_K and not problem.use_batch_invariant

    def get_large_m_tile(self) -> tuple[int, int]:
        experts = self.layer.num_experts
        rows = self.problem.shape_m
        block_m = self.block_m
        if self.is_dense or rows >= LARGE_M_ROWS_PER_EXPERT * experts:
            block_m = select_sm8x_int_block_m(self.problem, 128)
        elif not self.has_groups and 64 * experts < rows <= 96 * experts:
            # A single 96-row tile can avoid a second weight load per expert.
            # At 97-128 rows two 64-row tiles have less padding.
            block_m = select_sm8x_int_block_m(self.problem, 96)
        if block_m < 64:
            return block_m, block_m
        block_m = round_up(block_m, 32)
        return block_m, block_m // 2

    def add(
        self,
        name: str,
        block: tuple[int, int, int],
        warp: tuple[int, int, int],
        *,
        use_stream_k: bool | None = None,
    ) -> None:
        proposal = ScheduleCandidate(
            candidate_id=name,
            mma_type=MmaType.MMA,
            block_shape=block,
            warp_shape=warp,
            use_stream_k=self.use_stream_k if use_stream_k is None else use_stream_k,
            use_f16_accum=self.problem.use_f16_accum,
        )
        candidate = _align_geometry(self.problem, proposal)
        if candidate is None:
            return

        # Alignment can map different proposals to the same tile.
        key = (candidate.block_shape, candidate.warp_shape, candidate.use_stream_k)
        if key not in self.fitted:
            analysis = fit_sm8x_int_candidate(self.problem, candidate)
            if analysis is not None:
                self.fitted[key] = analysis


def _build_batch_invariant(ctx: _IntMmaTiles) -> None:
    # Keep reduction order constant across M. Only N and M may vary.
    block_m = ctx.block_m
    tile_k = ctx.fixed_k
    if block_m == 64 and not ctx.needs_unpack and tile_k == ctx.wide_k:
        ctx.add("split_warp", (block_m, 128, tile_k), (block_m // 2, 32, tile_k))
    # Do not let an unaligned 256-column proposal turn into a second
    # 128-column tile with half the warp N and different residency.
    ctx.add("direct_n128", (block_m, 128, tile_k), (block_m, 32, tile_k))
    can_use_wide_n = ctx.layer.shape_n % 256 == 0
    if can_use_wide_n:
        ctx.add("direct_n256", (block_m, 256, tile_k), (block_m, 32, tile_k))
    if ctx.tiles_n128 < 2 * ctx.num_sms:
        ctx.add("compact", (block_m, 64, tile_k), (block_m, ctx.narrow_warp_n, tile_k))
    if not ctx.is_dense or block_m < 64:
        return

    large_m, warp_m = ctx.get_large_m_tile()
    ctx.add("split_m", (large_m, 128, tile_k), (warp_m, 32, tile_k))
    if can_use_wide_n and not ctx.has_groups and not ctx.layer.use_ldmatrix_dequant:
        warp = (warp_m, 64, tile_k) if ctx.has_same_width else (large_m, 32, tile_k)
        ctx.add("wide_n", (large_m, 256, tile_k), warp)


def _build_small_m(ctx: _IntMmaTiles) -> None:
    # Give sparse grids more output tiles. Split K within the CTA to
    # retain enough loading warps when narrowing N.
    tile_k = ctx.group_tile_k
    if ctx.tiles_n128 * 2 < ctx.num_sms:
        # Divide N across more warps before splitting a scale group along K.
        # If the weights are no larger than the input tile, reuse each
        # activation across more columns instead of adding more N warps.
        reuse_input = 64 * ctx.b_bits <= 16 * ctx.a_bits
        warp_n = ctx.narrow_warp_n if tile_k == 64 or reuse_input else 16
        ctx.add("split_k", (16, 64, 256), (16, warp_n, tile_k))
        return

    if not ctx.is_dense and ctx.tiles_n128 < ctx.num_sms and ctx.use_stream_k:
        # Split K on narrow expert grids. For A4 or wide weights,
        # split N instead to avoid doubling the staged operand bytes.
        warp_k = tile_k if ctx.has_groups else 128
        if ctx.has_groups and (ctx.a_bits == 4 or warp_k * ctx.b_bits > 512):
            ctx.add("compact", (16, 64, 128), (16, 16, 128))
        else:
            ctx.add("split_k", (16, 64, 2 * warp_k), (16, 32, warp_k))
        return
    if ctx.tiles_n128 >= 2 * ctx.num_sms:
        # A wide N tile still fills the grid. Double K for light weight
        # tiles and keep the narrower N option for SMEM-limited pipelines.
        warp_n = 64 if ctx.has_same_width and not ctx.has_groups else 32
        wide_k = ctx.wide_k if 2 * ctx.b_bits < ctx.a_bits else tile_k
        ctx.add("wide_n", (16, 256, wide_k), (16, warp_n, wide_k))
        ctx.add("compact", (16, 128, tile_k), (16, 16, tile_k))
        return
    if ctx.is_dense and 0 < ctx.group_k <= ctx.min_k:
        ctx.add("compact_group", (16, 128, 128), (16, ctx.narrow_warp_n, ctx.min_k))
    else:
        ctx.add("compact", (16, 128, tile_k), (16, 32, tile_k))


def _prefer_direct_output(ctx: _IntMmaTiles, tiles: int) -> bool:
    # Avoid the Stream-K reduction for short loops or a full output grid.
    if tiles < ctx.num_sms or ctx.layer.shape_n % 128:
        return False
    waves = ceil_div(tiles, ctx.num_sms)
    full_grid = waves >= 4 and tiles >= 0.9 * waves * ctx.num_sms
    return ctx.layer.shape_k <= 16 * ctx.wide_k or full_grid


def _build_group_scale(ctx: _IntMmaTiles) -> None:
    block_m, tile_k = ctx.block_m, ctx.group_tile_k
    layer = ctx.layer
    one_group = layer.input_scale_group_size == layer.weight_scale_group_size == tile_k
    direct = ctx.is_dense and one_group and tile_k == ctx.min_k and _prefer_direct_output(ctx, ctx.tiles_n128)
    ctx.add(
        "group", (block_m, 128, tile_k), (block_m, 32, tile_k), use_stream_k=ctx.use_stream_k and not direct
    )

    if ctx.is_dense and ctx.tiles_n128 < ctx.num_sms:
        if 2 * ctx.tiles_n128 < ctx.num_sms and tile_k == 128:
            # Narrow N for grid coverage. Keep eight warps even if K
            # cannot fit two whole groups by partitioning M instead.
            if layer.shape_k % (2 * tile_k) == 0:
                ctx.add("split_k", (block_m, 64, 2 * tile_k), (block_m, 16, tile_k))
            else:
                ctx.add("split_m", (block_m, 64, tile_k), (block_m // 2, 16, tile_k))
        elif block_m >= 64 and not _has_dual_scales(layer) and (ctx.has_same_width or ctx.b_bits > 4):
            large_m, warp_m = ctx.get_large_m_tile()
            ctx.add("reuse_m", (large_m, 64, 128), (warp_m, 16, 128))
            return
        else:
            ctx.add("compact", (block_m, 64, tile_k), (block_m, 16, tile_k))

    # When each warp spans several groups, separate accumulators can
    # overlap. Offer smaller fragments as well as a larger reuse tile.
    fine_groups = ctx.group_k < ctx.min_k
    if block_m == 64 and (ctx.has_same_width or fine_groups):
        large_m, warp_m = ctx.get_large_m_tile()
        if large_m > block_m:
            ctx.add("large_m", (large_m, 128, tile_k), (warp_m, 32, tile_k))
    if ctx.a_bits == 8 and tile_k == 128:
        ctx.add("wide_n", (block_m, 256, tile_k), (block_m, 32, tile_k))
    if block_m % 32 == 0 and (_has_dual_scales(layer) or fine_groups):
        ctx.add("split_warp", (block_m, 128, tile_k), (block_m // 2, 32, tile_k))


def _build_ungrouped(ctx: _IntMmaTiles) -> None:
    block_m = ctx.block_m
    large_m, warp_m = ctx.get_large_m_tile()
    if not ctx.is_dense:
        # Reuse unpacked weights across the whole expert tile when the
        # fragment fits. Split full 128-row tiles to bound accumulator size.
        if ctx.needs_unpack and ctx.use_stream_k and large_m < 128:
            block_m = large_m
        if large_m > block_m:
            ctx.add("large_m", (large_m, 256, ctx.min_k), (warp_m, 64, ctx.min_k))
        block_n = 128 if block_m == 64 else 256
        tile_k = ctx.min_k if ctx.has_same_width or not ctx.use_stream_k else ctx.wide_k
        ctx.add("routed", (block_m, block_n, tile_k), (block_m, 32, tile_k))
        return

    blocks = ceil_div(ctx.problem.shape_m, large_m)
    wide_tiles = blocks * (ctx.layer.shape_n // 256)
    tiles = blocks * (ctx.layer.shape_n // 128)
    if tiles < ctx.num_sms:
        ctx.add("compact", (large_m, 64, 128), (warp_m, ctx.narrow_warp_n, ctx.min_k))

    aligned = ctx.layer.shape_n % 256 == 0
    # For unpacked mixed widths, a full M fragment can write directly
    # if the wide grid covers two waves and wastes at most half a wave.
    wide_waves = ceil_div(wide_tiles, ctx.num_sms)
    idle = wide_waves * ctx.num_sms - wide_tiles
    reuse_weights = wide_tiles >= 2 * ctx.num_sms and 2 * idle <= ctx.num_sms
    if aligned and large_m == 128 and reuse_weights and ctx.needs_unpack:
        ctx.add("direct", (large_m, 256, ctx.min_k), (large_m, 32, ctx.min_k), use_stream_k=False)

    # Retain N reuse when a split would add an almost empty second wave.
    direct = _prefer_direct_output(ctx, tiles)
    small_tail = ctx.num_sms < tiles and 3 * tiles <= 4 * ctx.num_sms
    keep_wide_n = small_tail and large_m == 128 and aligned and not direct
    if ctx.has_same_width or keep_wide_n:
        ctx.add("wide_n", (large_m, 256, ctx.min_k), (warp_m, 64, ctx.min_k))
    else:
        unpack_m = block_m if ctx.layer.use_ldmatrix_dequant else large_m
        ctx.add("wide_n", (unpack_m, 256, ctx.wide_k), (unpack_m, 32, ctx.wide_k))
        # A second CTA trades weight reuse across M for more independent
        # work. Make that trade only if the inputs dominate the tile bytes.
        reuse_inputs = 128 * ctx.b_bits <= block_m * ctx.a_bits
        if wide_tiles < ctx.num_sms and reuse_inputs:
            ctx.add("compact_k", (block_m, 128, ctx.min_k), (block_m, 32, ctx.min_k))

    # Halve N to remove a partial wave on a sparse grid. After two
    # full waves, favor reuse unless the split also avoids Stream-K.
    if keep_wide_n:
        return
    waves = ceil_div(tiles, ctx.num_sms)
    saves_wave = waves < 2 * wide_waves
    split_n = wide_tiles < ctx.num_sms or (saves_wave and wide_waves <= 2)
    if not aligned or split_n or (direct and (saves_wave or not ctx.has_same_width)):
        ctx.add(
            "split_n",
            (large_m, 128, ctx.wide_k),
            (warp_m, 32, ctx.wide_k),
            use_stream_k=ctx.use_stream_k and not direct,
        )


def _select_fixed_reduction(ctx: _IntMmaTiles, tiles: list[CandidateAnalysis]) -> CandidateAnalysis:
    """Count idle CTA slots as padded work since Stream-K is unavailable."""

    def wave_cost(tile: CandidateAnalysis) -> tuple[int, bool, int]:
        candidate = tile.candidate
        block_m, block_n, _ = candidate.block_shape
        waves = tile.waves or 1
        full_pipeline = candidate.num_ctas_per_sm > 1 and candidate.num_stages == _MAX_STAGES
        cta_slots = waves * candidate.num_ctas_per_sm
        padded = cta_slots * block_m * block_n
        # For equal padded work, fewer CTAs reuse ungrouped operands.
        # With grouped scales, keep parallel CTAs to hide scale loads.
        return padded, waves > 1 and not full_pipeline, waves if ctx.has_groups else cta_slots

    return min(tiles, key=wave_cost)


def _select_tile(ctx: _IntMmaTiles, fitted: list[CandidateAnalysis]) -> CandidateAnalysis:
    """Compare only legal tiles. Preserve proposal order for equal choices."""
    resident = [
        tile
        for tile in fitted
        if tile.num_math_threads * tile.candidate.num_ctas_per_sm >= 32 * _TARGET_WARPS_PER_SM
    ] or fitted
    # A tile with fewer than half a wave of work needs more independent splits.
    covered = [
        tile for tile in resident if 2 * tile.num_output_tiles >= ctx.num_sms * tile.candidate.num_ctas_per_sm
    ]
    if not covered and ctx.has_groups and not ctx.problem.use_batch_invariant:
        # For equal K work, prefer more independent output tiles.
        return max(resident, key=lambda tile: (tile.candidate.block_shape[2], tile.num_output_tiles))
    tiles = covered or resident
    if ctx.block_m == 16 and not ctx.problem.use_batch_invariant:
        return max(tiles, key=lambda tile: tile.candidate.num_stages > 2)

    if ctx.problem.use_batch_invariant:
        return _select_fixed_reduction(ctx, tiles)

    if ctx.has_groups:
        # Independent CTAs can hide scale loads and short expert tails.
        fine_moe = not ctx.is_dense and ctx.group_k < ctx.min_k
        if ctx.layer.input_scale_group_size or not ctx.use_stream_k or fine_moe:
            return max(tiles, key=lambda tile: tile.candidate.num_ctas_per_sm)

        # Only stages beyond the first two can prefetch across iterations.
        def lookahead(tile: CandidateAnalysis) -> int:
            candidate = tile.candidate
            return (candidate.num_stages - 2) * candidate.num_ctas_per_sm

        best = max(tiles, key=lookahead)
        if lookahead(best):
            return best
        return max(tiles, key=lambda tile: math.prod(tile.candidate.block_shape[:2]))

    if not ctx.is_dense:
        return tiles[0]
    for tile in tiles:
        if not tile.candidate.use_stream_k:
            return tile

    def reuse(tile: CandidateAnalysis) -> tuple[bool, int]:
        candidate = tile.candidate
        full_pipeline = candidate.num_ctas_per_sm > 1 and candidate.num_stages == _MAX_STAGES
        prefetched_k = candidate.warp_shape[2] if candidate.num_stages > 2 else 0
        return full_pipeline, prefetched_k

    return max(tiles, key=reuse)


def select_sm8x_int_schedule(problem: TuningProblem) -> TuningDecision:
    ctx = _IntMmaTiles(problem)
    if problem.use_batch_invariant:
        family = "sm8x_int_batch_invariant"
        _build_batch_invariant(ctx)
    elif ctx.block_m == 16:
        family = "sm8x_int_small_m"
        _build_small_m(ctx)
    elif ctx.has_groups:
        family = "sm8x_int_group_scale"
        _build_group_scale(ctx)
    else:
        family = "sm8x_int_g0"
        _build_ungrouped(ctx)

    if not ctx.fitted:
        # Reduce N without changing the batch-invariant K reduction order.
        tile_k = ctx.fixed_k if problem.use_batch_invariant else ctx.min_k
        ctx.add("compact", (ctx.block_m, 64, tile_k), (ctx.block_m, ctx.narrow_warp_n, tile_k))
    if not ctx.fitted:
        layer = problem.layer_config
        raise ValueError(
            f"no legal SM8x integer MMA tile for {layer.a_dtype}/{layer.b_dtype} "
            f"shape={(problem.shape_m, layer.shape_n, layer.shape_k)}, "
            f"input group={layer.input_scale_group_size}, "
            f"weight groups (N,K)={(layer.weight_scale_group_size_n, layer.weight_scale_group_size)}"
        )

    fitted = list(ctx.fitted.values())
    best = fitted[0] if len(fitted) == 1 else _select_tile(ctx, fitted)
    selected = best.candidate
    warps = best.num_math_threads // 32 * selected.num_ctas_per_sm
    reason = (
        f"{family}: {selected.candidate_id} block={selected.block_shape} warp={selected.warp_shape} "
        f"stages={selected.num_stages} CTAs/SM={selected.num_ctas_per_sm} target warps/SM={warps} "
        f"smem={best.smem_size}"
    )
    return TuningDecision(
        problem=problem, family=family, selected=selected, considered=tuple(fitted), reason=reason
    )


def finalize_sm8x_int_config(decision: TuningDecision) -> dict[str, Any]:
    problem, candidate = decision.problem, decision.selected
    layer = problem.layer_config
    num_sms = problem.device.num_sms
    assert num_sms is not None
    if not candidate.use_stream_k:
        block_m, block_n, _ = candidate.block_shape
        blocks_m = ceil_div(problem.shape_m, block_m)
        if problem.gemm_type != GemmType.DENSE:
            # Each additional expert can introduce one partially filled tile.
            blocks_m = min(problem.shape_m, blocks_m + layer.num_experts - 1)
        tiles = (layer.shape_n // block_n) * blocks_m
        num_sms = min(num_sms, ceil_div(tiles, candidate.num_ctas_per_sm))
    return {
        "block_shape": candidate.block_shape,
        "warp_shape": candidate.warp_shape,
        "use_stream_k": candidate.use_stream_k,
        "use_f16_accum": problem.use_f16_accum,
        "num_sms": num_sms,
        "num_stages": candidate.num_stages,
        "num_ctas_per_sm": candidate.num_ctas_per_sm,
        "output_chunk_rows": 0,
        "use_pdl": False,
    }
