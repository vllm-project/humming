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
    get_problem_rejection_reasons,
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

    def tile_cost(size: int) -> int:
        tiles = problem.estimate_num_blocks_m(size)
        # A routing table may also be balanced. Count partially filled tiles
        # at every boundary without charging all experts for one extra row.
        full, tail = divmod(problem.shape_m, size * experts)
        balanced = full * experts + min(tail, experts)
        # As in select_sm90_block_m, charge 32 rows of fixed work per tile.
        return max(tiles, balanced) * (size + 32)

    sizes = [size for size in (16, 32, 48, 64) if size < max_block_m]
    sizes.append(max_block_m)
    return min(sizes, key=tile_cost)


def _tile_limit(extent: int, *groups: int) -> int:
    """Largest power-of-two tile that divides the dimension and nests with each scale group."""
    tile = extent & -extent
    for group in groups:
        # Either a tile spans whole groups or it must divide the group.
        if group and tile % group:
            tile = math.gcd(tile, group)
    return tile


def _scale_interval(layer: LayerConfig) -> int:
    # Either operand can trigger promotion of the partial accumulator.
    groups = layer.input_scale_group_size, layer.weight_scale_group_size
    return min(filter(None, groups), default=0)


def _has_fine_weight_groups(layer: LayerConfig) -> bool:
    min_warp_k = 512 // layer.a_dtype.num_bits
    return 0 < layer.weight_scale_group_size < min(layer.input_scale_group_size, min_warp_k)


def _has_dual_scales(layer: LayerConfig) -> bool:
    return layer.input_scale_group_size > 0 and layer.weight_scale_group_size > 0


def _pipeline_limit(problem: TuningProblem, candidate: ScheduleCandidate) -> int:
    layer = problem.layer_config
    warp_m, warp_n, warp_k = candidate.warp_shape
    stages = min(_MAX_STAGES, max(2, layer.shape_k // candidate.block_shape[2]))
    group_k = _scale_interval(layer)
    if not group_k:
        # Limit the live input fragments of tall warps. An aligned
        # half-width K tile can still prefetch across iterations.
        if warp_m > 64 and warp_k * layer.a_dtype.num_bits > 512:
            return 2
        # Each lane holds 128 accumulators for a 64 x 64 warp tile.
        if warp_m * warp_n >= 64 * 64 and not candidate.use_stream_k:
            return min(stages, 3)
        return stages

    dual_scales = _has_dual_scales(layer)
    wide_input = warp_k * layer.a_dtype.num_bits >= 1024
    full_width = layer.a_dtype.num_bits == layer.b_dtype.num_bits
    simple_unpack = not (wide_input or full_width or layer.use_ldmatrix_dequant)
    # Two scale streams compete with the live accumulator. A narrow
    # unpack can still afford one prefetch stage.
    if _has_fine_weight_groups(layer):
        return min(stages, 3) if candidate.use_stream_k else 2
    if warp_m >= 64 and dual_scales and (candidate.use_stream_k or warp_k > group_k):
        return min(stages, 3) if simple_unpack else 2
    # Multiple promotions per warp keep partial sums live across the
    # unrolled direct loop.
    if problem.use_batch_invariant and group_k < warp_k:
        return 2
    if candidate.use_stream_k:
        # Limit prefetch when a K split keeps at least 64 partial sums per lane.
        block_m, block_n, block_k = candidate.block_shape
        split_accumulators = block_k > warp_k and warp_m * warp_n >= 64 * 32
        return min(stages, 3) if block_m > block_n or split_accumulators else stages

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

    # Small direct fragments can overlap two CTAs even after splitting M.
    if not candidate.use_stream_k and _has_fine_weight_groups(layer):
        target_ctas = 2

    # Stream-K divides the K loop among all resident CTAs. A grid with
    # less than one tile per SM needs fewer splits and less prefetch.
    if device.num_sms and (candidate.use_stream_k or block_m == 16):
        tiles = problem.estimate_num_blocks_m(block_m) * (layer.shape_n // block_n)
        if tiles < device.num_sms:
            target_ctas = 1
            if candidate.use_stream_k:
                slice_iters = tiles * (layer.shape_k // block_k) // device.num_sms
                stages = min(stages, max(2, slice_iters))

    # Only prune depths that cannot hold the operands. The analyzer owns
    # the layout, including alignment, scale storage and epilogue reuse.
    operand_bytes = block_k * (block_m * layer.a_dtype.num_bits + block_n * layer.b_dtype.num_bits) // 8
    for ctas in range(target_ctas, 0, -1):
        available = min(device.max_smem_size, device.resident_smem_size // ctas)
        for depth in range(min(stages, available // operand_bytes), 1, -1):
            trial = replace(candidate, num_ctas_per_sm=ctas, num_stages=depth)
            analysis = analyze_candidate(problem, trial)
            if analysis.legal:
                return analysis
    return None


class _IntMmaTiles:
    """Generate legal tiles using the same hardware limits for each proposal."""

    def __init__(self, problem: TuningProblem) -> None:
        self.problem = problem
        self.fitted: dict[tuple[tuple[int, ...], tuple[int, ...], bool], CandidateAnalysis] = {}
        self.layer = problem.layer_config
        assert problem.device.num_sms is not None
        self.num_sms = problem.device.num_sms
        self.is_dense = problem.gemm_type == GemmType.DENSE
        self.a_bits = self.layer.a_dtype.num_bits
        self.b_bits = self.layer.b_dtype.num_bits
        self.has_same_width = self.a_bits == self.b_bits
        self.needs_unpack = not self.has_same_width and not self.layer.use_ldmatrix_dequant

        # Block-scale offsets are relative to a CTA of at least 64 columns.
        # A group must nest with a power-of-two CTA and cover whole warps.
        group_n = self.layer.weight_scale_group_size_n if self.layer.is_block_weight_scale else 0
        if group_n % 64:
            raise ValueError(f"SM8x block scale N group {group_n} must be a multiple of 64")
        self.max_block_n = _tile_limit(self.layer.shape_n, group_n)
        input_group = self.layer.input_scale_group_size
        weight_group = self.layer.weight_scale_group_size
        self.max_block_k = _tile_limit(self.layer.shape_k, input_group, weight_group)
        self.min_k = 512 // self.a_bits
        self.wide_k = 2 * self.min_k

        # A finer input group flushes before the weight scale is converted.
        # End the warp at that boundary so both scales are ready.
        self.max_warp_k = self.max_block_k
        if self.layer.is_group_weight_scale and 0 < input_group < weight_group:
            if input_group < self.min_k:
                raise ValueError(
                    f"input scale group {input_group} is smaller than the minimum warp K {self.min_k}"
                )
            self.max_warp_k = input_group

        self.group_k = _scale_interval(self.layer)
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
        elif not self.has_groups and rows <= 96 * experts:
            # A 96-row tile can absorb routing imbalance without reloading
            # weights when the 256-column grid fits in one wave.
            fits_one_wave = experts * self.layer.shape_n <= 256 * self.num_sms
            if rows > 64 * experts or fits_one_wave:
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
        block_m, block_n, block_k = block
        warp_m, warp_n, warp_k = warp
        while block_n > self.max_block_n:
            block_n //= 2
            if warp_n > self.narrow_warp_n:
                warp_n //= 2
        block_k = min(block_k, self.max_block_k)
        warp_k = min(warp_k, block_k, self.max_warp_k)

        # Restore four loading warps after shrinking N or K. Prefer splitting
        # M over adding another K reduction.
        warps = (block_m // warp_m) * (block_n // warp_n) * (block_k // warp_k)
        if warps < 4:
            if warp_m % 32 == 0:
                warp_m //= 2
            elif warp_n >= 32:
                warp_n //= 2

        block = block_m, block_n, block_k
        warp = warp_m, warp_n, warp_k
        if use_stream_k is None:
            use_stream_k = self.use_stream_k
        # Alignment can map different proposals to the same tile.
        key = (block, warp, use_stream_k)
        if key in self.fitted:
            return
        candidate = ScheduleCandidate(
            name,
            block,
            warp,
            mma_type=MmaType.MMA,
            use_stream_k=use_stream_k,
            use_f16_accum=self.problem.use_f16_accum,
        )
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

    if not ctx.is_dense and ctx.use_stream_k and 2 * ctx.tiles_n128 < ctx.num_sms:
        ctx.add("compact", (block_m, 64, tile_k), (block_m, 16, tile_k))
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
            # Trading N for a taller M tile can leave a partial second wave.
            # Keep the original grid when it is closer to one full wave.
            trades_n_for_m = large_m > block_m and ctx.max_block_n >= 128
            narrow_tiles = ceil_div(ctx.problem.shape_m, large_m) * (layer.shape_n // 64)
            idle = ctx.num_sms - ctx.tiles_n128
            if trades_n_for_m and narrow_tiles - ctx.num_sms > idle:
                # Split K when two warp tiles fit, otherwise split M.
                block_k = min(128, ctx.max_block_k)
                warp_m = block_m if tile_k < block_k else block_m // 2
                ctx.add("keep_n", (block_m, 128, block_k), (warp_m, 32, tile_k))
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
        cta_slots = waves * candidate.num_ctas_per_sm
        padded = cta_slots * block_m * block_n
        # Native ungrouped MMA can reuse both operands without unpacking.
        # Prefer fewer CTAs there. Otherwise overlap unpack and scale loads.
        if ctx.has_same_width and not ctx.has_groups:
            return padded, False, cta_slots
        full_pipeline = candidate.num_ctas_per_sm > 1 and candidate.num_stages == _MAX_STAGES
        return padded, waves > 1 and not full_pipeline, waves if ctx.has_groups else cta_slots

    return min(tiles, key=wave_cost)


def _select_tile(ctx: _IntMmaTiles, fitted: list[CandidateAnalysis]) -> CandidateAnalysis:
    """Compare only legal tiles. Preserve proposal order for equal choices."""
    # Prioritize grid coverage when the fully resident alternative would
    # leave most of a wave idle. Then prefer eight warps per SM.
    covered = [
        tile for tile in fitted if 2 * tile.num_output_tiles >= ctx.num_sms * tile.candidate.num_ctas_per_sm
    ]
    available = covered or fitted
    tiles = [
        tile
        for tile in available
        if tile.num_math_threads * tile.candidate.num_ctas_per_sm >= 32 * _TARGET_WARPS_PER_SM
    ] or available
    if ctx.problem.use_batch_invariant:
        return _select_fixed_reduction(ctx, tiles)
    if not covered and ctx.has_groups:
        # For equal K work, prefer more independent output tiles.
        return max(tiles, key=lambda tile: (tile.candidate.block_shape[2], tile.num_output_tiles))
    if ctx.block_m == 16:
        return max(tiles, key=lambda tile: tile.candidate.num_stages > 2)

    if ctx.has_groups:
        # Independent CTAs can hide scale loads and short expert tails.
        fine_moe = not ctx.is_dense and ctx.group_k < ctx.min_k
        if ctx.layer.input_scale_group_size or not ctx.use_stream_k or fine_moe:
            return max(tiles, key=lambda tile: tile.candidate.num_ctas_per_sm)

        # Avoid a partially occupied second wave when the grid fits in one.
        if ctx.is_dense:
            tiles = [tile for tile in tiles if tile.waves == 1] or tiles

        # Only stages beyond the first two can prefetch across iterations.
        def lookahead(tile: CandidateAnalysis) -> tuple[int, int]:
            candidate = tile.candidate
            prefetch = (candidate.num_stages - 2) * candidate.num_ctas_per_sm
            # Without prefetch, maximize output reuse within each CTA.
            return prefetch, 0 if prefetch else math.prod(candidate.block_shape[:2])

        return max(tiles, key=lookahead)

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
    if ctx.block_m == 64 and _has_fine_weight_groups(ctx.layer):
        # Several weight groups share a single input scale. Split M to
        # bound live accumulators and write directly when the grid is full.
        family = "sm8x_int_batch_invariant" if problem.use_batch_invariant else "sm8x_int_group_scale"
        ctx.add(
            "split_warp",
            (ctx.block_m, 128, ctx.min_k),
            (ctx.block_m // 2, 32, ctx.min_k),
            use_stream_k=ctx.use_stream_k and ctx.tiles_n128 < 2 * ctx.num_sms,
        )
    elif problem.use_batch_invariant:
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
        reasons = get_problem_rejection_reasons(ctx.layer, MmaType.MMA)
        if reasons:
            raise ValueError(", ".join(reasons))
        raise ValueError(f"no legal SM8x integer MMA tile for {ctx.layer.a_dtype}/{ctx.layer.b_dtype}")

    fitted = list(ctx.fitted.values())
    best = fitted[0] if len(fitted) == 1 else _select_tile(ctx, fitted)
    selected = best.candidate
    reason = f"{selected.candidate_id} fits {selected.num_ctas_per_sm} CTAs/SM at {best.smem_size} bytes/CTA"
    return TuningDecision(problem, family, selected, tuple(fitted), reason)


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
