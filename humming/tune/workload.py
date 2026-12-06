"""Shared routed-row sampling for resource analysis and tuning policies."""

import functools
import math
from dataclasses import dataclass

import numpy as np

# Default multi-distribution mixture (probability_cv, weight) covering
# balanced (0.0), mild skew (0.4), moderate skew (0.8), and hot-expert (1.5).
DEFAULT_MOE_DISTRIBUTIONS: tuple[tuple[float, float], ...] = (
    (0.0, 0.25),
    (0.4, 0.30),
    (0.8, 0.25),
    (1.5, 0.20),
)


@dataclass(frozen=True, slots=True)
class MoeRowProfile:
    """Multi-distribution MoE row and M-block statistics for a given (M, E, bm)."""

    expected_m_blocks: float
    expected_active_experts: float
    max_m_blocks: int
    weighted_m_blocks: tuple[tuple[int, float], ...]


@functools.lru_cache(maxsize=256)
def sample_expert_rows(shape_m: int, num_experts: int, probability_cv: float) -> np.ndarray:
    """Sample routed rows without changing global RNG state."""
    if not math.isfinite(probability_cv) or probability_cv < 0:
        raise ValueError("expert probability CV must be finite and nonnegative")
    random_state = np.random.RandomState(0)
    counts = []
    for _ in range(16):
        if probability_cv == 0:
            probabilities = np.full(num_experts, 1 / num_experts)
        else:
            weights = random_state.gamma(1 / probability_cv**2, size=num_experts)
            probabilities = weights / weights.sum()
        counts.append(random_state.multinomial(shape_m, probabilities))
    result = np.asarray(counts)
    result.flags.writeable = False
    return result


def get_moe_distributions(probability_cv: float) -> tuple[tuple[float, float], ...]:
    """Return weighted routing CVs: custom pinned CV when > 0, else default mixture."""
    if probability_cv > 0:
        return ((probability_cv, 1.0),)
    return DEFAULT_MOE_DISTRIBUTIONS


@functools.lru_cache(maxsize=1024)
def analyze_moe_row_quantiles(
    shape_m: int,
    num_experts: int,
    distributions: tuple[tuple[float, float], ...] = DEFAULT_MOE_DISTRIBUTIONS,
) -> tuple[float, int, int]:
    """Return (mean_tpe, p75_nonzero_rows, p95_nonzero_rows) across weighted CVs."""
    total_weight = sum(weight for _, weight in distributions)
    p75_acc = 0.0
    p95_acc = 0.0
    for cv, weight in distributions:
        counts = sample_expert_rows(shape_m, num_experts, cv)
        nonzero = counts[counts > 0]
        if nonzero.size == 0:
            p75_val, p95_val = 1.0, 1.0
        else:
            p75_val = float(np.percentile(nonzero, 75))
            p95_val = float(np.percentile(nonzero, 95))
        norm_weight = weight / total_weight
        p75_acc += norm_weight * p75_val
        p95_acc += norm_weight * p95_val
    mean_tpe = shape_m / max(1, num_experts)
    return mean_tpe, max(1, math.ceil(p75_acc)), max(1, math.ceil(p95_acc))


@functools.lru_cache(maxsize=4096)
def analyze_moe_rows(
    shape_m: int,
    num_experts: int,
    block_shape_m: int,
    distributions: tuple[tuple[float, float], ...] = DEFAULT_MOE_DISTRIBUTIONS,
) -> MoeRowProfile:
    """Compute weighted expected M-blocks and active experts across routing CVs."""
    total_weight = sum(weight for _, weight in distributions)
    expected_m_blocks = 0.0
    expected_active = 0.0
    max_m_blocks = 1
    weighted_draws: dict[int, float] = {}

    for cv, weight in distributions:
        counts = sample_expert_rows(shape_m, num_experts, cv)
        m_blocks_per_draw = ((counts + block_shape_m - 1) // block_shape_m).sum(axis=1)
        active_per_draw = (counts > 0).sum(axis=1)

        norm_weight = weight / total_weight
        expected_m_blocks += norm_weight * float(m_blocks_per_draw.mean())
        expected_active += norm_weight * float(active_per_draw.mean())

        draw_weight = norm_weight / len(m_blocks_per_draw)
        for draw_blocks in m_blocks_per_draw:
            blocks = int(draw_blocks)
            if blocks > max_m_blocks:
                max_m_blocks = blocks
            weighted_draws[blocks] = weighted_draws.get(blocks, 0.0) + draw_weight

    return MoeRowProfile(
        expected_m_blocks=max(1.0, expected_m_blocks),
        expected_active_experts=max(1.0, expected_active),
        max_m_blocks=max_m_blocks,
        weighted_m_blocks=tuple(sorted(weighted_draws.items())),
    )
