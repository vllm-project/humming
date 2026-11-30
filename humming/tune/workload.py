"""Shared routed-row sampling for resource analysis and tuning policies."""

import functools
import math

import numpy as np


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
