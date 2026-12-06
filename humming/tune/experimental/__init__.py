"""Opt-in tuning experiments. Production dispatch does not import this package."""

from humming.tune.experimental.benchmark import CuptiBenchmark
from humming.tune.experimental.cache import (
    TUNE_CACHE_DIR_ENV,
    TUNE_CACHE_IGNORE_CUDA_HASH_ENV,
    TuningCache,
    get_cuda_code_id,
    get_tune_cache_dir,
    should_ignore_cuda_hash,
)
from humming.tune.experimental.search import (
    CandidateRejected,
    PointResult,
    SearchBudgetExceeded,
    SearchOptions,
    Tuner,
    normalize_config,
)
from humming.tune.strategies import Strategy, get_default_strategies

__all__ = [
    "TUNE_CACHE_DIR_ENV",
    "TUNE_CACHE_IGNORE_CUDA_HASH_ENV",
    "CandidateRejected",
    "CuptiBenchmark",
    "PointResult",
    "SearchBudgetExceeded",
    "SearchOptions",
    "Strategy",
    "Tuner",
    "TuningCache",
    "get_cuda_code_id",
    "get_default_strategies",
    "get_tune_cache_dir",
    "normalize_config",
    "should_ignore_cuda_hash",
]
