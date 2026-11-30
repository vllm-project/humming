from humming.tune.strategies.base import Strategy
from humming.tune.strategies.mma import (
    BatchInvariantDenseMmaStrategy,
    Sm8xMmaStrategy,
    Sm12xMmaStrategy,
    Sm75MmaStrategy,
)

__all__ = ["Strategy", "get_default_strategies"]


def get_default_strategies() -> tuple[Strategy, ...]:
    return (
        Sm75MmaStrategy(),
        Sm8xMmaStrategy(),
        BatchInvariantDenseMmaStrategy(),
        Sm12xMmaStrategy(),
    )
