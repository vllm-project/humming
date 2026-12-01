from humming.tune.strategies.base import Strategy
from humming.tune.strategies.mma import (
    BatchInvariantSm10xMmaStrategy,
    BatchInvariantSm12xMmaStrategy,
    BatchInvariantSm75Sm8xMmaStrategy,
    BatchInvariantSm90H20MmaStrategy,
    BatchInvariantSm90MmaStrategy,
    Sm8xMmaStrategy,
    Sm10xMmaStrategy,
    Sm12xMmaStrategy,
    Sm75MmaStrategy,
    Sm90H20MmaStrategy,
    Sm90MmaStrategy,
)

__all__ = ["Strategy", "get_default_strategies"]


def get_default_strategies() -> tuple[Strategy, ...]:
    return (
        Sm75MmaStrategy(),
        Sm8xMmaStrategy(),
        BatchInvariantSm75Sm8xMmaStrategy(),
        Sm90MmaStrategy(),
        Sm90H20MmaStrategy(),
        BatchInvariantSm90MmaStrategy(),
        BatchInvariantSm90H20MmaStrategy(),
        Sm10xMmaStrategy(),
        BatchInvariantSm10xMmaStrategy(),
        Sm12xMmaStrategy(),
        BatchInvariantSm12xMmaStrategy(),
    )
