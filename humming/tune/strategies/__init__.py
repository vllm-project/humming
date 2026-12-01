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
from humming.tune.strategies.umma import BatchInvariantSm10xUmmaStrategy, Sm10xUmmaStrategy
from humming.tune.strategies.wgmma import (
    BatchInvariantSm90H20WgmmaStrategy,
    BatchInvariantSm90WgmmaStrategy,
    Sm90H20WgmmaStrategy,
    Sm90WgmmaStrategy,
)

__all__ = ["Strategy", "get_default_strategies"]


def get_default_strategies() -> tuple[Strategy, ...]:
    return (
        Sm75MmaStrategy(),
        Sm8xMmaStrategy(),
        BatchInvariantSm75Sm8xMmaStrategy(),
        Sm90WgmmaStrategy(),
        Sm90H20WgmmaStrategy(),
        BatchInvariantSm90WgmmaStrategy(),
        BatchInvariantSm90H20WgmmaStrategy(),
        Sm90MmaStrategy(),
        Sm90H20MmaStrategy(),
        BatchInvariantSm90MmaStrategy(),
        BatchInvariantSm90H20MmaStrategy(),
        Sm10xUmmaStrategy(),
        BatchInvariantSm10xUmmaStrategy(),
        Sm10xMmaStrategy(),
        BatchInvariantSm10xMmaStrategy(),
        Sm12xMmaStrategy(),
        BatchInvariantSm12xMmaStrategy(),
    )
