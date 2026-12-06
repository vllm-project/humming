from humming.tune.strategies.base import Strategy
from humming.tune.strategies.mma import (
    Sm8xMmaStrategy,
    Sm10xMmaStrategy,
    Sm12xMmaStrategy,
    Sm75MmaStrategy,
    Sm90H20MmaStrategy,
    Sm90MmaStrategy,
)
from humming.tune.strategies.umma import Sm10xUmmaStrategy
from humming.tune.strategies.wgmma import Sm90H20WgmmaStrategy, Sm90WgmmaStrategy

__all__ = ["Strategy", "get_default_strategies"]


def get_default_strategies() -> tuple[Strategy, ...]:
    return (
        Sm75MmaStrategy(),
        Sm8xMmaStrategy(),
        Sm90WgmmaStrategy(),
        Sm90H20WgmmaStrategy(),
        Sm90MmaStrategy(),
        Sm90H20MmaStrategy(),
        Sm10xUmmaStrategy(),
        Sm10xMmaStrategy(),
        Sm12xMmaStrategy(),
    )
