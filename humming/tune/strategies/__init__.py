from humming.tune.strategies.base import Strategy
from humming.tune.strategies.sm10x_mma import Sm10xMmaStrategy
from humming.tune.strategies.sm10x_umma import Sm10xUmmaStrategy
from humming.tune.strategies.sm12x import Sm12xMmaStrategy
from humming.tune.strategies.sm75_sm8x import Sm8xMmaStrategy, Sm75MmaStrategy
from humming.tune.strategies.sm90_mma import Sm90H20MmaStrategy, Sm90MmaStrategy
from humming.tune.strategies.sm90_wgmma import Sm90H20WgmmaStrategy, Sm90WgmmaStrategy

__all__ = [
    "Sm75MmaStrategy",
    "Sm8xMmaStrategy",
    "Sm90H20MmaStrategy",
    "Sm90H20WgmmaStrategy",
    "Sm90MmaStrategy",
    "Sm90WgmmaStrategy",
    "Sm10xMmaStrategy",
    "Sm10xUmmaStrategy",
    "Sm12xMmaStrategy",
    "Strategy",
    "get_default_strategies",
]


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
