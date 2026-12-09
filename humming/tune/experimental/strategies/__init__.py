from humming.tune.experimental.strategies.base import Strategy
from humming.tune.experimental.strategies.hybrid import (
    BlendedBackendStrategy,
    Sm10xStrategy,
    Sm90H20Strategy,
    Sm90Strategy,
)
from humming.tune.experimental.strategies.sm10x_mma import Sm10xMmaStrategy
from humming.tune.experimental.strategies.sm10x_umma import Sm10xUmmaStrategy
from humming.tune.experimental.strategies.sm12x import Sm12xMmaStrategy
from humming.tune.experimental.strategies.sm75_sm8x import Sm8xMmaStrategy, Sm75MmaStrategy
from humming.tune.experimental.strategies.sm90_mma import Sm90H20MmaStrategy, Sm90MmaStrategy
from humming.tune.experimental.strategies.sm90_wgmma import Sm90H20WgmmaStrategy, Sm90WgmmaStrategy

__all__ = [
    "BlendedBackendStrategy",
    "Sm75MmaStrategy",
    "Sm8xMmaStrategy",
    "Sm90H20MmaStrategy",
    "Sm90H20Strategy",
    "Sm90H20WgmmaStrategy",
    "Sm90MmaStrategy",
    "Sm90Strategy",
    "Sm90WgmmaStrategy",
    "Sm10xMmaStrategy",
    "Sm10xStrategy",
    "Sm10xUmmaStrategy",
    "Sm12xMmaStrategy",
    "Strategy",
    "get_default_strategies",
]


def get_default_strategies() -> tuple[Strategy, ...]:
    return (
        Sm75MmaStrategy(),
        Sm8xMmaStrategy(),
        Sm90Strategy(),
        Sm90H20Strategy(),
        Sm10xStrategy(),
        Sm12xMmaStrategy(),
    )
