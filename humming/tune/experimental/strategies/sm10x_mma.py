from typing import ClassVar

from humming.tune.candidate import TuningProblem
from humming.tune.experimental.strategies.tma import TmaMmaStrategy


class Sm10xMmaStrategy(TmaMmaStrategy):
    """Dense MMA (mma_type='mma') strategy for Blackwell SM100/103/107/110."""

    name: ClassVar[str] = "sm10x_mma"
    architectures: ClassVar[tuple[int, ...]] = (100, 103, 107, 110)

    def is_applicable(self, problem: TuningProblem) -> bool:
        if not super().is_applicable(problem):
            return False
        if problem.use_batch_invariant:
            from humming.tune.experimental.strategies.sm10x_umma import Sm10xUmmaStrategy

            if Sm10xUmmaStrategy._has_supported_dtypes_and_scales(problem):
                return False
        return True
