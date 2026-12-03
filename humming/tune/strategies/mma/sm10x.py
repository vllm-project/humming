from typing import ClassVar

from humming.tune.candidate import TuningProblem
from humming.tune.strategies.mma.tma import BatchInvariantTmaMmaStrategy, TmaMmaStrategy


class Sm10xMmaStrategy(TmaMmaStrategy):
    """Dense MMA (mma_type='mma') strategy for Blackwell SM100/103/107/110."""

    name: ClassVar[str] = "sm10x_mma"
    architectures: ClassVar[tuple[int, ...]] = (100, 103, 107, 110)


class BatchInvariantSm10xMmaStrategy(BatchInvariantTmaMmaStrategy):
    """Batch-invariant Dense MMA fallback strategy for Blackwell SM100/103/107/110."""

    name: ClassVar[str] = "sm10x_batch_invariant_mma"
    architectures: ClassVar[tuple[int, ...]] = (100, 103, 107, 110)

    def is_applicable(self, problem: TuningProblem) -> bool:
        from humming.tune.strategies.umma.sm10x import Sm10xUmmaStrategy

        if Sm10xUmmaStrategy._has_supported_dtypes_and_scales(problem):
            return False
        return super().is_applicable(problem)
