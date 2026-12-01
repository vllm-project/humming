from humming.tune.candidate import TuningProblem
from humming.tune.strategies.mma.base import BatchInvariantTmaMmaStrategy, TmaMmaStrategy


class Sm10xMmaStrategy(TmaMmaStrategy):
    """Dense MMA (mma_type='mma') strategy for Blackwell SM100/103/107/110."""

    name = "sm10x_mma"
    architectures = (100, 103, 107, 110)
    use_multicast = True
    allow_bm8_int8 = False
    ws_reuse_order = ("none", "last_stage", "all_stages")


class BatchInvariantSm10xMmaStrategy(BatchInvariantTmaMmaStrategy):
    """Batch-invariant Dense MMA fallback strategy for Blackwell SM100/103/107/110."""

    name = "sm10x_batch_invariant_mma"
    architectures = (100, 103, 107, 110)
    use_multicast = True
    allow_bm8_int8 = False
    ws_reuse_order = ("none", "last_stage", "all_stages")

    def is_applicable(self, problem: TuningProblem) -> bool:
        from humming.tune.strategies.umma.sm10x import Sm10xUmmaStrategy

        if Sm10xUmmaStrategy._has_supported_dtypes_and_scales(problem):
            return False
        return super().is_applicable(problem)
