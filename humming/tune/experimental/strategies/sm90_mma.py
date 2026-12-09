from typing import ClassVar

from humming.tune.candidate import DeviceProfile, TuningProblem
from humming.tune.experimental.strategies.tma import TmaMmaStrategy


class Sm90MmaStrategy(TmaMmaStrategy):
    """Dense MMA (mma_type='mma') strategy for Hopper SM90 (H100/H200/H800)."""

    name: ClassVar[str] = "sm90_mma"
    architectures: ClassVar[tuple[int, ...]] = (90,)
    use_multicast: ClassVar[bool] = True
    allow_bm8_int8: ClassVar[bool] = True
    plain_stage_cap: ClassVar[int] = 5
    ws_stage_cap: ClassVar[int] = 6
    ws_reuse_order: ClassVar[tuple[str, ...]] = ("last_stage", "none", "all_stages")

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and not cls._is_h20_device(device)

    def is_applicable(self, problem: TuningProblem) -> bool:
        if not super().is_applicable(problem):
            return False
        if problem.use_batch_invariant:
            # Defer to Sm90*WgmmaStrategy when WGMMA supports the layer
            # so batch-invariant tuning never mixes WGMMA and MMA across different M values.
            from humming.tune.experimental.strategies.sm90_wgmma import Sm90WgmmaStrategy

            if Sm90WgmmaStrategy._has_supported_dtypes_and_scales(
                problem
            ) and Sm90WgmmaStrategy._has_supported_f16_accum(problem):
                return False
        return True


class Sm90H20MmaStrategy(Sm90MmaStrategy):
    """Dense MMA (mma_type='mma') strategy for Hopper H20 (low-TFLOPS SM90)."""

    name: ClassVar[str] = "sm90_h20_mma"
    use_multicast: ClassVar[bool] = False
    allow_bm8_int8: ClassVar[bool] = False
    ws_reuse_order: ClassVar[tuple[str, ...]] = ("none", "last_stage", "all_stages")

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and cls._is_h20_device(device)
