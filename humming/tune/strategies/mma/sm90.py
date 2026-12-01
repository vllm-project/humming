from humming.tune.candidate import DeviceProfile, TuningProblem
from humming.tune.strategies.mma.base import BatchInvariantTmaMmaStrategy, TmaMmaStrategy


def _is_h20_device(device: DeviceProfile) -> bool:
    upper_name = device.name.upper()
    return "H20" in upper_name and "H200" not in upper_name


class Sm90MmaStrategy(TmaMmaStrategy):
    """Dense MMA (mma_type='mma') strategy for Hopper SM90 (H100/H200/H800)."""

    name = "sm90_mma"
    architectures = (90,)
    use_multicast = True
    allow_bm8_int8 = True
    ws_reuse_order = ("last_stage", "none", "all_stages")

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and not _is_h20_device(device)


class Sm90H20MmaStrategy(Sm90MmaStrategy):
    """Dense MMA (mma_type='mma') strategy for Hopper H20 (low-TFLOPS SM90)."""

    name = "sm90_h20_mma"
    use_multicast = False
    allow_bm8_int8 = False
    ws_reuse_order = ("none", "last_stage", "all_stages")

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and _is_h20_device(device)


class BatchInvariantSm90MmaStrategy(BatchInvariantTmaMmaStrategy):
    """Batch-invariant Dense MMA fallback strategy for Hopper SM90 (H100/H200/H800)."""

    name = "sm90_batch_invariant_mma"
    architectures = (90,)
    use_multicast = True
    allow_bm8_int8 = True
    ws_reuse_order = ("last_stage", "none", "all_stages")

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and not _is_h20_device(device)

    def is_applicable(self, problem: TuningProblem) -> bool:
        if not super().is_applicable(problem):
            return False
        # Defer to BatchInvariantSm90*WgmmaStrategy when WGMMA supports the layer
        # so BI never mixes WGMMA and MMA across different M values.
        from humming.tune.strategies.wgmma.sm90 import Sm90WgmmaStrategy

        return not (
            Sm90WgmmaStrategy._has_supported_dtypes_and_scales(problem)
            and Sm90WgmmaStrategy._has_supported_accum(problem)
        )


class BatchInvariantSm90H20MmaStrategy(BatchInvariantSm90MmaStrategy):
    """Batch-invariant Dense MMA fallback strategy for Hopper H20 (low-TFLOPS SM90)."""

    name = "sm90_h20_batch_invariant_mma"
    use_multicast = False
    allow_bm8_int8 = False
    ws_reuse_order = ("none", "last_stage", "all_stages")

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and _is_h20_device(device)
