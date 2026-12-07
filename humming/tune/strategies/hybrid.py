"""Blended multi-backend strategies for Hopper (WGMMA+MMA) and Blackwell SM10x (UMMA+MMA)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from typing import Any, ClassVar

from humming import dtypes
from humming.config import GemmType, MmaType
from humming.tune.candidate import TuningProblem
from humming.tune.strategies.base import Strategy
from humming.tune.strategies.sm10x_mma import Sm10xMmaStrategy
from humming.tune.strategies.sm10x_umma import Sm10xUmmaStrategy
from humming.tune.strategies.sm90_mma import Sm90H20MmaStrategy, Sm90MmaStrategy
from humming.tune.strategies.sm90_wgmma import Sm90H20WgmmaStrategy, Sm90WgmmaStrategy


def _normalize_mma_type(raw_mma_type: Any) -> MmaType | None:
    if isinstance(raw_mma_type, MmaType):
        return raw_mma_type
    if isinstance(raw_mma_type, str):
        try:
            return MmaType(raw_mma_type.lower())
        except ValueError:
            return None
    return None


def _interleave_by_share(
    mma_configs: list[dict[str, Any]],
    fast_configs: list[dict[str, Any]],
    mma_share: float,
) -> Iterator[dict[str, Any]]:
    """Interleave MMA and fast-backend configs according to target ``mma_share`` in [0, 1].

    Uses error-accumulating weighted scheduling so any prefix ``[:k]`` maintains
    the target backend mix and puts the favored backend first.
    """
    if mma_share <= 0.0:
        yield from fast_configs
        yield from mma_configs
        return
    if mma_share >= 1.0:
        yield from mma_configs
        yield from fast_configs
        return

    mma_idx = 0
    fast_idx = 0
    # Bias initial accumulator toward whichever backend has >50% share so rank #1 matches.
    mma_acc = 0.5 if mma_share > 0.5 else 0.0
    total = len(mma_configs) + len(fast_configs)
    for _ in range(total):
        if mma_idx >= len(mma_configs):
            yield fast_configs[fast_idx]
            fast_idx += 1
            continue
        if fast_idx >= len(fast_configs):
            yield mma_configs[mma_idx]
            mma_idx += 1
            continue

        mma_acc += mma_share
        if mma_acc >= 1.0:
            mma_acc -= 1.0
            yield mma_configs[mma_idx]
            mma_idx += 1
        else:
            yield fast_configs[fast_idx]
            fast_idx += 1


class BlendedBackendStrategy(Strategy):
    """Combines a high-throughput backend (WGMMA/UMMA) with an MMA fallback backend.

    Selects a regime-aware backend mix based on GPU family, dtype, and effective
    M (Dense M scaled for small N <= 1024, or MoE tokens-per-expert). The primary
    backend always keeps its full ``base_limit`` (e.g. 4) candidates, while the
    secondary backend receives 1 fallback slot (4+1=5) in mild-fallback regimes
    (``share <= 0.20`` or ``share >= 0.80``) and 2 slots (4+2=6) in transition
    regimes (``0.20 < share < 0.80``). Refinement is routed directly to the
    strategy owning the config's ``mma_type``.
    """

    default_base_limit: ClassVar[int] = 4

    def __init__(self, fast_strategy: Strategy, mma_strategy: Strategy):
        self.fast_strategy = fast_strategy
        self.mma_strategy = mma_strategy

    def _effective_dense_m(self, problem: TuningProblem) -> float:
        layer = problem.layer_config
        eff_n = max(1, layer.shape_n - layer.pad_shape_n)
        # Small N <= 1024 underfills WGMMA/UMMA SM waves, extending MMA's advantage by ~2x.
        return problem.shape_m / 2.0 if eff_n <= 1024 else float(problem.shape_m)

    def _is_moe(self, problem: TuningProblem) -> bool:
        return problem.gemm_type != GemmType.DENSE and bool(problem.layer_config.num_experts)

    def _moe_tpe(self, problem: TuningProblem) -> float:
        num_experts = max(1, problem.layer_config.num_experts or 1)
        return problem.shape_m / num_experts

    def _mma_share(self, problem: TuningProblem) -> float:
        raise NotImplementedError

    def _backend_counts(self, problem: TuningProblem, base_limit: int) -> tuple[int, int]:
        """Return ``(mma_count, fast_count)`` guaranteeing the primary backend keeps ``base_limit``."""
        has_fast = self.fast_strategy.is_applicable(problem)
        has_mma = self.mma_strategy.is_applicable(problem)
        if not has_fast and not has_mma:
            return (0, 0)
        if not has_mma:
            return (0, base_limit)
        if not has_fast:
            return (base_limit, 0)

        share = self._mma_share(problem)
        if share <= 0.0:
            return (0, base_limit)
        if share >= 1.0:
            return (base_limit, 0)

        is_mild_fallback = share <= 0.20 or share >= 0.80
        secondary_count = (
            max(1, round(base_limit * 0.25)) if is_mild_fallback else max(1, math.ceil(base_limit * 0.5))
        )
        if share > 0.5:
            return (base_limit, secondary_count)
        return (secondary_count, base_limit)

    def is_applicable(self, problem: TuningProblem) -> bool:
        return self.fast_strategy.is_applicable(problem) or self.mma_strategy.is_applicable(problem)

    def candidate_limit(self, problem: TuningProblem, base_limit: int) -> int:
        mma_count, fast_count = self._backend_counts(problem, base_limit)
        return max(base_limit, mma_count + fast_count)

    def propose(self, problem: TuningProblem) -> Iterator[dict[str, Any]]:
        mma_count, fast_count = self._backend_counts(problem, self.default_base_limit)
        if mma_count == 0 and fast_count == 0:
            return
        if mma_count == 0:
            yield from self.fast_strategy.propose(problem)
            return
        if fast_count == 0:
            yield from self.mma_strategy.propose(problem)
            return

        share = self._mma_share(problem)
        fast_configs = list(self.fast_strategy.propose(problem))
        mma_configs = list(self.mma_strategy.propose(problem))
        head_share = mma_count / (mma_count + fast_count)
        yield from _interleave_by_share(mma_configs[:mma_count], fast_configs[:fast_count], head_share)
        yield from _interleave_by_share(mma_configs[mma_count:], fast_configs[fast_count:], share)

    def refine(self, problem: TuningProblem, config: dict[str, Any]) -> Iterable[dict[str, Any]]:
        mma_type = _normalize_mma_type(config.get("mma_type"))
        if mma_type == self.fast_strategy.backend:
            return self.fast_strategy.refine(problem, config)
        if mma_type == self.mma_strategy.backend:
            return self.mma_strategy.refine(problem, config)
        return ()


class Sm90Strategy(BlendedBackendStrategy):
    """Blended WGMMA + MMA strategy for Hopper SM90 (H100/H200/H800)."""

    name: ClassVar[str] = "sm90"
    backend: ClassVar[MmaType] = MmaType.WGMMA

    def __init__(self):
        super().__init__(Sm90WgmmaStrategy(), Sm90MmaStrategy())

    def _mma_share(self, problem: TuningProblem) -> float:
        a_dtype = problem.layer_config.a_dtype
        is_wna16 = a_dtype in (dtypes.float16, dtypes.bfloat16)
        is_int8 = a_dtype == dtypes.int8
        # Hopper: only consider MMA alongside WGMMA for fp16/bf16 and int8 activations.
        # (Unsupported WGMMA dtypes like int4 automatically fall back to 100% MMA.)
        if not (is_wna16 or is_int8):
            return 0.0

        if self._is_moe(problem):
            tpe = self._moe_tpe(problem)
            if is_wna16:
                if tpe <= 8.0:
                    return 0.67
                if tpe <= 16.0:
                    return 0.50
                if tpe <= 40.0:
                    return 0.34
                return 0.0
            return 0.34 if tpe <= 8.0 else 0.0

        eff_m = self._effective_dense_m(problem)
        if is_wna16:
            if eff_m <= 16.0:
                return 0.84
            if eff_m <= 32.0:
                return 0.67
            if eff_m <= 64.0:
                return 0.50
            if eff_m <= 128.0:
                return 0.34
            if eff_m <= 384.0:
                return 0.17
            return 0.0
        # Dense INT8 on H200: MMA competitive up to effM <= 64; WGMMA wins 100% above 64.
        if eff_m <= 32.0:
            return 0.50
        if eff_m <= 64.0:
            return 0.17
        return 0.0


class Sm90H20Strategy(BlendedBackendStrategy):
    """Blended WGMMA + MMA strategy for Hopper H20 (low-TFLOPS SM90)."""

    name: ClassVar[str] = "sm90_h20"
    backend: ClassVar[MmaType] = MmaType.WGMMA

    def __init__(self):
        super().__init__(Sm90H20WgmmaStrategy(), Sm90H20MmaStrategy())

    def _mma_share(self, problem: TuningProblem) -> float:
        a_dtype = problem.layer_config.a_dtype
        if a_dtype not in (dtypes.float16, dtypes.bfloat16):
            # H20 INT8 and FP8: WGMMA wins 100% across all M/tpe.
            return 0.0
        if self._is_moe(problem):
            tpe = self._moe_tpe(problem)
            return 0.17 if tpe <= 8.0 else 0.0

        eff_m = self._effective_dense_m(problem)
        if eff_m <= 8.0:
            return 0.84
        if eff_m <= 16.0:
            return 0.34
        if eff_m <= 32.0:
            return 0.17
        return 0.0


class Sm10xStrategy(BlendedBackendStrategy):
    """Blended UMMA + MMA strategy for Blackwell SM100/103/107/110."""

    name: ClassVar[str] = "sm10x"
    backend: ClassVar[MmaType] = MmaType.UMMA

    def __init__(self):
        super().__init__(Sm10xUmmaStrategy(), Sm10xMmaStrategy())

    def _mma_share(self, problem: TuningProblem) -> float:
        layer = problem.layer_config
        a_dtype = layer.a_dtype
        is_wna16 = a_dtype in (dtypes.float16, dtypes.bfloat16)

        if is_wna16:
            if self._is_moe(problem):
                tpe = self._moe_tpe(problem)
                if tpe <= 2.5:
                    return 0.84
                if tpe <= 10.0:
                    return 0.50
                if tpe <= 24.0:
                    return 0.34
                if tpe <= 48.0:
                    return 0.17
                return 0.0

            eff_m = self._effective_dense_m(problem)
            if eff_m <= 16.0:
                return 0.84
            if eff_m <= 64.0:
                return 0.67
            if eff_m <= 128.0:
                return 0.50
            if eff_m <= 256.0:
                return 0.17
            return 0.0

        # Non-WNA16 (FP8, and SM100 INT8 which shares FP8 policy; SM103+ INT8 has
        # is_umma_supported=False and automatically falls back to 100% MMA):
        # keep a small MMA fallback only for software group/block-scaled FP8/INT8 at small M/tpe.
        has_sw_group_scale = not layer.use_block_scaled_mma and (
            layer.is_group_input_scale or layer.is_group_weight_scale or layer.is_block_weight_scale
        )
        if not has_sw_group_scale:
            return 0.0
        if self._is_moe(problem):
            return 0.17 if self._moe_tpe(problem) <= 8.0 else 0.0
        return 0.17 if self._effective_dense_m(problem) <= 24.0 else 0.0
