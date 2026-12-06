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
    M (Dense M scaled for small N <= 1024, or MoE tokens-per-expert). When both
    backends are actively blended, allows ``ceil(base_limit * 1.5)`` candidates
    per M point. Refinement is routed directly to the strategy owning the
    config's ``mma_type``.
    """

    blended_limit_multiplier: ClassVar[float] = 1.5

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

    def is_applicable(self, problem: TuningProblem) -> bool:
        return self.fast_strategy.is_applicable(problem) or self.mma_strategy.is_applicable(problem)

    def candidate_limit(self, problem: TuningProblem, base_limit: int) -> int:
        has_fast = self.fast_strategy.is_applicable(problem)
        has_mma = self.mma_strategy.is_applicable(problem)
        if has_fast and has_mma:
            share = self._mma_share(problem)
            if 0.0 < share < 1.0:
                return max(base_limit, math.ceil(base_limit * self.blended_limit_multiplier))
        return base_limit

    def propose(self, problem: TuningProblem) -> Iterator[dict[str, Any]]:
        has_fast = self.fast_strategy.is_applicable(problem)
        has_mma = self.mma_strategy.is_applicable(problem)
        if not has_fast and not has_mma:
            return
        if not has_mma:
            yield from self.fast_strategy.propose(problem)
            return
        if not has_fast:
            yield from self.mma_strategy.propose(problem)
            return

        share = self._mma_share(problem)
        if share <= 0.0:
            yield from self.fast_strategy.propose(problem)
            return
        if share >= 1.0:
            yield from self.mma_strategy.propose(problem)
            return

        fast_configs = list(self.fast_strategy.propose(problem))
        mma_configs = list(self.mma_strategy.propose(problem))
        yield from _interleave_by_share(mma_configs, fast_configs, share)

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
                if tpe <= 4.5:
                    return 0.67
                if tpe <= 16.0:
                    return 0.50
                if tpe <= 40.0:
                    return 0.34
                return 0.0
            return 0.17 if tpe <= 20.0 else 0.0

        eff_m = self._effective_dense_m(problem)
        if is_wna16:
            if eff_m <= 24.0:
                return 0.84
            if eff_m <= 80.0:
                return 0.67
            if eff_m <= 160.0:
                return 0.50
            if eff_m <= 300.0:
                return 0.34
            if eff_m <= 512.0:
                return 0.17
            return 0.0
        # Dense INT8 on H200: MMA wins small M <= 24, WGMMA dominates >= 300.
        if eff_m <= 24.0:
            return 0.67
        if eff_m <= 160.0:
            return 0.34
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
            if tpe <= 2.5:
                return 0.34
            if tpe <= 10.0:
                return 0.17
            return 0.0

        eff_m = self._effective_dense_m(problem)
        if eff_m <= 10.0:
            return 0.84
        if eff_m <= 24.0:
            return 0.50
        if eff_m <= 80.0:
            return 0.34
        if eff_m <= 160.0:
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
            if eff_m <= 24.0:
                return 0.84
            if eff_m <= 64.0:
                return 0.67
            if eff_m <= 160.0:
                return 0.50
            if eff_m <= 300.0:
                return 0.34
            if eff_m <= 512.0:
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
