"""Blended multi-backend strategies for Hopper (WGMMA+MMA) and Blackwell SM10x (UMMA+MMA)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from typing import Any, ClassVar

from humming import dtypes
from humming.config import GemmType, MmaType
from humming.tune.candidate import TuningProblem
from humming.tune.experimental.strategies.base import Strategy
from humming.tune.experimental.strategies.sm10x_mma import Sm10xMmaStrategy
from humming.tune.experimental.strategies.sm10x_umma import Sm10xUmmaStrategy
from humming.tune.experimental.strategies.sm90_mma import Sm90H20MmaStrategy, Sm90MmaStrategy
from humming.tune.experimental.strategies.sm90_wgmma import Sm90H20WgmmaStrategy, Sm90WgmmaStrategy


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
    """Interleave MMA and fast-backend configs symmetrically by ``mma_share`` in [0, 1].

    Uses symmetric error-accumulating scheduling so any prefix ``[:k]`` (e.g.
    top-2, top-4, top-6, top-8) maintains the target backend ratio, puts the
    favored backend at rank #1, and treats ``share`` and ``1 - share`` as exact
    mirrors (e.g. 2/3 -> MMFMMF..., 1/3 -> FFMFFM..., 1/2 -> FMFMFM...).
    """
    if mma_share <= 0.0:
        yield from fast_configs
        yield from mma_configs
        return
    if mma_share >= 1.0:
        yield from mma_configs
        yield from fast_configs
        return

    if mma_share > 0.5:
        primary, secondary = mma_configs, fast_configs
        secondary_share = 1.0 - mma_share
    else:
        primary, secondary = fast_configs, mma_configs
        secondary_share = mma_share

    p_idx = 0
    s_idx = 0
    # Center the initial phase at 0.5 so primary always takes rank #1 and
    # secondary slots are evenly centered (e.g. 2/3 -> MFM MFM -> 4+2 at K=6,
    # 3/4 -> MFMMM -> 4+1 at K=5, 1/2 -> FMFMFM -> 3+3 at K=6).
    s_acc = 0.5 - 1e-9
    total = len(primary) + len(secondary)
    for _ in range(total):
        if p_idx >= len(primary):
            yield secondary[s_idx]
            s_idx += 1
            continue
        if s_idx >= len(secondary):
            yield primary[p_idx]
            p_idx += 1
            continue

        s_acc += secondary_share
        if s_acc >= 1.0 - 1e-9:
            s_acc -= 1.0
            yield secondary[s_idx]
            s_idx += 1
        else:
            yield primary[p_idx]
            p_idx += 1


class BlendedBackendStrategy(Strategy):
    """Combines a high-throughput backend (WGMMA/UMMA) with an MMA fallback backend.

    Selects a regime-aware backend mix based on GPU family, dtype, and effective
    M (Dense M scaled for small N <= 1024, or MoE tokens-per-expert), and
    interleaves both backend streams symmetrically so any prefix (top-2, top-4,
    top-6, top-8, ...) preserves the target ratio. Refinement is routed directly
    to the strategy owning the config's ``mma_type``.
    """

    def __init__(self, fast_strategy: Strategy, mma_strategy: Strategy):
        self.fast_strategy = fast_strategy
        self.mma_strategy = mma_strategy

    def _effective_dense_m(self, problem: TuningProblem) -> float:
        layer = problem.layer_config
        eff_n = max(1, layer.shape_n - layer.pad_shape_n)
        # WGMMA/UMMA require bn >= 128; narrow N underfills SM waves and extends MMA's advantage.
        if eff_n <= 256:
            return problem.shape_m / 4.5
        if eff_n <= 1024:
            return problem.shape_m / 3.0
        return float(problem.shape_m)

    def _is_moe(self, problem: TuningProblem) -> bool:
        return problem.gemm_type != GemmType.DENSE and bool(problem.layer_config.num_experts)

    def _moe_tpe(self, problem: TuningProblem) -> float:
        layer = problem.layer_config
        num_experts = max(1, layer.num_experts or 1)
        tpe = problem.shape_m / num_experts
        eff_n = max(1, layer.shape_n - layer.pad_shape_n)
        # Narrow-N MoE (eff_n <= 384) similarly underfills WGMMA/UMMA bn >= 128 tiles.
        return tpe / 2.0 if eff_n <= 384 else tpe

    def _mma_share(self, problem: TuningProblem) -> float:
        raise NotImplementedError

    blended_limit_multiplier: ClassVar[float] = 1.5

    def is_applicable(self, problem: TuningProblem) -> bool:
        return self.fast_strategy.is_applicable(problem) or self.mma_strategy.is_applicable(problem)

    def candidate_limit(self, problem: TuningProblem, base_limit: int) -> int:
        has_fast = self.fast_strategy.is_applicable(problem)
        has_mma = self.mma_strategy.is_applicable(problem)
        if not (has_fast and has_mma) or base_limit <= 0:
            return base_limit

        share = self._mma_share(problem)
        if share <= 0.0 or share >= 1.0:
            return base_limit
        return max(base_limit, math.ceil(base_limit * self.blended_limit_multiplier))

    def select_candidate_indices(
        self,
        problem: TuningProblem,
        configs: list[dict[str, Any]],
        base_limit: int,
    ) -> list[int]:
        max_total = self.candidate_limit(problem, base_limit)
        if max_total <= base_limit or base_limit <= 0:
            return list(range(min(len(configs), max(0, max_total))))

        selected: list[int] = []
        counts_by_backend: dict[MmaType, int] = {}
        for idx, config in enumerate(configs):
            backend = _normalize_mma_type(config.get("mma_type")) or MmaType.MMA
            count = counts_by_backend.get(backend, 0)
            if count >= base_limit:
                continue
            counts_by_backend[backend] = count + 1
            selected.append(idx)
            if len(selected) >= max_total:
                break
        return selected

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
            fast_configs = list(self.fast_strategy.propose(problem))
            if fast_configs:
                yield from fast_configs
            else:
                yield from self.mma_strategy.propose(problem)
            return
        if share >= 1.0:
            mma_configs = list(self.mma_strategy.propose(problem))
            if mma_configs:
                yield from mma_configs
            else:
                yield from self.fast_strategy.propose(problem)
            return

        fast_configs = list(self.fast_strategy.propose(problem))
        mma_configs = list(self.mma_strategy.propose(problem))
        yield from _interleave_by_share(mma_configs, fast_configs, share)

    def refine(
        self, problem: TuningProblem, config: dict[str, Any], *, level: int = 1
    ) -> Iterable[dict[str, Any]]:
        if level <= 0:
            return ()
        mma_type = _normalize_mma_type(config.get("mma_type"))
        if mma_type == self.fast_strategy.backend:
            return self.fast_strategy.refine(problem, config, level=level)
        if mma_type == self.mma_strategy.backend:
            return self.mma_strategy.refine(problem, config, level=level)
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
                if tpe <= 6.0:
                    return 0.75
                if tpe <= 14.0:
                    return 0.50
                if tpe <= 28.0:
                    return 0.25
                return 0.0
            if tpe <= 2.0:
                return 0.50
            return 0.25 if tpe <= 8.0 else 0.0

        eff_m = self._effective_dense_m(problem)
        if is_wna16:
            if eff_m <= 16.0:
                return 0.75
            if eff_m <= 96.0:
                return 0.50
            if eff_m <= 180.0:
                return 0.25
            return 0.0
        # Dense INT8 on H200: MMA competitive up to effM <= 64; WGMMA wins 100% above 64.
        if eff_m <= 32.0:
            return 0.50
        if eff_m <= 64.0:
            return 0.25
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
            if tpe <= 2.0:
                return 0.50
            return 0.25 if tpe <= 6.0 else 0.0

        eff_n = max(1, problem.layer_config.shape_n - problem.layer_config.pad_shape_n)
        eff_m = self._effective_dense_m(problem)
        if eff_m <= 8.0 or (eff_n <= 256 and problem.shape_m <= 128):
            # On H20 (high HBM3 BW/SM), TMA WGMMA leads even at M<=8; keep MMA at 50% for Top-4+.
            return 0.50
        if eff_m <= 16.0:
            return 1.0 / 3.0
        if eff_m <= 32.0:
            return 0.25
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
                if tpe <= 5.0 or (tpe <= 10.0 and layer.shape_k <= 1024):
                    return 0.75
                if tpe <= 12.0:
                    return 0.50
                if tpe <= 20.0:
                    return 0.25
                return 0.0

            eff_m = self._effective_dense_m(problem)
            if eff_m <= 24.0:
                return 0.75
            if eff_m <= 32.0:
                return 2.0 / 3.0
            if eff_m <= 112.0:
                return 0.50
            if eff_m <= 180.0:
                return 0.25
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
            return 0.25 if self._moe_tpe(problem) <= 8.0 else 0.0
        return 0.25 if self._effective_dense_m(problem) <= 24.0 else 0.0
