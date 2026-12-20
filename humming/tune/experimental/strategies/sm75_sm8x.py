import math
from collections.abc import Iterator
from typing import Any, ClassVar

from humming import dtypes
from humming.tune.candidate import TuningProblem
from humming.tune.experimental.strategies.base import BaseMmaStrategy, _ProblemEvalContext
from humming.utils.math import round_up

_CLEAN_M_STEPS = (8, 16, 32, 48, 64, 96, 128)


def _largest_pow2_le(value: int) -> int:
    return 1 if value < 1 else (1 << (value.bit_length() - 1))


class Sm75Sm8xMmaStrategy(BaseMmaStrategy):
    """Independent constructive multi-branch strategy for SM75-SM89 MMA.

    Completely decoupled from BaseMmaStrategy._score_physical_cycles and SM12x.
    Instead of generating a large pool and relying on a scalar cycle score,
    this strategy classifies each problem into one of three physical regimes
    (small-M memory-bound, medium wave-transition, saturated compute-bound)
    and directly constructs prioritized, distinct tile/schedule branches.
    """

    architectures: ClassVar[tuple[int, ...]] = (75, 80, 86, 87, 89)
    update_unroll_on_schedule: ClassVar[bool] = True

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_supported_device_match(problem)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_f16_accum(problem)
        )

    @classmethod
    def _is_bi_partial_accum_depth_valid(cls, problem: TuningProblem, block_k: int) -> bool:
        """Keep partial-accum flush cadence identical across M for batch invariance."""
        layer = problem.layer_config
        groups = []
        if layer.is_group_input_scale and layer.input_scale_group_size:
            groups.append(layer.input_scale_group_size)
        has_group_weight = (
            layer.is_group_weight_scale or layer.is_block_weight_scale
        ) and not layer.use_fused_e8m0_scale
        if has_group_weight and layer.weight_scale_group_size:
            groups.append(layer.weight_scale_group_size)
        if not groups:
            return True
        max_group = max(groups)
        k_scale = cls._k_scale(problem)
        if problem.device.sm_version in (80, 87) and max_group > 32 * k_scale:
            return block_k == 32 * k_scale
        if max_group <= 128 * k_scale:
            return block_k >= max_group and block_k % max_group == 0
        return block_k == 64 * k_scale

    def _has_supported_dtypes_and_scales(self, problem: TuningProblem) -> bool:
        layer, sm = problem.layer_config, problem.device.sm_version
        if layer.use_packed_k_layout or layer.use_block_scaled_mma:
            return False

        a_dtype = layer.a_dtype
        if sm == 75:
            supported_a: tuple[dtypes.DataType, ...] = (dtypes.float16, dtypes.int8, dtypes.int4)
        elif sm == 89:
            supported_a = (
                dtypes.float16,
                dtypes.bfloat16,
                dtypes.int8,
                dtypes.int4,
                dtypes.float8e4m3,
                dtypes.float8e5m2,
            )
        else:
            supported_a = (dtypes.float16, dtypes.bfloat16, dtypes.int8, dtypes.int4)
        if a_dtype not in supported_a:
            return False

        if a_dtype.num_bits == 16:
            if layer.b_dtype.num_bits >= 16 or layer.is_group_input_scale:
                return False
            if layer.weight_scale_group_size and layer.weight_scale_group_size < 16:
                return False
            if layer.is_block_weight_scale:
                return (
                    not layer.has_zero_point
                    and layer.weight_scale_group_size_n >= 64
                    and layer.bs_dtype == dtypes.float32
                )
            return True

        if layer.b_dtype.num_bits > a_dtype.num_bits:
            return False
        if layer.b_dtype in (dtypes.float4e0m3, dtypes.float8e3m4):
            return False
        if a_dtype.is_floating_point_type and layer.b_dtype.is_integer_type:
            if not self._is_supported_fp_int_weight(problem):
                return False
        if (
            a_dtype.is_integer_type
            and layer.b_dtype.is_floating_point_type
            and not layer.use_fused_e8m0_scale
        ):
            return False
        if layer.has_zero_point and layer.is_fp_zero_point:
            return False

        min_group_size = 256 // a_dtype.num_bits
        has_invalid_group = (
            bool(layer.input_scale_group_size) and layer.input_scale_group_size < min_group_size
        ) or (bool(layer.weight_scale_group_size) and layer.weight_scale_group_size < min_group_size)
        if has_invalid_group:
            return False

        if layer.is_block_weight_scale:
            has_matching_gs = (
                not layer.is_group_input_scale
                or layer.input_scale_group_size == layer.weight_scale_group_size
            )
            return not layer.has_zero_point and layer.weight_scale_group_size_n >= 64 and has_matching_gs

        has_non_fused_group_weight = layer.is_group_weight_scale and not layer.use_fused_e8m0_scale
        return layer.shape_n >= 64 or not has_non_fused_group_weight

    def _get_register_budget(self, problem: TuningProblem) -> tuple[int, int, int]:
        """Return (accum_div, max_total_accum_regs, non_accum_regs) from silicon spill cliffs."""
        layer = problem.layer_config
        a_bits, b_bits = layer.a_dtype.num_bits, layer.b_dtype.num_bits
        has_partial = self._has_partial_accum(problem)
        accum_div = 64 if problem.use_f16_accum else 32
        max_total_accum = 160 if has_partial else 128
        non_accum = (
            64
            + (16 if a_bits != b_bits else 0)
            + (20 if has_partial else 0)
            + (12 if layer.has_zero_point else 0)
        )
        return accum_div, max_total_accum, non_accum

    def _should_evict_weights_first(self, problem: TuningProblem, bm: int) -> bool:
        """Evict weights first in L2 when weight blocks have zero (or near-zero) M-tile reuse."""
        if self._is_moe(problem):
            skew_factor = 1.0 + 2.0 * max(0.0, problem.expert_probability_cv)
            return self._moe_tpe(problem) * skew_factor <= bm
        return problem.shape_m <= bm

    def _stage_unroll_for_config(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        num_stages: int,
        use_stream_k: bool,
    ) -> tuple[int, int]:
        sm = problem.device.sm_version
        if sm < 80 or sm == 89:
            return (1, 1)

        wm, wn, _ = config["warp_shape"]
        num_ctas_per_sm = config["num_ctas_per_sm"]
        accum_div = 64 if problem.use_f16_accum else 32
        accum_regs = ((wm * wn) // accum_div) * (2 if self._has_partial_accum(problem) else 1)

        if self._is_moe(problem):
            if not use_stream_k and accum_regs <= 64 and num_stages != 4:
                return (num_stages, num_stages)
            if num_stages == 2 and accum_regs <= 64:
                return (2, 2)
            return (1, 1)

        if num_stages == 2 and not use_stream_k:
            return (2, 2)
        if sm in (80, 87) and num_ctas_per_sm >= 2 and num_stages <= 4:
            return (num_stages, num_stages)
        if num_ctas_per_sm == 1 and num_stages >= 5:
            return (2, 2)
        return (1, 1)

    def _stage_cap(self, problem: TuningProblem, ctas: int, bn: int = 128) -> int:
        if problem.device.sm_version == 80:
            if not self._is_moe(problem) and bn == 64:
                return 6
            return 4 if (not self._is_moe(problem) and ctas >= 2) else 5
        return 6

    def _make_tile(
        self,
        problem: TuningProblem,
        *,
        bm: int,
        bn: int,
        bk: int,
        wm: int,
        wn: int,
        wk: int,
        ctas: int,
        tile_cache: dict[tuple, dict[str, Any] | None],
    ) -> dict[str, Any] | None:
        cache_key = (bm, bn, bk, wm, wn, wk, ctas)
        if cache_key in tile_cache:
            return tile_cache[cache_key]

        layer = problem.layer_config
        if layer.shape_n % 64 != 0:
            tile_cache[cache_key] = None
            return None
        if bm % wm != 0 or bn % wn != 0 or bk % wk != 0:
            tile_cache[cache_key] = None
            return None
        if layer.a_dtype.is_floating_point_type and layer.a_dtype.num_bits < 16 and wm % 16 != 0:
            tile_cache[cache_key] = None
            return None
        if not self._is_depth_aligned_to_scales(problem, bk):
            tile_cache[cache_key] = None
            return None

        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(self._stage_cap(problem, ctas, bn), k_iters))

        for num_stages in range(top_stages, 1, -1):
            for output_chunk_rows in (0, 32):
                candidate = {
                    "mma_type": "mma",
                    "block_shape": (bm, bn, bk),
                    "warp_shape": (wm, wn, wk),
                    "num_ctas_per_sm": ctas,
                    "num_stages": num_stages,
                    "output_chunk_rows": output_chunk_rows,
                    "evict_weights_first": False,
                    "raster_group_m": 1,
                    "producer_stage_unroll": 1,
                    "consumer_stage_unroll": 1,
                }
                if self._fits_tuning_resources(problem, candidate):
                    template = candidate | {"raster_group_m": None}
                    tile_cache[cache_key] = template
                    return template
        tile_cache[cache_key] = None
        return None

    def _construct_warps(
        self,
        problem: TuningProblem,
        *,
        bm: int,
        bn: int,
        bk: int,
        batch_invariant: bool,
    ) -> list[tuple[int, int, int]]:
        """Allocate (wm, wn, wk) with strict wn -> wk -> wm priority plus spill-safe contrasts."""
        layer = problem.layer_config
        a_bits = layer.a_dtype.num_bits
        k_scale = self._k_scale(problem)
        min_bm = self._min_block_m(problem)
        min_wn = 32 if a_bits == 16 else 16
        min_wk = 32 * k_scale
        can_split_k = not batch_invariant and (bk // 2) >= min_wk
        has_partial = self._has_partial_accum(problem)
        is_large_smem = problem.device.max_smem_size > 128 * 1024
        accum_div, max_total_accum, _ = self._get_register_budget(problem)

        warps: list[tuple[int, int, int]] = []

        def append_if_safe(wm: int, wn: int, wk: int) -> None:
            if bm % wm != 0 or bn % wn != 0 or bk % wk != 0:
                return
            if (bm // wm) * (bn // wn) * (bk // wk) not in (2, 4, 8):
                return
            if ((wm * wn) // accum_div) * (2 if has_partial else 1) <= max_total_accum:
                warps.append((wm, wn, wk))

        m_split_align = max(min_bm, 16) if bm >= 32 else min_bm
        if bm >= 112 and bn == 256 and not has_partial and bm % (2 * m_split_align) == 0:
            append_if_safe(bm // 2, 64, bk)

        for target_w in (8, 4) if (bn == 256 or bm >= 128) else (4, 8):
            # When bm is large enough to split cleanly along M (bm >= 96, or bm >= 64 at 8 warps),
            # reserve 2 warps for M first so we avoid huge wm (80..128) / skinny wn=16 tiles.
            prefer_m_split = bm % (2 * m_split_align) == 0 and (bm >= 96 or (bm >= 64 and target_w >= 8))
            if prefer_m_split:
                warps_m = 2
                rem_m = target_w // warps_m
                eff_min_wn = max(min_wn, 32)
                warps_n = _largest_pow2_le(min(rem_m, bn // eff_min_wn))
                wn = bn // warps_n
                rem_n = rem_m // warps_n
                max_wk_split = 4 if (bm <= 32 and bn == 64) else 2
                warps_k = (
                    _largest_pow2_le(min(rem_n, bk // min_wk, max_wk_split))
                    if (rem_n > 1 and can_split_k)
                    else 1
                )
                wk = bk // warps_k
                wm = bm // warps_m
            else:
                # 1. Split bn via wn -> 2. Split bk via wk -> 3. Split bm via wm.
                warps_n = _largest_pow2_le(min(target_w, bn // min_wn))
                wn = bn // warps_n
                rem_n = target_w // warps_n
                max_wk_split = 4 if (bm <= 32 and bn == 64) else 2
                warps_k = (
                    _largest_pow2_le(min(rem_n, bk // min_wk, max_wk_split))
                    if (rem_n > 1 and can_split_k)
                    else 1
                )
                wk = bk // warps_k
                rem_k = target_w // (warps_n * warps_k)
                warps_m = rem_k if (rem_k > 1 and bm % (rem_k * m_split_align) == 0) else 1
                wm = bm // warps_m

            if ((wm * wn) // accum_div) * (2 if has_partial else 1) > max_total_accum:
                if bm % (warps_m * 2 * m_split_align) == 0 and (warps_m * 2 * warps_n * warps_k) <= 8:
                    wm = bm // (warps_m * 2)
                elif wn >= 2 * min_wn and (warps_m * warps_n * 2 * warps_k) <= 8:
                    wn = bn // (warps_n * 2)
            append_if_safe(wm, wn, wk)

        if bm >= 64 and bm % (2 * min_bm) == 0:
            if bn == 256:
                append_if_safe(bm // 2, 64, bk)
            elif bn == 128 and (bm >= 96 or has_partial):
                append_if_safe(bm // 2, 32, bk)
            elif bn == 64 and (bm >= 128 or has_partial):
                append_if_safe(bm // 2, 32, bk)

        if bn == 64 and can_split_k and bm <= 32 and bk >= 4 * min_wk:
            append_if_safe(bm, 64, min_wk)
        if bn == 128 and a_bits == 16 and can_split_k and (bm <= 16 or is_large_smem):
            append_if_safe(bm, 64, bk // 2)

        return list(dict.fromkeys(warps))

    def _build_best_branch_config(
        self,
        problem: TuningProblem,
        *,
        bm: int,
        bn: int,
        bk: int,
        use_sk: bool,
        batch_invariant: bool,
        eval_ctx: _ProblemEvalContext,
        alt_warp: bool = False,
    ) -> dict[str, Any] | None:
        """Build the single best (warp_shape, ctas, stages) for a fixed (bm, bn, bk, sk)."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        num_sms = device.num_sms
        sm = device.sm_version
        is_moe = self._is_moe(problem)
        has_partial = self._has_partial_accum(problem)
        k_scale = self._k_scale(problem)
        eff_k = layer.shape_k - layer.pad_shape_k
        k_iters = max(1, math.ceil(eff_k / bk))
        tiles = self._estimate_tiles(problem, bm, bn, eval_ctx=eval_ctx)
        accum_div, max_total_accum, non_accum_regs = self._get_register_budget(problem)
        tile_cache = eval_ctx.layer.tile_cache

        if batch_invariant:
            use_sk = False
        if use_sk:
            if k_iters < 4:
                return None
            if is_moe:
                if k_iters < 6:
                    return None
            else:
                if bm == 8 and problem.shape_m > 8:
                    return None
                if tiles >= num_sms and tiles % num_sms == 0:
                    return None
                if tiles >= num_sms and k_iters < 16:
                    return None

        warps = self._construct_warps(problem, bm=bm, bn=bn, bk=bk, batch_invariant=batch_invariant)
        if not warps:
            return None
        if alt_warp:
            if len(warps) < 2:
                return None
            warps = warps[1:]

        best_key: tuple | None = None
        best_cfg: dict[str, Any] | None = None
        evict_default = self._should_evict_weights_first(problem, bm)

        for warp_idx, (wm, wn, wk) in enumerate(warps):
            math_warps = (bm // wm) * (bn // wn) * (bk // wk)
            total_accum = ((wm * wn) // accum_div) * (2 if has_partial else 1)
            if total_accum > max_total_accum:
                continue
            needed_regs = total_accum + non_accum_regs

            if math_warps >= 8:
                cta_opts: tuple[int, ...] = (
                    (1, 2) if (bm <= 32 or (layer.a_dtype.num_bits < 16 and bm <= 64)) else (1,)
                )
            elif bm <= 32 and (bn <= 128 or is_moe):
                cta_opts = (2, 1, 3, 4)
            elif bm <= 64 and bn <= 128:
                cta_opts = (2, 1, 3)
            elif bm <= 96 or bn <= 128:
                cta_opts = (2, 1)
            else:
                cta_opts = (1,)

            max_dp_ctas = 4 if is_moe else max(1, math.ceil(tiles / num_sms))
            for ctas in cta_opts:
                if not use_sk and ctas > max_dp_ctas:
                    continue
                if use_sk and ctas >= 2 and tiles * k_iters < num_sms * ctas:
                    continue
                avail_regs = min(255, (device.max_registers_per_sm // (math_warps * ctas * 32)) // 8 * 8)
                if ctas >= 2 and needed_regs >= avail_regs:
                    continue
                tile = self._make_tile(
                    problem,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    wm=wm,
                    wn=wn,
                    wk=wk,
                    ctas=ctas,
                    tile_cache=tile_cache,
                )
                if tile is None:
                    continue
                stages = tile["num_stages"]
                if ctas >= 3 and bm >= 64 and stages <= 2:
                    continue

                active_ctas = ctas if use_sk else min(ctas, max_dp_ctas)
                if sm == 75 and bn >= 256 and bk >= 128 * k_scale and active_ctas == 1 and stages <= 2:
                    continue
                total_warps = math_warps * active_ctas
                good_stages = int(sm == 75 or stages >= 3 or k_iters <= 4)
                not_sm75_stall = int(
                    not (sm == 75 and bn >= 256 and bk >= 128 * k_scale and active_ctas == 1 and stages <= 3)
                )
                occ_tier = 2 if total_warps >= 8 else (1 if total_warps >= 4 else 0)
                prefer_multi_cta = (
                    2
                    if (k_iters <= 6 and bm <= 64 and bn <= 64 and active_ctas >= 3)
                    else int(
                        active_ctas >= 2
                        and math_warps < 8
                        and wm < 112
                        and (sm == 75 or not use_sk or tiles >= num_sms)
                    )
                )
                # Avoid splitting SK across too many CTAs per tile when tiles < num_sms.
                low_sk_ctas = -ctas if (not is_moe and use_sk and tiles < num_sms) else 0
                rank_key = (
                    not_sm75_stall,
                    good_stages,
                    low_sk_ctas,
                    occ_tier,
                    prefer_multi_cta,
                    -warp_idx,
                    stages,
                )
                if best_key is None or rank_key > best_key:
                    cfg = tile | {"evict_weights_first": evict_default}
                    best_key = rank_key
                    best_cfg = self._apply_schedule(problem, cfg, use_sk)

        return best_cfg

    def _propose_candidates(
        self, problem: TuningProblem, *, batch_invariant: bool
    ) -> Iterator[dict[str, Any]]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        num_sms = device.num_sms
        k_scale = self._k_scale(problem)
        eff_k = layer.shape_k - layer.pad_shape_k
        k_ratio = eff_k / k_scale
        base_min_bm = self._min_block_m(problem)
        min_bm = max(16, base_min_bm) if (batch_invariant and device.sm_version != 75) else base_min_bm
        has_partial = self._has_partial_accum(problem)
        is_moe = self._is_moe(problem)
        eff_m = self._moe_tpe(problem) if is_moe else float(problem.shape_m)

        valid_bns = self._valid_block_ns(problem)
        valid_bks = [
            bk_a16 * k_scale
            for bk_a16 in (32, 64, 128, 256)
            if self._is_depth_aligned_to_scales(problem, bk_a16 * k_scale)
            and (
                not (batch_invariant and has_partial)
                or self._is_bi_partial_accum_depth_valid(problem, bk_a16 * k_scale)
            )
        ]
        if not valid_bns or not valid_bks:
            return

        def tighten_bm(bm_base: int) -> int:
            """For Dense, pick the smallest clean bm that yields the same m_tiles count."""
            if is_moe:
                return max(min_bm, min(128, bm_base))
            m_tiles = max(1, math.ceil(problem.shape_m / bm_base))
            min_needed = math.ceil(problem.shape_m / m_tiles)
            for step_bm in _CLEAN_M_STEPS:
                if step_bm >= min_bm and step_bm >= min_needed:
                    return step_bm
            return 128

        target_m = int(math.ceil(eff_m)) if is_moe else problem.shape_m
        if is_moe:
            if target_m <= 128:
                step = 16 if (target_m >= 16 or min_bm >= 16) else 8
                bm_anchor = min(128, max(min_bm, round_up(target_m, step)))
            else:
                bm_anchor = 128
        else:
            bm_anchor = tighten_bm(128)

        eval_ctx = self._make_eval_context(problem)
        selected: list[dict[str, Any]] = []
        seen_keys: set[tuple] = set()
        max_cands = self.max_candidates

        def emit(bm: int, bn: int, bk: int, use_sk: bool, *, alt_warp: bool = False) -> bool:
            if len(selected) >= max_cands:
                return False
            if bm < min_bm or bn not in valid_bns or bk not in valid_bks:
                return False
            cfg = self._build_best_branch_config(
                problem,
                bm=bm,
                bn=bn,
                bk=bk,
                use_sk=use_sk,
                batch_invariant=batch_invariant,
                eval_ctx=eval_ctx,
                alt_warp=alt_warp,
            )
            if cfg is None:
                return False
            ck = eval_ctx.config_key(cfg)
            if ck in seen_keys:
                return False
            seen_keys.add(ck)
            selected.append(cfg)
            return True

        def pick_bk(bm: int, bn: int = 128, *, use_sk: bool = False) -> int:
            """Unified hardware-introspective bk selection (no per-SM/K-ratio hardcoding).

            Picks the largest valid bk <= natural bm cap that preserves stages >= 3 (sm >= 80),
            total_warps >= 8, and multi-CTA occupancy (for bm >= 48) relative to the smallest bk.
            """
            bn_check = bn if bn in valid_bns else valid_bns[0]
            if bm <= 16 and eff_m <= 32.0:
                cap_a16 = 256
            elif bm <= 32:
                cap_a16 = 128
            elif bm == 48 and use_sk and not has_partial and bn_check <= 128:
                cap_a16 = 128
            elif bm == 64 and k_ratio >= 4096 and not has_partial and bn_check <= 128:
                cap_a16 = 128
            else:
                cap_a16 = 64

            cands = [bk for bk in valid_bks if bk <= cap_a16 * k_scale]
            if not cands:
                return valid_bks[0]

            tiles = self._estimate_tiles(problem, bm, bn_check, eval_ctx=eval_ctx)
            if use_sk:
                if bm <= 16 and k_ratio >= 4096:
                    min_work = num_sms // 2
                elif bm <= 16:
                    min_work = num_sms
                else:
                    min_work = 2 * num_sms
                sk_cands = [bk for bk in cands if tiles * math.ceil(eff_k / bk) >= min_work]
                if not sk_cands:
                    return cands[0]
                cands = sk_cands

            if len(cands) == 1:
                return cands[0]

            base_bk = cands[0]
            base_cfg = self._build_best_branch_config(
                problem,
                bm=bm,
                bn=bn_check,
                bk=base_bk,
                use_sk=use_sk,
                batch_invariant=batch_invariant,
                eval_ctx=eval_ctx,
            )
            probe_sk = use_sk
            if base_cfg is None and use_sk:
                probe_sk = False
                base_cfg = self._build_best_branch_config(
                    problem,
                    bm=bm,
                    bn=bn_check,
                    bk=base_bk,
                    use_sk=False,
                    batch_invariant=batch_invariant,
                    eval_ctx=eval_ctx,
                )
            base_ctas = base_cfg["num_ctas_per_sm"] if base_cfg is not None else 1
            base_stages = base_cfg["num_stages"] if base_cfg is not None else 2
            max_useful_ctas = (
                base_ctas
                if (probe_sk and tiles >= num_sms and eff_k >= 16 * max(base_bk, 64 * k_scale))
                else max(1, math.ceil(tiles / num_sms))
            )
            eff_base_ctas = min(base_ctas, max_useful_ctas)
            base_warps = (
                (bm // base_cfg["warp_shape"][0])
                * (bn_check // base_cfg["warp_shape"][1])
                * (base_bk // base_cfg["warp_shape"][2])
                * eff_base_ctas
                if base_cfg is not None
                else 4
            )
            min_iters = 2 if (bm <= 16 or (bm >= 48 and eff_k <= 2 * cands[-1])) else (4 if bm >= 48 else 3)
            need_multi_cta = (
                not probe_sk
                and (bm >= 48 or tiles >= 2 * num_sms)
                and eff_base_ctas >= 2
                and (device.sm_version == 75 or base_stages >= 3)
            )

            for bk in reversed(cands[1:]):
                k_iters = math.ceil(eff_k / bk)
                if k_iters < min_iters:
                    continue
                k_pad = (k_iters * bk) / max(1, eff_k)
                if eff_k % bk != 0 and k_pad > (1.10 if bm >= 48 else 1.15):
                    continue
                cfg = self._build_best_branch_config(
                    problem,
                    bm=bm,
                    bn=bn_check,
                    bk=bk,
                    use_sk=probe_sk,
                    batch_invariant=batch_invariant,
                    eval_ctx=eval_ctx,
                )
                if cfg is None:
                    continue
                if device.sm_version >= 80 and cfg["num_stages"] < 3:
                    continue
                if (
                    device.sm_version == 75
                    and bk >= 256 * k_scale
                    and base_stages >= 3
                    and cfg["num_stages"] < 3
                ):
                    continue
                ctas = cfg["num_ctas_per_sm"]
                eff_ctas = min(ctas, max_useful_ctas)
                total_warps = (
                    (bm // cfg["warp_shape"][0])
                    * (bn_check // cfg["warp_shape"][1])
                    * (bk // cfg["warp_shape"][2])
                    * eff_ctas
                )
                if total_warps < min(8, base_warps):
                    continue
                if need_multi_cta and eff_ctas < 2:
                    continue
                return bk
            return base_bk

        def pick_bk_for_bm(bm: int, bn: int = 128) -> int:
            return pick_bk(bm, bn, use_sk=False)

        def pick_sk_bk(bm: int, bn: int) -> int:
            return pick_bk(bm, bn, use_sk=True)

        def dp_ctas(bm: int, bn: int, bk: int) -> int:
            cfg = self._build_best_branch_config(
                problem,
                bm=bm,
                bn=bn,
                bk=bk,
                use_sk=False,
                batch_invariant=batch_invariant,
                eval_ctx=eval_ctx,
            )
            return cfg["num_ctas_per_sm"] if cfg is not None else 1

        def pick_pad_bm() -> int | None:
            if is_moe or problem.shape_m <= 128:
                return None
            shape_m = problem.shape_m
            best_pow2_pad = min(math.ceil(shape_m / 128) * 128, math.ceil(shape_m / 64) * 64)
            best_cand: int | None = None
            best_pad = best_pow2_pad
            for cand_bm in (96, 48):
                if cand_bm < min_bm:
                    continue
                cand_pad = math.ceil(shape_m / cand_bm) * cand_bm
                if cand_pad <= best_pow2_pad * 0.95 and cand_pad < best_pad:
                    best_pad = cand_pad
                    best_cand = cand_bm
            return best_cand

        pad_bm = pick_pad_bm()

        def pick_alt_bk(bk_cur: int, bm: int) -> int:
            cap = 256 if (bm <= 16 and eff_m <= 32.0) else (128 if bm <= 64 else 64)
            others = [bk for bk in valid_bks if bk != bk_cur and bk <= cap * k_scale]
            if not others:
                return bk_cur
            # Nearest neighbor (prefer smaller bk on ties).
            others.sort(key=lambda bk: (abs(bk - bk_cur), bk))
            return others[0]

        ref_bn = 128 if 128 in valid_bns else valid_bns[0]
        ref_tiles = self._estimate_tiles(problem, bm_anchor, ref_bn)

        # ------------------------------------------------------------------
        # REGIME 1: Small-M Memory-Bound (eff_m <= 32)
        # ------------------------------------------------------------------
        if eff_m <= 32.0:
            bm = bm_anchor
            bk_big = pick_bk_for_bm(bm)
            bk_mid = pick_alt_bk(bk_big, bm)
            tiles_64 = self._estimate_tiles(problem, bm, 64) if 64 in valid_bns else 0
            tiles_128 = self._estimate_tiles(problem, bm, 128) if 128 in valid_bns else 0
            tiles_256 = self._estimate_tiles(problem, bm, 256) if 256 in valid_bns else 0

            if tiles_64 < num_sms:
                # Subcase 1a: Underfilled SMs — lead with SK when K is long enough to amortize SK.
                bk_1a_dp = pick_bk_for_bm(bm, 64)
                bk_1a_sk = pick_sk_bk(bm, 64)
                if is_moe:
                    sk_first_1a = (
                        not batch_invariant
                        and tiles_64 < int(0.75 * num_sms)
                        and eff_k >= 16 * max(bk_1a_sk, 64 * k_scale)
                    )
                else:
                    sk_first_1a = self._should_lead_dense_stream_k(
                        problem,
                        tiles=tiles_64,
                        ctas=dp_ctas(bm, 64, bk_1a_dp),
                        bk=bk_1a_sk,
                    )
                if sk_first_1a:
                    emit(bm, 64, bk_1a_sk, True)
                    emit(bm, 64, bk_1a_dp, False)
                else:
                    emit(bm, 64, bk_1a_dp, False)
                    emit(bm, 64, bk_1a_sk, True)
                half_bm = bm // 2
                can_split_bm = bm >= 16 and half_bm >= min_bm and eff_m > half_bm
                high_m_pad = (bm - eff_m) / bm >= 0.25
                half_fills_sm = (
                    can_split_bm
                    and 64 in valid_bns
                    and self._estimate_tiles(problem, half_bm, 64) >= int(0.65 * num_sms)
                )
                if bm in (24, 32) and layer.shape_n <= 256 and k_ratio >= 4096 and min_bm <= 16:
                    emit(16, 64, pick_sk_bk(16, 64), True)
                elif can_split_bm and (high_m_pad or half_fills_sm):
                    emit(half_bm, 64, pick_bk_for_bm(half_bm, 64), False)
                elif 128 in valid_bns and tiles_128 >= 4:
                    emit(bm, 128, pick_bk_for_bm(bm, 128), False)
                else:
                    emit(bm, 64, bk_mid, False)
                if 128 in valid_bns:
                    emit(bm, 128, pick_sk_bk(bm, 128), True)
                else:
                    emit(bm, 64, bk_mid, True)

                # Slots 5..16: alternate bk, cut-bm DP, bn=128/256 contrasts.
                emit(bm, 64, bk_mid, False)
                emit(bm, 64, bk_mid, True)
                if can_split_bm:
                    emit(half_bm, 64, pick_bk_for_bm(half_bm, 64), False)
                    emit(half_bm, 64, pick_sk_bk(half_bm, 64), True)
                emit(bm, 128, bk_big, False)
                if 256 in valid_bns and tiles_256 >= max(2, num_sms // 8):
                    emit(bm, 256, pick_sk_bk(bm, 256), True)
                    emit(bm, 256, bk_mid, False)
                if is_moe and bm * 2 <= 64:
                    emit(bm * 2, 64, pick_bk_for_bm(bm * 2), False)
                    emit(bm * 2, 128, pick_bk_for_bm(bm * 2), True)
            else:
                # Subcase 1b: Half-to-full SMs (e.g. 8192x8192 M=1, 24576x768 M=1).
                bk_1b_dp = pick_bk_for_bm(bm, 128) if 128 in valid_bns else bk_big
                bk_1b_sk = pick_sk_bk(bm, 128) if 128 in valid_bns else bk_big
                if is_moe:
                    lead_sk_1b = (
                        not batch_invariant
                        and 128 in valid_bns
                        and tiles_128 < int(0.75 * num_sms)
                        and eff_k >= 16 * max(bk_1b_sk, 64 * k_scale)
                    )
                else:
                    lead_sk_1b = 128 in valid_bns and self._should_lead_dense_stream_k(
                        problem,
                        tiles=tiles_128,
                        ctas=dp_ctas(bm, 128, bk_1b_dp),
                        bk=bk_1b_sk,
                    )
                if 128 in valid_bns:
                    emit(bm, 128, bk_1b_sk if lead_sk_1b else bk_1b_dp, lead_sk_1b)
                emit(bm, 64, bk_big, False)
                half_bm = bm // 2
                if is_moe and bm >= 16 and half_bm >= min_bm:
                    emit(half_bm, 128, pick_bk_for_bm(half_bm, 128), False)
                elif is_moe and bm * 2 <= 64:
                    emit(bm * 2, 128, pick_bk_for_bm(bm * 2), False)
                elif 128 in valid_bns:
                    emit(bm, 128, bk_mid, lead_sk_1b)
                if 256 in valid_bns and tiles_256 >= num_sms // 4:
                    sk_256 = (
                        not batch_invariant
                        and tiles_256 < int(0.75 * num_sms)
                        and eff_k >= 16 * max(bk_mid, 64 * k_scale)
                    )
                    emit(bm, 256, bk_mid, sk_256)
                else:
                    emit(bm, 64, bk_mid, True)

                # Slots 5..16: opposite schedules, half-bm for MoE, & alternate bk/warp.
                if is_moe and bm >= 16 and half_bm >= min_bm:
                    emit(half_bm, 64, pick_bk_for_bm(half_bm, 64), False)
                    if 256 in valid_bns:
                        emit(half_bm, 256, pick_bk_for_bm(half_bm, 256), False)
                emit(bm, 64, bk_big, True)
                emit(bm, 128, bk_big, tiles_128 >= num_sms)
                emit(bm, 64, bk_mid, False)
                if 256 in valid_bns:
                    emit(bm, 256, bk_big, tiles_256 < num_sms)
                    emit(bm, 256, bk_mid, tiles_256 >= num_sms)
                if is_moe and bm * 2 <= 64:
                    emit(bm * 2, 128, pick_bk_for_bm(bm * 2), False)
                    emit(bm * 2, 64, pick_bk_for_bm(bm * 2), False)

            for bn in (64, 128, 256):
                for bk in reversed(valid_bks):
                    emit(bm, bn, bk, False)
                    emit(bm, bn, bk, True)
                    emit(bm, bn, bk, False, alt_warp=True)

        # ------------------------------------------------------------------
        # REGIME 2: Medium / Wave-Transition (eff_m > 32, tiles < 4 * num_sms)
        # ------------------------------------------------------------------
        elif ref_tiles < 4 * num_sms:
            # Find best Full-SM DP branch (cut bm/bn just enough to fill SMs cleanly).
            raw_dp_bms = [
                tighten_bm(b)
                for b in (
                    (128, 96, 64, 48, 32)
                    if (
                        (eff_m >= 64.0 and layer.shape_n >= 2048) or (eff_m >= 256.0 and layer.shape_n >= 512)
                    )
                    else (128, 96, 64, 48, 32, 16)
                )
            ]
            if pad_bm is not None and pad_bm not in raw_dp_bms:
                raw_dp_bms.insert(1, pad_bm)
            dp_bms = list(dict.fromkeys(bm for bm in raw_dp_bms if min_bm <= bm <= bm_anchor))
            dp_bns = [bn for bn in ((64, 128) if layer.shape_n <= 512 else (256, 128, 64)) if bn in valid_bns]
            if has_partial and 256 in dp_bns and len(dp_bns) > 1:
                dp_bns.remove(256)

            fit_cache: dict[tuple[int, int], bool] = {}

            def can_build(bm: int, bn: int) -> bool:
                key = (bm, bn)
                cached = fit_cache.get(key)
                if cached is not None:
                    return cached
                cfg = self._build_best_branch_config(
                    problem,
                    bm=bm,
                    bn=bn,
                    bk=valid_bks[0],
                    use_sk=False,
                    batch_invariant=batch_invariant,
                    eval_ctx=eval_ctx,
                )
                ok = cfg is not None
                fit_cache[key] = ok
                return ok

            best_dp: tuple[int, int] | None = None
            best_dp_key: tuple | None = None
            base_m_tiles = math.ceil(eff_m / max(1, bm_anchor))
            for cand_bm in dp_bms:
                for cand_bn in dp_bns:
                    if cand_bm > cand_bn and cand_bn < max(dp_bns):
                        continue
                    if not can_build(cand_bm, cand_bn):
                        continue
                    tiles = self._estimate_tiles(problem, cand_bm, cand_bn)
                    wave_eff = tiles / (math.ceil(tiles / num_sms) * num_sms)
                    fills_sm = int(tiles >= int(0.70 * num_sms) and wave_eff >= 0.72)
                    high_wave = int(tiles >= int(0.85 * num_sms) and wave_eff >= 0.85)
                    m_tiles = math.ceil(eff_m / cand_bm)
                    low_reread = int(
                        layer.shape_n < 2048
                        or m_tiles <= base_m_tiles
                        or (ref_tiles < num_sms and m_tiles <= 2 * base_m_tiles)
                    )
                    pad_m = (m_tiles * cand_bm) / max(1.0, eff_m)
                    good_pad = int(pad_m <= 1.10)
                    key = (
                        fills_sm,
                        low_reread,
                        good_pad,
                        high_wave,
                        min(tiles, num_sms) if not fills_sm else 0,
                        cand_bm * cand_bn,
                        round(wave_eff, 2),
                    )
                    if best_dp_key is None or key > best_dp_key:
                        best_dp_key = key
                        best_dp = (cand_bm, cand_bn)
            bm_dp, bn_dp = best_dp if best_dp is not None else (bm_anchor, ref_bn)
            bk_dp = pick_bk_for_bm(bm_dp, bn_dp)

            # Find best Anchor-M Stream-K branch (keep large bm, avoid excessive ctas_per_tile).
            bm_sk = (
                pad_bm
                if (pad_bm is not None and pad_bm >= 64)
                else (
                    bm_anchor
                    if bm_anchor <= 80
                    else (tighten_bm(64) if ref_tiles < num_sms // 2 else bm_anchor)
                )
            )
            tiles_sk_128 = self._estimate_tiles(problem, bm_sk, 128) if 128 in valid_bns else 0
            use_bn64_sk = 64 in valid_bns and (layer.shape_n <= 512 or tiles_sk_128 < num_sms // 3)
            bn_sk = 64 if use_bn64_sk else ref_bn
            bk_sk = pick_sk_bk(bm_sk, bn_sk)

            dp_tiles = self._estimate_tiles(problem, bm_dp, bn_dp, eval_ctx=eval_ctx)
            dp_wave_eff = dp_tiles / (math.ceil(dp_tiles / num_sms) * num_sms)
            has_long_k_r2 = eff_k >= 16 * max(bk_sk, 64 * k_scale)
            sk_wave_eff_thresh = 0.75 if eff_k >= 32 * max(bk_sk, 64 * k_scale) else 0.65
            dp_splits_large_n = (
                math.ceil(eff_m / bm_dp) > base_m_tiles and eff_m <= 64.0 and layer.shape_n >= 8192
            )
            if is_moe:
                dp_leads = (
                    batch_invariant
                    or not has_long_k_r2
                    or (
                        not dp_splits_large_n
                        and dp_tiles >= int(0.85 * num_sms)
                        and dp_wave_eff >= sk_wave_eff_thresh
                        and bm_dp >= max(min_bm, bm_anchor // 2)
                    )
                )
            else:
                want_sk_r2 = dp_splits_large_n and has_long_k_r2 and not batch_invariant
                want_sk_r2 = want_sk_r2 or self._should_lead_dense_stream_k(
                    problem,
                    tiles=dp_tiles,
                    ctas=dp_ctas(bm_dp, bn_dp, bk_dp),
                    bk=bk_sk,
                )
                dp_leads = not want_sk_r2
            tiles_at_128_64 = (
                self._estimate_tiles(problem, min(128, bm_anchor), 64, eval_ctx=eval_ctx)
                if 64 in valid_bns
                else num_sms
            )
            is_extreme_narrow_n = (
                not is_moe
                and not batch_invariant
                and 64 in valid_bns
                and layer.shape_n <= 512
                and (eff_m <= 512.0 or tiles_at_128_64 < num_sms // 4)
                and tiles_at_128_64 < num_sms // 2
                and has_long_k_r2
            )
            bm_small_dp = tighten_bm(min(64, bm_dp // 2) if bm_dp >= 64 else max(min_bm, bm_dp // 2))
            alt_bn_dp = 128 if (bn_dp != 128 and 128 in valid_bns) else (64 if 64 in valid_bns else ref_bn)

            if is_extreme_narrow_n:
                narrow_bm = max(min_bm, 16 if eff_m <= 64.0 else (32 if eff_m <= 256.0 else 48))
                emitted_sk = emit(narrow_bm, 64, pick_sk_bk(narrow_bm, 64), True)
                if eff_m >= 64.0 and narrow_bm != 32 and min_bm <= 32:
                    emit(32, 64, pick_sk_bk(32, 64), True)
                emit(bm_sk, bn_sk, bk_sk, True)
                emit(bm_dp, bn_dp, bk_dp, False)
            elif dp_leads:
                emit(bm_dp, bn_dp, bk_dp, False)
                emitted_sk = emit(bm_sk, bn_sk, bk_sk, True)
            else:
                emitted_sk = emit(bm_sk, bn_sk, bk_sk, True)
                emit(bm_dp, bn_dp, bk_dp, False)

            if not emitted_sk:
                # Stream-K unavailable: if best_dp already shrank bm, preserve full bm_anchor DP
                # (avoids 2x weight DRAM traffic on huge-weight layers); otherwise emit smaller-bm DP.
                if bm_dp < bm_anchor:
                    emit(bm_anchor, ref_bn, pick_bk_for_bm(bm_anchor, ref_bn), False)
                else:
                    emit(bm_small_dp, alt_bn_dp, pick_bk_for_bm(bm_small_dp, alt_bn_dp), False)

            # Branch C: Alternate bn contrast (falls back to small-bm DP when Stream-K is disallowed).
            if bn_sk == 64 and 128 in valid_bns:
                if not emit(bm_sk, 128, pick_sk_bk(bm_sk, 128), True):
                    emit(bm_small_dp, 128, pick_bk_for_bm(bm_small_dp, 128), False)
            elif bn_sk == 128 and 64 in valid_bns:
                if not emit(bm_sk, 64, pick_sk_bk(bm_sk, 64), True):
                    emit(bm_small_dp, 64, pick_bk_for_bm(bm_small_dp, 64), False)
            elif 256 in valid_bns and not has_partial:
                emit(bm_anchor, 256, pick_bk_for_bm(bm_anchor, 256), False)

            # Branch D: Padding-aligned bm, half-bm on narrow/medium N, short-K bn=64, or alternate bk.
            bk_dp_alt = pick_alt_bk(bk_dp, bm_dp)
            if pad_bm is not None and pad_bm != bm_dp and pad_bm != bm_sk:
                emit(pad_bm, bn_dp, pick_bk_for_bm(pad_bm, bn_dp), False)
            elif layer.shape_n <= 1536 and bm_dp == 32 and min_bm <= 16 and eff_m <= 256.0:
                emit(16, bn_dp, pick_bk_for_bm(16, bn_dp), False)
            elif k_ratio <= 512 and 64 in valid_bns and (bm_dp != 64 or bn_dp != 64):
                emit(64 if bm_anchor >= 64 else bm_dp, 64, pick_bk_for_bm(64, 64), False)
            elif bk_dp_alt > bk_dp and bm_dp <= 64:
                emit(bm_dp, bn_dp, bk_dp_alt, False)
            elif bm_dp <= 32 and bm_dp != bm_sk:
                emit(bm_dp, bn_dp, bk_dp, True)
            else:
                alt_bm = 64 if bm_sk != 64 else bm_anchor
                emit(alt_bm, bn_dp, pick_bk_for_bm(alt_bm, bn_dp), False)

            # For 32 < eff_m <= 64, ensure a bm=32 DP branch lands in top-8 (doubles bk & avoids SK).
            if eff_m <= 64.0 and min_bm <= 32 and 32 not in (bm_dp, bm_sk):
                emit(32, ref_bn, pick_bk_for_bm(32, ref_bn), False)

            # Slots 5..16: systematic sweep of clean (bm, bn, bk, sk) neighbors.
            sweep_bms = list(
                dict.fromkeys([b for b in (bm_dp, bm_sk, pad_bm, bm_anchor, 64, 48, 32, 16) if b is not None])
            )
            bn_order = (64, 128, 256) if layer.shape_n <= 512 else (128, 64, 256)
            sweep_bns = [bn for bn in bn_order if bn in valid_bns]
            for cand_bm in sweep_bms:
                if cand_bm < min_bm or cand_bm > bm_anchor:
                    continue
                for cand_bn in sweep_bns:
                    if has_partial and cand_bn == 256 and cand_bm >= 64:
                        continue
                    bk1 = pick_bk_for_bm(cand_bm, cand_bn)
                    bk2 = pick_alt_bk(bk1, cand_bm)
                    emit(cand_bm, cand_bn, bk1, False)
                    emit(cand_bm, cand_bn, bk1, True)
                    emit(cand_bm, cand_bn, bk2, False)
                    emit(cand_bm, cand_bn, bk2, True)

        # ------------------------------------------------------------------
        # REGIME 3: Saturated Compute-Bound (eff_m > 32, tiles >= 4 * num_sms)
        # ------------------------------------------------------------------
        else:
            if is_moe and eff_m <= 96.0:
                # MoE experts round up independently (~bm/2 waste each): pair 64 & 32 with wide bn.
                bm_big = 64
                bm_mid = 32
            else:
                bm_big = pad_bm if (pad_bm is not None and pad_bm >= 80) else bm_anchor
                if bm_big > 64:
                    mid_base = min(64, bm_big // 2) if (not is_moe and problem.shape_m <= 128) else 64
                    bm_mid = tighten_bm(mid_base)
                else:
                    bm_mid = bm_big // 2 if bm_big >= 32 else bm_big

            bn_r3_lead = (
                128
                if (has_partial or layer.shape_n <= 512 or k_ratio <= 512) and 128 in valid_bns
                else (256 if 256 in valid_bns else ref_bn)
            )
            # On 64KB-smem GPUs (e.g. SM75), 128x256 often collapses to 1 CTA / 2 stages while
            # 64x256 fits 2 CTAs/SM (2x latency hiding + 2x weight reuse over 128x128 c1).
            prefer_64x256_smem = False
            if (
                device.max_smem_size <= 64 * 1024
                and not has_partial
                and bn_r3_lead == 256
                and bm_big > 64
                and bm_mid == 64
            ):
                cfg_big_256 = self._build_best_branch_config(
                    problem,
                    bm=bm_big,
                    bn=256,
                    bk=pick_bk_for_bm(bm_big, 256),
                    use_sk=False,
                    batch_invariant=batch_invariant,
                    eval_ctx=eval_ctx,
                )
                cfg_mid_256 = self._build_best_branch_config(
                    problem,
                    bm=bm_mid,
                    bn=256,
                    bk=pick_bk_for_bm(bm_mid, 256),
                    use_sk=False,
                    batch_invariant=batch_invariant,
                    eval_ctx=eval_ctx,
                )
                prefer_64x256_smem = (
                    cfg_mid_256 is not None
                    and cfg_mid_256["num_ctas_per_sm"] >= 2
                    and (
                        cfg_big_256 is None
                        or (cfg_big_256["num_ctas_per_sm"] == 1 and cfg_big_256["num_stages"] <= 2)
                    )
                )

            bm_r3_lead = bm_mid if prefer_64x256_smem else bm_big
            lead_tiles_r3 = self._estimate_tiles(problem, bm_r3_lead, bn_r3_lead, eval_ctx=eval_ctx)
            lead_wave_eff_r3 = lead_tiles_r3 / (math.ceil(lead_tiles_r3 / num_sms) * num_sms)
            bk_r3_dp = pick_bk_for_bm(bm_r3_lead, bn_r3_lead)
            bk_r3_sk = pick_sk_bk(bm_r3_lead, bn_r3_lead)
            if is_moe:
                lead_sk_r3 = (
                    not batch_invariant
                    and lead_tiles_r3 < 4 * num_sms
                    and lead_wave_eff_r3 < 0.75
                    and eff_k >= 16 * max(bk_r3_sk, 64 * k_scale)
                )
            else:
                lead_sk_r3 = self._should_lead_dense_stream_k(
                    problem,
                    tiles=lead_tiles_r3,
                    ctas=dp_ctas(bm_r3_lead, bn_r3_lead, bk_r3_dp),
                    bk=bk_r3_sk,
                )
            if lead_sk_r3:
                emit(bm_r3_lead, bn_r3_lead, bk_r3_sk, True)

            if has_partial:
                # Dual-accumulator: bn=256 spills/underperforms at large M; 128 and 64 lead.
                # On A100 (>=164KB smem) int8 large M, bm=64 c=2 (16 warps/SM) hides dequant + dual-accum ALU.
                prefer_mid_int8_a100 = (
                    device.max_smem_size >= 160 * 1024
                    and layer.a_dtype == dtypes.int8
                    and eff_m >= 256.0
                    and bm_mid == 64
                    and bm_big > 64
                )
                if prefer_mid_int8_a100:
                    emit(bm_mid, 128, pick_bk_for_bm(bm_mid, 128), False)
                    emit(bm_big, 128, pick_bk_for_bm(bm_big, 128), False)
                else:
                    emit(bm_big, 128, pick_bk_for_bm(bm_big, 128), False)
                    emit(bm_mid, 128, pick_bk_for_bm(bm_mid, 128), False)
                emit(bm_mid, 64, pick_bk_for_bm(bm_mid, 64), False)
                emit(bm_big, 64, pick_bk_for_bm(bm_big, 64), False)
            elif layer.shape_n <= 512 or k_ratio <= 512:
                # Narrow-N or short-K saturated: high-CTA bn=64 + bn=128 + bn=256.
                emit(bm_big, 128, pick_bk_for_bm(bm_big, 128), False)
                emit(bm_mid, 64, pick_bk_for_bm(bm_mid, 64), False)
                emit(bm_mid, 128, pick_bk_for_bm(bm_mid, 128), False)
                emit(bm_big, 256, pick_bk_for_bm(bm_big, 256), False)
            elif prefer_64x256_smem:
                emit(bm_mid, 256, pick_bk_for_bm(bm_mid, 256), False)
                emit(bm_big, 256, pick_bk_for_bm(bm_big, 256), False)
                emit(bm_big, 128, pick_bk_for_bm(bm_big, 128), False)
                emit(bm_mid, 128, pick_bk_for_bm(bm_mid, 128), False)
            else:
                # Wide-N, long-K, single-accum: max tile area 128x256 / 64x256 / 128x128 / 64x128.
                emit(bm_big, 256, pick_bk_for_bm(bm_big, 256), False)
                emit(bm_mid, 256, pick_bk_for_bm(bm_mid, 256), False)
                emit(bm_big, 128, pick_bk_for_bm(bm_big, 128), False)
                emit(bm_mid, 128, pick_bk_for_bm(bm_mid, 128), False)

            # Slots 5..16: alt bm (128/pad_bm), alt bk, alt warp, bn=64/256 contrasts, and SK if waves < 8.
            if is_moe and eff_m <= 160.0:
                raw_sat_bms: tuple[int | None, ...] = (bm_big, bm_mid, 32, 48, 16, bm_anchor)
            elif is_moe:
                raw_sat_bms = (bm_big, bm_anchor, bm_mid, 32, 96, 48)
            else:
                raw_sat_bms = (bm_big, bm_anchor, bm_mid, pad_bm, 96, 64)
            sat_bms = list(dict.fromkeys(b for b in raw_sat_bms if b is not None and min_bm <= b <= 128))
            sat_bns = tuple(bn for bn in ((128, 64) if has_partial else (256, 128, 64)) if bn in valid_bns)
            for cand_bn in sat_bns:
                for cand_bm in sat_bms[:4]:
                    bk1 = pick_bk_for_bm(cand_bm, cand_bn)
                    bk2 = pick_alt_bk(bk1, cand_bm)
                    emit(cand_bm, cand_bn, bk1, False)
                    emit(cand_bm, cand_bn, bk2, False)
            if ref_tiles < 8 * num_sms:
                for cand_bn in sat_bns:
                    emit(bm_big, cand_bn, pick_bk_for_bm(bm_big, cand_bn), True)
                    emit(bm_mid, cand_bn, pick_bk_for_bm(bm_mid, cand_bn), True)
            for cand_bn in sat_bns:
                for cand_bm in sat_bms[:4]:
                    emit(cand_bm, cand_bn, pick_bk_for_bm(cand_bm, cand_bn), False, alt_warp=True)

        if not selected:
            return
        yield from self._finalize_proposed_configs(problem, selected[:max_cands])

    def propose(self, problem: TuningProblem) -> Iterator[dict[str, Any]]:
        if not self.is_applicable(problem):
            return
        yield from self._propose_candidates(problem, batch_invariant=problem.use_batch_invariant)

    def refine(
        self, problem: TuningProblem, config: dict[str, Any], *, level: int = 1
    ) -> Iterator[dict[str, Any]]:
        if level <= 0 or not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        block_m, block_n, block_k = config["block_shape"]
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        m_tiles = math.ceil(problem.shape_m / block_m)
        n_tiles = math.ceil(shape_n / block_n)
        k_iters = math.ceil(shape_k / block_k)
        seen = {self._config_key(config)}

        def validate(candidate: dict[str, Any]) -> dict[str, Any] | None:
            key = self._config_key(candidate)
            if key in seen or not self._fits_tuning_resources(problem, candidate):
                return None
            seen.add(key)
            return candidate

        is_moe = self._is_moe(problem)
        max_dp_ctas = 4 if is_moe else max(2, self._max_useful_dp_ctas(problem, config))
        stage_cap = (
            8
            if level >= 2
            else max(self._stage_cap(problem, config["num_ctas_per_sm"], block_n), config["num_stages"])
        )
        yield from self._refine_sk_and_stages(
            problem,
            config,
            level=level,
            validate=validate,
            max_dp_ctas=max_dp_ctas,
            stage_cap=stage_cap,
            k_iters=k_iters,
            moe_stage_deltas=(-1,),
        )

        wm, wn, wk = config["warp_shape"]
        math_warps = (block_m // wm) * (block_n // wn) * (block_k // wk)
        accum_div, _, non_accum_regs = self._get_register_budget(problem)
        has_partial = self._has_partial_accum(problem)
        needed_regs = ((wm * wn) // accum_div) * (2 if has_partial else 1) + non_accum_regs
        max_cta = 2 if block_m > 64 else 4
        if not is_moe and not config["use_stream_k"]:
            max_cta = min(max_cta, max_dp_ctas)
        total_tiles = m_tiles * n_tiles
        for delta in (1, -1):
            next_cta = config["num_ctas_per_sm"] + delta
            if 1 <= next_cta <= max_cta:
                if delta > 0 and next_cta >= 2:
                    avail_regs = min(
                        255, (device.max_registers_per_sm // (math_warps * next_cta * 32)) // 8 * 8
                    )
                    if needed_regs >= avail_regs:
                        continue
                next_sk = config["use_stream_k"]
                if not is_moe and next_sk and total_tiles % max(1, device.num_sms * next_cta) == 0:
                    next_sk = False
                stage_candidates = (
                    range(config["num_stages"], 1, -1) if delta > 0 else (config["num_stages"],)
                )
                for next_stages in stage_candidates:
                    if next_cta >= 3 and block_m >= 64 and next_stages <= 2:
                        continue
                    cta_cfg = validate(
                        self._apply_schedule(
                            problem,
                            config | {"num_ctas_per_sm": next_cta, "num_stages": next_stages},
                            next_sk,
                        )
                    )
                    if cta_cfg is not None:
                        yield cta_cfg
                        break

        cur_warp = tuple(config["warp_shape"])
        alt_warps = [
            ws
            for ws in self._construct_warps(
                problem, bm=block_m, bn=block_n, bk=block_k, batch_invariant=problem.use_batch_invariant
            )
            if ws != cur_warp
        ]
        for ws in alt_warps[: (len(alt_warps) if level >= 2 else 1)]:
            warp_cfg = validate(
                self._apply_schedule(problem, config | {"warp_shape": ws}, config["use_stream_k"])
            )
            if warp_cfg is not None:
                yield warp_cfg

        if level >= 2:
            cur_stages = config["num_stages"]
            for unroll in (1, 2, cur_stages):
                if unroll <= cur_stages:
                    unroll_cfg = validate(
                        config | {"producer_stage_unroll": unroll, "consumer_stage_unroll": unroll}
                    )
                    if unroll_cfg is not None:
                        yield unroll_cfg

        yield from self._refine_evict_and_raster(
            problem,
            config,
            level=level,
            validate=validate,
            m_tiles=m_tiles,
            n_tiles=n_tiles,
            allow_moe_evict=True,
            allow_dense_raster_one=False,
        )


class Sm75MmaStrategy(Sm75Sm8xMmaStrategy):
    name: ClassVar[str] = "sm75_mma"
    architectures: ClassVar[tuple[int, ...]] = (75,)


class Sm8xMmaStrategy(Sm75Sm8xMmaStrategy):
    name: ClassVar[str] = "sm8x_mma"
    architectures: ClassVar[tuple[int, ...]] = (80, 86, 87, 89)
