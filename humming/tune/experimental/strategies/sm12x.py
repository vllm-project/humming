import math
from collections.abc import Iterator
from typing import Any, ClassVar

from humming import dtypes
from humming.config import GemmType
from humming.config.mma import get_mxmma_scale_config, supports_undocumented_fp_dtypes
from humming.tune.candidate import TuningProblem
from humming.tune.experimental.strategies.base import BaseMmaStrategy, _ProblemEvalContext
from humming.utils.math import round_up

_SM12X_CLEAN_M_STEPS = (8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160)
_SM12X_MOE_LARGE_M_STEPS = (8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256)


class Sm12xMmaStrategy(BaseMmaStrategy):
    """Dense MMA / MXMMA strategy for Blackwell GeForce/Workstation SM120/121."""

    name: ClassVar[str] = "sm12x_mma"
    architectures: ClassVar[tuple[int, ...]] = (120, 121)
    evict_l2_ratio: ClassVar[float] = 0.20

    @staticmethod
    def _has_supported_dtypes_and_scales(problem: TuningProblem) -> bool:
        layer = problem.layer_config
        if layer.use_packed_k_layout:
            return False

        a_dtype, b_dtype = layer.a_dtype, layer.b_dtype
        is_a16 = a_dtype in (dtypes.float16, dtypes.bfloat16) and b_dtype.num_bits < 16
        if is_a16:
            if layer.is_group_input_scale:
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

        if a_dtype.num_bits not in (4, 8) or b_dtype.num_bits > a_dtype.num_bits:
            return False
        if layer.has_zero_point and layer.is_fp_zero_point:
            return False
        if layer.mxmma_supported:
            has_undoc_fp = dtypes.float8e3m4 in (a_dtype, b_dtype) or dtypes.float4e0m3 in (a_dtype, b_dtype)
            if has_undoc_fp and not supports_undocumented_fp_dtypes(problem.device.sm_version):
                return False
            if b_dtype.num_bits == 8 and a_dtype.is_floating_point_type and b_dtype.is_integer_type:
                return False
            if dtypes.float4e0m3 in (a_dtype, b_dtype):
                scale_vectors, _ = get_mxmma_scale_config(layer)
                if scale_vectors != 4:
                    return False
            return True

        supported_non_mx_a = (dtypes.int8, dtypes.int4, dtypes.float8e4m3, dtypes.float8e5m2)
        if a_dtype not in supported_non_mx_a:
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

    @classmethod
    def _has_supported_accum(cls, problem: TuningProblem) -> bool:
        if not problem.use_f16_accum:
            return True
        if problem.layer_config.use_block_scaled_mma:
            return False
        return cls._has_supported_f16_accum(problem)

    @classmethod
    def _min_warp_k(cls, problem: TuningProblem, *, use_warp_spec: bool) -> int:
        layer = problem.layer_config
        base = 32 * cls._k_scale(problem)
        is_plain_mxfp8 = (
            not use_warp_spec
            and layer.mxmma_supported
            and layer.is_group_input_scale
            and layer.a_dtype.num_bits == 8
        )
        if is_plain_mxfp8:
            group_word_k = 4 * layer.input_scale_group_size
            if layer.shape_k >= group_word_k and layer.shape_k % group_word_k == 0:
                return max(base, group_word_k)
        return base

    @staticmethod
    def _mma_type_str(problem: TuningProblem) -> str:
        return "mxmma" if problem.layer_config.mxmma_supported else "mma"

    def _disallows_stream_k(self, problem: TuningProblem, config: dict[str, Any]) -> bool:
        mma_type = self._normalize_mma_type(config.get("mma_type", "mma"))
        return problem.use_batch_invariant or (mma_type == "mxmma" and problem.layer_config.has_zero_point)

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_supported_device_match(problem)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
        )

    def _fits_config(self, problem: TuningProblem, config: dict[str, Any]) -> bool:
        layer = problem.layer_config
        block, warp = config["block_shape"], config["warp_shape"]
        if problem.use_batch_invariant:
            if config.get("use_stream_k", False) or warp[2] != block[2]:
                return False
            if not self._is_bi_partial_accum_depth_valid(problem, block[2]):
                return False
        if any(b % w != 0 for b, w in zip(block, warp, strict=True)):
            return False
        if layer.shape_n % 64 != 0:
            return False
        if not self._is_depth_aligned_to_scales(problem, block[2]):
            return False
        if layer.a_dtype.num_bits == 16 and warp[1] < 32:
            return False
        if layer.a_dtype.num_bits < 16:
            min_warp_m = self._min_block_m(problem)
            min_warp_k = 32 * self._k_scale(problem)
            has_valid_warp_m = warp[0] >= min_warp_m and warp[0] % min_warp_m == 0
            has_valid_warp_nk = 16 <= warp[1] <= 64 and warp[2] >= min_warp_k
            if not (has_valid_warp_m and has_valid_warp_nk):
                return False
        if self._uses_forbidden_indexed_tma(problem, config):
            return False
        if problem.gemm_type != GemmType.DENSE and block[0] + 4 > 256 and config.get("use_tma_as", False):
            return False
        accum_div = 64 if problem.use_f16_accum else 32
        accum_regs = ((warp[0] * warp[1]) // accum_div) * (2 if self._has_partial_accum(problem) else 1)
        if accum_regs > 128 or (accum_regs >= 128 and config["num_ctas_per_sm"] >= 2):
            return False
        if (
            config.get("use_warp_spec", False)
            and layer.use_block_scaled_mma
            and layer.a_dtype.num_bits == 8
            and block[0] >= 128
            and block[1] >= 256
            and accum_regs >= 128
        ):
            return False
        return self._fits_tuning_resources(problem, config)

    def _stage_unroll_for_config(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        num_stages: int,
        use_stream_k: bool,
    ) -> tuple[int, int]:
        del use_stream_k
        if config.get("use_warp_spec", False):
            raw_mma = config["mma_type"]
            mma_type = raw_mma.value if hasattr(raw_mma, "value") else str(raw_mma)
            if mma_type == "mxmma":
                bm = config["block_shape"][0]
                wm, wn, _ = config["warp_shape"]
                accum_div = 64 if problem.use_f16_accum else 32
                if (wm * wn) // accum_div > 64 or (bm >= 96 and num_stages >= 7):
                    return (1, 1)
                consumer_unroll = min(num_stages, 2) if self._is_moe(problem) else num_stages
                return (1, consumer_unroll)
            return (1, 1)

        layer = problem.layer_config
        bm = config["block_shape"][0]
        _, warp_n, warp_k = config["warp_shape"]
        ctas = config.get("num_ctas_per_sm", 1)
        is_plain_mxfp8 = layer.mxmma_supported and layer.is_group_input_scale and layer.a_dtype.num_bits == 8
        should_cap_unroll = is_plain_mxfp8 and (warp_k == 64 or warp_n == 64)
        max_unroll_bm = 16 if self._has_partial_accum(problem) else 32
        use_full_unroll = (
            not self._is_moe(problem) and bm <= max_unroll_bm and ctas == 1 and not should_cap_unroll
        )
        unroll = num_stages if use_full_unroll else 1
        return (unroll, unroll)

    def _make_tile(
        self,
        problem: TuningProblem,
        *,
        mode: str,
        bm: int,
        bn: int,
        bk: int,
        wm: int,
        wn: int,
        wk: int,
        ctas: int,
        tile_cache: dict[tuple, dict[str, Any] | None],
    ) -> dict[str, Any] | None:
        cache_key = (mode, bm, bn, bk, wm, wn, wk, ctas)
        if cache_key in tile_cache:
            return tile_cache[cache_key]

        layer = problem.layer_config
        if layer.shape_n % 64 != 0:
            tile_cache[cache_key] = None
            return None
        if bm % wm != 0 or bn % wn != 0 or bk % wk != 0:
            tile_cache[cache_key] = None
            return None
        if problem.use_batch_invariant and (
            wk != bk or not self._is_bi_partial_accum_depth_valid(problem, bk)
        ):
            tile_cache[cache_key] = None
            return None

        use_warp_spec = mode == "warp_spec"
        use_tma = mode in ("tma", "warp_spec")
        math_warps = (bm // wm) * (bn // wn) * (bk // wk)
        allow_16_warps = not use_warp_spec and self._is_moe(problem) and layer.a_dtype == dtypes.int4
        allow_2_warps = not use_warp_spec and bm == 8 and bn == 64 and problem.use_batch_invariant
        if allow_16_warps:
            valid_math_warps: tuple[int, ...] = (4, 8, 16)
        elif allow_2_warps:
            valid_math_warps = (2, 4, 8)
        else:
            valid_math_warps = (4, 8)
        if math_warps not in valid_math_warps or (use_warp_spec and wk != bk):
            tile_cache[cache_key] = None
            return None

        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(8, k_iters))
        mma_type = self._mma_type_str(problem)
        is_a16 = layer.a_dtype.num_bits == 16

        is_moe = self._is_moe(problem)
        is_indexed = problem.gemm_type == GemmType.INDEXED
        use_tma_c = False if (is_moe or is_indexed) else (use_tma and bm >= 32)
        default_chunk_rows = 32 if (use_warp_spec and not is_a16 and bm >= 64 and bn >= 128) else 0
        if not use_warp_spec:
            reuse_order: tuple[str, ...] = ("all_stages",)
        else:
            reuse_order = ("none", "last_stage", "all_stages")

        extra_fields: dict[str, Any] = {}
        if use_warp_spec:
            extra_fields["producer_registers"] = 24 if (ctas >= 2 and math_warps >= 8) else 40
        if use_tma and is_indexed:
            extra_fields["use_tma_a"] = False
        if use_tma and layer.is_group_input_scale:
            extra_fields["use_tma_as"] = self._can_use_tma_as(problem, bm)

        for num_stages in range(top_stages, 1, -1):
            for reuse in reuse_order:
                candidate = {
                    "mma_type": mma_type,
                    "block_shape": (bm, bn, bk),
                    "warp_shape": (wm, wn, wk),
                    "num_ctas_per_sm": ctas,
                    "num_stages": num_stages,
                    "output_chunk_rows": default_chunk_rows,
                    "evict_weights_first": False,
                    "raster_group_m": 1,
                    "use_tma": use_tma,
                    "use_tma_c": use_tma_c,
                    "use_warp_spec": use_warp_spec,
                    "smem_reuse_mode": reuse,
                } | extra_fields
                producer_unroll, consumer_unroll = self._stage_unroll_for_config(
                    problem, candidate, num_stages=num_stages, use_stream_k=False
                )
                candidate["producer_stage_unroll"] = producer_unroll
                candidate["consumer_stage_unroll"] = consumer_unroll
                if self._fits_config(problem, candidate):
                    template = candidate | {"raster_group_m": None}
                    tile_cache[cache_key] = template
                    return template
        tile_cache[cache_key] = None
        return None

    def _iter_plain_warps(
        self, problem: TuningProblem, bm: int, bn: int, bk: int, min_wk: int
    ) -> list[tuple[int, int, int]]:
        is_batch_invariant = problem.use_batch_invariant
        min_bm = self._min_block_m(problem)
        half_k = bk // 2
        can_split_k = not is_batch_invariant and half_k >= min_wk
        warps: list[tuple[int, int, int]] = []
        if bn == 256:
            if bm >= 128 and bm % (2 * min_bm) == 0:
                warps.append((bm // 2, 64, bk))
                if self._is_moe(problem) and bm == 128:
                    warps.append((128, 32, bk))
            else:
                warps.append((bm, 32, bk))
                warps.append((bm, 64, bk))
        elif bn == 128:
            if bm == 256 and bm % (4 * min_bm) == 0:
                warps.append((64, 64, bk))
            wm = (bm // 2) if (bm >= 128 and bm % (2 * min_bm) == 0) else bm
            warps.append((wm, 32, bk))
            if bm <= 96:
                warps.append((bm, 16, bk))
            if can_split_k and bm <= 32:
                warps.append((bm, 64, half_k))
                warps.append((bm, 32, half_k))
                if bk >= 4 * min_wk:
                    warps.append((bm, 64, bk // 4))
        else:  # bn == 64
            if bm >= 128 and bm % (2 * min_bm) == 0:
                warps.extend([(bm // 2, 32, bk), (bm // 2, 16, bk)])
            else:
                warps.append((bm, 16, bk))
                if bm >= 2 * min_bm and bm % (2 * min_bm) == 0:
                    warps.append((bm // 2, 32, bk))
                warps.append((bm, 32, bk))
                if can_split_k:
                    warps.append((bm, 32, half_k))
                    if bm <= 32:
                        if bk >= 4 * min_wk:
                            warps.append((bm, 32, bk // 4))
                        warps.append((bm, 16, half_k))
                        is_moe_i4_wide_k = (
                            self._is_moe(problem)
                            and problem.layer_config.a_dtype == dtypes.int4
                            and bk >= 4 * min_wk
                        )
                        if is_moe_i4_wide_k:
                            warps.append((bm, 16, min_wk))
        return list(dict.fromkeys(warps))

    def _iter_ws_warps(self, problem: TuningProblem, bm: int, bn: int, bk: int) -> list[tuple[int, int, int]]:
        min_bm = self._min_block_m(problem)
        # Keep M-split warps 16-row aligned when bm >= 32 (avoids slow wm=56 on bm=112)
        # and cap single-warp M at 128 (avoids wm=208/240 register pressure / wn=16 collapse).
        m_split_align = max(min_bm, 16) if bm >= 32 else min_bm
        can_split_m = bm % (2 * m_split_align) == 0
        warps: list[tuple[int, int, int]] = []
        if bn == 256:
            if bm >= 128 and can_split_m:
                if problem.layer_config.b_dtype.num_bits < problem.layer_config.a_dtype.num_bits:
                    warps.extend([(bm, 32, bk), (bm // 2, 64, bk)])
                else:
                    warps.extend([(bm // 2, 64, bk), (bm, 32, bk)])
            else:
                warps.extend([(bm, 32, bk), (bm, 64, bk)])
        elif bn == 128:
            if bm >= 128 and can_split_m:
                warps.extend([(bm // 2, 32, bk), (bm // 2, 64, bk)])
                if bm == 128:
                    warps.extend([(128, 16, bk), (128, 32, bk)])
            else:
                if bm >= 64 and can_split_m:
                    warps.append((bm // 2, 32, bk))
                warps.extend([(bm, 32, bk), (bm, 16, bk)])
        else:  # bn == 64
            if bm >= 128 and can_split_m:
                warps.extend([(bm // 2, 32, bk), (bm // 2, 16, bk)])
            else:
                warps.append((bm, 16, bk))
                if bm >= 2 * m_split_align and can_split_m:
                    warps.append((bm // 2, 32, bk))
        return [w for w in dict.fromkeys(warps) if w[0] <= 128]

    def _build_best_branch_config(
        self,
        problem: TuningProblem,
        *,
        mode: str,
        bm: int,
        bn: int,
        bk: int,
        use_sk: bool,
        eval_ctx: _ProblemEvalContext,
        alt_warp: bool = False,
    ) -> dict[str, Any] | None:
        """Build the best (warp_shape, ctas, stages) for a fixed (mode, bm, bn, bk, sk)."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        num_sms = device.num_sms
        is_moe = self._is_moe(problem)
        use_ws = mode == "warp_spec"
        has_partial = self._has_partial_accum(problem)
        eff_k = layer.shape_k - layer.pad_shape_k
        k_iters = max(1, math.ceil(eff_k / bk))
        tiles = self._estimate_tiles(problem, bm, bn, eval_ctx=eval_ctx)
        mma_type = self._mma_type_str(problem)
        tile_cache = eval_ctx.layer.tile_cache

        if use_ws:
            min_ws_bm = 8 if (is_moe and layer.a_dtype == dtypes.int4) else 16
            if bm < min_ws_bm:
                return None

        min_wk = self._min_warp_k(problem, use_warp_spec=use_ws)
        if bk < min_wk:
            return None

        if problem.use_batch_invariant:
            use_sk = False
        if use_sk:
            if self._disallows_stream_k(problem, {"mma_type": mma_type}):
                return None
            if k_iters < 4:
                return None
            if is_moe:
                if k_iters < 6:
                    return None
            else:
                if bm == 8 and problem.shape_m > 8:
                    return None
                if bm >= 64 and tiles >= num_sms // 2 and k_iters < 8:
                    return None
                if tiles >= num_sms and tiles % num_sms == 0:
                    return None
                if tiles >= num_sms and k_iters < 16:
                    return None

        warps = (
            self._iter_ws_warps(problem, bm, bn, bk)
            if use_ws
            else self._iter_plain_warps(problem, bm, bn, bk, min_wk)
        )
        if not warps:
            return None
        if alt_warp:
            if len(warps) < 2:
                return None
            warps = warps[1:]

        if use_ws:
            cta_opts: tuple[int, ...] = (1, 2) if (bm <= 128 and (bn <= 128 or bm <= 64)) else (1,)
        elif is_moe:
            if bm <= 32:
                cta_opts = (2, 1, 3, 4)
            elif bm <= 48 and bn <= 128:
                cta_opts = (2, 1, 3)
            elif bm <= 96 or bn <= 128:
                cta_opts = (2, 1)
            else:
                cta_opts = (1,)
        elif bm <= 32 and bn == 64:
            cta_opts = (2, 1, 4)
        elif bm <= 96 or bn <= 128:
            cta_opts = (2, 1)
        else:
            cta_opts = (1,)

        max_dp_ctas = 4 if is_moe else max(1, math.ceil(tiles / num_sms))
        max_multi_cta_spill = 8 if is_moe else 0
        min_good_stages = min(3, k_iters)
        best_key: tuple | None = None
        best_cfg: dict[str, Any] | None = None

        for warp_idx, (wm, wn, wk) in enumerate(warps):
            if bm % wm != 0 or bn % wn != 0 or bk % wk != 0:
                continue
            math_warps = (bm // wm) * (bn // wn) * (bk // wk)
            for ctas in cta_opts:
                if not use_sk and ctas > max_dp_ctas:
                    continue
                if use_sk and ctas >= 2 and tiles * k_iters < num_sms * ctas:
                    continue
                tile = self._make_tile(
                    problem,
                    mode=mode,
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
                ts = eval_ctx.get_tile_static(tile, cache_id=True)
                spill = ts.spill_partial if has_partial else ts.spill_no_partial
                if ctas >= 2 and spill > max_multi_cta_spill:
                    continue
                stages = tile["num_stages"]
                if ctas >= 3 and bm >= 64 and stages <= 2:
                    continue

                active_ctas = ctas if use_sk else min(ctas, max_dp_ctas)
                total_warps = math_warps * active_ctas
                good_stages = int(stages >= min_good_stages)
                occ_tier = 2 if total_warps >= 8 else (1 if total_warps >= 4 else 0)
                if use_ws:
                    # Warp-specialized kernels strongly favor 1 CTA/SM with deep pipelines;
                    # only prefer 2 CTAs when math_warps < 8 and pipeline stays >= min(4, k_iters).
                    deep_ws_stages = stages >= min(4, k_iters)
                    prefer_ctas = (
                        int(active_ctas == 1) if math_warps >= 8 else int(active_ctas >= 2 and deep_ws_stages)
                    )
                else:
                    prefer_ctas = int(
                        active_ctas >= 2
                        and math_warps < 8
                        and good_stages
                        and (not use_sk or tiles >= num_sms)
                    )
                low_sk_ctas = -ctas if (not is_moe and use_sk and tiles < num_sms) else 0
                rank_key = (
                    good_stages,
                    int(spill == 0),
                    low_sk_ctas,
                    occ_tier,
                    prefer_ctas,
                    -warp_idx,
                    stages,
                )
                if best_key is None or rank_key > best_key:
                    best_key = rank_key
                    sched_tile = tile
                    if use_ws and use_sk and tile.get("smem_reuse_mode") == "none":
                        accum_div = 64 if problem.use_f16_accum else 32
                        accum_regs = ((wm * wn) // accum_div) * (2 if has_partial else 1)
                        if accum_regs >= 64:
                            ls_tile = tile | {"smem_reuse_mode": "last_stage", "raster_group_m": 1}
                            if self._fits_config(problem, ls_tile):
                                sched_tile = tile | {"smem_reuse_mode": "last_stage"}
                    best_cfg = self._apply_schedule(problem, sched_tile, use_sk)

        return best_cfg

    def propose(self, problem: TuningProblem) -> Iterator[dict[str, Any]]:
        if not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        num_sms = device.num_sms
        is_moe = self._is_moe(problem)
        is_bw_starved = self._is_bw_starved(device)
        is_a16 = layer.a_dtype.num_bits == 16
        b_bits = layer.b_dtype.num_bits
        is_mxmma = layer.mxmma_supported
        has_partial = self._has_partial_accum(problem)
        k_scale = self._k_scale(problem)
        eff_k = layer.shape_k - layer.pad_shape_k
        k_ratio = eff_k / k_scale
        min_bm = self._min_block_m(problem)
        eff_m = self._moe_tpe(problem) if is_moe else float(problem.shape_m)
        scale_group = max(layer.input_scale_group_size, layer.weight_scale_group_size)

        valid_bns = self._valid_block_ns(problem)
        base_k = 32 * k_scale
        raw_bks = [base_k, 2 * base_k, 4 * base_k]
        if 8 * base_k <= 512 and layer.shape_k >= 4 * (8 * base_k) and (is_moe or is_a16):
            raw_bks.append(8 * base_k)
        valid_bks = [
            bk
            for bk in raw_bks
            if self._is_depth_aligned_to_scales(problem, bk)
            and (
                not (problem.use_batch_invariant and has_partial)
                or self._is_bi_partial_accum_depth_valid(problem, bk)
            )
        ]
        if not valid_bns or not valid_bks:
            return

        allow_large_m_mxmma = is_mxmma and not is_moe and eff_m >= 96
        clean_steps = _SM12X_MOE_LARGE_M_STEPS if allow_large_m_mxmma else _SM12X_CLEAN_M_STEPS

        def max_bm_for_bn(bn: int) -> int:
            if allow_large_m_mxmma:
                return 256 if bn <= 128 else 128
            return 128

        def tighten_bm(bm_base: int, bn: int = 128) -> int:
            cap_bm = max_bm_for_bn(bn)
            if is_moe:
                return max(min_bm, min(cap_bm, bm_base))
            bm_clamped = min(cap_bm, bm_base)
            m_tiles = max(1, math.ceil(problem.shape_m / bm_clamped))
            min_needed = math.ceil(problem.shape_m / m_tiles)
            for step_bm in clean_steps:
                if min_bm <= step_bm <= cap_bm and step_bm >= min_needed and step_bm % min_bm == 0:
                    if step_bm > 128 and step_bm % 32 != 0:
                        continue
                    return step_bm
            return cap_bm

        target_m = int(math.ceil(eff_m)) if is_moe else problem.shape_m
        if is_moe:
            if target_m <= 128:
                step = 16 if (target_m >= 16 or min_bm >= 16) else 8
                bm_anchor = min(128, max(min_bm, round_up(target_m, step)))
            else:
                bm_anchor = 128
        else:
            bm_anchor = tighten_bm(128, 128)

        eval_ctx = self._make_eval_context(problem)
        selected: list[dict[str, Any]] = []
        seen_keys: set[tuple] = set()
        max_cands = self.max_candidates

        def emit(
            mode: str,
            bm: int,
            bn: int,
            bk: int,
            use_sk: bool,
            *,
            alt_warp: bool = False,
        ) -> bool:
            if len(selected) >= max_cands:
                return False
            if bm < min_bm or bm > max_bm_for_bn(bn) or bn not in valid_bns or bk not in valid_bks:
                return False
            cfg = self._build_best_branch_config(
                problem,
                mode=mode,
                bm=bm,
                bn=bn,
                bk=bk,
                use_sk=use_sk,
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

        fit_cache: dict[tuple[str, int, int], bool] = {}

        def can_build(mode: str, bm: int, bn: int) -> bool:
            key = (mode, bm, bn)
            cached = fit_cache.get(key)
            if cached is not None:
                return cached
            if bm < min_bm or bm > max_bm_for_bn(bn) or bn not in valid_bns:
                fit_cache[key] = False
                return False
            min_wk = self._min_warp_k(problem, use_warp_spec=(mode == "warp_spec"))
            mode_bks = [bk for bk in valid_bks if bk >= min_wk]
            if not mode_bks:
                fit_cache[key] = False
                return False
            cfg = self._build_best_branch_config(
                problem, mode=mode, bm=bm, bn=bn, bk=mode_bks[0], use_sk=False, eval_ctx=eval_ctx
            )
            ok = cfg is not None
            fit_cache[key] = ok
            return ok

        def pick_bk(mode: str, bm: int, bn: int = 128, *, use_sk: bool = False) -> int:
            bn_check = bn if bn in valid_bns else valid_bns[0]
            use_ws = mode == "warp_spec"
            min_wk = self._min_warp_k(problem, use_warp_spec=use_ws)
            mode_bks = [bk for bk in valid_bks if bk >= min_wk]
            if not mode_bks:
                return valid_bks[0]

            if bm <= 32:
                cap_a16 = 256
            elif bm <= 64 and not has_partial:
                cap_a16 = 128
            elif b_bits <= 4 and not has_partial:
                cap_a16 = 128
            else:
                cap_a16 = 64
            if is_moe and bm <= 48 and not is_mxmma and 8 * base_k in mode_bks:
                cap_a16 = max(cap_a16, 256)

            cands = [bk for bk in mode_bks if bk <= cap_a16 * k_scale]
            if not cands:
                cands = [mode_bks[0]]

            tiles = self._estimate_tiles(problem, bm, bn_check, eval_ctx=eval_ctx)
            if use_sk:
                min_work = (
                    (num_sms // 2)
                    if (bm <= 16 and k_ratio >= 4096)
                    else (num_sms if bm <= 16 else 2 * num_sms)
                )
                sk_cands = [bk for bk in cands if tiles * math.ceil(eff_k / bk) >= min_work]
                if not sk_cands:
                    return cands[0]
                cands = sk_cands

            if len(cands) == 1:
                return cands[0]

            base_bk = cands[0]
            probe_sk = use_sk
            base_cfg = self._build_best_branch_config(
                problem, mode=mode, bm=bm, bn=bn_check, bk=base_bk, use_sk=probe_sk, eval_ctx=eval_ctx
            )
            if base_cfg is None and use_sk:
                probe_sk = False
                base_cfg = self._build_best_branch_config(
                    problem, mode=mode, bm=bm, bn=bn_check, bk=base_bk, use_sk=False, eval_ctx=eval_ctx
                )
            base_ctas = base_cfg["num_ctas_per_sm"] if base_cfg is not None else 1
            base_stages = base_cfg["num_stages"] if base_cfg is not None else 2
            max_useful_ctas = (
                base_ctas
                if (probe_sk and eff_k >= 16 * max(base_bk, 2 * base_k))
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
            need_multi_cta = (
                not use_ws
                and (
                    bm >= 48 or (probe_sk and eff_k >= 16 * max(base_bk, 2 * base_k)) or tiles >= 2 * num_sms
                )
                and eff_base_ctas >= 2
                and base_stages >= 3
            )
            min_iters = 2 if (bm >= 48 and eff_k <= 2 * cands[-1]) else (4 if bm >= 48 else 3)

            for bk in reversed(cands[1:]):
                k_iters = math.ceil(eff_k / bk)
                if k_iters < min_iters:
                    continue
                k_pad = (k_iters * bk) / max(1, eff_k)
                if eff_k % bk != 0 and k_pad > (1.10 if bm >= 48 else 1.20):
                    continue
                cfg = self._build_best_branch_config(
                    problem, mode=mode, bm=bm, bn=bn_check, bk=bk, use_sk=probe_sk, eval_ctx=eval_ctx
                )
                if cfg is None:
                    continue
                # Large-tile low-bit WS (bm>=96, bn=256, b_bits<=4, 4x base_k) has high
                # arithmetic intensity (~175 FLOPs/B) so 2-stage double buffering hides
                # latency while avoiding 3-stage unroll register spills (STACK:0 vs 160).
                allow_two_stage_wide = (
                    use_ws
                    and bm >= 96
                    and bn_check == 256
                    and b_bits <= 4
                    and not has_partial
                    and bk >= 4 * base_k
                )
                min_req_stages = min(2 if allow_two_stage_wide else 3, k_iters)
                if cfg["num_stages"] < min_req_stages:
                    continue
                if not allow_two_stage_wide and base_stages >= 4 and k_iters >= 4 and cfg["num_stages"] < 3:
                    continue
                if not allow_two_stage_wide and base_stages >= 4 and k_iters <= 3 and cfg["num_stages"] < 4:
                    continue
                # On BW-starved GPUs with 8-bit weights, collapsing a >=4-stage pipeline
                # down to <4 stages fails to hide memory latency; keep base_bk instead.
                if (
                    is_bw_starved
                    and b_bits >= 8
                    and k_iters >= 4
                    and base_stages >= 4
                    and cfg["num_stages"] < 4
                ):
                    continue
                # On BW-starved GPUs, never jump to 4x base_bk if it collapses a deep
                # >=5-stage pipeline down to <5 stages; prefer 2x base_bk instead.
                if (
                    not allow_two_stage_wide
                    and is_bw_starved
                    and bk >= 4 * base_bk
                    and k_iters >= 4
                    and base_stages >= 5
                    and cfg["num_stages"] < 5
                ):
                    continue
                ctas = cfg["num_ctas_per_sm"]
                eff_ctas = min(ctas, max_useful_ctas)
                # Never sacrifice CTA residency just to double bk down to a 2-stage K-loop.
                if k_iters == 2 and eff_ctas < eff_base_ctas:
                    continue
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
                if scale_group > 0 and bk < scale_group and base_bk >= scale_group:
                    continue
                return bk
            return base_bk

        def pick_alt_bk(mode: str, bk_cur: int, bm: int) -> int:
            min_wk = self._min_warp_k(problem, use_warp_spec=(mode == "warp_spec"))
            cap = 256 if (bm <= 16 and eff_m <= 32.0) else (128 if bm <= 64 else 64)
            others = [bk for bk in valid_bks if bk != bk_cur and min_wk <= bk <= cap * k_scale]
            if not others:
                return bk_cur
            others.sort(key=lambda bk: (abs(bk - bk_cur), bk))
            return others[0]

        def pick_pad_bm(bn: int = 128) -> int | None:
            if is_moe or problem.shape_m <= 128:
                return None
            shape_m = problem.shape_m
            cap_bm = max_bm_for_bn(bn)
            best_pow2_pad = min(math.ceil(shape_m / 128) * 128, math.ceil(shape_m / 64) * 64)
            if cap_bm >= 256:
                best_pow2_pad = min(best_pow2_pad, math.ceil(shape_m / 256) * 256)
            best_cand: int | None = None
            best_pad = best_pow2_pad
            cand_list = (224, 192, 160, 112, 96, 80, 48) if cap_bm >= 256 else (112, 96, 80, 48)
            for cand_bm in cand_list:
                if cand_bm < min_bm or cand_bm > cap_bm:
                    continue
                cand_pad = math.ceil(shape_m / cand_bm) * cand_bm
                if cand_pad <= best_pow2_pad * 0.95 and cand_pad < best_pad:
                    best_pad = cand_pad
                    best_cand = cand_bm
            return best_cand

        def emit_auto(mode: str, bm: int, bn: int, use_sk: bool = False, *, alt_warp: bool = False) -> bool:
            return emit(mode, bm, bn, pick_bk(mode, bm, bn, use_sk=use_sk), use_sk, alt_warp=alt_warp)

        def emit_alt_bk(mode: str, bm: int, bn: int, use_sk: bool = False) -> bool:
            bk_cur = pick_bk(mode, bm, bn, use_sk=use_sk)
            return emit(mode, bm, bn, pick_alt_bk(mode, bk_cur, bm), use_sk)

        non_ws_primary = "tma" if (is_moe or is_mxmma) else "plain"
        non_ws_secondary = "plain" if (is_moe or is_mxmma) else "tma"

        n_tiles_64 = layer.shape_n // 64
        is_narrow_n = n_tiles_64 <= max(4, num_sms // 24)
        is_moderate_narrow_n = n_tiles_64 <= max(8, num_sms // 12)

        ref_bn = 128 if 128 in valid_bns else valid_bns[0]
        ref_tiles = self._estimate_tiles(problem, bm_anchor, ref_bn, eval_ctx=eval_ctx)

        def dp_ctas(mode: str, bm: int, bn: int) -> int:
            bk = pick_bk(mode, bm, bn, use_sk=False)
            cfg = self._build_best_branch_config(
                problem, mode=mode, bm=bm, bn=bn, bk=bk, use_sk=False, eval_ctx=eval_ctx
            )
            return cfg["num_ctas_per_sm"] if cfg is not None else 1

        # ------------------------------------------------------------------
        # REGIME 1: Small-M Memory-Bound (eff_m <= 32)
        # ------------------------------------------------------------------
        if eff_m <= 32.0:
            bm = bm_anchor
            tiles_64 = self._estimate_tiles(problem, bm, 64, eval_ctx=eval_ctx) if 64 in valid_bns else 0
            tiles_128 = self._estimate_tiles(problem, bm, 128, eval_ctx=eval_ctx) if 128 in valid_bns else 0
            tiles_256 = self._estimate_tiles(problem, bm, 256, eval_ctx=eval_ctx) if 256 in valid_bns else 0

            # Primary and contrast mode for Regime 1 based on empirical SM120/SM121 physics.
            if is_moe:
                m_prim = "tma"
                m_sec = "warp_spec" if (not is_a16 and (eff_m > 16.0 or is_mxmma)) else "plain"
                m_tert = "plain" if m_sec == "warp_spec" else "warp_spec"
            elif eff_m <= 16.0:
                if is_mxmma and is_bw_starved:
                    m_prim, m_sec, m_tert = "warp_spec", "plain", "tma"
                elif is_a16 and not is_mxmma:
                    m_prim, m_sec, m_tert = "plain", "tma", "warp_spec"
                else:
                    m_prim, m_sec, m_tert = "plain", "warp_spec", "tma"
            else:  # 16 < eff_m <= 32 Dense
                m_prim, m_sec, m_tert = (
                    ("plain", "warp_spec", "tma") if is_a16 else ("warp_spec", "plain", "tma")
                )

            if tiles_64 < num_sms:
                # Subcase 1a: Underfilled SMs — lead with SK when actual K-iters >= 16
                # (includes TP narrow-N / long-K MoE gate_up where DP underfills SMs).
                bk_1a = pick_bk(m_prim, bm, 64, use_sk=True)
                if is_moe:
                    sk_first_1a = (
                        not problem.use_batch_invariant
                        and tiles_64 < int(0.75 * num_sms)
                        and eff_k >= 16 * max(bk_1a, 2 * base_k)
                    )
                else:
                    sk_first_1a = self._should_lead_dense_stream_k(
                        problem,
                        tiles=tiles_64,
                        ctas=dp_ctas(m_prim, bm, 64),
                        bk=bk_1a,
                        is_bw_starved=is_bw_starved,
                    )
                emit_auto(m_prim, bm, 64, sk_first_1a)
                emit_auto(m_prim, bm, 64, not sk_first_1a)
                emit_auto(m_sec, bm, 64, False)

                half_bm = bm // 2
                can_split_bm = bm >= 16 and half_bm >= min_bm and eff_m > half_bm
                high_m_pad = (bm - eff_m) / bm >= 0.25
                half_fills_sm = (
                    can_split_bm
                    and 64 in valid_bns
                    and self._estimate_tiles(problem, half_bm, 64, eval_ctx=eval_ctx) >= int(0.65 * num_sms)
                )
                if not is_bw_starved and can_split_bm and (high_m_pad or half_fills_sm):
                    emit_auto(m_prim, half_bm, 64, False)
                elif 128 in valid_bns and (tiles_128 >= 4 or is_moe):
                    emit_auto(m_prim, bm, 128, not is_moe and tiles_128 < num_sms)
                else:
                    emit_auto(m_sec, bm, 64, True)

                # Slots 5..16: mode/bn/sk/bk contrasts.
                emit_auto(m_sec, bm, 64, True)
                emit_auto(m_tert, bm, 64, False)
                emit_alt_bk(m_prim, bm, 64, False)
                if 128 in valid_bns:
                    emit_auto(m_prim, bm, 128, False)
                    emit_auto(m_prim, bm, 128, True)
                    emit_auto(m_sec, bm, 128, False)
                if can_split_bm:
                    emit_auto(m_prim, half_bm, 64, False)
                    emit_auto(m_prim, half_bm, 64, True)
                    emit_auto(m_sec, half_bm, 64, False)
                emit_alt_bk(m_prim, bm, 64, True)
                if 256 in valid_bns and tiles_256 >= max(2, num_sms // 8):
                    emit_auto(m_prim, bm, 256, False)
                    emit_auto(m_sec, bm, 256, False)
                if is_moe and bm * 2 <= 64:
                    emit_auto(m_prim, bm * 2, 128, False)
                    emit_auto(m_sec, bm * 2, 128, False)
            else:
                # Subcase 1b: Half-to-full SMs (including wide-N on 48-SM GPUs where bn=256 fills!).
                use_256_lead = 256 in valid_bns and (
                    tiles_256 >= num_sms or (is_bw_starved and tiles_256 >= int(0.75 * num_sms))
                )
                bn_lead = 256 if use_256_lead else (128 if 128 in valid_bns else 64)
                tiles_lead = tiles_256 if bn_lead == 256 else (tiles_128 if bn_lead == 128 else tiles_64)
                bk_1b = pick_bk(m_prim, bm, bn_lead, use_sk=True)
                has_long_k_1b = eff_k >= 16 * max(bk_1b, 2 * base_k)
                if is_moe:
                    lead_sk = (
                        not problem.use_batch_invariant
                        and not is_bw_starved
                        and bn_lead == 128
                        and tiles_128 < int(0.75 * num_sms)
                        and has_long_k_1b
                    )
                else:
                    lead_sk = self._should_lead_dense_stream_k(
                        problem,
                        tiles=tiles_lead,
                        ctas=dp_ctas(m_prim, bm, bn_lead),
                        bk=bk_1b,
                        is_bw_starved=is_bw_starved,
                    )

                emit_auto(m_prim, bm, bn_lead, lead_sk)
                emit_auto(m_sec, bm, bn_lead, lead_sk)
                if lead_sk:
                    emit_auto(m_prim, bm, bn_lead, False)
                elif (
                    is_moe and not problem.use_batch_invariant and tiles_lead < 2 * num_sms and has_long_k_1b
                ):
                    # Low-wave MoE routing jitter can spill +1..2 tiles into an extra tail wave;
                    # keep an SK contrast in top-4 when K is long enough to amortize it.
                    emit_auto(m_prim, bm, bn_lead, True)

                # Contrast next bn width in top 4: when bn_lead=128 still underfills SMs,
                # prefer bn=64 (fills SMs) before bn=256 (even fewer tiles).
                bn_alt_order = (64, 256) if (bn_lead == 128 and tiles_128 < num_sms) else (256, 128, 64)
                for bn_alt in bn_alt_order:
                    if bn_alt != bn_lead and bn_alt in valid_bns:
                        if is_moe and eff_m > 16.0 and bn_alt == 64:
                            continue
                        emit_auto(m_prim, bm, bn_alt, False)
                        if len(selected) >= 4:
                            break

                # Slots 5..16: alt_bk, DP across bns, half/double bm, then tertiary & SK contrasts.
                emit_alt_bk(m_prim, bm, bn_lead, False)
                emit_alt_bk(m_sec, bm, bn_lead, False)
                r1b_bns = [
                    bn
                    for bn in (256, 128, 64)
                    if bn in valid_bns and not (is_moe and eff_m > 16.0 and bn == 64)
                ]
                for bn_alt in r1b_bns:
                    emit_auto(m_prim, bm, bn_alt, False)
                    emit_auto(m_sec, bm, bn_alt, False)

                half_bm = bm // 2
                if bm >= 16 and half_bm >= min_bm and (not is_bw_starved or is_moe):
                    emit_auto(m_prim, half_bm, bn_lead, False)
                    emit_auto(m_sec, half_bm, bn_lead, False)
                if is_moe and bm * 2 <= 64:
                    emit_auto(m_prim, bm * 2, bn_lead, False)
                    emit_auto(m_sec, bm * 2, bn_lead, False)

                for bn_alt in r1b_bns:
                    emit_auto(m_tert, bm, bn_alt, False)
                    t_alt = self._estimate_tiles(problem, bm, bn_alt, eval_ctx=eval_ctx)
                    if t_alt < num_sms or (not is_moe and t_alt % num_sms != 0 and t_alt < 2 * num_sms):
                        emit_auto(m_prim, bm, bn_alt, True)
                        emit_auto(m_sec, bm, bn_alt, True)

        # ------------------------------------------------------------------
        # REGIME 2: Wave-Transition (eff_m > 32 and ref_tiles < 4 * num_sms)
        # ------------------------------------------------------------------
        elif ref_tiles < 4 * num_sms:
            is_ultra_short_k = not is_bw_starved and eff_k <= 4 * base_k
            prefer_plain_r2 = (
                is_ultra_short_k
                or (is_bw_starved and is_a16 and eff_m <= 128.0)
                or (not is_moe and is_mxmma and not is_bw_starved and is_moderate_narrow_n and eff_m <= 128.0)
            )
            m_prim = non_ws_primary if prefer_plain_r2 else "warp_spec"
            m_sec = "warp_spec" if prefer_plain_r2 else non_ws_primary
            r2_bns = (
                [bn for bn in (256, 128) if bn in valid_bns] or valid_bns
                if is_moe
                else [bn for bn in (64, 128, 256) if bn in valid_bns]
            )

            # Wave-quantization search for best buildable non-SK (bm, bn) DP tile.
            best_dp_tuple: tuple[int, int] | None = None
            best_dp_key: tuple[float, ...] | None = None
            max_r2_bm = 256 if allow_large_m_mxmma else 128
            tiles_at_128_64 = self._estimate_tiles(
                problem, min(128, bm_anchor), 64 if 64 in valid_bns else ref_bn, eval_ctx=eval_ctx
            )
            if problem.use_batch_invariant or is_narrow_n:
                min_dp_bm = min_bm
            elif tiles_at_128_64 < num_sms:
                min_dp_bm = max(min_bm, 32 if eff_m >= 48.0 else min_bm)
            else:
                min_dp_bm = max(min_bm, min(64, int(eff_m / 2.5)))
            dp_bms = list(
                dict.fromkeys(
                    tighten_bm(raw_bm, 128)
                    for raw_bm in (256, 224, 192, 160, 128, 96, 80, 64, 48, 32, 16)
                    if min_dp_bm <= raw_bm <= max_r2_bm and not (raw_bm > eff_m * 1.5 and raw_bm > 32)
                )
            ) or [bm_anchor]

            tiles_128_anchor = (
                self._estimate_tiles(problem, min(128, bm_anchor), 128, eval_ctx=eval_ctx)
                if 128 in valid_bns
                else 0
            )
            for cand_bn in r2_bns:
                if cand_bn == 64 and tiles_128_anchor >= num_sms and not problem.use_batch_invariant:
                    continue
                for cand_bm in dp_bms:
                    if cand_bm > max_bm_for_bn(cand_bn):
                        continue
                    if not (can_build(m_prim, cand_bm, cand_bn) or can_build(m_sec, cand_bm, cand_bn)):
                        continue
                    t = self._estimate_tiles(problem, cand_bm, cand_bn, eval_ctx=eval_ctx)
                    wave_eff = t / (math.ceil(t / num_sms) * num_sms)
                    m_pad = (
                        1.0
                        if is_moe
                        else (math.ceil(problem.shape_m / cand_bm) * cand_bm) / max(1, problem.shape_m)
                    )
                    op_intensity = (cand_bm * cand_bn) / float(cand_bm + cand_bn)
                    key = ((wave_eff / m_pad) * op_intensity, float(t >= num_sms), float(cand_bm * cand_bn))
                    if best_dp_key is None or key > best_dp_key:
                        best_dp_key = key
                        best_dp_tuple = (cand_bm, cand_bn)

            bm_dp, bn_dp = best_dp_tuple if best_dp_tuple is not None else (bm_anchor, ref_bn)
            tiles_dp = self._estimate_tiles(problem, bm_dp, bn_dp, eval_ctx=eval_ctx)
            dp_wave_eff = tiles_dp / (math.ceil(tiles_dp / num_sms) * num_sms)

            # Anchor SK candidate: prefer wide buildable bn (256/128) when tiles * k_iters fills SMs.
            bn_sk = 64 if (not is_moe and 64 in valid_bns) else ref_bn
            for cand_bn_sk in (256, 128, 64):
                if cand_bn_sk not in valid_bns or (is_moe and cand_bn_sk == 64):
                    continue
                cand_bm_sk = tighten_bm(min(128, bm_anchor), cand_bn_sk)
                if not can_build("warp_spec", cand_bm_sk, cand_bn_sk):
                    continue
                t_sk = self._estimate_tiles(problem, cand_bm_sk, cand_bn_sk, eval_ctx=eval_ctx)
                k_est = max(1, math.ceil(eff_k / (base_k * 2)))
                if t_sk >= max(16, num_sms // 6) and t_sk * k_est >= 4 * num_sms:
                    bn_sk = cand_bn_sk
                    break
            bm_sk = tighten_bm(
                tighten_bm(256, bn_sk)
                if (allow_large_m_mxmma and bn_sk <= 128 and eff_m <= 256.0)
                else min(128, bm_anchor),
                bn_sk,
            )
            bn_sk_alt = next(
                (
                    bn
                    for bn in ((128, 64) if bn_sk == 256 else (256, 64) if bn_sk == 128 else (128, 256))
                    if bn in valid_bns
                ),
                bn_sk,
            )

            is_extreme_narrow_n = (
                not is_moe
                and not problem.use_batch_invariant
                and is_narrow_n
                and 64 in valid_bns
                and (eff_m <= 512.0 or tiles_at_128_64 < num_sms // 4)
                and tiles_at_128_64 < num_sms // 2
            )
            bk_r2_sk = pick_bk("warp_spec", bm_sk, bn_sk, use_sk=True)
            has_long_k_r2 = eff_k >= 16 * max(bk_r2_sk, 2 * base_k)
            moe_low_wave_sk = is_moe and (
                tiles_dp < num_sms or (tiles_dp < int(1.5 * num_sms) and dp_wave_eff < 0.70)
            )
            if is_moe:
                want_sk_lead = (
                    not problem.use_batch_invariant
                    and not is_bw_starved
                    and has_long_k_r2
                    and moe_low_wave_sk
                )
            else:
                want_sk_lead = self._should_lead_dense_stream_k(
                    problem,
                    tiles=tiles_dp,
                    ctas=dp_ctas("warp_spec", bm_dp, bn_dp),
                    bk=bk_r2_sk,
                    is_bw_starved=is_bw_starved,
                )
            if is_extreme_narrow_n:
                if eff_m <= 64.0:
                    narrow_bm = max(min_bm, 16)
                elif eff_m <= 256.0:
                    narrow_bm = max(min_bm, 32)
                else:
                    narrow_bm = max(min_bm, 48)
                if is_bw_starved and 128 in valid_bns:
                    bm_n128 = tighten_bm(min(128, bm_anchor), 128)
                    emit_auto("warp_spec", bm_n128, 128, True)
                    emit_auto("plain", bm_n128, 128, True)
                    emit_auto("warp_spec", narrow_bm, 64, True)
                    emit_auto("plain", narrow_bm, 64, True)
                else:
                    emit_auto("warp_spec", narrow_bm, 64, True)
                    emit_auto("plain", narrow_bm, 64, True)
                    if eff_m >= 64.0:
                        emit_auto("warp_spec", 32, 64, True)
                        emit_auto("plain", 32, 64, True)
                    emit_auto(m_prim, bm_sk, bn_sk, True)
                    emit_auto(m_prim, bm_dp, bn_dp, False)
            elif want_sk_lead:
                emit_auto("warp_spec", bm_sk, bn_sk, True)
                if bn_sk_alt != bn_sk:
                    bm_sk_alt = tighten_bm(
                        tighten_bm(256, bn_sk_alt)
                        if (allow_large_m_mxmma and bn_sk_alt <= 128 and eff_m <= 256.0)
                        else min(128, bm_anchor),
                        bn_sk_alt,
                    )
                    emit_auto("warp_spec", bm_sk_alt, bn_sk_alt, True)
                emit_auto(m_prim, bm_dp, bn_dp, False)
                emit_auto(m_sec, bm_dp, bn_dp, False)
                emit_auto(m_sec, bm_sk, bn_sk, True)
            else:
                emit_auto(m_prim, bm_dp, bn_dp, False)
                emit_auto(m_sec, bm_dp, bn_dp, False)
                if (not is_moe and (tiles_dp < num_sms or dp_wave_eff < 0.85)) or (
                    is_moe and tiles_dp < 2 * num_sms and has_long_k_r2
                ):
                    emit_auto("warp_spec", bm_sk, bn_sk, True)
                elif bm_anchor != bm_dp or ref_bn != bn_dp:
                    emit_auto(m_prim, bm_anchor, ref_bn, False)
                alt_bn_r2 = next(
                    (
                        bn
                        for bn in ((128, 256) if bn_dp == 64 else (256, 64) if bn_dp == 128 else (128, 64))
                        if bn in r2_bns
                    ),
                    bn_dp,
                )
                if alt_bn_r2 != bn_dp:
                    emit_auto(m_prim, tighten_bm(bm_dp, alt_bn_r2), alt_bn_r2, False)

            # Slots 5..16: alt_bk, narrow-N SK, pad_bm, 64x256 SK, large mxmma, bn & small_bm sweeps.
            emit_alt_bk(m_prim, bm_dp, bn_dp, False)

            if not is_moe and is_moderate_narrow_n and 64 in valid_bns:
                # Put both 32x64 SK and 48x64 SK into top-8 (1 slot each) before expanding DP/sec variants.
                for fast_bm in (32, 48):
                    if fast_bm >= min_bm:
                        emit_auto(m_prim, fast_bm, 64, True)

            pad_bm = pick_pad_bm(bn_dp)
            if pad_bm is not None:
                emit_auto(m_prim, pad_bm, bn_dp, False)

            if not is_moe and bm_dp > 64 and 256 in r2_bns:
                emit_auto(m_prim, 64, 256, True)

            if pad_bm is not None:
                emit_auto(m_prim, pad_bm, bn_dp, True)
                emit_auto(m_sec, pad_bm, bn_dp, False)

            if allow_large_m_mxmma:
                for big_bm in (192, 256, 160):
                    if big_bm <= eff_m * 1.25:
                        t_big = tighten_bm(big_bm, 128)
                        emit_auto("warp_spec", t_big, 128, False)
                        emit_auto("warp_spec", t_big, 128, True)

            if not is_moe and is_moderate_narrow_n:
                narrow_bns = [bn for bn in (64, bn_dp) if bn in valid_bns]
                for narrow_bm in (16, 32, 48) if is_narrow_n else (32, 48):
                    if narrow_bm < min_bm:
                        continue
                    for cand_bn in narrow_bns:
                        emit_auto(m_prim, narrow_bm, cand_bn, True)
                        emit_auto(m_prim, narrow_bm, cand_bn, False)
                        emit_auto(m_sec, narrow_bm, cand_bn, False)

            for cand_bn in r2_bns:
                bm_for_bn = tighten_bm(bm_anchor, cand_bn)
                emit_auto(m_prim, bm_for_bn, cand_bn, False)
                emit_auto(m_sec, bm_for_bn, cand_bn, False)
                emit_auto(m_prim, bm_for_bn, cand_bn, True)
                emit_auto(m_sec, bm_for_bn, cand_bn, True)

            for small_bm in (64, 48, 32):
                if small_bm < min_bm or small_bm >= bm_dp:
                    continue
                for cand_bn in (bn_dp, 256, 128, 64):
                    if cand_bn not in r2_bns:
                        continue
                    emit_auto(m_prim, small_bm, cand_bn, False)
                    emit_auto(m_prim, small_bm, cand_bn, True)
                    emit_auto(m_sec, small_bm, cand_bn, False)

            emit_auto(m_prim, bm_dp, bn_dp, False, alt_warp=True)

        # ------------------------------------------------------------------
        # REGIME 3: Saturated Compute-Bound (ref_tiles >= 4 * num_sms)
        # ------------------------------------------------------------------
        else:
            is_ultra_short_k = not is_bw_starved and eff_k <= 4 * base_k
            is_w4a4_mxmma = not is_moe and is_mxmma and layer.a_dtype.num_bits == 4 and b_bits == 4
            is_a8_mxmma = not is_moe and is_mxmma and layer.a_dtype.num_bits == 8
            prefer_plain_r3 = (
                is_ultra_short_k
                or is_w4a4_mxmma
                or (not is_moe and is_mxmma and not is_bw_starved and is_moderate_narrow_n)
            )
            m_prim = non_ws_primary if prefer_plain_r3 else "warp_spec"
            m_sec = "warp_spec" if prefer_plain_r3 else non_ws_primary

            bn_wide = 256 if 256 in valid_bns else (128 if 128 in valid_bns else 64)
            bn_mid = 128 if 128 in valid_bns else bn_wide

            def emit_r3_lead(mode: str, bm_target: int) -> tuple[int, int] | None:
                """Emit (bm_target, bn_wide) with smem fallback: 112x256 -> bm x bn_mid -> 96 x bn_mid."""
                t_wide = self._estimate_tiles(problem, bm_target, bn_wide, eval_ctx=eval_ctx)
                wave_eff_wide = t_wide / (math.ceil(t_wide / num_sms) * num_sms)
                bk_wide_sk = pick_bk(mode, bm_target, bn_wide, use_sk=True)
                if is_moe:
                    lead_sk_wide = (
                        not problem.use_batch_invariant
                        and not is_bw_starved
                        and t_wide < 4 * num_sms
                        and wave_eff_wide < 0.75
                        and eff_k >= 16 * max(bk_wide_sk, 2 * base_k)
                    )
                else:
                    lead_sk_wide = self._should_lead_dense_stream_k(
                        problem,
                        tiles=t_wide,
                        ctas=dp_ctas(mode, bm_target, bn_wide),
                        bk=bk_wide_sk,
                        is_bw_starved=is_bw_starved,
                    )
                if lead_sk_wide and emit_auto(mode, bm_target, bn_wide, True):
                    emit_auto(mode, bm_target, bn_wide, False)
                    return (bm_target, bn_wide)
                if emit_auto(mode, bm_target, bn_wide, False):
                    return (bm_target, bn_wide)
                if bm_target == 128 and bn_wide == 256 and emit_auto(mode, 112, 256, False):
                    return (112, 256)
                if bn_mid != bn_wide:
                    bm_m = min(bm_target, max_bm_for_bn(bn_mid))
                    if emit_auto(mode, bm_m, bn_mid, False):
                        return (bm_m, bn_mid)
                    if bm_m == 128 and emit_auto(mode, 96, bn_mid, False):
                        return (96, bn_mid)
                return None

            is_short_k_r3 = eff_k <= 8 * base_k
            lead_bm, lead_bn = 128, bn_wide
            bm_half = 64
            if is_moe:
                bm_lead = min(bm_anchor, max_bm_for_bn(bn_wide))
                if is_mxmma and layer.a_dtype.num_bits == 8 and bm_lead == 128 and bn_wide == 256:
                    bm_lead = 112
                bm_half = max(min_bm, min(64, bm_lead // 2))
                if bm_half == bm_lead and bm_lead > min_bm:
                    bm_half = max(min_bm, bm_lead - 16)
                lead_bm, lead_bn = emit_r3_lead(m_prim, bm_lead) or (bm_lead, bn_wide)
                if bm_lead < 128:
                    emit_r3_lead(m_prim, 128)
                # When bn_wide couldn't fit bm_lead (fell back to bn_mid), keep large-bm bn_mid
                # contrasts in top-4 BEFORE dropping bm down to bm_half on bn_wide.
                if lead_bn != bn_wide:
                    if lead_bm > 96 and 96 >= min_bm:
                        emit_auto(m_prim, 96, bn_mid, False)
                    emit_auto(m_sec, lead_bm, lead_bn, False)
                elif is_bw_starved and b_bits >= 8 and bn_mid != bn_wide and 96 >= min_bm:
                    emit_auto(m_prim, 96, bn_mid, False)
                emit_auto(m_prim, bm_half, bn_wide, False)
                emit_auto(m_sec, bm_half, bn_wide, False)
                if bn_mid != bn_wide:
                    emit_auto(m_prim, min(bm_anchor, max_bm_for_bn(bn_mid)), bn_mid, False)
                else:
                    emit_auto(m_sec, lead_bm, lead_bn, False)
            elif allow_large_m_mxmma and 128 in valid_bns:
                bm_mx = tighten_bm(256 if eff_m >= 224 else 192, 128)
                if prefer_plain_r3 and not is_w4a4_mxmma and 64 in valid_bns:
                    emit_auto(m_prim, 128, 64, False)
                    emit_auto(m_sec, 128, 128, False)
                    emit_auto(m_prim, bm_mx, 128, False)
                    emit_r3_lead(m_prim, 128)
                    lead_bm, lead_bn = 128, 64
                elif is_a8_mxmma and bn_wide == 256:
                    # A8 MXMMA warp-spec 128x256 has 12 warps / 128 acc_regs (42 regs headroom -> spill,
                    # 3 stages); 112x256 (112 acc_regs, 58 headroom) & 128x128 avoid spill at 4-5 stages.
                    lead_bm, lead_bn = emit_r3_lead(m_prim, 112) or (112, 256)
                    emit_auto(m_prim, 128, 128, False)
                    emit_auto(m_prim, lead_bm, lead_bn, True)
                    emit_auto(m_sec, 128, 256, False)
                    if is_short_k_r3:
                        emit_auto(m_prim, 64, 256, False)
                    emit_auto(m_prim, bm_mx, 128, False)
                    pad_bm_r3 = pick_pad_bm(bn_mid)
                    if pad_bm_r3 is not None and problem.shape_m <= 1024:
                        emit_auto(m_prim, pad_bm_r3, bn_mid, False)
                else:
                    lead_bm, lead_bn = emit_r3_lead(m_prim, 128) or (128, bn_wide)
                    if is_short_k_r3 and bn_wide == 256:
                        emit_auto(m_prim, 64, 256, False)
                    emit_auto(m_prim, bm_mx, 128, False)
                    pad_bm_r3 = pick_pad_bm(bn_mid)
                    if pad_bm_r3 is not None and problem.shape_m <= 1024:
                        emit_auto(m_prim, pad_bm_r3, bn_mid, False)
                    emit_auto(m_sec, lead_bm, lead_bn, False)
                    emit_auto(m_prim, lead_bm, lead_bn, True)
            else:
                bm_lead = tighten_bm(128, bn_wide)
                lead_bm, lead_bn = emit_r3_lead(m_prim, bm_lead) or (bm_lead, bn_wide)
                if bn_mid != lead_bn:
                    emit_auto(m_prim, tighten_bm(128, bn_mid), bn_mid, False)
                elif lead_bm > 64:
                    # When bn_wide == bn_mid (e.g. narrow N=384), include bm=64 in top-4 for
                    # deep-pipeline activation-streaming contrast against bm=128.
                    emit_auto(m_prim, 64, lead_bn, False)
                if is_short_k_r3 and bn_wide == 256:
                    emit_auto(m_prim, 64, 256, False)
                else:
                    emit_auto(m_prim, lead_bm, lead_bn, True)
                emit_auto(m_sec, lead_bm, lead_bn, False)

            # Slots 5..16: alt_bk, pad_bm, narrow-N splits, large mxmma bm, SK & non-WS contrasts.
            emit_alt_bk(m_prim, lead_bm, lead_bn, False)
            if is_moe and bm_half != lead_bm:
                emit_alt_bk(m_prim, bm_half, bn_wide, False)

            pad_bm = pick_pad_bm(bn_wide)
            if pad_bm is not None:
                emit_auto(m_prim, pad_bm, bn_wide, False)
                emit_auto(m_prim, pad_bm, bn_mid, False)

            if allow_large_m_mxmma and 128 in valid_bns:
                for big_bm in (256, 192, 160):
                    t_big = tighten_bm(big_bm, 128)
                    emit_auto(m_prim, t_big, 128, False)
                    emit_auto(m_prim, t_big, 128, True)

            if not is_moe and is_moderate_narrow_n:
                narrow_bns_r3 = [bn for bn in (bn_mid, 64) if bn in valid_bns]
                for narrow_bm in (48, 32):
                    if narrow_bm < min_bm:
                        continue
                    for cand_bn in narrow_bns_r3:
                        emit_auto(m_prim, narrow_bm, cand_bn, True)
                        emit_auto(m_prim, narrow_bm, cand_bn, False)
                        emit_auto(m_sec, narrow_bm, cand_bn, False)
                if 64 in valid_bns:
                    emit_auto(m_prim, 128, 64, False)
                    emit_auto(m_sec, 128, 64, False)

            if is_moe:
                moe_bms = (96, 64, 32, 112, 80, 128) if eff_m >= 128.0 else (32, 64, 96, 112, 80, 128)
                for moe_bm in moe_bms:
                    if min_bm <= moe_bm <= max_bm_for_bn(bn_wide):
                        emit_auto(m_prim, moe_bm, bn_wide, False)
                        if bn_mid != bn_wide:
                            emit_auto(m_prim, moe_bm, bn_mid, False)
                for moe_bm in moe_bms:
                    if min_bm <= moe_bm <= max_bm_for_bn(bn_wide):
                        emit_auto(m_sec, moe_bm, bn_wide, False)
                emit_auto(m_prim, lead_bm, lead_bn, True)
            else:
                for cand_bn in (bn_wide, bn_mid):
                    bm_c = tighten_bm(128, cand_bn)
                    emit_auto(m_prim, bm_c, cand_bn, True)
                    emit_auto(m_sec, bm_c, cand_bn, False)
                    emit_auto(m_sec, bm_c, cand_bn, True)
                    emit_auto(m_prim, 64, cand_bn, False)
                    emit_auto(m_prim, 64, cand_bn, True)
                    emit_auto(m_sec, 64, cand_bn, False)
                if 64 in valid_bns:
                    emit_auto(m_prim, 128, 64, False)
                    emit_auto(m_sec, 128, 64, False)

            emit_auto(m_prim, lead_bm, lead_bn, False, alt_warp=True)
            if not is_moe and non_ws_secondary not in (m_prim, m_sec):
                emit_auto(non_ws_secondary, lead_bm, lead_bn, False)

        # Fallback: if all regime branches yielded nothing (e.g., extreme shape/scale alignment),
        # emit the first legal config across modes/bns/bms/bks.
        if not selected:
            for cand_bn in valid_bns:
                for cand_bm in (bm_anchor, 64, 32, 16, 8):
                    for cand_bk in valid_bks:
                        for cand_mode in ("warp_spec", non_ws_primary, non_ws_secondary):
                            if emit(cand_mode, cand_bm, cand_bn, cand_bk, False):
                                break
                        if selected:
                            break
                    if selected:
                        break
                if selected:
                    break

        yield from self._finalize_proposed_configs(problem, selected)

    def refine(
        self, problem: TuningProblem, config: dict[str, Any], *, level: int = 1
    ) -> Iterator[dict[str, Any]]:
        if level <= 0 or not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        block_m, block_n, block_k = config["block_shape"]
        _, warp_n, warp_k = config["warp_shape"]
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        m_tiles = math.ceil(problem.shape_m / block_m)
        n_tiles = math.ceil(shape_n / block_n)
        k_iters = math.ceil(shape_k / block_k)
        is_warp_spec = bool(config.get("use_warp_spec", False))
        is_moe = self._is_moe(problem)
        seen = {self._config_key(config)}

        def validate(candidate: dict[str, Any]) -> dict[str, Any] | None:
            key = self._config_key(candidate)
            if key in seen or not self._fits_config(problem, candidate):
                return None
            seen.add(key)
            return candidate

        max_dp_ctas = 4 if is_moe else self._max_useful_dp_ctas(problem, config)
        max_stages = min(8, max(2, k_iters))
        yield from self._refine_sk_and_stages(
            problem,
            config,
            level=level,
            validate=validate,
            max_dp_ctas=max_dp_ctas,
            stage_cap=8,
            k_iters=k_iters,
            moe_stage_deltas=(),
        )

        # Toggle per-SM CTA residency to explore higher or lower occupancy.
        eval_ctx = self._make_eval_context(problem)
        has_partial = self._has_partial_accum(problem)
        max_multi_cta_spill = 8 if is_moe else 0
        max_ctas = 2 if block_m >= 64 else 4
        if not is_moe and not config["use_stream_k"]:
            max_ctas = min(max_ctas, max_dp_ctas)
        total_tiles = m_tiles * n_tiles
        for delta in (1, -1):
            next_ctas = config["num_ctas_per_sm"] + delta
            if 1 <= next_ctas <= max_ctas:
                next_sk = config["use_stream_k"]
                if not is_moe and next_sk and total_tiles % max(1, device.num_sms * next_ctas) == 0:
                    next_sk = False
                stage_opts = (
                    range(config["num_stages"], 1, -1)
                    if delta > 0
                    else range(max_stages, config["num_stages"] - 1, -1)
                )
                for next_stages in stage_opts:
                    cta_base = config | {
                        "num_ctas_per_sm": next_ctas,
                        "num_stages": next_stages,
                        "raster_group_m": None,
                    }
                    if is_warp_spec and next_ctas >= 2 and (config.get("producer_registers") or 24) > 24:
                        cta_base["producer_registers"] = 24
                    if delta > 0 and next_ctas >= 2:
                        ts = eval_ctx.get_tile_static(cta_base, cache_id=False)
                        spill = ts.spill_partial if has_partial else ts.spill_no_partial
                        if spill > max_multi_cta_spill:
                            continue
                    cta_cfg = validate(self._apply_schedule(problem, cta_base, next_sk))
                    if cta_cfg is not None:
                        yield cta_cfg
                        break

        if is_warp_spec:
            use_tma = bool(config.get("use_tma", False))
            uses_cp_async_a = not use_tma or not config.get("use_tma_a", use_tma)
            uses_cp_async_b = not use_tma or not config.get("use_tma_b", use_tma)
            uses_cp_async_as = layer.is_group_input_scale and not config.get("use_tma_as", False)
            uses_cp_async_bs = layer.is_group_weight_scale and not config.get("use_tma_bs", use_tma)
            uses_cp_async_bzp = layer.has_zero_point and not config.get("use_tma_bzp", use_tma)
            has_cp_async_producer_load = (
                uses_cp_async_a
                or uses_cp_async_b
                or uses_cp_async_as
                or uses_cp_async_bs
                or uses_cp_async_bzp
            )
            if level >= 2:
                for prod_regs in (24, 40, 56):
                    if prod_regs != config.get("producer_registers", 40):
                        producer_regs_cfg = validate(config | {"producer_registers": prod_regs})
                        if producer_regs_cfg is not None:
                            yield producer_regs_cfg
            elif not is_moe and has_cp_async_producer_load and config.get("producer_registers", 40) != 56:
                producer_regs_cfg = validate(config | {"producer_registers": 56})
                if producer_regs_cfg is not None:
                    yield producer_regs_cfg

            current_reuse = config.get("smem_reuse_mode", "last_stage")
            if level >= 2:
                alt_reuses: tuple[str, ...] = tuple(
                    mode for mode in ("none", "last_stage", "all_stages") if mode != current_reuse
                )
            elif is_moe:
                alt_reuses = ("none",) if current_reuse != "none" else ()
            elif current_reuse == "last_stage":
                alt_reuses = ("none",)
            elif current_reuse == "all_stages":
                alt_reuses = ("none", "last_stage")
            else:
                alt_reuses = ("last_stage",)
            for alt_reuse in alt_reuses:
                stage_opts = (
                    range(config["num_stages"], 1, -1)
                    if alt_reuse == "none"
                    else (min(max_stages, config["num_stages"] + 1), config["num_stages"])
                )
                for next_stages in dict.fromkeys(stage_opts):
                    reuse_cfg = validate(
                        self._with_num_stages(problem, config | {"smem_reuse_mode": alt_reuse}, next_stages)
                    )
                    if reuse_cfg is not None:
                        yield reuse_cfg
                        break

        is_plain_mxfp8 = (
            not is_warp_spec
            and layer.mxmma_supported
            and layer.is_group_input_scale
            and layer.a_dtype.num_bits == 8
        )
        should_cap_unroll = is_plain_mxfp8 and (warp_k == 64 or warp_n == 64)
        if level >= 2:
            cur_stages = config["num_stages"]
            if is_warp_spec:
                unroll_pairs: tuple[tuple[int, int], ...] = (
                    (1, 1),
                    (1, 2),
                    (1, cur_stages),
                    (2, 2),
                )
            elif not should_cap_unroll:
                unroll_pairs = ((1, 1), (2, 2), (cur_stages, cur_stages))
            else:
                unroll_pairs = ()
            for p_u, c_u in unroll_pairs:
                if p_u > cur_stages or c_u > cur_stages:
                    continue
                unroll_cfg = validate(config | {"producer_stage_unroll": p_u, "consumer_stage_unroll": c_u})
                if unroll_cfg is not None:
                    yield unroll_cfg
        else:
            can_flip_unroll = (
                not is_warp_spec
                and config["num_stages"] >= 3
                and not should_cap_unroll
                and problem.gemm_type != GemmType.GROUPED_MASKED
            )
            if can_flip_unroll:
                current_unroll = config.get("producer_stage_unroll", 1)
                alt_unroll = 1 if current_unroll > 1 else config["num_stages"]
                if alt_unroll != current_unroll or alt_unroll != config.get("consumer_stage_unroll"):
                    unroll_cfg = validate(
                        config
                        | {
                            "producer_stage_unroll": alt_unroll,
                            "consumer_stage_unroll": alt_unroll,
                        }
                    )
                    if unroll_cfg is not None:
                        yield unroll_cfg

        if not is_moe and block_m > 32:
            current_chunk_rows = config.get("output_chunk_rows", 0)
            for alt_chunk_rows in (0, 32):
                if alt_chunk_rows == current_chunk_rows or alt_chunk_rows >= block_m:
                    continue
                chunk_cfg = validate(config | {"output_chunk_rows": alt_chunk_rows})
                if chunk_cfg is not None:
                    yield chunk_cfg

        can_flip_moe_tma_a = (
            is_moe
            and problem.gemm_type != GemmType.INDEXED
            and config.get("use_tma", False)
            and block_m <= 32
        )
        if can_flip_moe_tma_a:
            tma_a_cfg = validate(config | {"use_tma_a": not config.get("use_tma_a", True)})
            if tma_a_cfg is not None:
                yield tma_a_cfg

        cur_warp = tuple(config["warp_shape"])
        min_wk = 32 * self._k_scale(problem)
        raw_alt_warps = (
            self._iter_ws_warps(problem, block_m, block_n, block_k)
            if is_warp_spec
            else self._iter_plain_warps(problem, block_m, block_n, block_k, min_wk)
        )
        alt_warps = [ws for ws in raw_alt_warps if ws != cur_warp]
        if alt_warps:
            max_alt_warps = len(alt_warps) if level >= 2 else 1
            emitted_warps = 0
            for ws in alt_warps:
                warp_cfg = self._apply_schedule(problem, config | {"warp_shape": ws}, config["use_stream_k"])
                valid_warp = validate(warp_cfg)
                if valid_warp is not None:
                    yield valid_warp
                    emitted_warps += 1
                    if emitted_warps >= max_alt_warps:
                        break

        yield from self._refine_evict_and_raster(
            problem,
            config,
            level=level,
            validate=validate,
            m_tiles=m_tiles,
            n_tiles=n_tiles,
            allow_moe_evict=False,
            allow_dense_raster_one=True,
        )
