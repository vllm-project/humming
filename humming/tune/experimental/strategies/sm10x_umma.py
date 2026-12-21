import math
from collections.abc import Iterator
from typing import Any, ClassVar

from humming import dtypes
from humming.config import GemmType, MmaType
from humming.config.mma import supports_undocumented_fp_dtypes
from humming.tune import can_load_row_major_input_scale_with_tma
from humming.tune.candidate import TuningProblem
from humming.tune.experimental.strategies.base import BaseMmaStrategy
from humming.tune.sm100 import Sm100UmmaHeuristics
from humming.utils.math import round_up


class Sm10xUmmaStrategy(BaseMmaStrategy):
    """Dense UMMA (mma_type='umma') strategy for Blackwell SM100/103/107/110."""

    name: ClassVar[str] = "sm10x_umma"
    backend: ClassVar[MmaType] = MmaType.UMMA
    architectures: ClassVar[tuple[int, ...]] = (100, 103, 107, 110)
    evict_l2_ratio: ClassVar[float] = 0.30
    update_unroll_on_schedule: ClassVar[bool] = True

    @staticmethod
    def _has_supported_dtypes_and_scales(problem: TuningProblem) -> bool:
        layer = problem.layer_config
        if problem.use_f16_accum or not layer.is_umma_supported:
            return False
        a_dtype, b_dtype = layer.a_dtype, layer.b_dtype
        if b_dtype.num_bits > 8 or b_dtype.num_bits > a_dtype.num_bits:
            return False
        if layer.has_zero_point and layer.is_fp_zero_point and a_dtype.num_bits != 16:
            return False
        if layer.is_block_weight_scale and layer.has_zero_point:
            return False
        has_undoc_fp = dtypes.float8e3m4 in (a_dtype, b_dtype) or dtypes.float4e0m3 in (a_dtype, b_dtype)
        if has_undoc_fp and not supports_undocumented_fp_dtypes(problem.device.sm_version):
            return False
        if layer.shape_n % 128 != 0 or layer.shape_k % (512 // a_dtype.num_bits) != 0:
            return False
        if a_dtype.num_bits == 4 and not layer.use_block_scaled_mma:
            return False
        return True

    def is_applicable(self, problem: TuningProblem) -> bool:
        return self._is_supported_device_match(problem) and self._has_supported_dtypes_and_scales(problem)

    @staticmethod
    def _align_m(problem: TuningProblem, rows: int, cta_group: int = 1) -> int:
        is_int8 = problem.layer_config.a_dtype == dtypes.int8
        alignment = 16 if (cta_group == 2 or (is_int8 and rows > 32)) else 8
        return min(256, max(8, round_up(rows, alignment)))

    @staticmethod
    def _default_dequant_warpgroups(problem: TuningProblem, block_n: int, ctas: int) -> int:
        layer = problem.layer_config
        is_moe = problem.gemm_type != GemmType.DENSE and bool(layer.num_experts)
        if layer.use_raw_weight or layer.use_flat_weight:
            return 1
        if layer.use_native_dequant:
            # FP6 native dequant still pays 6-bit bit-stitching; 1-CTA MoE benefits from 2 dequant WGs.
            if is_moe and layer.b_dtype.num_bits == 6 and ctas == 1:
                return 2
            return 1
        a_dtype, b_dtype = layer.a_dtype, layer.b_dtype
        is_aligned_int = b_dtype.is_integer_type and b_dtype.num_bits in (1, 2, 4, 8)
        fits_mantissa = a_dtype.num_bits == 16 and b_dtype.num_bits <= a_dtype.mantissa_bits
        has_stage_scale = layer.is_group_weight_scale or layer.is_block_weight_scale
        if is_aligned_int and fits_mantissa and not has_stage_scale:
            return 1
        if is_moe and ctas >= 2:
            return 1
        if block_n == 128 and ctas >= 2:
            return 1
        return 2

    def _fits_config(self, problem: TuningProblem, config: dict[str, Any]) -> bool:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        block, warp = config["block_shape"], config["warp_shape"]
        bm, bn, bk = block
        a_bits = layer.a_dtype.num_bits

        if problem.use_batch_invariant:
            if config.get("use_stream_k", False):
                return False
            if not self._is_bi_partial_accum_depth_valid(problem, bk):
                return False

        if warp != (bm, 32, bk):
            return False
        if bm < 8 or bm > 256 or bm % 8 != 0:
            return False
        if layer.a_dtype == dtypes.int8 and bm > 32 and bm % 16 != 0:
            return False
        if bn not in (128, 256, 512) or layer.shape_n % 64 != 0:
            return False
        if bk * a_bits < 512:
            return False
        if not self._is_depth_aligned_to_scales(problem, bk):
            return False
        if config["num_stages"] < 2:
            return False

        ctas = config["num_ctas_per_sm"]
        cta_group = config.get("umma_cta_group_size", 1)
        if cta_group not in (1, 2):
            return False
        if cta_group == 2:
            is_valid_2cta = (
                bm % 16 == 0
                and ctas == 1
                and not layer.is_block_weight_scale
                and device.num_sms >= 2
                and bool(config.get("use_tma", False))
            )
            if not is_valid_2cta:
                return False

        if config.get("umma_num_dequant_warpgroups", 1) not in (1, 2):
            return False
        if layer.use_raw_weight and not config.get("use_tma", False):
            return False
        if self._uses_forbidden_indexed_tma(problem, config):
            return False
        if config.get("umma_split_async_loads", False):
            use_tma = bool(config.get("use_tma", False))
            has_valid_split_async = (
                layer.supports_umma_split_async_loads
                and not layer.is_block_weight_scale
                and use_tma
                and not config.get("use_tma_a", use_tma)
                and bool(config.get("use_tma_b", use_tma))
                and (not layer.is_group_weight_scale or bool(config.get("use_tma_bs", use_tma)))
                and (not layer.has_zero_point or bool(config.get("use_tma_bzp", use_tma)))
                and not (layer.has_zero_point and layer.is_fp_zero_point and bn > 256)
            )
            if not has_valid_split_async:
                return False

        tmem_cols = Sm100UmmaHeuristics.get_tmem_columns(layer, block, config["num_stages"], ctas, cta_group)
        if tmem_cols * ctas > 512:
            return False

        return self._fits_tuning_resources(problem, config)

    def _pick_schedules(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
    ) -> tuple[bool, ...]:
        """Constructive DP vs Stream-K preference for SM10x UMMA (first = primary)."""
        layer = problem.layer_config
        eff_k = max(1, layer.shape_k - layer.pad_shape_k)
        k_iters = math.ceil(eff_k / config["block_shape"][2])
        min_sk_overhead = 6.0 if (layer.use_raw_weight and k_iters <= 16) else None
        return self._pick_tma_stream_k_schedules(
            problem,
            config,
            moe_dp_preferred=True,
            min_sk_overhead=min_sk_overhead,
        )

    def _stage_unroll_for_config(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        num_stages: int,
        use_stream_k: bool,
    ) -> tuple[int, int]:
        del config
        is_raw_weight = problem.layer_config.use_raw_weight
        if use_stream_k and (is_raw_weight or num_stages <= 4):
            prod, cons = 2, 2
        elif is_raw_weight:
            prod, cons = 4, 4
        elif self._is_moe(problem) and not use_stream_k and num_stages >= 5:
            prod, cons = 2, 2
        else:
            prod, cons = 2, 4
        return (min(num_stages, prod), min(num_stages, cons))

    def _make_umma_tile(
        self,
        problem: TuningProblem,
        bm: int,
        bn: int,
        bk: int,
        *,
        cta_group: int = 1,
        ctas: int = 1,
        max_stages: int = 8,
        dequant_warpgroups: int | None = None,
        output_chunk_rows: int | None = None,
        tile_cache: dict[tuple, dict[str, Any] | None] | None = None,
    ) -> dict[str, Any] | None:
        layer = problem.layer_config
        bm = self._align_m(problem, bm, cta_group)
        cache = self._get_layer_tile_cache(problem) if tile_cache is None else tile_cache
        cache_key = (bm, bn, bk, cta_group, ctas, max_stages, dequant_warpgroups, output_chunk_rows)
        if cache_key in cache:
            return cache[cache_key]

        if layer.shape_n % 64 != 0:
            cache[cache_key] = None
            return None
        if cta_group == 2 and layer.is_block_weight_scale:
            cache[cache_key] = None
            return None

        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(max_stages, k_iters))
        resolved_dequant_wgs = (
            self._default_dequant_warpgroups(problem, bn, ctas)
            if dequant_warpgroups is None
            else dequant_warpgroups
        )
        is_moe = self._is_moe(problem)
        if is_moe and layer.use_raw_weight:
            default_chunk_rows = 32 if bm >= 32 else 0
        else:
            default_chunk_rows = 32 if (cta_group == 2 or bm > 32) else 0
        resolved_chunk_rows = default_chunk_rows if output_chunk_rows is None else output_chunk_rows

        is_indexed = problem.gemm_type == GemmType.INDEXED
        # On multi-CTA raw-weight (SS) MoE, disabling TMA-C avoids epilogue SMEM/store contention.
        use_tma_c = not is_indexed and not (is_moe and layer.use_raw_weight and ctas >= 2)
        tma_as_fields: dict[str, Any] = {}
        if layer.is_group_input_scale:
            can_load_rows = can_load_row_major_input_scale_with_tma(
                {"mma_type": "umma", "block_shape": (bm, bn, bk)}, layer
            )
            tma_as_fields["use_tma_as"] = bool(
                not is_indexed and (problem.use_m_major_input_scale or can_load_rows)
            )

        reuse_modes: tuple[str, ...] = ("none", "last_stage", "all_stages")

        for reuse_mode in reuse_modes:
            for num_stages in range(top_stages, 1, -1):
                producer_unroll, consumer_unroll = self._stage_unroll_for_config(
                    problem, {}, num_stages=num_stages, use_stream_k=False
                )
                candidate = {
                    "mma_type": "umma",
                    "block_shape": (bm, bn, bk),
                    "warp_shape": (bm, 32, bk),
                    "num_ctas_per_sm": ctas,
                    "num_stages": num_stages,
                    "producer_stage_unroll": producer_unroll,
                    "consumer_stage_unroll": consumer_unroll,
                    "output_chunk_rows": resolved_chunk_rows,
                    "evict_weights_first": False,
                    "raster_group_m": 1,
                    "smem_reuse_mode": reuse_mode,
                    "use_warp_spec": True,
                    "use_tma": True,
                    "use_tma_a": not is_indexed,
                    "use_tma_c": use_tma_c,
                    "umma_cta_group_size": cta_group,
                    "umma_num_dequant_warpgroups": resolved_dequant_wgs,
                } | tma_as_fields
                if self._fits_config(problem, candidate):
                    template = candidate | {"raster_group_m": None}
                    cache[cache_key] = template
                    return template
        cache[cache_key] = None
        return None

    def _valid_bks(self, problem: TuningProblem) -> list[int]:
        layer = problem.layer_config
        a_bits = layer.a_dtype.num_bits
        stage_k = 1024 // a_bits
        double_k = 2 * stage_k
        half_k = 512 // a_bits
        eff_k = max(1, layer.shape_k - layer.pad_shape_k)
        is_moe = self._is_moe(problem)
        is_raw_weight = layer.use_raw_weight

        def is_valid_bk(bk: int) -> bool:
            if bk * a_bits < 512 or not self._is_depth_aligned_to_scales(problem, bk):
                return False
            if problem.use_batch_invariant and not self._is_bi_partial_accum_depth_valid(problem, bk):
                return False
            if layer.shape_k % bk == 0:
                return True
            return eff_k >= bk and (math.ceil(eff_k / bk) * bk) / eff_k <= 1.25

        # SM103/SM107 FP4 UMMA enables kUseK96 (1.33x TC throughput) when bk >= 256.
        if a_bits == 4:
            raw_bks = [stage_k, double_k]
            if not is_raw_weight and layer.b_dtype.num_bits == 3:
                raw_bks.append(half_k)
        elif is_moe:
            raw_bks = [double_k, stage_k, min(512, 4 * stage_k)]
            if a_bits == 16 and eff_k <= 1024:
                raw_bks.append(half_k)
        else:
            raw_bks = [double_k, stage_k]
            if eff_k <= 2048 or layer.shape_k % stage_k != 0:
                raw_bks.append(half_k)

        valid = [bk for bk in dict.fromkeys(raw_bks) if is_valid_bk(bk)]
        if not valid and is_valid_bk(half_k):
            valid = [half_k]
        return valid

    def _valid_2cta_block_ns(self, problem: TuningProblem, block_ns: tuple[int, ...]) -> list[int]:
        layer = problem.layer_config
        if layer.is_block_weight_scale:
            return []
        eff_n = max(1, layer.shape_n - layer.pad_shape_n)
        return [
            bn
            for bn in block_ns
            if layer.shape_n % (bn * 2) == 0
            or (eff_n >= bn * 2 and (math.ceil(eff_n / (bn * 2)) * (bn * 2)) / eff_n <= 1.15)
        ]

    def _wave_matched_bm(
        self,
        problem: TuningProblem,
        *,
        bn: int,
        ctas: int,
        cta_group: int,
        max_bm: int,
        min_bm: int,
    ) -> int:
        step = 16 if (cta_group == 2 or (problem.layer_config.a_dtype == dtypes.int8 and max_bm > 32)) else 8
        return self._wave_matched_block_m(
            problem,
            bn=bn,
            ctas=ctas,
            group_n=cta_group,
            max_bm=max_bm,
            min_bm=min_bm,
            step=step,
            align_bm=lambda rows: self._align_m(problem, rows, cta_group),
        )

    def propose(self, problem: TuningProblem) -> Iterator[dict[str, Any]]:
        if not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        num_sms = device.num_sms
        is_moe = self._is_moe(problem)
        is_raw_weight = layer.use_raw_weight
        a_bits = layer.a_dtype.num_bits
        eff_n = max(1, layer.shape_n - layer.pad_shape_n)
        eff_k = max(1, layer.shape_k - layer.pad_shape_k)
        tile_cache = self._get_layer_tile_cache(problem)

        valid_bks = self._valid_bks(problem)
        if not valid_bks:
            return
        valid_bns = self._valid_block_ns(problem, (128, 256))
        if not valid_bns:
            return
        valid_2cta_bns = self._valid_2cta_block_ns(problem, (128, 256))

        # Order bks: primary bk balances stage residency (>= 3 stages) and K-loop amortization.
        stage_k = 1024 // a_bits
        double_k = 2 * stage_k
        half_k = 512 // a_bits
        eff_m = self._moe_tpe(problem) if is_moe else float(problem.shape_m)
        is_sm103_fp4 = device.sm_version in (103, 107) and a_bits == 4
        is_sm103_blk_a8 = device.sm_version in (103, 107) and a_bits == 8 and layer.use_block_scaled_mma
        allow_double_k_primary = (
            a_bits >= 8
            and eff_k >= 1024
            and (eff_m <= 64.0 or (is_sm103_blk_a8 and not is_moe and eff_m <= 512.0 and eff_k >= 2048))
        )
        if is_sm103_fp4:
            # For deep-K FP4 (A=0.5B/elem), bk=512 fits >=4 stages and halves K-iters;
            # mixed-width int2/int3 benefits up to m<=256 (int3 across all M), raw FP4 up to m<=64.
            want_fp4_double_k = (
                not is_moe
                and eff_k >= 2048
                and double_k in valid_bks
                and (eff_m <= 64.0 or (not is_raw_weight and (layer.b_dtype.num_bits == 3 or eff_m <= 256.0)))
            )
            if want_fp4_double_k:
                primary_bk = double_k
            else:
                primary_bk = stage_k if stage_k in valid_bks else valid_bks[0]
        elif allow_double_k_primary and eff_k >= 3 * double_k and double_k in valid_bks:
            primary_bk = double_k
        elif stage_k in valid_bks:
            primary_bk = stage_k
        else:
            primary_bk = valid_bks[0]
        alt_bks = [bk for bk in valid_bks if bk != primary_bk]

        branches: list[dict[str, Any]] = []
        seen_keys: set[tuple] = set()

        def emit(
            bm: int,
            bn: int,
            bk: int,
            *,
            cta_group: int = 1,
            ctas: int = 1,
            sk_override: bool | None = None,
            emit_alt_sk: bool = False,
        ) -> bool:
            if len(branches) >= self.max_candidates:
                return False
            if cta_group == 2 and (bn not in valid_2cta_bns or ctas != 1):
                return False
            if cta_group == 1 and bn not in valid_bns and not (is_moe and is_raw_weight and bn == 512):
                return False
            tile = self._make_umma_tile(
                problem,
                bm,
                bn,
                bk,
                cta_group=cta_group,
                ctas=ctas,
                max_stages=8,
                tile_cache=tile_cache,
            )
            if tile is None:
                return False
            if ctas >= 2 and bm >= 64 and tile["num_stages"] <= 2:
                return False
            schedules = (sk_override,) if sk_override is not None else self._pick_schedules(problem, tile)
            if not emit_alt_sk:
                schedules = schedules[:1]
            added = False
            for use_sk in schedules:
                if len(branches) >= self.max_candidates:
                    break
                if use_sk and self._disallows_stream_k(problem, tile):
                    continue
                cfg = self._apply_schedule(problem, tile, use_sk)
                key = self._config_key(cfg)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                branches.append(cfg)
                added = True
            return added

        bn_primary = 128 if 128 in valid_bns else valid_bns[0]
        bn_wide = 256 if 256 in valid_bns else None

        if is_moe:
            tpe = self._moe_tpe(problem)
            n_tiles_128 = max(1, math.ceil(eff_n / bn_primary))
            exp_tiles_8 = self._moe_profile(problem, 8).expected_m_blocks * n_tiles_128
            k_iters_primary = math.ceil(eff_k / primary_bk)
            is_short_k = eff_k <= 768 or k_iters_primary <= 5

            if tpe <= 32.0:
                # Regime 1 (MoE Small-M): low tokens/expert; underfilled grid uses SK on deep K,
                # multi-wave grid favors 2-CTA residency to hide epilogue & dequant latency.
                bm_lead = min(32, max(8, self._align_m(problem, max(8, math.ceil(tpe * 1.25)), 1)))
                is_underfilled_deep_k = exp_tiles_8 < 0.70 * num_sms and eff_k >= 2048
                if is_underfilled_deep_k:
                    emit(8, bn_primary, primary_bk, ctas=1, sk_override=True)
                    for abk in alt_bks:
                        emit(8, bn_primary, abk, ctas=1, sk_override=True)
                    emit(8, bn_primary, primary_bk, ctas=1, sk_override=False)
                    if bn_wide is not None:
                        emit(8, bn_wide, primary_bk, ctas=1, sk_override=True)
                        emit(8, bn_wide, primary_bk, ctas=1, sk_override=False)
                else:
                    # Multi-wave small-M MoE: ctas=2 (bn=128) dominates on TS & SS UMMA.
                    if not emit(bm_lead, bn_primary, primary_bk, ctas=2, sk_override=False):
                        emit(bm_lead, bn_primary, primary_bk, ctas=1, sk_override=False)
                    if bn_wide is not None:
                        emit(bm_lead, bn_wide, primary_bk, ctas=1, sk_override=False)
                    emit(bm_lead, bn_primary, primary_bk, ctas=1, sk_override=False)
                    for abk in alt_bks:
                        emit(bm_lead, bn_primary, abk, ctas=2, sk_override=False)
                        emit(bm_lead, bn_primary, abk, ctas=1, sk_override=False)
                    # Explore tighter or wider bm & higher ctas for bm <= 16.
                    alt_bm = 8 if bm_lead > 8 else 16
                    emit(alt_bm, bn_primary, primary_bk, ctas=2, sk_override=False)
                    if bm_lead <= 16:
                        emit(bm_lead, bn_primary, primary_bk, ctas=4, sk_override=False)
                        emit(bm_lead, bn_primary, primary_bk, ctas=3, sk_override=False)
                    if bn_wide is not None:
                        for abk in alt_bks:
                            emit(bm_lead, bn_wide, abk, ctas=1, sk_override=False)
            elif tpe <= 128.0:
                # Regime 2 (MoE Medium-M): balance ctas=2 (TS/dequant latency hiding) vs bn=256 / 2-CTA SS.
                bm_c2 = min(128, max(32, self._align_m(problem, math.ceil(tpe * 1.15), 1)))
                bm_c1 = min(160, max(48, self._align_m(problem, math.ceil(tpe * 1.15), 1)))
                if is_raw_weight:
                    emit(bm_c2, bn_primary, primary_bk, ctas=2, sk_override=False)
                    if bn_wide is not None:
                        emit(bm_c1, bn_wide, primary_bk, ctas=1, sk_override=False)
                    if 128 in valid_2cta_bns and tpe >= 48.0:
                        emit(bm_c1, 128, primary_bk, cta_group=2, ctas=1, sk_override=False)
                    emit(bm_c1, bn_primary, primary_bk, ctas=1, sk_override=False)
                else:
                    if bn_wide is not None and not is_short_k:
                        emit(bm_c1, bn_wide, primary_bk, ctas=1, sk_override=False)
                    emit(bm_c2, bn_primary, primary_bk, ctas=2, sk_override=False)
                    if bn_wide is not None and is_short_k:
                        emit(bm_c1, bn_wide, primary_bk, ctas=1, sk_override=False)
                    emit(bm_c1, bn_primary, primary_bk, ctas=1, sk_override=False)
                    if 128 in valid_2cta_bns and tpe >= 64.0:
                        emit(bm_c1, 128, primary_bk, cta_group=2, ctas=1, sk_override=False)
                for abk in alt_bks:
                    emit(bm_c2, bn_primary, abk, ctas=2, sk_override=False)
                    if bn_wide is not None:
                        emit(bm_c1, bn_wide, abk, ctas=1, sk_override=False)
                    emit(bm_c1, bn_primary, abk, ctas=1, sk_override=False)
                for extra_bm in (64, 96, 128):
                    emit(extra_bm, bn_primary, primary_bk, ctas=2, sk_override=False)
                    if bn_wide is not None:
                        emit(extra_bm, bn_wide, primary_bk, ctas=1, sk_override=False)
            else:
                # Regime 3 (MoE Large-M): saturated compute-bound MoE.
                bm_big = min(224, max(128, self._align_m(problem, math.ceil(tpe * 0.85), 1)))
                bm_c2 = min(128, max(80, self._align_m(problem, math.ceil(tpe * 0.5), 1)))
                if is_raw_weight:
                    if is_short_k:
                        emit(bm_c2, bn_primary, primary_bk, ctas=2, sk_override=False)
                        emit(bm_big, bn_primary, primary_bk, ctas=1, sk_override=False)
                    else:
                        if 128 in valid_2cta_bns:
                            emit(bm_big, 128, primary_bk, cta_group=2, ctas=1, sk_override=False)
                        emit(bm_big, bn_primary, primary_bk, ctas=1, sk_override=False)
                        emit(bm_c2, bn_primary, primary_bk, ctas=2, sk_override=False)
                    if bn_wide is not None:
                        emit(min(192, bm_big), bn_wide, primary_bk, ctas=1, sk_override=False)
                else:
                    # TS UMMA MoE: bn=256 (ctas=1) leads on large-M MoE; bn=128 ctas=1/2 follow.
                    if bn_wide is not None and not is_short_k:
                        emit(min(192, bm_big), bn_wide, primary_bk, ctas=1, sk_override=False)
                    if is_short_k:
                        emit(bm_c2, bn_primary, primary_bk, ctas=2, sk_override=False)
                        if bn_wide is not None:
                            emit(min(128, bm_big), bn_wide, primary_bk, ctas=1, sk_override=False)
                        emit(bm_big, bn_primary, primary_bk, ctas=1, sk_override=False)
                    else:
                        emit(bm_big, bn_primary, primary_bk, ctas=1, sk_override=False)
                        emit(bm_c2, bn_primary, primary_bk, ctas=2, sk_override=False)
                    if 128 in valid_2cta_bns and not is_short_k:
                        emit(bm_big, 128, primary_bk, cta_group=2, ctas=1, sk_override=False)
                for abk in alt_bks:
                    emit(bm_big, bn_primary, abk, ctas=1, sk_override=False)
                    emit(bm_c2, bn_primary, abk, ctas=2, sk_override=False)
                    if bn_wide is not None:
                        emit(min(192, bm_big), bn_wide, abk, ctas=1, sk_override=False)
                for extra_bm in (128, 160, 192, 224):
                    emit(extra_bm, bn_primary, primary_bk, ctas=1, sk_override=False)
                    if bn_wide is not None:
                        emit(extra_bm, bn_wide, primary_bk, ctas=1, sk_override=False)
        else:
            # Dense UMMA: 3-regime constructive branches.
            m = problem.shape_m
            n_tiles_128 = max(1, math.ceil(eff_n / bn_primary))
            is_short_k = eff_k <= 2 * stage_k
            bm_tight = min(256, max(8, self._align_m(problem, m, 1)))
            sat_tiles = math.ceil(m / 128) * n_tiles_128

            if m <= 32:
                # Regime 1 (Dense Small-M): tight bm matching M; bn=128 + bn=256 + alt bk + ctas=2.
                emit(bm_tight, bn_primary, primary_bk, ctas=1, emit_alt_sk=True)
                if bn_wide is not None:
                    emit(bm_tight, bn_wide, primary_bk, ctas=1, emit_alt_sk=False)
                for abk in alt_bks:
                    emit(bm_tight, bn_primary, abk, ctas=1, emit_alt_sk=False)
                emit(bm_tight, bn_primary, primary_bk, ctas=2, emit_alt_sk=False)
                if bn_wide is not None:
                    emit(bm_tight, bn_wide, primary_bk, ctas=1, emit_alt_sk=True)
                    for abk in alt_bks:
                        emit(bm_tight, bn_wide, abk, ctas=1, emit_alt_sk=False)
                for abk in alt_bks:
                    emit(bm_tight, bn_primary, abk, ctas=2, emit_alt_sk=False)
                if bm_tight > 8:
                    emit(max(8, bm_tight // 2), bn_primary, primary_bk, ctas=1, emit_alt_sk=False)
            elif m <= 256 or sat_tiles < 2 * num_sms:
                # Regime 2 (Dense Wave-Transition): wave-matched bm on bn=128, plus ctas=2/2-CTA/bn=256.
                bm_w1 = self._wave_matched_bm(
                    problem, bn=bn_primary, ctas=1, cta_group=1, max_bm=256, min_bm=16
                )
                bm_w2 = self._wave_matched_bm(
                    problem, bn=bn_primary, ctas=2, cta_group=1, max_bm=128, min_bm=16
                )
                prefer_c2 = (
                    is_short_k and not is_raw_weight and (math.ceil(m / bm_w2) * n_tiles_128 >= num_sms)
                ) or (m >= 512 and n_tiles_128 <= 4)
                if prefer_c2:
                    emit(bm_w2, bn_primary, primary_bk, ctas=2, emit_alt_sk=False)
                    emit(bm_w1, bn_primary, primary_bk, ctas=1, emit_alt_sk=False)
                else:
                    emit(bm_w1, bn_primary, primary_bk, ctas=1, emit_alt_sk=False)
                    emit(bm_w2, bn_primary, primary_bk, ctas=2, emit_alt_sk=False)
                if alt_bks:
                    emit(bm_w1, bn_primary, alt_bks[0], ctas=1, emit_alt_sk=False)
                if 128 in valid_2cta_bns and m >= 96 and not is_short_k:
                    bm_2cta = self._wave_matched_bm(
                        problem, bn=128, ctas=1, cta_group=2, max_bm=256, min_bm=64
                    )
                    emit(bm_2cta, 128, primary_bk, cta_group=2, ctas=1, emit_alt_sk=False)
                if bn_wide is not None:
                    bm_wide = self._wave_matched_bm(
                        problem, bn=bn_wide, ctas=1, cta_group=1, max_bm=256, min_bm=16
                    )
                    emit(bm_wide, bn_wide, primary_bk, ctas=1, emit_alt_sk=False)
                # Alt schedule on primary + alt bk branches.
                emit(bm_w1, bn_primary, primary_bk, ctas=1, emit_alt_sk=True)
                for abk in alt_bks:
                    emit(bm_w1, bn_primary, abk, ctas=1, emit_alt_sk=False)
                    emit(bm_w2, bn_primary, abk, ctas=2, emit_alt_sk=False)
                if bm_tight != bm_w1:
                    emit(bm_tight, bn_primary, primary_bk, ctas=1, emit_alt_sk=False)
                if 128 in valid_2cta_bns and m >= 64:
                    for abk in alt_bks:
                        emit(min(256, max(64, self._align_m(problem, m, 2))), 128, abk, cta_group=2, ctas=1)
                if bn_wide is not None:
                    for abk in alt_bks:
                        emit(bm_wide, bn_wide, abk, ctas=1, emit_alt_sk=False)
            else:
                # Regime 3 (Dense Saturated Compute-Bound): large M, multi-wave SM saturation.
                bm_1cta = self._wave_matched_bm(
                    problem, bn=bn_primary, ctas=1, cta_group=1, max_bm=256, min_bm=128
                )
                bm_2cta = self._wave_matched_bm(problem, bn=128, ctas=1, cta_group=2, max_bm=256, min_bm=128)
                bm_c2 = self._wave_matched_bm(
                    problem, bn=bn_primary, ctas=2, cta_group=1, max_bm=128, min_bm=64
                )
                use_2cta_lead = (
                    128 in valid_2cta_bns
                    and not is_short_k
                    and eff_k >= 1024
                    and (is_raw_weight or eff_n >= 1024)
                )
                if is_short_k and not is_raw_weight:
                    # Short-K TS UMMA (e.g. mxfp4_int2 K=384): 2-CTA residency hides epilogue & dequant.
                    emit(bm_c2, bn_primary, primary_bk, ctas=2, emit_alt_sk=False)
                    emit(bm_1cta, bn_primary, primary_bk, ctas=1, emit_alt_sk=False)
                    if 128 in valid_2cta_bns:
                        emit(bm_2cta, 128, primary_bk, cta_group=2, ctas=1, emit_alt_sk=False)
                    if bn_wide is not None:
                        emit(min(192, bm_1cta), bn_wide, primary_bk, ctas=1, emit_alt_sk=False)
                elif use_2cta_lead:
                    emit(bm_2cta, 128, primary_bk, cta_group=2, ctas=1, emit_alt_sk=False)
                    emit(bm_1cta, bn_primary, primary_bk, ctas=1, emit_alt_sk=False)
                    emit(bm_c2, bn_primary, primary_bk, ctas=2, emit_alt_sk=False)
                    if bn_wide is not None:
                        emit(min(192, bm_1cta), bn_wide, primary_bk, ctas=1, emit_alt_sk=False)
                else:
                    emit(bm_1cta, bn_primary, primary_bk, ctas=1, emit_alt_sk=False)
                    if 128 in valid_2cta_bns:
                        emit(bm_2cta, 128, primary_bk, cta_group=2, ctas=1, emit_alt_sk=False)
                    emit(bm_c2, bn_primary, primary_bk, ctas=2, emit_alt_sk=False)
                    if bn_wide is not None:
                        emit(min(192, bm_1cta), bn_wide, primary_bk, ctas=1, emit_alt_sk=False)

                for abk in alt_bks:
                    if 128 in valid_2cta_bns and not is_short_k:
                        emit(bm_2cta, 128, abk, cta_group=2, ctas=1, emit_alt_sk=False)
                    emit(bm_1cta, bn_primary, abk, ctas=1, emit_alt_sk=False)
                    emit(bm_c2, bn_primary, abk, ctas=2, emit_alt_sk=False)
                emit(bm_1cta, bn_primary, primary_bk, ctas=1, emit_alt_sk=True)
                if 128 in valid_2cta_bns:
                    emit(bm_2cta, 128, primary_bk, cta_group=2, ctas=1, emit_alt_sk=True)
                if 256 in valid_2cta_bns and not is_short_k:
                    emit(min(192, bm_2cta), 256, primary_bk, cta_group=2, ctas=1, emit_alt_sk=False)
                for extra_bm in (128, 192, 256):
                    emit(extra_bm, bn_primary, primary_bk, ctas=1, emit_alt_sk=False)

        # Fallback to half_k if resource constraints excluded all deeper-K candidates.
        if not branches and half_k in valid_bks:
            fallback_bm = min(128, max(8, self._align_m(problem, problem.shape_m, 1)))
            for bn in valid_bns:
                emit(fallback_bm, bn, half_k, ctas=1)

        if not branches:
            return
        yield from self._finalize_proposed_configs(problem, branches)

    def _refine_cta_group_and_residency(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        validate,
    ) -> Iterator[dict[str, Any]]:
        bm, bn, bk = config["block_shape"]
        cta_group = config.get("umma_cta_group_size", 1)
        target_stages = min(8, max(config["num_stages"], 6))
        dequant_wgs = config.get("umma_num_dequant_warpgroups", 1)

        if cta_group == 1:
            is_moe = self._is_moe(problem)
            if is_moe and bm <= 16 and bn == 128:
                max_ctas = 4
            elif is_moe and bm <= 48 and bn == 128:
                max_ctas = 3
            else:
                max_ctas = 2
            if is_moe:
                next_cta = config["num_ctas_per_sm"] + 1
                cta_choices: tuple[int, ...] = (next_cta,) if next_cta <= max_ctas else ()
            else:
                alt = 2 if config["num_ctas_per_sm"] == 1 else 1
                max_dp_ctas = self._max_useful_dp_ctas(problem, config)
                if not config["use_stream_k"] and alt > max_dp_ctas:
                    cta_choices = ()
                else:
                    cta_choices = (alt,)
            device = problem.device
            assert device.num_sms is not None
            total_tiles = math.ceil(problem.shape_m / bm) * math.ceil(
                (problem.layer_config.shape_n - problem.layer_config.pad_shape_n) / bn
            )
            for alt_cta in cta_choices:
                next_sk = config["use_stream_k"]
                if not is_moe and next_sk and total_tiles % max(1, device.num_sms * alt_cta) == 0:
                    next_sk = False
                stage_opts = (
                    range(config["num_stages"], 1, -1)
                    if alt_cta > config["num_ctas_per_sm"]
                    else (config["num_stages"],)
                )
                for next_stages in stage_opts:
                    cta_base = config | {
                        "num_ctas_per_sm": alt_cta,
                        "num_stages": next_stages,
                        "raster_group_m": None,
                    }
                    cta_cfg = validate(self._apply_schedule(problem, cta_base, next_sk))
                    if cta_cfg is not None:
                        yield cta_cfg
                        break
        else:
            one_cta_tile = self._make_umma_tile(
                problem,
                bm,
                bn,
                bk,
                cta_group=1,
                ctas=1,
                max_stages=target_stages,
                dequant_warpgroups=dequant_wgs,
                output_chunk_rows=32,
            )
            if one_cta_tile is not None:
                evict_weights = self._default_evict_weights(problem, one_cta_tile["block_shape"][0])
                one_cta_cfg = validate(
                    self._apply_schedule(
                        problem,
                        one_cta_tile | {"evict_weights_first": evict_weights},
                        config["use_stream_k"],
                    )
                )
                if one_cta_cfg is not None:
                    yield one_cta_cfg

    def refine(
        self, problem: TuningProblem, config: dict[str, Any], *, level: int = 1
    ) -> Iterator[dict[str, Any]]:
        if level <= 0 or not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        bm, bn, bk = config["block_shape"]
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        cta_group = config.get("umma_cta_group_size", 1)
        m_tiles = math.ceil(problem.shape_m / bm)
        n_groups = math.ceil(shape_n / (bn * cta_group))
        k_iters = math.ceil(shape_k / bk)
        is_moe = self._is_moe(problem)
        is_indexed = problem.gemm_type == GemmType.INDEXED
        seen = {self._config_key(config)}

        def validate(candidate: dict[str, Any] | None) -> dict[str, Any] | None:
            if candidate is None:
                return None
            key = self._config_key(candidate)
            if key in seen or not self._fits_config(problem, candidate):
                return None
            seen.add(key)
            return candidate

        allow_moe_sk_flip = problem.gemm_type == GemmType.GROUPED_CONTIGUOUS and not config["use_stream_k"]
        can_flip_sk = (level >= 2 or not is_moe or allow_moe_sk_flip) and self._can_flip_stream_k_in_refine(
            problem, config
        )
        if can_flip_sk:
            next_sk = not config["use_stream_k"]
            flip_base = config
            if not is_moe and not next_sk:
                max_dp_ctas = self._max_useful_dp_ctas(problem, config)
                if config["num_ctas_per_sm"] > max_dp_ctas:
                    flip_base = config | {"num_ctas_per_sm": max_dp_ctas}
            flipped = validate(self._apply_schedule(problem, flip_base, next_sk))
            if flipped is not None:
                yield flipped

        max_stages = min(8, max(2, k_iters))
        if level >= 2:
            stage_list = [s for s in range(2, max_stages + 1) if s != config["num_stages"]]
        else:
            stage_deltas = (1,) if (not is_moe and config["num_stages"] <= 4) else (1, -1)
            stage_list = [
                config["num_stages"] + d for d in stage_deltas if 2 <= config["num_stages"] + d <= max_stages
            ]
        for next_stages in stage_list:
            staged = validate(self._with_num_stages(problem, config, next_stages))
            if staged is not None:
                yield staged

        can_bump_dequant_wgs = (
            not is_moe
            and not layer.use_raw_weight
            and not layer.use_flat_weight
            and config.get("umma_num_dequant_warpgroups", 1) == 1
        )
        if can_bump_dequant_wgs:
            dequant_cfg = validate(config | {"umma_num_dequant_warpgroups": 2})
            if dequant_cfg is not None:
                yield dequant_cfg

        # Explore epilogue output chunk sizes for both 1-CTA and 2-CTA groups.
        current_chunk_rows = config.get("output_chunk_rows", 0)
        if is_moe:
            chunk_choices: tuple[int, ...] = (0,) if current_chunk_rows != 0 else ()
        elif current_chunk_rows == 32:
            chunk_choices = (0,)
        elif current_chunk_rows == 0:
            chunk_choices = (32,)
        else:
            chunk_choices = (32, 0)
        for alt_chunk_rows in chunk_choices:
            if alt_chunk_rows > bm:
                continue
            chunk_cfg = validate(config | {"output_chunk_rows": alt_chunk_rows})
            if chunk_cfg is not None:
                yield chunk_cfg

        yield from self._refine_cta_group_and_residency(problem, config, validate=validate)

        # Tune producer/consumer unroll and non-TMA A for dequantized or small-M tiles.
        if (not layer.use_raw_weight and is_moe) or level >= 2:
            cur_stages = config["num_stages"]
            unroll_pairs = (
                ((1, 1), (1, 2), (2, 2), (2, 4), (1, cur_stages)) if level >= 2 else ((1, 2), (2, 2), (2, 4))
            )
            for prod_unroll, cons_unroll in unroll_pairs:
                if prod_unroll > cur_stages or cons_unroll > cur_stages:
                    continue
                unroll_cfg = validate(
                    config | {"producer_stage_unroll": prod_unroll, "consumer_stage_unroll": cons_unroll}
                )
                if unroll_cfg is not None:
                    yield unroll_cfg
        if is_moe:
            if not is_indexed:
                tma_c_cfg = validate(config | {"use_tma_c": not config.get("use_tma_c", True)})
                if tma_c_cfg is not None:
                    yield tma_c_cfg
                if bm <= 64:
                    current_tma_a = bool(config.get("use_tma_a", True))
                    tma_a_patch: dict[str, Any] = {"use_tma_a": not current_tma_a}
                    if not current_tma_a:
                        tma_a_patch["umma_split_async_loads"] = False
                    tma_a_cfg = validate(config | tma_a_patch)
                    if tma_a_cfg is not None:
                        yield tma_a_cfg
            if (
                not config.get("use_tma_a", True)
                and layer.supports_umma_split_async_loads
                and not layer.is_block_weight_scale
            ):
                alt_split = not bool(config.get("umma_split_async_loads", False))
                split_cfg = validate(config | {"umma_split_async_loads": alt_split})
                if split_cfg is not None:
                    yield split_cfg
        elif m_tiles == 1 and bm <= 32 and config.get("use_tma_a", False):
            tma_a_cfg = validate(config | {"use_tma_a": False})
            if tma_a_cfg is not None:
                yield tma_a_cfg

        yield from self._refine_evict_and_raster(
            problem,
            config,
            level=level,
            validate=validate,
            m_tiles=m_tiles,
            n_tiles=n_groups,
            n_groups=n_groups,
            cluster_size=cta_group,
            multi_cast_a=cta_group,
            allow_moe_evict=False,
            allowed_moe_rasters=(1, 4, 8, 16),
        )
