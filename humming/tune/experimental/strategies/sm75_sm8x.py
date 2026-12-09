import math
from collections.abc import Iterator
from typing import Any, ClassVar

from humming import dtypes
from humming.tune.candidate import TuningProblem
from humming.tune.experimental.strategies.base import BaseMmaStrategy, _ProblemEvalContext, _TileStatic
from humming.utils.math import round_up

_CLEAN_M_STEPS = (8, 16, 32, 48, 64, 80, 96, 112, 128)


class Sm75Sm8xMmaStrategy(BaseMmaStrategy):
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

        is_a16 = a_dtype.num_bits == 16
        if is_a16:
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
        if a_dtype.is_floating_point_type and layer.b_dtype.is_integer_type and layer.b_dtype.num_bits == 8:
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

    @staticmethod
    def _min_block_m(problem: TuningProblem) -> int:
        a_dtype = problem.layer_config.a_dtype
        return 16 if a_dtype.is_floating_point_type and a_dtype.num_bits < 16 else 8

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

    def _get_schedules(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        eval_ctx: _ProblemEvalContext | None = None,
        tile_static: _TileStatic | None = None,
    ) -> tuple[bool, ...]:
        if eval_ctx is None:
            eval_ctx = self._make_eval_context(problem)
        lctx = eval_ctx.layer
        if not lctx.is_moe and lctx.sm_version >= 80:
            ts = eval_ctx.get_tile_static(config) if tile_static is None else tile_static
            tiles, _, waves = eval_ctx.get_tile_geometry(ts)
            if waves == 1 and 0.80 * lctx.num_sms <= tiles <= lctx.num_sms:
                return (False,)
        return super()._get_schedules(problem, config, eval_ctx=eval_ctx, tile_static=tile_static)

    def _stage_cap(self, problem: TuningProblem, ctas: int, bn: int = 128) -> int:
        if problem.device.sm_version == 80:
            if not self._is_moe(problem) and bn == 64:
                return 6
            # SM80 dense multi-CTA wide tiles only fully unroll <=4 stages; 5 stages drops to
            # unroll=(1, 1) and consumes more unified L1/SMEM for no latency-hiding gain.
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
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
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
        stage_cap = self._stage_cap(problem, ctas, bn)
        top_stages = max(2, min(stage_cap, k_iters))

        # Prefer the deepest pipeline that fits SMEM, using output_chunk_rows=32 only when needed.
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

    def _score_config(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        eval_ctx: _ProblemEvalContext | None = None,
    ) -> float:
        """Physical SM-cycle latency estimator for SM75/SM8x MMA (smaller = faster)."""
        if eval_ctx is None:
            eval_ctx = self._make_eval_context(problem)
        device = problem.device
        assert device.num_sms is not None
        use_sk = bool(config["use_stream_k"])
        lctx = eval_ctx.layer
        ts = eval_ctx.get_tile_static(config)
        bm, bn, bk = ts.bm, ts.bn, ts.bk
        wm, wn, wk = ts.wm, ts.wn, ts.wk
        ctas = ts.ctas
        stages = ts.stages
        a_bits = lctx.a_bits
        k_scale = lctx.k_scale
        is_moe = lctx.is_moe
        warps_m, warps_k, math_warps = ts.warps_m, ts.warps_k, ts.math_warps
        tiles = eval_ctx.get_tile_geometry(ts)[0]
        shape_n = lctx.shape_n

        has_partial = self._has_partial_accum(problem)

        active_ctas = ctas if use_sk else min(ctas, max(1, (tiles + device.num_sms - 1) // device.num_sms))
        total_warps = math_warps * active_ctas

        sat_warps = (device.max_threads_per_sm // 32) / 4.0
        occ_ratio = total_warps / max(1.0, sat_warps)
        if occ_ratio >= 1.0:
            occ_factor = 1.0
        elif occ_ratio >= 0.75:
            occ_factor = 1.08
        elif occ_ratio >= 0.50:
            occ_factor = 1.24
        else:
            occ_factor = 1.55
        per_cta_eff = 1.75 if math_warps < 4 else 1.0
        mem_warp_eff = per_cta_eff * (1.0 if total_warps >= 8 else (1.12 if total_warps >= 4 else 1.32))
        alu_warp_div = 6.0 if is_moe else 4.0
        alu_warp_eff = min(1.0, total_warps / alu_warp_div) / per_cta_eff

        extra_iter_clk = 0.0
        if has_partial and bk > 64 * k_scale:
            extra_iter_clk += 150.0 * (bk / (64.0 * k_scale) - 1.0)
        if has_partial and total_warps <= 4:
            extra_iter_clk += 110.0 if total_warps == 4 else 200.0
        if a_bits == 16 and (wk >= 256 or (bk >= 256 and bn >= 128)):
            extra_iter_clk += 95.0
        split_k_epilogue = 0.0
        if is_moe and warps_k >= 4 and shape_n > 256:
            extra_iter_clk += 95.0 * (warps_k - 2)
            split_k_epilogue = 240.0 * (warps_k - 2)

        accum_div = 64 if problem.use_f16_accum else 32
        total_acc = ((wm * wn) // accum_div) * (2 if has_partial else 1)
        iter_mult = 1.0
        if device.sm_version >= 80 and total_acc >= 96 and stages <= 2:
            iter_mult *= 1.32
        elif device.sm_version >= 80 and total_acc >= 112 and stages <= 3:
            iter_mult *= 1.18
        elif device.sm_version < 80 and math_warps <= 4 and active_ctas == 1:
            if is_moe and a_bits < 16 and bm > 64:
                iter_mult *= 1.38
            elif total_acc >= 96:
                iter_mult *= 1.20
        if is_moe and device.sm_version < 80 and bn >= 256 and bk >= 128 and active_ctas == 1 and stages <= 3:
            iter_mult *= 1.48

        is_a800 = device.sm_version in (80, 87)
        mem_lat_clk = 240.0 if device.sm_version < 80 else (480.0 if is_a800 else 400.0)
        eff_bm_tc = float(max(bm, 8)) if is_moe else float(max(bm, 16))
        spill_excess = ts.spill_partial if has_partial else ts.spill_no_partial
        return self._score_physical_cycles(
            problem,
            config,
            mma_type="mma",
            eff_bm_tc=eff_bm_tc,
            warps_m_dequant=warps_m,
            tc_warp_eff=occ_factor * per_cta_eff,
            alu_warp_eff=alu_warp_eff,
            mem_warp_eff=mem_warp_eff,
            mem_lat_clk=mem_lat_clk,
            loop_overhead_clk=95.0,
            extra_iter_clk=extra_iter_clk,
            iter_mult=iter_mult,
            spill_excess=spill_excess,
            math_warps=math_warps,
            sk_drain_mult=1.70 if is_a800 else 1.30,
            sk_barrier_clk=360.0 if is_a800 else 260.0,
            epilogue_base_clk=150.0 + split_k_epilogue,
            eval_ctx=eval_ctx,
            tile_static=ts,
        )

    @staticmethod
    def _iter_candidate_warps(
        *,
        bm: int,
        bn: int,
        bk: int,
        a_bits: int,
        k_scale: int,
        batch_invariant: bool,
        is_moe: bool = False,
    ) -> list[tuple[int, int, int]]:
        wm_main = 64 if bm == 128 else bm
        min_wk = 32 * k_scale
        half_k = bk // 2
        can_split_k = not batch_invariant and half_k >= min_wk
        warps: list[tuple[int, int, int]] = []

        if bn == 256:
            warps.append((wm_main, 64, bk))
            if is_moe and bm >= 32 and bm % 32 == 0 and bm < 128:
                warps.append((bm // 2, 64, bk))
            if (a_bits < 16 and bm <= 96) or (is_moe and bm <= 128):
                warps.append((bm, 32, bk))
        elif bn == 128:
            warps.append((wm_main, 32, bk))
            warps.append((wm_main, 64, bk))
            if is_moe and bm == 128:
                warps.append((128, 32, bk))
            if bm <= 96 and a_bits < 16:
                warps.append((bm, 16, bk))
            if can_split_k and bk >= 128 * k_scale:
                warps.append((wm_main, 64, half_k))
                if a_bits < 16:
                    warps.append((wm_main, 32, half_k))
        else:  # bn == 64
            if a_bits < 16:
                warps.append((wm_main, 16, bk))
            if can_split_k and bk >= 128 * k_scale:
                warps.append((bm, 64, min_wk))
                if bk == 128 * k_scale and ((is_moe and 16 <= bm <= 64) or 48 <= bm <= 64):
                    warps.append((bm, 32, min_wk))
            if bm >= 32 and bm % 32 == 0:
                warps.append((bm // 2, 32, bk))
            warps.append((wm_main, 32, bk))
            if can_split_k:
                if a_bits < 16 and bm <= 64:
                    warps.append((bm, 16, half_k))
                warps.append((bm, 32, half_k))
                warps.append((bm, 64, half_k))
        return list(dict.fromkeys(warps))

    def _propose_candidates(
        self, problem: TuningProblem, *, batch_invariant: bool
    ) -> Iterator[dict[str, Any]]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        a_bits = layer.a_dtype.num_bits
        b_bits = layer.b_dtype.num_bits
        k_scale = self._k_scale(problem)
        base_min_bm = self._min_block_m(problem)
        min_bm = max(16, base_min_bm) if (batch_invariant and device.sm_version != 75) else base_min_bm
        has_partial = self._has_partial_accum(problem)
        is_large_smem = device.max_smem_size > 128 * 1024

        is_moe = self._is_moe(problem)
        eff_m = self._moe_tpe(problem) if is_moe else float(shape_m)
        raw_bks_a16: tuple[int, ...] = (32, 64, 128, 256) if eff_m <= 48 else (32, 64, 128)
        bks = [
            bk_a16 * k_scale
            for bk_a16 in raw_bks_a16
            if layer.shape_k % (bk_a16 * k_scale) == 0
            and self._is_depth_aligned_to_scales(problem, bk_a16 * k_scale)
            and (
                not (batch_invariant and has_partial)
                or self._is_bi_partial_accum_depth_valid(problem, bk_a16 * k_scale)
            )
        ]
        if not bks:
            return

        def align_bm(rows: int) -> int:
            step = 16 if (rows >= 16 or min_bm >= 16) else 8
            return min(128, max(min_bm, round_up(rows, step)))

        eval_ctx = self._make_eval_context(problem)
        pool: list[dict[str, Any]] = []
        seen_keys: set[tuple] = set()
        tile_cache = eval_ctx.layer.tile_cache
        fixed_schedules = (False,) if batch_invariant else None
        max_accum_regs = 96 if (has_partial and a_bits != b_bits and is_large_smem) else 128

        for bn in (64, 128, 256):
            if layer.shape_n % bn != 0:
                continue
            if not is_moe and shape_m <= 16 and bn == 256 and math.ceil(shape_n / 128) < device.num_sms:
                continue
            block_ms = self._dynamic_block_m_candidates(
                problem,
                bn,
                min_bm=min_bm,
                max_bm=128,
                align_fn=align_bm,
                ctas_options=(1, 2),
                anchors=(32, 48, 64, 80, 96, 128),
                clean_steps=_CLEAN_M_STEPS,
            )
            if not is_moe and not batch_invariant and shape_m <= 37 and bn <= 128 and min_bm not in block_ms:
                block_ms = [min_bm, *block_ms]
            for bm in block_ms:
                if bm <= 48 and bn <= 128:
                    cta_opts: tuple[int, ...] = (1, 2, 3, 4)
                elif is_moe and bm <= 32 and bn == 256:
                    cta_opts = (1, 2, 3, 4)
                elif bm <= 64 and bn <= 128:
                    cta_opts = (1, 2, 3)
                elif bm <= 96 or bn <= 128:
                    cta_opts = (1, 2)
                else:
                    cta_opts = (1,)

                for bk in bks:
                    warps = self._iter_candidate_warps(
                        bm=bm,
                        bn=bn,
                        bk=bk,
                        a_bits=a_bits,
                        k_scale=k_scale,
                        batch_invariant=batch_invariant,
                        is_moe=is_moe,
                    )
                    for wm, wn, wk in warps:
                        math_warps = (bm // wm) * (bn // wn) * (bk // wk)
                        accum_regs = (wm * wn) // (64 if problem.use_f16_accum else 32)
                        total_accum = accum_regs * (2 if has_partial else 1)
                        if total_accum > max_accum_regs:
                            continue
                        non_accum = 64 + (16 if a_bits != b_bits else 0) + (20 if has_partial else 0)
                        needed_regs = total_accum + non_accum
                        for ctas in cta_opts:
                            # Prevent local-memory register spills from high residency or dual accumulators.
                            avail_regs = min(
                                255, (device.max_registers_per_sm // (math_warps * ctas * 32)) // 8 * 8
                            )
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
                            self._append_scheduled_tile(
                                problem, tile, pool, seen_keys, schedules=fixed_schedules, eval_ctx=eval_ctx
                            )

        if not pool:
            return
        scored = [(self._score_config(problem, cfg, eval_ctx=eval_ctx), cfg) for cfg in pool]

        def get_regime_key(cfg: dict[str, Any]) -> tuple:
            if is_moe:
                ts = eval_ctx.get_tile_static(cfg)
                return (cfg["block_shape"], bool(cfg["use_stream_k"]), eval_ctx.effective_ctas(cfg, ts))
            return (cfg["block_shape"], bool(cfg["use_stream_k"]))

        ranked = self._select_diverse_top_k(
            scored,
            regime_key_fn=get_regime_key,
            axis_fn=lambda cfg: (bool(cfg["use_stream_k"]), cfg["block_shape"][1] >= 128),
            top_k=self.max_candidates,
            diverse_prefix=4,
            axis_ratio_limit=1.55,
            config_key_fn=eval_ctx.config_key,
        )
        yield from self._finalize_proposed_configs(problem, ranked)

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
        can_flip_sk = (
            (not is_moe or config["use_stream_k"] or level >= 2)
            and not problem.use_batch_invariant
            and self._can_flip_stream_k_in_refine(problem, config)
        )
        if can_flip_sk:
            next_sk = not config["use_stream_k"]
            flip_base = config
            if not is_moe and not next_sk and config["num_ctas_per_sm"] > max_dp_ctas:
                flip_base = config | {"num_ctas_per_sm": max_dp_ctas}
            flipped = validate(self._apply_schedule(problem, flip_base, next_sk))
            if flipped is not None:
                yield flipped

        stage_cap = (
            8
            if level >= 2
            else max(self._stage_cap(problem, config["num_ctas_per_sm"], block_n), config["num_stages"])
        )
        max_stages = min(stage_cap, max(2, k_iters))
        if level >= 2:
            stage_candidates_list = [s for s in range(2, max_stages + 1) if s != config["num_stages"]]
        else:
            stage_deltas = (-1,) if is_moe else (1, -1)
            stage_candidates_list = [
                config["num_stages"] + d for d in stage_deltas if 2 <= config["num_stages"] + d <= max_stages
            ]
        for next_stages in stage_candidates_list:
            staged = validate(self._with_num_stages(problem, config, next_stages))
            if staged is not None:
                yield staged

        max_cta = 2 if block_m > 64 else 4
        if not is_moe and not config["use_stream_k"]:
            max_cta = min(max_cta, max_dp_ctas)
        total_tiles = m_tiles * n_tiles
        for delta in (1, -1):
            next_cta = config["num_ctas_per_sm"] + delta
            if 1 <= next_cta <= max_cta:
                next_sk = config["use_stream_k"]
                if not is_moe and next_sk and total_tiles % max(1, device.num_sms * next_cta) == 0:
                    next_sk = False
                stage_candidates = (
                    range(config["num_stages"], 1, -1) if delta > 0 else (config["num_stages"],)
                )
                for next_stages in stage_candidates:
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
            for ws in self._iter_candidate_warps(
                bm=block_m,
                bn=block_n,
                bk=block_k,
                a_bits=layer.a_dtype.num_bits,
                k_scale=self._k_scale(problem),
                batch_invariant=problem.use_batch_invariant,
                is_moe=is_moe,
            )
            if ws != cur_warp
        ]
        if alt_warps:
            eval_ctx = self._make_eval_context(problem)
            seed_score = self._score_config(problem, config, eval_ctx=eval_ctx)
            warp_score_limit = seed_score * 1.12
            scored_warps: list[tuple[float, dict[str, Any]]] = []
            for ws in alt_warps:
                warp_cfg = self._apply_schedule(problem, config | {"warp_shape": ws}, config["use_stream_k"])
                if self._fits_tuning_resources(problem, warp_cfg):
                    warp_score = self._score_config(problem, warp_cfg, eval_ctx=eval_ctx)
                    if level >= 2 or warp_score <= warp_score_limit:
                        scored_warps.append((warp_score, warp_cfg))
            scored_warps.sort(key=lambda item: item[0])
            max_alt_warps = len(scored_warps) if level >= 2 else 1
            for _, warp_cfg in scored_warps[:max_alt_warps]:
                valid_warp = validate(warp_cfg)
                if valid_warp is not None:
                    yield valid_warp

        if level >= 2:
            cur_stages = config["num_stages"]
            for unroll in (1, 2, cur_stages):
                if unroll > cur_stages:
                    continue
                unroll_cfg = validate(
                    config | {"producer_stage_unroll": unroll, "consumer_stage_unroll": unroll}
                )
                if unroll_cfg is not None:
                    yield unroll_cfg

            if self._can_flip_evict_weights(problem, config, m_tiles=m_tiles, max_m_tiles=4):
                evicted = validate(config | {"evict_weights_first": not config["evict_weights_first"]})
                if evicted is not None:
                    yield evicted

            for raster in self._iter_refine_rasters(
                problem,
                config,
                m_groups=m_tiles,
                n_groups=n_tiles,
                max_dense_raster=8,
                allowed_moe_rasters=(1, 4, 8),
            ):
                raster_cfg = validate(config | {"raster_group_m": raster})
                if raster_cfg is not None:
                    yield raster_cfg
        elif config.get("raster_group_m", 1) > 1:
            raster_fallback = validate(config | {"raster_group_m": 1})
            if raster_fallback is not None:
                yield raster_fallback


class Sm75MmaStrategy(Sm75Sm8xMmaStrategy):
    name: ClassVar[str] = "sm75_mma"
    architectures: ClassVar[tuple[int, ...]] = (75,)


class Sm8xMmaStrategy(Sm75Sm8xMmaStrategy):
    name: ClassVar[str] = "sm8x_mma"
    architectures: ClassVar[tuple[int, ...]] = (80, 86, 87, 89)
