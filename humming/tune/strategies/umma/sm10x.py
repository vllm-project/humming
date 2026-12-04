import math
from collections.abc import Iterator
from typing import Any, ClassVar

from humming import dtypes
from humming.config import MmaType
from humming.tune import can_load_row_major_input_scale_with_tma
from humming.tune.candidate import TuningProblem
from humming.tune.sm100 import Sm100UmmaHeuristics
from humming.tune.strategies.mma.base import BaseMmaStrategy
from humming.utils.math import round_up


class Sm10xUmmaStrategy(BaseMmaStrategy):
    """Dense UMMA (mma_type='umma') strategy for Blackwell SM100/103/107/110."""

    name: ClassVar[str] = "sm10x_umma"
    backend: ClassVar[MmaType] = MmaType.UMMA
    architectures: ClassVar[tuple[int, ...]] = (100, 103, 107, 110)
    evict_l2_ratio: ClassVar[float] = 0.30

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
        if layer.shape_n % 128 != 0 or layer.shape_k % (512 // a_dtype.num_bits) != 0:
            return False
        if a_dtype.num_bits == 4 and not layer.use_block_scaled_mma:
            return False
        return True

    def is_applicable(self, problem: TuningProblem) -> bool:
        return self._is_dense_device_match(
            problem, batch_invariant=False
        ) and self._has_supported_dtypes_and_scales(problem)

    @staticmethod
    def _align_m(problem: TuningProblem, rows: int, cta_group: int = 1) -> int:
        is_int8 = problem.layer_config.a_dtype == dtypes.int8
        alignment = 16 if (cta_group == 2 or (is_int8 and rows > 32)) else 8
        return min(256, max(8, round_up(rows, alignment)))

    @staticmethod
    def _default_dequant_warpgroups(problem: TuningProblem, block_n: int, ctas: int) -> int:
        layer = problem.layer_config
        if layer.use_raw_weight or layer.use_flat_weight or layer.use_native_dequant:
            return 1
        a_dtype, b_dtype = layer.a_dtype, layer.b_dtype
        is_aligned_int = b_dtype.is_integer_type and b_dtype.num_bits in (1, 2, 4, 8)
        fits_mantissa = a_dtype.num_bits == 16 and b_dtype.num_bits <= a_dtype.mantissa_bits
        has_stage_scale = layer.is_group_weight_scale or layer.is_block_weight_scale
        if is_aligned_int and fits_mantissa and not has_stage_scale:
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

        if warp != (bm, 32, bk):
            return False
        if bm < 8 or bm > 256 or bm % 8 != 0:
            return False
        if layer.a_dtype == dtypes.int8 and bm > 32 and bm % 16 != 0:
            return False
        if bn not in (128, 256, 512) or layer.shape_n % bn != 0:
            return False
        if bk * a_bits < 512 or layer.shape_k % bk != 0:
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
                and layer.shape_n % (2 * bn) == 0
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

        tmem_cols = Sm100UmmaHeuristics.get_tmem_columns(layer, block, config["num_stages"], ctas, cta_group)
        if tmem_cols * ctas > 512:
            return False

        return self._fits_tuning_resources(problem, config)

    def _get_schedules(self, problem: TuningProblem, config: dict[str, Any]) -> tuple[bool, ...]:
        if self._disallows_stream_k(problem, config):
            return (False,)
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        bm, bn, bk = config["block_shape"]
        stages = config["num_stages"]
        ctas = config["num_ctas_per_sm"]
        cta_group = config.get("umma_cta_group_size", 1)
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        k_iters = math.ceil(shape_k / bk)
        resident_ctas = (device.num_sms // cta_group) * ctas
        output_tiles = math.ceil(problem.shape_m / bm) * math.ceil(shape_n / (bn * cta_group))

        block_alignment = self._stream_k_block_alignment(problem, bk)
        if resident_ctas <= 0 or output_tiles % resident_ctas == 0 or k_iters < max(4, 2 * block_alignment):
            return (False,)

        waves = math.ceil(output_tiles / resident_ctas)
        last_wave = output_tiles % resident_ctas or resident_ctas
        if waves > 10 and last_wave > 0.75 * resident_ctas:
            return (False,)

        # A nearly full single data-parallel wave avoids Stream-K reduction/barrier overhead.
        is_dp_sm_saturated = waves == 1 and output_tiles >= 0.75 * resident_ctas
        stream_work, sk_iters, slices_per_tile = self._simulate_stream_k(problem, config)
        dp_work = waves * k_iters
        sk_overhead = min(stages, 4) + (2.0 * slices_per_tile if slices_per_tile > 1.5 else 0.0)
        can_amortize = sk_iters > 0 and (stream_work + sk_overhead < dp_work)
        use_sk = not is_dp_sm_saturated and can_amortize
        return (use_sk, not use_sk)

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
    ) -> dict[str, Any] | None:
        layer = problem.layer_config
        bm = self._align_m(problem, bm, cta_group)
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
            return None
        if cta_group == 2 and (layer.shape_n % (2 * bn) != 0 or layer.is_block_weight_scale):
            return None

        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(max_stages, k_iters))
        resolved_dequant_wgs = (
            self._default_dequant_warpgroups(problem, bn, ctas)
            if dequant_warpgroups is None
            else dequant_warpgroups
        )
        default_chunk_rows = 32 if (cta_group == 2 or bm > 32) else 0
        resolved_chunk_rows = default_chunk_rows if output_chunk_rows is None else output_chunk_rows
        evict_weights = False if cta_group == 2 else self._default_evict_weights(problem, bm)

        tma_as_fields: dict[str, Any] = {}
        if layer.is_group_input_scale:
            can_load_rows = can_load_row_major_input_scale_with_tma(
                {"mma_type": "umma", "block_shape": (bm, bn, bk)}, layer
            )
            tma_as_fields["use_tma_as"] = bool(problem.use_m_major_input_scale or can_load_rows)

        for num_stages in range(top_stages, 1, -1):
            candidate = {
                "mma_type": "umma",
                "block_shape": (bm, bn, bk),
                "warp_shape": (bm, 32, bk),
                "num_ctas_per_sm": ctas,
                "num_stages": num_stages,
                "producer_stage_unroll": 4,
                "consumer_stage_unroll": 4,
                "output_chunk_rows": resolved_chunk_rows,
                "evict_weights_first": evict_weights,
                "raster_group_m": 1,
                "smem_reuse_mode": "none",
                "use_warp_spec": True,
                "use_tma": True,
                "use_tma_a": True,
                "use_tma_c": True,
                "umma_cta_group_size": cta_group,
                "umma_num_dequant_warpgroups": resolved_dequant_wgs,
            } | tma_as_fields
            if self._fits_config(problem, candidate):
                return candidate | {"raster_group_m": None}
        return None

    def _score_umma_config(self, problem: TuningProblem, config: dict[str, Any]) -> float:
        """Physical SM-cycle latency estimator for Blackwell SM10x UMMA (smaller = faster)."""
        layer = problem.layer_config
        bm, bn, bk = config["block_shape"]
        ctas = config["num_ctas_per_sm"]
        cta_group = config.get("umma_cta_group_size", 1)
        num_dequant_wgs = config.get("umma_num_dequant_warpgroups", 1)

        shape_k = layer.shape_k - layer.pad_shape_k
        is_raw_weight = layer.use_raw_weight
        k_iters = math.ceil(shape_k / bk)

        # Mirror umma.cuh TMEM double-buffering: bn=256 splits 512 cols into 2 output groups (256 cols
        # each), leaving zero/partial spare TMEM cols for large bm so TC stalls during FP32 epilogue.
        output_groups = max(1, bn // 128)
        avail_cols = (512 // max(1, ctas)) // output_groups
        acc_cols = round_up(bm, 32) if (is_raw_weight and cta_group == 2) else bm
        can_overlap_tmem = is_raw_weight and config.get("smem_reuse_mode", "none") == "none"
        spare_cols = max(0, avail_cols - acc_cols) if can_overlap_tmem else 0
        overlap_rows = min(bm, (spare_cols // 32) * 32)
        unoverlapped_frac = max(0.0, (bm - overlap_rows) / max(1, bm)) if is_raw_weight else 0.0
        tmem_epilogue_stall = unoverlapped_frac * (bm * bn * 4.0 / 16.0)

        cluster_epilogue = (1100.0 if k_iters <= 4 else 180.0) if cta_group == 2 else 0.0
        if cta_group == 2 and bm < 64:
            cluster_epilogue += 1200.0

        # Dedicated dequant warpgroups run in parallel with async tcgen05 UMMA.
        alu_warp_eff = 1.0 if num_dequant_wgs >= 2 else 0.55
        return self._score_physical_cycles(
            problem,
            config,
            mma_type="umma",
            eff_bm_tc=float(max(bm, 64 if is_raw_weight else 48)),
            warps_m_dequant=1,
            tc_warp_eff=1.0,
            alu_warp_eff=alu_warp_eff,
            mem_warp_eff=1.0,
            load_eff=0.88,
            dequant_parallel_with_tc=True,
            cta_group_tc_eff=0.85 if cta_group == 2 else 1.0,
            mem_lat_clk=560.0,
            loop_overhead_clk=120.0,
            sk_drain_mult=1.35,
            sk_barrier_clk=380.0,
            epilogue_base_clk=280.0 + cluster_epilogue + tmem_epilogue_stall,
            cold_fill_mult=0.75,
        )

    def _build_candidate_pool(self, problem: TuningProblem) -> list[dict[str, Any]]:
        layer = problem.layer_config
        a_bits = layer.a_dtype.num_bits
        stage_k = 1024 // a_bits
        double_k = 2 * stage_k
        half_k = 512 // a_bits

        preferred_bks = [bk for bk in (double_k, stage_k) if layer.shape_k % bk == 0]
        if not preferred_bks and layer.shape_k % half_k == 0:
            preferred_bks = [half_k]

        pool: list[dict[str, Any]] = []
        seen_keys: set[tuple] = set()

        for cta_group in (1, 2):
            if cta_group == 2 and layer.is_block_weight_scale:
                continue
            min_bm = 32 if cta_group == 2 else 8
            for block_n in (128, 256):
                if layer.shape_n % (block_n * cta_group) != 0:
                    continue
                ctas_opts = (1, 2) if (cta_group == 1 and block_n == 128) else (1,)
                block_ms = self._dynamic_block_m_candidates(
                    problem,
                    block_n,
                    min_bm=min_bm,
                    max_bm=256,
                    align_fn=lambda rows, _cg=cta_group: self._align_m(problem, rows, _cg),
                    ctas_options=ctas_opts,
                    cta_group=cta_group,
                    anchors=(64, 128, 256),
                )
                for bm in block_ms:
                    for bk in preferred_bks:
                        if problem.use_batch_invariant and not self._is_bi_partial_accum_depth_valid(
                            problem, bk
                        ):
                            continue
                        cur_ctas_opts = (1, 2) if (cta_group == 1 and block_n == 128 and bm <= 128) else (1,)
                        for ctas in cur_ctas_opts:
                            tile = self._make_umma_tile(
                                problem,
                                bm,
                                block_n,
                                bk,
                                cta_group=cta_group,
                                ctas=ctas,
                                max_stages=8,
                            )
                            self._append_scheduled_tile(problem, tile, pool, seen_keys)

        # Fallback to half_k if resource constraints excluded all deeper-K candidates.
        if not pool and layer.shape_k % half_k == 0:
            for block_n in (128, 256):
                if layer.shape_n % block_n != 0:
                    continue
                for bm in (self._align_m(problem, min(problem.shape_m, 128), 1), 64, 128):
                    tile = self._make_umma_tile(problem, bm, block_n, half_k, cta_group=1, ctas=1)
                    self._append_scheduled_tile(problem, tile, pool, seen_keys)

        return pool

    def propose(self, problem: TuningProblem) -> Iterator[dict[str, Any]]:
        if not self.is_applicable(problem):
            return
        pool = self._build_candidate_pool(problem)
        if not pool:
            return
        scored = [(self._score_umma_config(problem, cfg), cfg) for cfg in pool]
        selected = self._select_diverse_top_k(
            scored,
            regime_key_fn=lambda cfg: (
                cfg["block_shape"],
                bool(cfg["use_stream_k"]),
                cfg.get("umma_cta_group_size", 1),
            ),
            axis_fn=lambda cfg: cfg.get("umma_cta_group_size", 1),
            top_k=self.max_candidates,
            diverse_prefix=4,
            axis_ratio_limit=1.45,
        )
        yield from selected

    def _refine_cta_group_and_residency(
        self,
        problem: TuningProblem,
        config: dict[str, Any],
        *,
        shape_n: int,
        validate,
    ) -> Iterator[dict[str, Any]]:
        layer = problem.layer_config
        bm, bn, bk = config["block_shape"]
        cta_group = config.get("umma_cta_group_size", 1)
        target_stages = min(8, max(config["num_stages"], 6))
        dequant_wgs = config.get("umma_num_dequant_warpgroups", 1)

        if cta_group == 1:
            alt_cta = 2 if config["num_ctas_per_sm"] == 1 else 1
            cta_base = config | {"num_ctas_per_sm": alt_cta, "raster_group_m": None}
            cta_cfg = validate(self._apply_schedule(problem, cta_base, config["use_stream_k"]))
            if cta_cfg is not None:
                yield cta_cfg

            can_try_two_cta = (
                bm >= 32 and bm % 16 == 0 and shape_n % (2 * bn) == 0 and not layer.is_block_weight_scale
            )
            if can_try_two_cta:
                two_cta_tile = self._make_umma_tile(
                    problem,
                    bm,
                    bn,
                    bk,
                    cta_group=2,
                    ctas=1,
                    max_stages=target_stages,
                    dequant_warpgroups=dequant_wgs,
                    output_chunk_rows=32,
                )
                if two_cta_tile is not None:
                    two_cta_cfg = validate(
                        self._apply_schedule(problem, two_cta_tile, config["use_stream_k"])
                    )
                    if two_cta_cfg is not None:
                        yield two_cta_cfg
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
                one_cta_cfg = validate(self._apply_schedule(problem, one_cta_tile, config["use_stream_k"]))
                if one_cta_cfg is not None:
                    yield one_cta_cfg

    def refine(self, problem: TuningProblem, config: dict[str, Any]) -> Iterator[dict[str, Any]]:
        if not self.is_applicable(problem):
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
        seen = {self._config_key(config)}

        def validate(candidate: dict[str, Any] | None) -> dict[str, Any] | None:
            if candidate is None:
                return None
            key = self._config_key(candidate)
            if key in seen or not self._fits_config(problem, candidate):
                return None
            seen.add(key)
            return candidate

        if self._can_flip_stream_k_in_refine(problem, config):
            flipped = validate(self._apply_schedule(problem, config, not config["use_stream_k"]))
            if flipped is not None:
                yield flipped

        max_stages = min(8, max(2, k_iters))
        for delta in (1, -1):
            next_stages = config["num_stages"] + delta
            if 2 <= next_stages <= max_stages:
                staged = validate(config | {"num_stages": next_stages})
                if staged is not None:
                    yield staged

        if not layer.use_raw_weight and not layer.use_flat_weight:
            alt_dequant_wgs = 1 if config.get("umma_num_dequant_warpgroups", 1) == 2 else 2
            dequant_cfg = validate(config | {"umma_num_dequant_warpgroups": alt_dequant_wgs})
            if dequant_cfg is not None:
                yield dequant_cfg

        # Explore epilogue output chunk sizes for both 1-CTA and 2-CTA groups.
        current_chunk_rows = config.get("output_chunk_rows", 0)
        if current_chunk_rows == 32:
            chunk_choices = (0, 64)
        elif current_chunk_rows == 0:
            chunk_choices = (32, 64)
        else:
            chunk_choices = (32, 0)
        for alt_chunk_rows in chunk_choices:
            if alt_chunk_rows > bm:
                continue
            chunk_cfg = validate(config | {"output_chunk_rows": alt_chunk_rows})
            if chunk_cfg is not None:
                yield chunk_cfg

        yield from self._refine_cta_group_and_residency(problem, config, shape_n=shape_n, validate=validate)

        # Tune producer unroll, shared-memory reuse, and non-TMA A for dequantized or small-M tiles.
        if not layer.use_raw_weight:
            unroll_cfg = validate(config | {"producer_stage_unroll": 2})
            if unroll_cfg is not None:
                yield unroll_cfg
            if config.get("smem_reuse_mode", "none") == "none":
                reuse_cfg = validate(config | {"smem_reuse_mode": "last_stage"})
                if reuse_cfg is not None:
                    yield reuse_cfg
        if m_tiles == 1 and bm <= 32 and config.get("use_tma_a", False):
            tma_a_cfg = validate(config | {"use_tma_a": False})
            if tma_a_cfg is not None:
                yield tma_a_cfg

        if self._can_flip_evict_weights(
            problem, config, m_tiles=m_tiles, max_m_tiles=4, cluster_size=cta_group
        ):
            evicted = validate(config | {"evict_weights_first": not config["evict_weights_first"]})
            if evicted is not None:
                yield evicted

        for raster in self._iter_refine_rasters(
            problem,
            config,
            m_groups=m_tiles,
            n_groups=n_groups,
            multi_cast_a=cta_group,
            multi_cast_b=1,
        ):
            raster_cfg = validate(config | {"raster_group_m": raster})
            if raster_cfg is not None:
                yield raster_cfg


class BatchInvariantSm10xUmmaStrategy(Sm10xUmmaStrategy):
    """Batch-invariant Dense UMMA strategy for Blackwell SM100/103/107/110."""

    name: ClassVar[str] = "sm10x_batch_invariant_umma"

    def is_applicable(self, problem: TuningProblem) -> bool:
        return self._is_dense_device_match(
            problem, batch_invariant=True
        ) and self._has_supported_dtypes_and_scales(problem)

    def _disallows_stream_k(self, problem: TuningProblem, config: dict[str, Any]) -> bool:
        return True

    def _fits_config(self, problem: TuningProblem, config: dict[str, Any]) -> bool:
        if config.get("use_stream_k", False):
            return False
        if not self._is_bi_partial_accum_depth_valid(problem, config["block_shape"][2]):
            return False
        return super()._fits_config(problem, config)
