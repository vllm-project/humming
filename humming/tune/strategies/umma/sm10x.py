import math
from collections.abc import Iterator

from humming import dtypes
from humming.config import MmaType
from humming.tune.candidate import TuningProblem
from humming.tune.sm100 import Sm100UmmaHeuristics
from humming.tune.strategies.mma.base import BaseMmaStrategy
from humming.utils.math import round_up


class Sm10xUmmaStrategy(BaseMmaStrategy):
    """Dense UMMA (mma_type='umma') strategy for Blackwell SM100/103/107/110."""

    name = "sm10x_umma"
    backend = MmaType.UMMA
    architectures: tuple[int, ...] = (100, 103, 107, 110)
    evict_l2_ratio: float = 0.30
    interleave_after: int = 4
    alt_batch: int = 2
    guard_dp_sm_saturated: bool = True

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
    def _default_dq(problem: TuningProblem, block_n: int, ctas: int) -> int:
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

    def _fits_config(self, problem: TuningProblem, config: dict) -> bool:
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

        tmem_cols = Sm100UmmaHeuristics._get_tmem_columns(layer, block, config["num_stages"], ctas, cta_group)
        if tmem_cols * ctas > 512:
            return False

        return self._fits_tuning_resources(problem, config)

    def _get_schedules(
        self, problem: TuningProblem, config: dict, *, prefer_dp: bool = False
    ) -> tuple[bool, ...]:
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

        if resident_ctas <= 0 or output_tiles % resident_ctas == 0 or k_iters <= 2 * stages:
            return (False,)

        waves = math.ceil(output_tiles / resident_ctas)
        last_wave = output_tiles % resident_ctas or resident_ctas
        if waves > 10 and last_wave > 0.75 * resident_ctas:
            return (False,)

        # A nearly full single data-parallel wave avoids Stream-K reduction/barrier overhead.
        is_dp_sm_saturated = waves == 1 and output_tiles >= 0.75 * resident_ctas
        stream_work = Sm100UmmaHeuristics._get_stream_k_work(
            layer, output_tiles, k_iters, bk, stages, resident_ctas
        )
        dp_work = waves * k_iters
        slices_per_tile = max(1.0, resident_ctas / max(1, output_tiles))
        sk_overhead = 2.0 * stages + (2.0 * slices_per_tile if slices_per_tile > 1.5 else 0.0)
        use_sk = not prefer_dp and not is_dp_sm_saturated and (stream_work + sk_overhead < dp_work)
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
        dq: int | None = None,
        output_chunk_rows: int | None = None,
        use_tma: bool = True,
        raster: int | None = None,
    ) -> dict | None:
        layer = problem.layer_config
        bm = self._align_m(problem, bm, cta_group)
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
            return None
        if cta_group == 2 and (layer.shape_n % (2 * bn) != 0 or layer.is_block_weight_scale):
            return None

        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stg = max(2, min(max_stages, k_iters))
        resolved_dq = self._default_dq(problem, bn, ctas) if dq is None else dq
        default_oc = 32 if (cta_group == 2 or bm > 32) else 0
        resolved_oc = default_oc if output_chunk_rows is None else output_chunk_rows
        evict_weights = False if cta_group == 2 else self._default_evict_weights(problem, bm)
        check_raster = 1 if raster is None else raster

        tma_as_fields: dict = {}
        if use_tma and layer.is_group_input_scale:
            scale_word_k = 4 * layer.input_scale_group_size
            has_aligned_words = bk % scale_word_k == 0
            has_aligned_rows = math.ceil((layer.shape_k - layer.pad_shape_k) / scale_word_k) % 4 == 0
            tma_as_fields["use_tma_as"] = bool(
                problem.use_m_major_input_scale or (has_aligned_words and has_aligned_rows)
            )

        for cur_stg in range(top_stg, 1, -1):
            cfg = {
                "mma_type": "umma",
                "block_shape": (bm, bn, bk),
                "warp_shape": (bm, 32, bk),
                "num_ctas_per_sm": ctas,
                "num_stages": cur_stg,
                "producer_stage_unroll": 4,
                "consumer_stage_unroll": 4,
                "output_chunk_rows": resolved_oc,
                "evict_weights_first": evict_weights,
                "raster_group_m": check_raster,
                "smem_reuse_mode": "none",
                "use_warp_spec": True,
                "use_tma": use_tma,
                "use_tma_a": use_tma,
                "use_tma_c": use_tma,
                "umma_cta_group_size": cta_group,
                "umma_num_dequant_warpgroups": resolved_dq,
            } | tma_as_fields
            if self._fits_config(problem, cfg):
                return cfg | {"raster_group_m": raster}
        return None

    def _score_umma_config(self, problem: TuningProblem, config: dict) -> float:
        """Dimensionless analytical latency proxy for ranking UMMA tiles (smaller = faster)."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        bm, bn, bk = config["block_shape"]
        cta_group = config.get("umma_cta_group_size", 1)
        ctas = config["num_ctas_per_sm"]
        stages = config["num_stages"]
        use_sk = bool(config["use_stream_k"])

        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        a_bits = layer.a_dtype.num_bits
        b_bits = layer.b_dtype.num_bits
        is_ss = layer.use_raw_weight

        k_iters = math.ceil(shape_k / bk)
        m_tiles = math.ceil(shape_m / bm)
        n_groups = math.ceil(shape_n / (bn * cta_group))
        output_tiles = m_tiles * n_groups
        resident_groups = max(1, (device.num_sms // cta_group) * ctas)
        waves = math.ceil(output_tiles / resident_groups)

        if use_sk:
            sk_work = Sm100UmmaHeuristics._get_stream_k_work(
                layer, output_tiles, k_iters, bk, stages, resident_groups
            )
            slices_per_tile = max(1.0, resident_groups / max(1, output_tiles))
            sk_penalty = 2.0 * stages + (2.5 * slices_per_tile if slices_per_tile > 1.5 else 0.0)
            eff_k_work = sk_work + sk_penalty
        else:
            eff_k_work = float(waves * k_iters)

        stage_k = 1024 // a_bits
        k_ratio = bk / stage_k
        scale_bits = (
            layer.bs_dtype.num_bits / layer.weight_scale_group_size
            if layer.is_group_weight_scale and layer.weight_scale_group_size > 0
            else 0.0
        )
        weight_bits = b_bits + scale_bits
        dequant_factor = 1.0 if is_ss else (2.2 if not layer.use_native_dequant else 1.3)
        mem_pressure = self._device_mem_pressure(problem, ref_bw_per_sm=54.0)

        # 2-CTA cooperative UMMA splits B and A loads across the pair, reducing per-CTA traffic.
        b_share = 0.55 if cta_group == 2 else 1.0
        a_share = 0.55 if cta_group == 2 else 1.0
        b_load = (bn / 128.0) * k_ratio * (weight_bits / 16.0) * b_share * dequant_factor * mem_pressure
        a_load = (bm / 128.0) * k_ratio * (a_bits / 16.0) * a_share * mem_pressure

        # Tensor core issue time saturates near bm=128..256; tiny bm hits a fixed UMMA/TMEM floor.
        eff_bm_math = max(bm, 64) if is_ss else max(bm, 48)
        math_time = (eff_bm_math / 128.0) * (bn / 128.0) * k_ratio * (0.72 if cta_group == 2 else 1.0)
        # Shallow pipelines (stages <= 2) cannot hide TMA load latency when K spans multiple stages.
        stage_stall = (
            0.55 if (stages <= 2 and k_iters > 2) else (0.18 if (stages == 3 and k_iters > 3) else 0.0)
        )
        stage_overhead = (0.45 if is_ss else 0.35) + stage_stall
        iter_time = max(math_time, b_load + a_load) + stage_overhead
        if ctas == 2:
            iter_time *= 1.82

        # Epilogue output-store volume scales with bm * bn, plus 2-CTA cluster synchronization overhead.
        cluster_overhead = (1.8 if k_iters <= 4 else 0.5) if cta_group == 2 else 0.0
        if cta_group == 2 and bm < 64:
            cluster_overhead += 3.5
        epilogue = waves * (0.8 + 0.22 * math.ceil(bm / 32) * (bn / 128.0) + cluster_overhead)

        # Global DRAM/L2 B-traffic amplification across repeated M tiles.
        total_b_work = (
            output_tiles
            * (bn * cta_group / 128.0)
            * k_iters
            * k_ratio
            * (weight_bits / 16.0)
            * dequant_factor
        ) / device.num_sms
        b_amplification = 0.35 * total_b_work * mem_pressure

        return eff_k_work * iter_time + epilogue + b_amplification

    def _build_candidate_pool(self, problem: TuningProblem) -> list[dict]:
        layer = problem.layer_config
        a_bits = layer.a_dtype.num_bits
        stage_k = 1024 // a_bits
        double_k = 2 * stage_k
        half_k = 512 // a_bits

        preferred_bks = [bk for bk in (double_k, stage_k) if layer.shape_k % bk == 0]
        if not preferred_bks and layer.shape_k % half_k == 0:
            preferred_bks = [half_k]

        pool: list[dict] = []
        seen_keys: set[tuple] = set()

        def push_tile(tile: dict | None) -> None:
            if tile is None:
                return
            schedules = self._get_schedules(problem, tile)
            for use_sk in schedules:
                cfg = self._apply_schedule(problem, tile, use_sk)
                key = self._config_key(cfg)
                if key not in seen_keys:
                    seen_keys.add(key)
                    pool.append(cfg)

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
                            push_tile(tile)

        # Fallback to half_k if resource constraints excluded all deeper-K candidates.
        if not pool and layer.shape_k % half_k == 0:
            for block_n in (128, 256):
                if layer.shape_n % block_n != 0:
                    continue
                for bm in (self._align_m(problem, min(problem.shape_m, 128), 1), 64, 128):
                    push_tile(self._make_umma_tile(problem, bm, block_n, half_k, cta_group=1, ctas=1))

        return pool

    def propose(self, problem: TuningProblem) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        pool = self._build_candidate_pool(problem)
        if not pool:
            return
        scored = [(self._score_umma_config(problem, cfg), cfg) for cfg in pool]
        selected = self._select_diverse_top_k(
            scored,
            regime_key_fn=lambda cfg: (cfg["block_shape"][:2], cfg.get("umma_cta_group_size", 1)),
            axis_fn=lambda cfg: cfg.get("umma_cta_group_size", 1),
            top_k=self.max_candidates,
            diverse_prefix=4,
            axis_ratio_limit=1.45,
        )
        yield from selected

    def refine(self, problem: TuningProblem, config: dict) -> Iterator[dict]:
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

        def valid(candidate: dict | None) -> dict | None:
            if candidate is None:
                return None
            key = self._config_key(candidate)
            if key in seen or not self._fits_config(problem, candidate):
                return None
            seen.add(key)
            return candidate

        if self._can_flip_stream_k_in_refine(problem, config):
            flipped = valid(self._apply_schedule(problem, config, not config["use_stream_k"]))
            if flipped is not None:
                yield flipped

        max_stages = min(8, max(2, k_iters))
        for delta in (1, -1):
            next_stg = config["num_stages"] + delta
            if 2 <= next_stg <= max_stages:
                staged = valid(config | {"num_stages": next_stg})
                if staged is not None:
                    yield staged

        if not layer.use_raw_weight and not layer.use_flat_weight:
            alt_dq = 1 if config.get("umma_num_dequant_warpgroups", 1) == 2 else 2
            dq_cfg = valid(config | {"umma_num_dequant_warpgroups": alt_dq})
            if dq_cfg is not None:
                yield dq_cfg

        # Output chunk rows: ablation shows oc=0 (+3.6% at M=4096) and oc=64 (+2.9%) win even on g=2.
        cur_oc = config.get("output_chunk_rows", 0)
        oc_choices = (0, 64) if cur_oc == 32 else (32, 64) if cur_oc == 0 else (32, 0)
        for alt_oc in oc_choices:
            if alt_oc > bm:
                continue
            oc_cfg = valid(config | {"output_chunk_rows": alt_oc})
            if oc_cfg is not None:
                yield oc_cfg

        if cta_group == 1:
            alt_cta = 2 if config["num_ctas_per_sm"] == 1 else 1
            cta_base = config | {"num_ctas_per_sm": alt_cta, "raster_group_m": None}
            cta_cfg = valid(self._apply_schedule(problem, cta_base, config["use_stream_k"]))
            if cta_cfg is not None:
                yield cta_cfg

            if bm >= 32 and bm % 16 == 0 and shape_n % (2 * bn) == 0 and not layer.is_block_weight_scale:
                two_cta_tile = self._make_umma_tile(
                    problem,
                    bm,
                    bn,
                    bk,
                    cta_group=2,
                    ctas=1,
                    max_stages=min(8, max(config["num_stages"], 6)),
                    dq=config.get("umma_num_dequant_warpgroups", 1),
                    output_chunk_rows=32,
                )
                if two_cta_tile is not None:
                    two_cta_cfg = valid(self._apply_schedule(problem, two_cta_tile, config["use_stream_k"]))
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
                max_stages=min(8, max(config["num_stages"], 6)),
                dq=config.get("umma_num_dequant_warpgroups", 1),
                output_chunk_rows=32,
            )
            if one_cta_tile is not None:
                one_cta_cfg = valid(self._apply_schedule(problem, one_cta_tile, config["use_stream_k"]))
                if one_cta_cfg is not None:
                    yield one_cta_cfg

        # Verified UMMA knob gains: producer unroll & last_stage reuse (+6.6% on W4A16), non-TMA A (+4.2%).
        if not layer.use_raw_weight:
            pu_cfg = valid(config | {"producer_stage_unroll": 2})
            if pu_cfg is not None:
                yield pu_cfg
            if config.get("smem_reuse_mode", "none") == "none":
                reuse_cfg = valid(config | {"smem_reuse_mode": "last_stage"})
                if reuse_cfg is not None:
                    yield reuse_cfg
        if m_tiles == 1 and bm <= 32 and config.get("use_tma_a", False):
            tma_a_cfg = valid(config | {"use_tma_a": False})
            if tma_a_cfg is not None:
                yield tma_a_cfg

        l2_bytes = device.l2_cache_size or 0
        weight_bytes = shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
        can_flip_evict = (
            cta_group == 1
            and m_tiles <= 4
            and (not l2_bytes or weight_bytes > 0.15 * l2_bytes or config["evict_weights_first"])
        )
        if can_flip_evict:
            evicted = valid(config | {"evict_weights_first": not config["evict_weights_first"]})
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
            raster_cfg = valid(config | {"raster_group_m": raster})
            if raster_cfg is not None:
                yield raster_cfg


class BatchInvariantSm10xUmmaStrategy(Sm10xUmmaStrategy):
    """Batch-invariant Dense UMMA strategy for Blackwell SM100/103/107/110."""

    name = "sm10x_batch_invariant_umma"

    def is_applicable(self, problem: TuningProblem) -> bool:
        return self._is_dense_device_match(
            problem, batch_invariant=True
        ) and self._has_supported_dtypes_and_scales(problem)

    def _disallows_stream_k(self, problem: TuningProblem, config: dict) -> bool:
        return True

    def _fits_config(self, problem: TuningProblem, config: dict) -> bool:
        if config.get("use_stream_k", False):
            return False
        if not self._is_bi_partial_accum_depth_valid(problem, config["block_shape"][2]):
            return False
        return super()._fits_config(problem, config)
