import math
from collections.abc import Iterator

from humming import dtypes
from humming.config import ComputeConfig, GemmType, MmaType, TuningConfig
from humming.config.mma import get_register_budget_error
from humming.tune.candidate import TuningProblem
from humming.tune.raster import raster_group_m
from humming.tune.strategies.base import Strategy
from humming.utils.math import round_up
from humming.utils.smem import estimate_smem_size_config

_MAX_SK_SLICES_PER_TILE = 10


class Sm12xMmaStrategy(Strategy):
    name = "sm12x_mma"
    backend = MmaType.MMA
    architectures: tuple[int, ...] = (120, 121)
    max_candidates: int = 16

    @staticmethod
    def _has_supported_dtypes_and_scales(problem: TuningProblem) -> bool:
        layer = problem.layer_config
        is_a16 = layer.a_dtype in (dtypes.float16, dtypes.bfloat16) and layer.b_dtype.num_bits < 16
        if is_a16:
            return not layer.is_block_weight_scale and not layer.is_group_input_scale

        is_low_bit = (
            layer.a_dtype != dtypes.int4
            and layer.a_dtype.num_bits in (4, 8)
            and layer.b_dtype.num_bits <= layer.a_dtype.num_bits
        )
        if not is_low_bit:
            return False
        if layer.mxmma_supported:
            return True
        if layer.is_block_weight_scale or layer.is_group_input_scale:
            return False
        return not layer.is_group_weight_scale or layer.use_fused_e8m0_scale

    @staticmethod
    def _has_supported_accum(problem: TuningProblem) -> bool:
        if not problem.use_f16_accum:
            return True
        layer = problem.layer_config
        if layer.use_block_scaled_mma:
            return False
        if layer.a_dtype == dtypes.float16:
            return True
        if layer.a_dtype == dtypes.float8e4m3:
            has_valid_b = layer.b_dtype.is_integer_type or layer.b_dtype.exponent_bits <= 4
            return layer.c_dtype == dtypes.float16 and has_valid_b
        return False

    @staticmethod
    def _k_scale(problem: TuningProblem) -> int:
        return 16 // problem.layer_config.a_dtype.num_bits

    @classmethod
    def _effective_k(cls, problem: TuningProblem) -> int:
        layer = problem.layer_config
        return (layer.shape_k - layer.pad_shape_k) // cls._k_scale(problem)

    @staticmethod
    def _min_block_m(problem: TuningProblem) -> int:
        layer = problem.layer_config
        is_fp_low_bit = layer.a_dtype.is_floating_point_type and layer.a_dtype.num_bits < 16
        return 16 if (layer.mxmma_supported or is_fp_low_bit) else 8

    @classmethod
    def _min_warp_k(cls, problem: TuningProblem, *, use_warp_spec: bool) -> int:
        layer = problem.layer_config
        base = 32 * cls._k_scale(problem)
        # Plain MXFP8 group-32 with WK=64 spills heavily and doubles K iterations.
        is_plain_mxfp8 = not use_warp_spec and layer.is_group_input_scale and layer.a_dtype.num_bits == 8
        if is_plain_mxfp8:
            group_word_k = 4 * layer.input_scale_group_size
            if layer.shape_k >= group_word_k and layer.shape_k % group_word_k == 0:
                return max(base, group_word_k)
        return base

    @staticmethod
    def _mma_type_str(problem: TuningProblem) -> str:
        return "mxmma" if problem.layer_config.mxmma_supported else "mma"

    def is_applicable(self, problem: TuningProblem) -> bool:
        layer, device = problem.layer_config, problem.device
        has_device = (
            device.sm_version == layer.sm_version
            and device.sm_version in self.architectures
            and not device.is_ppu
            and bool(device.num_sms)
        )
        has_dense = problem.gemm_type == GemmType.DENSE and not layer.num_experts
        has_valid_dtypes = self._has_supported_dtypes_and_scales(problem)
        has_valid_accum = self._has_supported_accum(problem)
        return (
            has_device
            and has_dense
            and has_valid_dtypes
            and has_valid_accum
            and not problem.use_batch_invariant
        )

    def propose(self, problem: TuningProblem) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        is_low_bit = layer.a_dtype.num_bits < 16
        effective_k = self._effective_k(problem)
        min_large_k = 256 if is_low_bit else 512

        if shape_m <= 64:
            if is_low_bit:
                yield from self._propose_low_bit_small_m(problem)
            else:
                yield from self._propose_small_m(problem)
            return

        is_large_m = (
            shape_m >= 1024
            and shape_n >= 512
            and effective_k >= min_large_k
            and math.ceil(shape_m / 128) * math.ceil(shape_n / 256) >= device.num_sms
        )
        if is_large_m:
            if is_low_bit:
                yield from self._propose_low_bit_large_m(problem)
            else:
                yield from self._propose_large_m(problem)
        elif is_low_bit:
            yield from self._propose_low_bit_medium_m(problem)
        else:
            yield from self._propose_medium_m(problem)

    def refine(self, problem: TuningProblem, config: dict) -> Iterator[dict]:
        if not self.is_applicable(problem):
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
        seen = {self._config_key(config)}

        def valid(candidate: dict) -> dict | None:
            key = self._config_key(candidate)
            if key in seen or not self._fits_config(problem, candidate):
                return None
            seen.add(key)
            return candidate

        disallows_stream_k = config.get("mma_type") == "mxmma" and layer.has_zero_point
        can_flip_stream_k = (
            not disallows_stream_k
            and k_iters > 2 * config["num_stages"]
            and bool((m_tiles * n_tiles) % (device.num_sms * config["num_ctas_per_sm"]))
        )
        if can_flip_stream_k:
            flipped = valid(self._apply_schedule(problem, config, not config["use_stream_k"]))
            if flipped is not None:
                yield flipped

        is_plain_mxfp8 = (
            not config.get("use_warp_spec", False)
            and layer.is_group_input_scale
            and layer.a_dtype.num_bits == 8
        )
        cap_unroll = is_plain_mxfp8 and (warp_k == 64 or warp_n == 64)
        for delta in (1, -1):
            next_stages = config["num_stages"] + delta
            if 2 <= next_stages <= 6:
                next_unroll = 1 if cap_unroll else next_stages
                staged = valid(
                    config
                    | {
                        "num_stages": next_stages,
                        "producer_stage_unroll": next_unroll,
                        "consumer_stage_unroll": next_unroll,
                    }
                )
                if staged is not None:
                    yield staged

        if m_tiles > 1 and n_tiles > 1:
            for raster in (1, 2, 4):
                if raster <= m_tiles and raster != config.get("raster_group_m", 1):
                    raster_cfg = valid(config | {"raster_group_m": raster})
                    if raster_cfg is not None:
                        yield raster_cfg

    def _fits_config(self, problem: TuningProblem, config: dict) -> bool:
        layer, device = problem.layer_config, problem.device
        block, warp = config["block_shape"], config["warp_shape"]
        if any(b % w != 0 for b, w in zip(block, warp, strict=True)):
            return False
        if layer.shape_k % block[2] != 0 or layer.shape_n % block[1] != 0:
            return False
        if layer.a_dtype.num_bits < 16:
            min_warp_m = self._min_block_m(problem)
            min_warp_k = 32 * self._k_scale(problem)
            if warp[0] < min_warp_m or warp[1] < 16 or warp[1] > 64 or warp[2] < min_warp_k:
                return False

        fields = {key: value for key, value in config.items() if key != "num_sms"}
        try:
            tuning = TuningConfig(**fields)
        except Exception:
            return False
        if (
            tuning.num_threads > 1024
            or tuning.num_threads * tuning.num_ctas_per_sm > device.max_threads_per_sm
        ):
            return False
        if tuning.use_warp_spec and (tuning.num_math_threads % 128 != 0 or not tuning.use_tma):
            return False

        reg_err = get_register_budget_error(
            layer,
            tuning,
            use_f16_accum=problem.use_f16_accum,
            registers_per_sm=device.max_registers_per_sm,
        )
        if reg_err is not None:
            return False

        compute = ComputeConfig(
            gemm_type=problem.gemm_type,
            use_f16_accum=problem.use_f16_accum,
            use_batch_invariant=problem.use_batch_invariant,
            use_m_major_input_scale=problem.use_m_major_input_scale,
        )
        shared = estimate_smem_size_config(layer, compute, tuning)
        resident = (shared + device.reserved_smem_per_block) * tuning.num_ctas_per_sm
        return shared <= device.max_smem_size and resident <= device.resident_smem_size

    def _make_plain_tile(
        self,
        problem: TuningProblem,
        rows: int,
        cols: int,
        depth: int,
        ctas: int = 2,
        *,
        stages: int | None = None,
        warp_n_override: int | None = None,
        reduce_depth: bool = True,
    ) -> dict | None:
        layer = problem.layer_config
        if layer.a_dtype.num_bits == 16:
            if stages is None:
                stages = 3 if depth in (32, 256) else (6 if depth == 128 else 4)
            warp_m = 64 if rows == 128 else rows
            if cols == 256:
                warp_n, warp_k = 64, depth
            elif cols == 128:
                warp_n = 64 if depth == 128 else 32
                warp_k = 64 if depth >= 64 else 32
            else:
                warp_n = 64 if depth >= 128 else 32
                warp_k = 32
            evict_weights = rows >= problem.shape_m
            for cur_cta in range(ctas, 0, -1):
                for cur_stg in range(max(2, stages), 1, -1):
                    cfg = {
                        "mma_type": "mma",
                        "block_shape": (rows, cols, depth),
                        "warp_shape": (warp_m, warp_n, warp_k),
                        "num_ctas_per_sm": cur_cta,
                        "num_stages": cur_stg,
                        "output_chunk_rows": 0,
                        "evict_weights_first": evict_weights,
                        "raster_group_m": 1,
                        "producer_stage_unroll": cur_stg,
                        "consumer_stage_unroll": cur_stg,
                    }
                    if self._fits_config(problem, cfg):
                        return cfg
            return None

        rows = max(self._min_block_m(problem), rows)
        k_scale = self._k_scale(problem)
        min_wk = self._min_warp_k(problem, use_warp_spec=False)
        scaled_depth = max(min_wk, depth * k_scale)
        while reduce_depth and scaled_depth > min_wk and layer.shape_k % scaled_depth != 0:
            scaled_depth //= 2
        if stages is None:
            stages = 3 if depth in (32, 256) else (6 if depth == 128 else 4)

        is_mxfp8 = layer.is_group_input_scale and layer.a_dtype.num_bits == 8
        warp_m = 128 if rows == 256 else (64 if rows == 128 else rows)
        if cols == 256:
            warp_n, warp_k = 64, scaled_depth
        elif cols == 128:
            warp_n = 64 if depth == 128 else 32
            warp_k = max(min_wk, (64 if depth >= 64 else 32) * k_scale)
        elif is_mxfp8:
            # For plain MXFP8 BN=64, WN=16 with WK=BK avoids both WK=64 and WN=64 register spills.
            warp_n, warp_k = 16, scaled_depth
        else:
            warp_n = 64 if depth >= 128 else 32
            warp_k = min_wk

        if warp_n_override is not None:
            warp_n = warp_n_override
        warp_k = min(warp_k, scaled_depth)

        evict_weights = rows >= problem.shape_m
        mma_type = self._mma_type_str(problem)
        depths = [scaled_depth, min_wk] if (reduce_depth and scaled_depth > min_wk) else [scaled_depth]

        for cur_depth in depths:
            cur_wk = min(warp_k, cur_depth)
            cur_wm = min(warp_m, 32) if (is_mxfp8 and cur_wk == 64) else warp_m
            cap_unroll = is_mxfp8 and (cur_wk == 64 or warp_n == 64)
            for cur_cta in range(ctas, 0, -1):
                for cur_stg in range(max(2, stages), 1, -1):
                    unroll = 1 if cap_unroll else cur_stg
                    cfg = {
                        "mma_type": mma_type,
                        "block_shape": (rows, cols, cur_depth),
                        "warp_shape": (cur_wm, warp_n, cur_wk),
                        "num_ctas_per_sm": cur_cta,
                        "num_stages": cur_stg,
                        "output_chunk_rows": 0,
                        "evict_weights_first": evict_weights,
                        "raster_group_m": 1,
                        "producer_stage_unroll": unroll,
                        "consumer_stage_unroll": unroll,
                    }
                    if self._fits_config(problem, cfg):
                        return cfg
        return None

    def _make_ws_tile(
        self,
        problem: TuningProblem,
        rows: int,
        cols: int,
        depth: int,
        *,
        stages: int = 2,
        raster: int = 1,
        warp_n: int | None = None,
        reduce_depth: bool = False,
    ) -> dict | None:
        layer = problem.layer_config
        if layer.a_dtype.num_bits == 16:
            if cols not in (128, 256):
                return None
            evict_weights = rows >= problem.shape_m
            for reuse in ("all_stages", "last_stage"):
                for cur_stg in range(max(2, stages), 1, -1):
                    cfg = {
                        "mma_type": "mma",
                        "block_shape": (rows, cols, depth),
                        "warp_shape": (rows, 32, depth),
                        "num_ctas_per_sm": 1,
                        "num_stages": cur_stg,
                        "output_chunk_rows": 0,
                        "evict_weights_first": evict_weights,
                        "raster_group_m": raster,
                        "producer_stage_unroll": cur_stg,
                        "consumer_stage_unroll": cur_stg,
                        "use_tma": True,
                        "use_tma_c": False,
                        "use_warp_spec": True,
                        "producer_registers": 24,
                        "smem_reuse_mode": reuse,
                    }
                    if self._fits_config(problem, cfg):
                        return cfg
            return None

        if cols not in (64, 128, 256):
            return None
        rows = max(self._min_block_m(problem), rows)
        k_scale = self._k_scale(problem)
        min_wk = self._min_warp_k(problem, use_warp_spec=True)
        scaled_depth = max(min_wk, depth * k_scale)
        while reduce_depth and scaled_depth > min_wk and layer.shape_k % scaled_depth != 0:
            scaled_depth //= 2

        if warp_n is not None:
            resolved_wn = warp_n
        elif cols == 64:
            resolved_wn = 16
        elif cols == 128 and rows >= 64 and layer.is_group_input_scale:
            # 8 math warps (WN=16) halve per-thread accumulators on MXMMA BN=128 tiles with BM>=64.
            resolved_wn = 16
        else:
            resolved_wn = 32

        evict_weights = rows >= problem.shape_m
        mma_type = self._mma_type_str(problem)
        use_tma_as = bool(layer.is_group_input_scale and problem.use_m_major_input_scale)
        use_tma_c = problem.gemm_type != GemmType.INDEXED
        reuse_order = (
            ("last_stage", "all_stages", "none")
            if layer.is_group_input_scale
            else ("all_stages", "last_stage", "none")
        )
        depths = [scaled_depth, min_wk] if (reduce_depth and scaled_depth > min_wk) else [scaled_depth]

        for cur_depth in depths:
            for reuse in reuse_order:
                for cur_stg in range(max(2, stages), 1, -1):
                    cfg = {
                        "mma_type": mma_type,
                        "block_shape": (rows, cols, cur_depth),
                        "warp_shape": (rows, resolved_wn, cur_depth),
                        "num_ctas_per_sm": 1,
                        "num_stages": cur_stg,
                        "output_chunk_rows": 0,
                        "evict_weights_first": evict_weights,
                        "raster_group_m": raster,
                        "producer_stage_unroll": cur_stg,
                        "consumer_stage_unroll": cur_stg,
                        "use_tma": True,
                        "use_tma_as": use_tma_as,
                        "use_tma_c": use_tma_c,
                        "use_warp_spec": True,
                        "producer_registers": 40,
                        "smem_reuse_mode": reuse,
                    }
                    if self._fits_config(problem, cfg):
                        return cfg
        return None

    def _tile_geometry(self, problem: TuningProblem, config: dict) -> tuple[int, int, int, int]:
        assert problem.device.num_sms is not None
        rows, cols, _ = config["block_shape"]
        shape_n = problem.layer_config.shape_n - problem.layer_config.pad_shape_n
        tiles = math.ceil(problem.shape_m / rows) * math.ceil(shape_n / cols)
        grid = problem.device.num_sms * config["num_ctas_per_sm"]
        waves = math.ceil(tiles / grid)
        padding = round_up(problem.shape_m, rows) * round_up(shape_n, cols)
        return tiles, grid, waves, padding

    def _apply_schedule(self, problem: TuningProblem, config: dict, use_stream_k: bool) -> dict:
        assert problem.device.num_sms is not None
        tiles, _, _, _ = self._tile_geometry(problem, config)
        sms = (
            problem.device.num_sms
            if use_stream_k
            else min(problem.device.num_sms, math.ceil(tiles / config["num_ctas_per_sm"]))
        )
        return config | {"use_stream_k": use_stream_k, "num_sms": sms}

    def _get_schedules(self, problem: TuningProblem, config: dict) -> tuple[bool, ...]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        if config.get("mma_type") == "mxmma" and layer.has_zero_point:
            return (False,)

        _, _, depth = config["block_shape"]
        stages = config["num_stages"]
        tiles, grid, waves, _ = self._tile_geometry(problem, config)
        shape_k = layer.shape_k - layer.pad_shape_k
        effective_k = self._effective_k(problem)
        k_iters = math.ceil(shape_k / depth)
        group_blocks = (
            max(1, layer.weight_scale_group_size // depth) if layer.weight_scale_group_size > 0 else 1
        )
        max_slices = max(1, min(_MAX_SK_SLICES_PER_TILE, k_iters // max(stages, group_blocks)))
        max_sk_waves = 6 if effective_k >= 4096 else 4
        has_enough_k = effective_k >= 1024 and k_iters > 3 * stages and max_slices >= 2
        if not has_enough_k or tiles % grid == 0 or waves >= max_sk_waves:
            return (False,)

        sk_active = min(grid, tiles * max_slices)
        can_amortize = math.ceil(tiles * k_iters / sk_active) + 2 * stages < waves * k_iters
        sk_fill_limit = (
            (0.80 if waves == 1 else 0.85) if effective_k >= 4096 else (0.60 if waves == 1 else 0.75)
        )
        use_sk = (tiles / (waves * grid) < sk_fill_limit) and can_amortize
        return (use_sk, not use_sk)

    def _emit_tiles(
        self, problem: TuningProblem, raw_tiles: list[dict | None], *, interleave_after: int = 3
    ) -> Iterator[dict]:
        primaries: list[dict] = []
        alternates: list[dict] = []
        seen_geom: set[tuple] = set()
        for tile in raw_tiles:
            if tile is None:
                continue
            geom = (
                tile["block_shape"],
                tile["warp_shape"],
                tile["num_ctas_per_sm"],
                tile["num_stages"],
                tile.get("producer_stage_unroll", tile["num_stages"]),
                tile.get("use_warp_spec", False),
                tile.get("raster_group_m", 1),
                tile.get("smem_reuse_mode", "none"),
            )
            if geom in seen_geom:
                continue
            seen_geom.add(geom)
            schedules = self._get_schedules(problem, tile)
            primaries.append(self._apply_schedule(problem, tile, schedules[0]))
            if len(schedules) > 1:
                alternates.append(self._apply_schedule(problem, tile, schedules[1]))

        ordered: list[dict] = []
        seen_keys: set[tuple] = set()

        def push(cfg: dict) -> None:
            key = self._config_key(cfg)
            if key not in seen_keys:
                seen_keys.add(key)
                ordered.append(cfg)

        for cfg in primaries[:interleave_after]:
            push(cfg)
        for cfg in alternates[:3]:
            push(cfg)
        for cfg in primaries[interleave_after:8]:
            push(cfg)
        for cfg in alternates[3:6]:
            push(cfg)
        for cfg in primaries[8:]:
            push(cfg)
        for cfg in alternates[6:]:
            push(cfg)
        yield from ordered[: self.max_candidates]

    def _get_raster_group(self, problem: TuningProblem, rows: int, cols: int) -> int:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        l2_bytes = device.l2_cache_size or 0
        if not l2_bytes or problem.shape_m <= rows:
            return 1
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        return raster_group_m(
            shape_m=problem.shape_m,
            shape_n=shape_n,
            shape_k=shape_k,
            block_m=rows,
            block_n=cols,
            a_dtype_bits=layer.a_dtype.num_bits,
            b_dtype_bits=layer.b_dtype.num_bits,
            l2_bytes=l2_bytes,
            num_sms=device.num_sms,
        )

    def _propose_small_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        cover_bm = next(bm for bm in (8, 16, 32, 48, 64) if bm >= shape_m)
        ws_bm = max(16, cover_bm)
        n_tiles_128 = math.ceil(shape_n / 128)
        n_tiles_64 = math.ceil(shape_n / 64)

        plain: list[dict | None] = []
        if cover_bm >= 48:
            if 2 * n_tiles_64 < device.num_sms // 2:
                plain.extend(
                    [
                        self._make_plain_tile(problem, 16, 64, 128, 2, stages=4),
                        self._make_plain_tile(problem, 32, 64, 128, 2, stages=4),
                        self._make_plain_tile(problem, 32, 64, 64, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 64, 64, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 64, 128, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 128, 64, 2, stages=4),
                    ]
                )
            else:
                plain.extend(
                    [
                        self._make_plain_tile(problem, 32, 64, 128, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 64, 64, 2, stages=4),
                        self._make_plain_tile(problem, 32, 64, 64, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 64, 128, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 128, 64, 2, stages=4),
                        self._make_plain_tile(problem, 16, 64, 128, 2, stages=4),
                    ]
                )
        else:
            if cover_bm == 32 and n_tiles_64 < device.num_sms // 2:
                plain.append(self._make_plain_tile(problem, 16, 64, 128, 2, stages=4))
            # When underfilled on SMs with deep K, BK=64 exposes 2x more K-slices for Stream-K.
            if n_tiles_64 < device.num_sms and shape_k >= 4096:
                plain.extend(
                    [
                        self._make_plain_tile(problem, cover_bm, 64, 64, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 64, 128, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 128, 64, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 64, 64, 3, stages=4),
                        self._make_plain_tile(problem, cover_bm, 64, 128, 2, stages=6),
                        self._make_plain_tile(problem, cover_bm, 128, 128, 2, stages=4),
                    ]
                )
            else:
                plain.extend(
                    [
                        self._make_plain_tile(problem, cover_bm, 64, 128, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 64, 64, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 128, 64, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 64, 128, 2, stages=6),
                        self._make_plain_tile(problem, cover_bm, 64, 64, 3, stages=4),
                        self._make_plain_tile(problem, cover_bm, 128, 128, 2, stages=4),
                    ]
                )
            if cover_bm <= 16 and shape_k >= 1024:
                plain.insert(3, self._make_plain_tile(problem, cover_bm, 64, 256, 1, stages=3))
            if cover_bm == 16 and n_tiles_64 < device.num_sms // 4:
                plain.append(self._make_plain_tile(problem, 8, 64, 128, 2, stages=4))

        if shape_n >= 16384:
            ws: list[dict | None] = [
                self._make_ws_tile(problem, ws_bm, 128, 128, stages=4),
                self._make_ws_tile(problem, ws_bm, 256, 64, stages=4),
                self._make_ws_tile(problem, ws_bm, 256, 128, stages=4),
                self._make_ws_tile(problem, ws_bm, 128, 64, stages=4),
                self._make_ws_tile(problem, ws_bm, 128, 64, stages=2),
            ]
        else:
            ws = [
                self._make_ws_tile(problem, ws_bm, 128, 128, stages=4),
                self._make_ws_tile(problem, ws_bm, 128, 64, stages=4),
                self._make_ws_tile(problem, ws_bm, 256, 64, stages=4),
                self._make_ws_tile(problem, ws_bm, 256, 128, stages=4),
                self._make_ws_tile(problem, ws_bm, 128, 64, stages=2),
            ]

        # When BN=128 already saturates >=65% of SMs with sufficient K, TMA+WarpSpec wins even at M<=16.
        prefer_ws = shape_n >= 512 and shape_k >= 512 and n_tiles_128 >= int(0.65 * device.num_sms)
        tiles: list[dict | None] = []
        if prefer_ws:
            tiles.extend(ws[:3])
            tiles.extend(plain[:4])
            tiles.extend(ws[3:])
            tiles.extend(plain[4:])
        elif shape_k < 512 or shape_n <= 256:
            tiles.extend(plain)
            tiles.extend(ws[:2])
        else:
            tiles.extend(plain[:4])
            tiles.extend(ws[:3])
            tiles.extend(plain[4:])
            tiles.extend(ws[3:])
        yield from self._emit_tiles(problem, tiles, interleave_after=3)

    def _propose_medium_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        tiles_64x128 = math.ceil(shape_m / 64) * math.ceil(shape_n / 128)
        raster_128 = self._get_raster_group(problem, 128, 256)
        raster_64 = self._get_raster_group(problem, 64, 256)

        ws_raw: list[dict | None] = [
            self._make_ws_tile(problem, 128, 256, 64, stages=2, raster=raster_128),
            self._make_ws_tile(problem, 128, 256, 128, stages=2, raster=raster_128),
            self._make_ws_tile(problem, 96, 256, 64, stages=4, raster=1),
            self._make_ws_tile(problem, 96, 256, 128, stages=2, raster=1),
            self._make_ws_tile(problem, 64, 256, 64, stages=4, raster=raster_64),
            self._make_ws_tile(problem, 48, 256, 128, stages=2, raster=1),
            self._make_ws_tile(problem, 48, 256, 64, stages=4, raster=1),
            self._make_ws_tile(problem, 128, 128, 128, stages=2, raster=1),
            self._make_ws_tile(problem, 128, 128, 64, stages=2, raster=1),
            self._make_ws_tile(problem, 48, 128, 128, stages=4, raster=1),
            self._make_ws_tile(problem, 64, 128, 128, stages=2, raster=1),
            self._make_ws_tile(problem, 64, 128, 64, stages=4, raster=1),
        ]
        if shape_m <= 192 and math.ceil(shape_n / 128) >= int(0.65 * device.num_sms):
            ws_raw = [
                self._make_ws_tile(problem, 128, 128, 128, stages=2, raster=1),
                self._make_ws_tile(problem, 128, 128, 64, stages=2, raster=1),
                *ws_raw,
            ]
        if shape_n <= 512 or tiles_64x128 < device.num_sms // 2:
            plain_raw: list[dict | None] = [
                self._make_plain_tile(problem, 16, 64, 128, 2, stages=4),
                self._make_plain_tile(problem, 64, 64, 64, 2, stages=4),
                self._make_plain_tile(problem, 64, 128, 64, 2, stages=3),
                self._make_plain_tile(problem, 64, 64, 128, 1, stages=4),
                self._make_plain_tile(problem, 32, 128, 64, 3, stages=3),
            ]
        else:
            plain_raw = [
                self._make_plain_tile(problem, 64, 128, 64, 2, stages=3),
                self._make_plain_tile(problem, 32, 128, 64, 3, stages=3),
                self._make_plain_tile(problem, 64, 64, 64, 2, stages=4),
                self._make_plain_tile(problem, 64, 256, 32, 2, stages=3),
                self._make_plain_tile(problem, 16, 64, 128, 2, stages=4),
            ]

        ws_fitted = [cfg for cfg in ws_raw if cfg is not None]
        if ws_fitted:
            min_pad = min(self._tile_geometry(problem, cfg)[3] for cfg in ws_fitted)
            underfill_limit = int((0.65 if shape_k >= 4096 else 0.80) * device.num_sms)

            def ws_priority(cfg: dict) -> tuple[bool, bool, bool, bool]:
                count, grid, waves, padding = self._tile_geometry(problem, cfg)
                is_too_wide = shape_n <= 512 and cfg["block_shape"][1] == 256
                is_underfill = count < underfill_limit
                has_padding = padding > 1.13 * min_pad
                has_tail = shape_k < 4096 and waves >= 2 and waves < 8 and count < 0.88 * grid * waves
                return is_too_wide, is_underfill, has_padding, has_tail

            ws_fitted.sort(key=ws_priority)

        if shape_n <= 256 or shape_k < 512:
            tiles = plain_raw + ws_fitted[:3]
        elif tiles_64x128 < int(0.65 * device.num_sms) or shape_k < 1024:
            tiles = plain_raw[:3] + ws_fitted[:4] + plain_raw[3:] + ws_fitted[4:]
        else:
            tiles = ws_fitted[:5] + plain_raw[:2] + ws_fitted[5:] + plain_raw[2:]
        yield from self._emit_tiles(problem, tiles, interleave_after=3)

    def _propose_large_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer = problem.layer_config
        shape_n = layer.shape_n - layer.pad_shape_n
        raster_128 = self._get_raster_group(problem, 128, 256)
        raster_96 = self._get_raster_group(problem, 96, 256)

        raw: list[dict | None] = [
            self._make_ws_tile(problem, 128, 256, 64, stages=2, raster=raster_128),
            self._make_ws_tile(problem, 128, 256, 128, stages=2, raster=raster_128),
            self._make_ws_tile(problem, 96, 256, 128, stages=2, raster=raster_96),
            self._make_ws_tile(problem, 96, 256, 64, stages=4, raster=raster_96),
            self._make_ws_tile(problem, 128, 256, 64, stages=2, raster=1),
            self._make_ws_tile(problem, 128, 256, 128, stages=2, raster=1),
            self._make_ws_tile(problem, 64, 256, 64, stages=4, raster=1),
            self._make_ws_tile(problem, 128, 128, 64, stages=2, raster=1),
            self._make_plain_tile(problem, 64, 128, 64, 2, stages=3),
            self._make_plain_tile(problem, 64, 256, 32, 2, stages=3),
            self._make_plain_tile(problem, 128, 256, 64, 1, stages=3),
        ]
        fitted = [cfg for cfg in raw if cfg is not None]
        if not fitted:
            return
        if shape_n <= 1024:
            fitted.sort(key=lambda cfg: 1 if cfg["block_shape"][1] == 256 else 0)
        yield from self._emit_tiles(problem, fitted, interleave_after=3)

    def _propose_low_bit_small_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        effective_k = self._effective_k(problem)
        is_a4 = layer.a_dtype.num_bits == 4
        is_mxfp8 = layer.is_group_input_scale and layer.a_dtype.num_bits == 8
        min_bm = self._min_block_m(problem)
        cover_bm = next(bm for bm in (min_bm, 16, 32, 48, 64) if bm >= shape_m)
        ws_bm = max(16, cover_bm)
        n_tiles_128 = math.ceil(shape_n / 128)
        n_tiles_64 = math.ceil(shape_n / 64)

        plain: list[dict | None] = []
        if cover_bm >= 48:
            if 2 * n_tiles_64 < device.num_sms // 2:
                plain.extend(
                    [
                        self._make_plain_tile(problem, 16, 64, 128, 2, stages=4),
                        self._make_plain_tile(problem, 32, 64, 128, 2, stages=4),
                        self._make_plain_tile(problem, 32, 64, 64, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 64, 64, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 64, 128, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 128, 64, 2, stages=4),
                    ]
                )
            else:
                plain.extend(
                    [
                        self._make_plain_tile(problem, 32, 64, 128, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 64, 64, 2, stages=4),
                        self._make_plain_tile(problem, 32, 64, 64, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 64, 128, 2, stages=4),
                        self._make_plain_tile(problem, cover_bm, 128, 64, 2, stages=4),
                        self._make_plain_tile(problem, 16, 64, 128, 2, stages=4),
                    ]
                )
            plain.insert(2, self._make_plain_tile(problem, 16, 128, 128, 1, stages=4))
            if is_mxfp8:
                plain.insert(1, self._make_plain_tile(problem, 16, 64, 128, 1, stages=4, warp_n_override=16))
        else:
            if cover_bm == 32 and n_tiles_64 < device.num_sms // 2:
                plain.append(self._make_plain_tile(problem, 16, 64, 64, 2, stages=4))
                plain.append(self._make_plain_tile(problem, 16, 64, 128, 1, stages=4, warp_n_override=16))
            first_depth = 128 if (is_mxfp8 or n_tiles_64 >= device.num_sms) else 64
            second_depth = 64 if first_depth == 128 else 128
            plain.extend(
                [
                    self._make_plain_tile(problem, cover_bm, 64, first_depth, 2, stages=4),
                    self._make_plain_tile(problem, cover_bm, 64, second_depth, 2, stages=4),
                    self._make_plain_tile(problem, cover_bm, 128, 64, 2, stages=4),
                    self._make_plain_tile(problem, cover_bm, 64, 64, 2 if is_mxfp8 else 3, stages=4),
                    self._make_plain_tile(problem, cover_bm, 64, 128, 2, stages=6),
                    self._make_plain_tile(problem, cover_bm, 128, 128, 2, stages=4),
                ]
            )
            if n_tiles_64 < device.num_sms and not is_mxfp8:
                plain.insert(
                    1, self._make_plain_tile(problem, cover_bm, 64, 64, 2, stages=4, warp_n_override=16)
                )
            if cover_bm <= 16 and effective_k >= 1024 and not is_a4:
                plain.insert(3, self._make_plain_tile(problem, cover_bm, 64, 256, 1, stages=3))
            if cover_bm == 16 and min_bm == 8 and n_tiles_64 < device.num_sms // 4:
                plain.append(self._make_plain_tile(problem, 8, 64, 128, 2, stages=4))

        ws: list[dict | None] = []
        if n_tiles_128 < device.num_sms:
            ws.extend(
                [
                    self._make_ws_tile(problem, ws_bm, 64, 64, stages=4, reduce_depth=True),
                    self._make_ws_tile(problem, ws_bm, 64, 128, stages=3, reduce_depth=True),
                ]
            )
        if shape_n >= 16384:
            ws.extend(
                [
                    self._make_ws_tile(problem, ws_bm, 128, 128, stages=4, reduce_depth=True),
                    self._make_ws_tile(problem, ws_bm, 256, 32, stages=4, reduce_depth=True),
                    self._make_ws_tile(problem, ws_bm, 256, 64, stages=4, reduce_depth=True),
                    self._make_ws_tile(problem, ws_bm, 128, 64, stages=4, reduce_depth=True),
                    self._make_ws_tile(problem, ws_bm, 128, 32, stages=4, reduce_depth=True),
                ]
            )
        else:
            ws.extend(
                [
                    self._make_ws_tile(problem, ws_bm, 128, 64, stages=4, reduce_depth=True),
                    self._make_ws_tile(problem, ws_bm, 128, 128, stages=4, reduce_depth=True),
                    self._make_ws_tile(problem, ws_bm, 256, 32, stages=4, reduce_depth=True),
                    self._make_ws_tile(problem, ws_bm, 256, 64, stages=4, reduce_depth=True),
                    self._make_ws_tile(problem, ws_bm, 128, 32, stages=4, reduce_depth=True),
                ]
            )
            if ws_bm >= 64 and n_tiles_128 >= int(0.5 * device.num_sms):
                bn128_depth = 32 if is_a4 else 64
                ws.insert(0, self._make_ws_tile(problem, ws_bm, 256, 32, stages=4, reduce_depth=True))
                ws.insert(
                    0,
                    self._make_ws_tile(
                        problem, ws_bm, 128, bn128_depth, stages=4, warp_n=16, reduce_depth=True
                    ),
                )

        has_ws_occupancy = n_tiles_128 >= int(0.65 * device.num_sms) or (
            ws_bm >= 32 and n_tiles_64 >= int(0.30 * device.num_sms)
        )
        prefer_ws = shape_n >= 512 and effective_k >= 256 and has_ws_occupancy
        tiles: list[dict | None] = []
        if prefer_ws:
            tiles.extend(ws[:4])
            tiles.extend(plain[:3])
            tiles.extend(ws[4:])
            tiles.extend(plain[3:])
        elif effective_k < 256 or shape_n <= 256:
            tiles.extend(plain)
            tiles.extend(ws[:2])
        else:
            tiles.extend(plain[:4])
            tiles.extend(ws[:3])
            tiles.extend(plain[4:])
            tiles.extend(ws[3:])
        yield from self._emit_tiles(problem, tiles, interleave_after=3)

    def _propose_low_bit_medium_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        effective_k = self._effective_k(problem)
        is_a4 = layer.a_dtype.num_bits == 4
        tiles_64x128 = math.ceil(shape_m / 64) * math.ceil(shape_n / 128)
        tiles_64x64 = math.ceil(shape_m / 64) * math.ceil(shape_n / 64)
        raster_128 = self._get_raster_group(problem, 128, 256)
        raster_64 = self._get_raster_group(problem, 64, 256)

        ws_raw: list[dict | None] = [
            self._make_ws_tile(problem, 128, 256, 64, stages=2, raster=raster_128, reduce_depth=True),
            self._make_ws_tile(problem, 128, 256, 32, stages=3, raster=raster_128, reduce_depth=True),
            self._make_ws_tile(problem, 128, 128, 32 if is_a4 else 64, stages=3, raster=1, reduce_depth=True),
            self._make_ws_tile(problem, 128, 128, 64, stages=3, raster=1, reduce_depth=True),
            self._make_ws_tile(problem, 96, 256, 64, stages=3, raster=1, reduce_depth=True),
            self._make_ws_tile(problem, 96, 256, 32, stages=3, raster=1, reduce_depth=True),
            self._make_ws_tile(problem, 64, 256, 64, stages=3, raster=raster_64, reduce_depth=True),
            self._make_ws_tile(problem, 64, 256, 32, stages=4, raster=raster_64, reduce_depth=True),
            self._make_ws_tile(problem, 64, 128, 64, stages=4, raster=1, reduce_depth=True),
            self._make_ws_tile(
                problem, 64, 128, 32 if is_a4 else 64, stages=3, raster=1, warp_n=32, reduce_depth=True
            ),
            self._make_ws_tile(problem, 64, 64, 64, stages=4, raster=1, reduce_depth=True),
            self._make_ws_tile(problem, 128, 64, 64, stages=3, raster=1, reduce_depth=True),
            self._make_ws_tile(problem, 48, 256, 64, stages=3, raster=1, reduce_depth=True),
            self._make_ws_tile(problem, 48, 128, 128, stages=3, raster=1, reduce_depth=True),
        ]
        if is_a4:
            ws_raw.insert(
                4, self._make_ws_tile(problem, 128, 128, 64, stages=2, raster=1, warp_n=32, reduce_depth=True)
            )
            ws_raw.insert(
                5, self._make_ws_tile(problem, 64, 128, 32, stages=4, raster=1, warp_n=16, reduce_depth=True)
            )

        small_n_or_underfilled = shape_n <= 512 or tiles_64x128 < device.num_sms // 2
        if small_n_or_underfilled:
            plain_raw: list[dict | None] = [
                self._make_plain_tile(problem, 16, 64, 128, 2, stages=4),
                self._make_plain_tile(
                    problem, 32, 64, 128 if layer.is_group_input_scale else 64, 2, stages=4
                ),
                self._make_plain_tile(problem, 64, 64, 64, 2, stages=4),
                self._make_plain_tile(problem, 64, 128, 64, 2, stages=3),
                self._make_plain_tile(problem, 96, 128, 32, 2, stages=3) if is_a4 else None,
                self._make_plain_tile(problem, 128, 128, 64, 1, stages=3) if is_a4 else None,
            ]
        else:
            plain_raw = [
                self._make_plain_tile(problem, 128, 128, 64, 1, stages=3) if is_a4 else None,
                self._make_plain_tile(problem, 96, 128, 32, 2, stages=3) if is_a4 else None,
                self._make_plain_tile(problem, 64, 128, 64, 2, stages=3),
                self._make_plain_tile(problem, 32, 128, 64, 3, stages=3),
                self._make_plain_tile(problem, 64, 64, 64, 2, stages=4),
                self._make_plain_tile(problem, 16, 64, 128, 2, stages=4),
            ]

        ws_fitted = [cfg for cfg in ws_raw if cfg is not None]
        if ws_fitted:
            min_pad = min(self._tile_geometry(problem, cfg)[3] for cfg in ws_fitted)
            underfill_limit = int((0.50 if shape_k >= 4096 else 0.75) * device.num_sms)

            def ws_priority(cfg: dict) -> tuple[bool, bool, bool, int, bool, bool]:
                count, grid, waves, padding = self._tile_geometry(problem, cfg)
                rows, cols, depth = cfg["block_shape"]
                k_iters = math.ceil(shape_k / depth)
                stages = cfg["num_stages"]
                max_slices = max(1, min(_MAX_SK_SLICES_PER_TILE, k_iters // max(stages, 1)))
                is_sk_saturated = (
                    shape_k >= 12288
                    and k_iters >= 48
                    and count >= int(0.15 * device.num_sms)
                    and count * max_slices >= device.num_sms
                )
                is_too_wide = shape_n <= 512 and cols == 256 and count < int(0.80 * device.num_sms)
                is_underfill = count < underfill_limit and not is_sk_saturated
                # At M>=128 on low-bit A8/A4, BM=48 has lower compute density than BM>=64 when SMs are filled.
                is_small_bm = shape_m >= 128 and rows < 64 and not is_underfill
                underfill_gap = max(0, underfill_limit - count) if is_underfill else 0
                has_padding = padding > 1.13 * min_pad
                has_tail = shape_k < 4096 and 2 <= waves < 8 and count < 0.88 * grid * waves
                return is_too_wide, is_underfill, is_small_bm, underfill_gap, has_padding, has_tail

            ws_fitted.sort(key=ws_priority)

        ws_fill_target = int(0.65 * device.num_sms)
        needs_plain_lead = (
            tiles_64x128 < ws_fill_target and tiles_64x64 < ws_fill_target
        ) or effective_k < 512
        if shape_n <= 256 or effective_k < 256:
            tiles = plain_raw + ws_fitted[:3]
        elif needs_plain_lead:
            tiles = plain_raw[:3] + ws_fitted[:4] + plain_raw[3:] + ws_fitted[4:]
        else:
            tiles = ws_fitted[:5] + plain_raw[:2] + ws_fitted[5:] + plain_raw[2:]
        yield from self._emit_tiles(problem, tiles, interleave_after=3)

    def _propose_low_bit_large_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer = problem.layer_config
        shape_n = layer.shape_n - layer.pad_shape_n
        is_a4 = layer.a_dtype.num_bits == 4
        raster_128 = self._get_raster_group(problem, 128, 256)
        raster_96 = self._get_raster_group(problem, 96, 256)

        raw: list[dict | None] = [
            self._make_ws_tile(problem, 128, 256, 64, stages=2, raster=raster_128, reduce_depth=False),
            self._make_ws_tile(problem, 96, 256, 64, stages=3, raster=raster_96, reduce_depth=False),
            self._make_ws_tile(problem, 128, 256, 32, stages=3, raster=raster_128, reduce_depth=True),
            self._make_ws_tile(problem, 96, 256, 32, stages=3, raster=raster_96, reduce_depth=True),
            self._make_ws_tile(problem, 128, 256, 64, stages=2, raster=1, reduce_depth=False),
            self._make_ws_tile(problem, 128, 256, 32, stages=3, raster=1, reduce_depth=True),
            self._make_ws_tile(problem, 64, 256, 32, stages=4, raster=1, reduce_depth=True),
            self._make_ws_tile(problem, 128, 128, 64, stages=3, raster=1, reduce_depth=True),
            self._make_ws_tile(problem, 128, 128, 32, stages=4, raster=1, reduce_depth=True),
            self._make_plain_tile(problem, 256, 128, 32, 1, stages=3),
            self._make_plain_tile(problem, 96, 128, 32, 2, stages=3) if is_a4 else None,
            self._make_plain_tile(problem, 64, 128, 64, 2, stages=3),
            self._make_plain_tile(problem, 64, 256, 32, 2, stages=3),
            self._make_plain_tile(problem, 128, 256, 64, 1, stages=3),
        ]
        if is_a4 and layer.input_scale_group_size == 16:
            raw.insert(2, self._make_plain_tile(problem, 256, 128, 32, 1, stages=3))
        fitted = [cfg for cfg in raw if cfg is not None]
        if not fitted:
            return
        if shape_n <= 1024:
            fitted.sort(key=lambda cfg: 1 if cfg["block_shape"][1] == 256 else 0)
        yield from self._emit_tiles(problem, fitted, interleave_after=3)

    @staticmethod
    def _config_key(config: dict) -> tuple:
        return (
            config.get("mma_type", "mma"),
            config["block_shape"],
            config["warp_shape"],
            config["num_ctas_per_sm"],
            config["num_stages"],
            config.get("producer_stage_unroll", config["num_stages"]),
            config.get("consumer_stage_unroll", config["num_stages"]),
            config["use_stream_k"],
            config["num_sms"],
            config["output_chunk_rows"],
            config["evict_weights_first"],
            config["raster_group_m"],
            config.get("use_tma", False),
            config.get("use_tma_as", False),
            config.get("use_tma_c", False),
            config.get("use_warp_spec", False),
            config.get("producer_registers", 0),
            config.get("smem_reuse_mode", "none"),
        )


class Sm120MmaStrategy(Sm12xMmaStrategy):
    name = "sm120_mma"
    architectures = (120,)


class Sm121MmaStrategy(Sm12xMmaStrategy):
    name = "sm121_mma"
    architectures = (121,)
