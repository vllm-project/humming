import math
from collections.abc import Iterable, Iterator

from humming import dtypes
from humming.config import GemmType
from humming.tune.candidate import TuningProblem
from humming.tune.strategies.mma.base import BaseMmaStrategy

_MAX_SK_SLICES_PER_TILE = 10


class Sm12xMmaStrategy(BaseMmaStrategy):
    name = "sm12x_mma"
    architectures: tuple[int, ...] = (120, 121)
    evict_l2_ratio = 0.20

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
    def _min_block_m(problem: TuningProblem) -> int:
        layer = problem.layer_config
        is_fp_low_bit = layer.a_dtype.is_floating_point_type and layer.a_dtype.num_bits < 16
        return 16 if (layer.mxmma_supported or is_fp_low_bit) else 8

    @classmethod
    def _min_warp_k(cls, problem: TuningProblem, *, use_warp_spec: bool) -> int:
        layer = problem.layer_config
        base = 32 * cls._k_scale(problem)
        is_plain_mxfp8 = not use_warp_spec and layer.is_group_input_scale and layer.a_dtype.num_bits == 8
        if is_plain_mxfp8:
            group_word_k = 4 * layer.input_scale_group_size
            if layer.shape_k >= group_word_k and layer.shape_k % group_word_k == 0:
                return max(base, group_word_k)
        return base

    @staticmethod
    def _mma_type_str(problem: TuningProblem) -> str:
        return "mxmma" if problem.layer_config.mxmma_supported else "mma"

    def _disallows_stream_k(self, problem: TuningProblem, config: dict) -> bool:
        return config.get("mma_type") == "mxmma" and problem.layer_config.has_zero_point

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_dense_device_match(problem, batch_invariant=False)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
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
            yield from (
                self._propose_low_bit_small_m(problem) if is_low_bit else self._propose_small_m(problem)
            )
            return

        tiles_128x256 = math.ceil(shape_m / 128) * math.ceil(shape_n / 256)
        is_large_m = (
            shape_m >= 1024
            and shape_n >= 512
            and effective_k >= min_large_k
            and tiles_128x256 >= device.num_sms
        )
        if is_large_m:
            yield from (
                self._propose_low_bit_large_m(problem) if is_low_bit else self._propose_large_m(problem)
            )
        elif is_low_bit:
            yield from self._propose_low_bit_medium_m(problem)
        else:
            yield from self._propose_medium_m(problem)

    def refine(self, problem: TuningProblem, config: dict) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        block_m, block_n, _ = config["block_shape"]
        _, warp_n, warp_k = config["warp_shape"]
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        m_tiles = math.ceil(problem.shape_m / block_m)
        n_tiles = math.ceil(shape_n / block_n)
        seen = {self._config_key(config)}

        def valid(candidate: dict) -> dict | None:
            key = self._config_key(candidate)
            if key in seen or not self._fits_config(problem, candidate):
                return None
            seen.add(key)
            return candidate

        if self._can_flip_stream_k_in_refine(problem, config):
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

        l2_bytes = device.l2_cache_size or 0
        weight_bytes = shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
        can_flip_evict = m_tiles <= 2 and (
            not l2_bytes or weight_bytes > 0.15 * l2_bytes or config["evict_weights_first"]
        )
        if can_flip_evict:
            evicted = valid(config | {"evict_weights_first": not config["evict_weights_first"]})
            if evicted is not None:
                yield evicted

        for raster in self._iter_refine_rasters(problem, config, m_groups=m_tiles, n_groups=n_tiles):
            raster_cfg = valid(config | {"raster_group_m": raster})
            if raster_cfg is not None:
                yield raster_cfg

    def _fits_config(self, problem: TuningProblem, config: dict) -> bool:
        layer = problem.layer_config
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
        return self._fits_tuning_resources(problem, config)

    def _get_plain_warp_shape(
        self,
        problem: TuningProblem,
        rows: int,
        cols: int,
        depth: int,
        scaled_depth: int,
        *,
        min_wk: int = 32,
        warp_m_override: int | None = None,
        warp_n_override: int | None = None,
    ) -> tuple[int, int, int]:
        layer = problem.layer_config
        if layer.a_dtype.num_bits == 16:
            warp_m = 64 if rows == 128 else rows
            if cols == 256:
                warp_n, warp_k = 64, scaled_depth
            elif cols == 128:
                warp_n, warp_k = (64 if depth == 128 else 32), (64 if depth >= 64 else 32)
            else:
                warp_n, warp_k = (64 if depth >= 128 else 32), 32
        else:
            is_mxfp8 = layer.is_group_input_scale and layer.a_dtype.num_bits == 8
            k_scale = self._k_scale(problem)
            warp_m = 128 if rows == 256 else (64 if rows == 128 else rows)
            if cols == 256:
                warp_n, warp_k = 64, scaled_depth
            elif cols == 128:
                warp_n = 64 if depth == 128 else 32
                warp_k = max(min_wk, (64 if depth >= 64 else 32) * k_scale)
            elif is_mxfp8:
                warp_n, warp_k = 16, scaled_depth
            else:
                warp_n, warp_k = (64 if depth >= 128 else 32), min_wk
        if warp_m_override is not None:
            warp_m = min(rows, warp_m_override)
        if warp_n_override is not None:
            warp_n = warp_n_override
        return warp_m, warp_n, min(warp_k, scaled_depth)

    def _make_plain_tile(
        self,
        problem: TuningProblem,
        rows: int,
        cols: int,
        depth: int,
        ctas: int = 2,
        *,
        stages: int | None = None,
        raster: int | None = None,
        warp_m_override: int | None = None,
        warp_n_override: int | None = None,
        reduce_depth: bool = True,
    ) -> dict | None:
        layer = problem.layer_config
        check_raster = 1 if raster is None else raster
        if stages is None:
            stages = 3 if depth in (32, 256) else (6 if depth == 128 else 4)

        if layer.a_dtype.num_bits == 16:
            warp_m, warp_n, warp_k = self._get_plain_warp_shape(
                problem,
                rows,
                cols,
                depth,
                depth,
                warp_m_override=warp_m_override,
                warp_n_override=warp_n_override,
            )
            evict_weights = self._default_evict_weights(problem, rows)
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
                        "raster_group_m": check_raster,
                        "producer_stage_unroll": cur_stg,
                        "consumer_stage_unroll": cur_stg,
                    }
                    if self._fits_config(problem, cfg):
                        return cfg | {"raster_group_m": raster}
            return None

        rows = max(self._min_block_m(problem), rows)
        k_scale = self._k_scale(problem)
        min_wk = self._min_warp_k(problem, use_warp_spec=False)
        scaled_depth = max(min_wk, depth * k_scale)
        while reduce_depth and scaled_depth > min_wk and layer.shape_k % scaled_depth != 0:
            scaled_depth //= 2

        is_mxfp8 = layer.is_group_input_scale and layer.a_dtype.num_bits == 8
        warp_m, warp_n, warp_k = self._get_plain_warp_shape(
            problem,
            rows,
            cols,
            depth,
            scaled_depth,
            min_wk=min_wk,
            warp_m_override=warp_m_override,
            warp_n_override=warp_n_override,
        )

        evict_weights = self._default_evict_weights(problem, rows)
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
                        "raster_group_m": check_raster,
                        "producer_stage_unroll": unroll,
                        "consumer_stage_unroll": unroll,
                    }
                    if self._fits_config(problem, cfg):
                        return cfg | {"raster_group_m": raster}
        return None

    def _make_ws_tile(
        self,
        problem: TuningProblem,
        rows: int,
        cols: int,
        depth: int,
        *,
        stages: int = 2,
        raster: int | None = None,
        warp_n: int | None = None,
        reduce_depth: bool = False,
    ) -> dict | None:
        layer = problem.layer_config
        check_raster = 1 if raster is None else raster
        if layer.a_dtype.num_bits == 16:
            if cols not in (128, 256):
                return None
            evict_weights = self._default_evict_weights(problem, rows)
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
                        "raster_group_m": check_raster,
                        "producer_stage_unroll": cur_stg,
                        "consumer_stage_unroll": cur_stg,
                        "use_tma": True,
                        "use_tma_c": False,
                        "use_warp_spec": True,
                        "producer_registers": 24,
                        "smem_reuse_mode": reuse,
                    }
                    if self._fits_config(problem, cfg):
                        return cfg | {"raster_group_m": raster}
            return None

        if cols not in (64, 128, 256):
            return None
        rows = max(self._min_block_m(problem), rows)
        min_wk = self._min_warp_k(problem, use_warp_spec=True)
        scaled_depth = max(min_wk, depth * self._k_scale(problem))
        while reduce_depth and scaled_depth > min_wk and layer.shape_k % scaled_depth != 0:
            scaled_depth //= 2

        if warp_n is not None:
            resolved_wn = warp_n
        elif cols == 64 or (cols == 128 and rows >= 64 and layer.is_group_input_scale):
            resolved_wn = 16
        else:
            resolved_wn = 32

        evict_weights = self._default_evict_weights(problem, rows)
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
                        "raster_group_m": check_raster,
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
                        return cfg | {"raster_group_m": raster}
        return None

    def _plain_tiles(self, problem: TuningProblem, specs: Iterable[tuple]) -> list[dict | None]:
        tiles: list[dict | None] = []
        for spec in specs:
            bm, bn, bk, ctas, stages = spec[:5]
            wn_override = spec[5] if len(spec) > 5 else None
            wm_override = spec[6] if len(spec) > 6 else None
            tiles.append(
                self._make_plain_tile(
                    problem,
                    bm,
                    bn,
                    bk,
                    ctas,
                    stages=stages,
                    warp_m_override=wm_override,
                    warp_n_override=wn_override,
                )
            )
        return tiles

    def _ws_tiles(
        self, problem: TuningProblem, specs: Iterable[tuple], *, reduce_depth: bool = False
    ) -> list[dict | None]:
        tiles: list[dict | None] = []
        for spec in specs:
            bm, bn, bk, stages = spec[:4]
            wn = spec[4] if len(spec) > 4 else None
            raster = spec[5] if len(spec) > 5 else None
            red = spec[6] if len(spec) > 6 else reduce_depth
            tiles.append(
                self._make_ws_tile(
                    problem, bm, bn, bk, stages=stages, warp_n=wn, raster=raster, reduce_depth=red
                )
            )
        return tiles

    def _propose_small_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        cover_bm = next(bm for bm in (8, 16, 32, 48, 64) if bm >= problem.shape_m)
        ws_bm = max(16, cover_bm)
        n_tiles_128 = math.ceil(shape_n / 128)
        n_tiles_64 = math.ceil(shape_n / 64)

        plain_specs: list[tuple] = []
        if cover_bm >= 48:
            if 2 * n_tiles_64 < device.num_sms // 2:
                plain_specs = [
                    (16, 64, 128, 2, 4),
                    (32, 64, 128, 2, 4),
                    (32, 64, 64, 2, 4),
                    (cover_bm, 64, 64, 2, 4),
                    (cover_bm, 64, 128, 2, 4),
                    (cover_bm, 128, 64, 2, 4),
                ]
            else:
                plain_specs = [
                    (32, 64, 128, 2, 4),
                    (cover_bm, 64, 64, 2, 4),
                    (32, 64, 64, 2, 4),
                    (cover_bm, 64, 128, 2, 4),
                    (cover_bm, 128, 64, 2, 4),
                    (16, 64, 128, 2, 4),
                ]
        else:
            if cover_bm == 32 and n_tiles_64 < device.num_sms // 2:
                plain_specs.append((16, 64, 128, 2, 4))
            if n_tiles_64 < device.num_sms and shape_k >= 4096:
                plain_specs.extend(
                    [
                        (cover_bm, 64, 64, 2, 4),
                        (cover_bm, 64, 128, 2, 4),
                        (cover_bm, 128, 64, 2, 4),
                        (cover_bm, 64, 64, 3, 4),
                        (cover_bm, 64, 128, 2, 6),
                        (cover_bm, 128, 128, 2, 4),
                    ]
                )
            else:
                plain_specs.extend(
                    [
                        (cover_bm, 64, 128, 2, 4),
                        (cover_bm, 64, 64, 2, 4),
                        (cover_bm, 128, 64, 2, 4),
                        (cover_bm, 64, 128, 2, 6),
                        (cover_bm, 64, 64, 3, 4),
                        (cover_bm, 128, 128, 2, 4),
                    ]
                )
            if cover_bm <= 16 and shape_k >= 1024:
                plain_specs.insert(3, (cover_bm, 64, 256, 1, 3))
            if cover_bm == 16 and n_tiles_64 < device.num_sms // 4:
                plain_specs.append((8, 64, 128, 2, 4))
        plain = self._plain_tiles(problem, plain_specs)

        ws_specs = (
            [
                (ws_bm, 128, 128, 4),
                (ws_bm, 256, 64, 4),
                (ws_bm, 256, 128, 4),
                (ws_bm, 128, 64, 4),
                (ws_bm, 128, 64, 2),
            ]
            if shape_n >= 16384
            else [
                (ws_bm, 128, 128, 4),
                (ws_bm, 128, 64, 4),
                (ws_bm, 256, 64, 4),
                (ws_bm, 256, 128, 4),
                (ws_bm, 128, 64, 2),
            ]
        )
        ws = self._ws_tiles(problem, ws_specs)

        prefer_ws = shape_n >= 512 and shape_k >= 512 and n_tiles_128 >= int(0.65 * device.num_sms)
        if prefer_ws:
            tiles = ws[:3] + plain[:4] + ws[3:] + plain[4:]
        elif shape_k < 512 or shape_n <= 256:
            tiles = plain + ws[:2]
        else:
            tiles = plain[:4] + ws[:3] + plain[4:] + ws[3:]
        yield from self._emit_tiles(problem, tiles)

    def _propose_medium_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        tiles_64x128 = math.ceil(shape_m / 64) * math.ceil(shape_n / 128)

        ws_specs: list[tuple] = [
            (128, 256, 64, 2),
            (128, 256, 128, 2),
            (96, 256, 64, 4),
            (96, 256, 128, 2),
            (64, 256, 64, 4),
            (48, 256, 128, 2),
            (48, 256, 64, 4),
            (128, 128, 128, 2),
            (128, 128, 64, 2),
            (48, 128, 128, 4),
            (64, 128, 128, 2),
            (64, 128, 64, 4),
        ]
        if shape_m <= 192 and math.ceil(shape_n / 128) >= int(0.65 * device.num_sms):
            ws_specs = [(128, 128, 128, 2), (128, 128, 64, 2), *ws_specs]
        plain_specs = (
            [
                (16, 64, 128, 2, 4),
                (64, 64, 64, 2, 4),
                (64, 128, 64, 2, 3),
                (64, 64, 128, 1, 4),
                (32, 128, 64, 3, 3),
            ]
            if (shape_n <= 512 or tiles_64x128 < device.num_sms // 2)
            else [
                (64, 128, 64, 2, 3),
                (32, 128, 64, 3, 3),
                (64, 64, 64, 2, 4),
                (64, 256, 32, 2, 3),
                (16, 64, 128, 2, 4),
            ]
        )
        plain_raw = self._plain_tiles(problem, plain_specs)
        ws_fitted = [cfg for cfg in self._ws_tiles(problem, ws_specs) if cfg is not None]
        if ws_fitted:
            min_pad = min(self._tile_geometry(problem, cfg)[3] for cfg in ws_fitted)
            underfill_limit = int((0.65 if shape_k >= 4096 else 0.80) * device.num_sms)

            def ws_priority(cfg: dict) -> tuple[bool, bool, bool, bool]:
                count, grid, waves, padding = self._tile_geometry(problem, cfg)
                is_too_wide = shape_n <= 512 and cfg["block_shape"][1] == 256
                is_underfill = count < underfill_limit
                has_padding = padding > 1.13 * min_pad
                has_tail = shape_k < 4096 and 2 <= waves < 8 and count < 0.88 * grid * waves
                return is_too_wide, is_underfill, has_padding, has_tail

            ws_fitted.sort(key=ws_priority)

        if shape_n <= 256 or shape_k < 512:
            tiles = plain_raw + ws_fitted[:3]
        elif tiles_64x128 < int(0.65 * device.num_sms) or shape_k < 1024:
            tiles = plain_raw[:3] + ws_fitted[:4] + plain_raw[3:] + ws_fitted[4:]
        else:
            tiles = ws_fitted[:5] + plain_raw[:2] + ws_fitted[5:] + plain_raw[2:]
        yield from self._emit_tiles(problem, tiles)

    def _propose_large_m(self, problem: TuningProblem) -> Iterator[dict]:
        shape_n = problem.layer_config.shape_n - problem.layer_config.pad_shape_n
        ws = self._ws_tiles(
            problem,
            [
                (128, 256, 64, 2),
                (128, 256, 128, 2),
                (96, 256, 128, 2),
                (96, 256, 64, 4),
                (128, 256, 64, 2, None, 1),
                (128, 256, 128, 2, None, 1),
                (64, 256, 64, 4),
                (128, 128, 64, 2),
            ],
        )
        plain = self._plain_tiles(problem, [(64, 128, 64, 2, 3), (64, 256, 32, 2, 3), (128, 256, 64, 1, 3)])
        fitted = [cfg for cfg in (*ws, *plain) if cfg is not None]
        if not fitted:
            return
        if shape_n <= 1024:
            fitted.sort(key=lambda cfg: 1 if cfg["block_shape"][1] == 256 else 0)
        yield from self._emit_tiles(problem, fitted)

    def _propose_low_bit_small_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_n = layer.shape_n - layer.pad_shape_n
        effective_k = self._effective_k(problem)
        is_a4 = layer.a_dtype.num_bits == 4
        is_mxfp8 = layer.is_group_input_scale and layer.a_dtype.num_bits == 8
        min_bm = self._min_block_m(problem)
        cover_bm = next(bm for bm in (min_bm, 16, 32, 48, 64) if bm >= problem.shape_m)
        ws_bm = max(16, cover_bm)
        n_tiles_128 = math.ceil(shape_n / 128)
        n_tiles_64 = math.ceil(shape_n / 64)

        plain_specs: list[tuple] = []
        if cover_bm >= 48:
            if 2 * n_tiles_64 < device.num_sms // 2:
                plain_specs = [
                    (16, 64, 128, 2, 4),
                    (32, 64, 128, 2, 4),
                    (32, 64, 64, 2, 4),
                    (cover_bm, 64, 64, 2, 4),
                    (cover_bm, 64, 128, 2, 4),
                    (cover_bm, 128, 64, 2, 4),
                ]
            else:
                plain_specs = [
                    (32, 64, 128, 2, 4),
                    (cover_bm, 64, 64, 2, 4),
                    (32, 64, 64, 2, 4),
                    (cover_bm, 64, 128, 2, 4),
                    (cover_bm, 128, 64, 2, 4),
                    (16, 64, 128, 2, 4),
                ]
            plain_specs.insert(2, (16, 128, 128, 1, 4))
            if is_mxfp8:
                plain_specs.insert(1, (16, 64, 128, 1, 4, 16))
        else:
            if cover_bm == 32 and n_tiles_64 < device.num_sms // 2:
                plain_specs.extend([(16, 64, 64, 2, 4), (16, 64, 128, 1, 4, 16)])
            first_bk = 128 if (is_mxfp8 or n_tiles_64 >= device.num_sms) else 64
            second_bk = 64 if first_bk == 128 else 128
            plain_specs.extend(
                [
                    (cover_bm, 64, first_bk, 2, 4),
                    (cover_bm, 64, second_bk, 2, 4),
                    (cover_bm, 128, 64, 2, 4),
                    (cover_bm, 64, 64, 2 if is_mxfp8 else 3, 4),
                    (cover_bm, 64, 128, 2, 6),
                    (cover_bm, 128, 128, 2, 4),
                ]
            )
            if n_tiles_64 < device.num_sms and not is_mxfp8:
                plain_specs.insert(1, (cover_bm, 64, 64, 2, 4, 16))
            if cover_bm <= 16 and effective_k >= 1024 and not is_a4:
                plain_specs.insert(3, (cover_bm, 64, 256, 1, 3))
            if cover_bm == 16 and min_bm == 8 and n_tiles_64 < device.num_sms // 4:
                plain_specs.append((8, 64, 128, 2, 4))
        plain = self._plain_tiles(problem, plain_specs)

        ws_specs: list[tuple] = []
        if n_tiles_128 < device.num_sms:
            ws_specs.extend([(ws_bm, 64, 64, 4), (ws_bm, 64, 128, 3)])
        if shape_n >= 16384:
            ws_specs.extend(
                [
                    (ws_bm, 128, 128, 4),
                    (ws_bm, 256, 32, 4),
                    (ws_bm, 256, 64, 4),
                    (ws_bm, 128, 64, 4),
                    (ws_bm, 128, 32, 4),
                ]
            )
        else:
            ws_specs.extend(
                [
                    (ws_bm, 128, 64, 4),
                    (ws_bm, 128, 128, 4),
                    (ws_bm, 256, 32, 4),
                    (ws_bm, 256, 64, 4),
                    (ws_bm, 128, 32, 4),
                ]
            )
            if ws_bm >= 64 and n_tiles_128 >= int(0.5 * device.num_sms):
                ws_specs[0:0] = [(ws_bm, 128, 32 if is_a4 else 64, 4, 16), (ws_bm, 256, 32, 4)]
        ws = self._ws_tiles(problem, ws_specs, reduce_depth=True)

        has_ws_occupancy = n_tiles_128 >= int(0.65 * device.num_sms) or (
            ws_bm >= 32 and n_tiles_64 >= int(0.30 * device.num_sms)
        )
        if shape_n >= 512 and effective_k >= 256 and has_ws_occupancy:
            tiles = ws[:4] + plain[:3] + ws[4:] + plain[3:]
        elif effective_k < 256 or shape_n <= 256:
            tiles = plain + ws[:2]
        else:
            tiles = plain[:4] + ws[:3] + plain[4:] + ws[3:]
        yield from self._emit_tiles(problem, tiles)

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

        bk_a4 = 32 if is_a4 else 64
        ws_specs: list[tuple] = [
            (128, 256, 64, 2),
            (128, 256, 32, 3),
            (128, 128, bk_a4, 3),
            (128, 128, 64, 3),
            (96, 256, 64, 3),
            (96, 256, 32, 3),
            (64, 256, 64, 3),
            (64, 256, 32, 4),
            (64, 128, 64, 4),
            (64, 128, bk_a4, 3, 32),
            (64, 64, 64, 4),
            (128, 64, 64, 3),
            (48, 256, 64, 3),
            (48, 128, 128, 3),
        ]
        if is_a4:
            ws_specs.insert(4, (128, 128, 64, 2, 32))
            ws_specs.insert(5, (64, 128, 32, 4, 16))
        ws_fitted = [cfg for cfg in self._ws_tiles(problem, ws_specs, reduce_depth=True) if cfg is not None]

        if shape_n <= 512 or tiles_64x128 < device.num_sms // 2:
            plain_specs: list[tuple] = [
                (16, 64, 128, 2, 4),
                (32, 64, 128 if layer.is_group_input_scale else 64, 2, 4),
                (64, 64, 64, 2, 4),
                (64, 128, 64, 2, 3),
            ]
            if is_a4:
                plain_specs.extend([(96, 128, 32, 2, 3), (128, 128, 64, 1, 3)])
        else:
            plain_specs = [(128, 128, 64, 1, 3), (96, 128, 32, 2, 3)] if is_a4 else []
            plain_specs.extend(
                [(64, 128, 64, 2, 3), (32, 128, 64, 3, 3), (64, 64, 64, 2, 4), (16, 64, 128, 2, 4)]
            )
        plain_raw = self._plain_tiles(problem, plain_specs)
        if not (shape_n <= 512 or tiles_64x128 < device.num_sms // 2) and not is_a4:
            plain_raw = [None, None, *plain_raw]

        if ws_fitted:
            min_pad = min(self._tile_geometry(problem, cfg)[3] for cfg in ws_fitted)
            underfill_limit = int((0.50 if shape_k >= 4096 else 0.75) * device.num_sms)

            def ws_priority(cfg: dict) -> tuple[bool, bool, bool, int, bool, bool]:
                count, grid, waves, padding = self._tile_geometry(problem, cfg)
                rows, cols, depth = cfg["block_shape"]
                k_iters = math.ceil(shape_k / depth)
                max_slices = max(1, min(_MAX_SK_SLICES_PER_TILE, k_iters // max(cfg["num_stages"], 1)))
                is_sk_saturated = (
                    shape_k >= 12288
                    and k_iters >= 48
                    and count >= int(0.15 * device.num_sms)
                    and count * max_slices >= device.num_sms
                )
                is_too_wide = shape_n <= 512 and cols == 256 and count < int(0.80 * device.num_sms)
                is_underfill = count < underfill_limit and not is_sk_saturated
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
        yield from self._emit_tiles(problem, tiles)

    def _propose_low_bit_large_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer = problem.layer_config
        shape_n = layer.shape_n - layer.pad_shape_n
        is_a4 = layer.a_dtype.num_bits == 4

        ws = self._ws_tiles(
            problem,
            [
                (128, 256, 64, 2, None, None, False),
                (96, 256, 64, 3, None, None, False),
                (128, 256, 32, 3, None, None, True),
                (96, 256, 32, 3, None, None, True),
                (128, 256, 64, 2, None, 1, False),
                (128, 256, 32, 3, None, 1, True),
                (64, 256, 32, 4, None, None, True),
                (128, 128, 64, 3, None, None, True),
                (128, 128, 32, 4, None, None, True),
            ],
        )
        plain_specs: list[tuple] = [(256, 128, 32, 1, 3)]
        if is_a4:
            plain_specs.append((96, 128, 32, 2, 3))
        plain_specs.extend([(64, 128, 64, 2, 3), (64, 256, 32, 2, 3), (128, 256, 64, 1, 3)])
        raw = [*ws, *self._plain_tiles(problem, plain_specs)]
        if is_a4 and layer.input_scale_group_size == 16:
            raw.insert(2, self._make_plain_tile(problem, 256, 128, 32, 1, stages=3))
        fitted = [cfg for cfg in raw if cfg is not None]
        if not fitted:
            return
        if shape_n <= 1024:
            fitted.sort(key=lambda cfg: 1 if cfg["block_shape"][1] == 256 else 0)
        yield from self._emit_tiles(problem, fitted)


class Sm120MmaStrategy(Sm12xMmaStrategy):
    name = "sm120_mma"
    architectures = (120,)


class Sm121MmaStrategy(Sm12xMmaStrategy):
    name = "sm121_mma"
    architectures = (121,)


class BatchInvariantSm12xMmaStrategy(Sm12xMmaStrategy):
    """Batch-invariant Dense MMA/MXMMA strategy for Blackwell GeForce/Workstation SM120/121."""

    name = "sm12x_batch_invariant_mma"

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_dense_device_match(problem, batch_invariant=True)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
        )

    def _disallows_stream_k(self, problem: TuningProblem, config: dict) -> bool:
        return True

    def _fits_config(self, problem: TuningProblem, config: dict) -> bool:
        block, warp = config["block_shape"], config["warp_shape"]
        if config.get("use_stream_k", False) or warp[2] != block[2]:
            return False
        return super()._fits_config(problem, config)

    def _get_plain_warp_shape(
        self,
        problem: TuningProblem,
        rows: int,
        cols: int,
        depth: int,
        scaled_depth: int,
        *,
        min_wk: int = 32,
        warp_m_override: int | None = None,
        warp_n_override: int | None = None,
    ) -> tuple[int, int, int]:
        layer = problem.layer_config
        is_mxfp8 = layer.is_group_input_scale and layer.a_dtype.num_bits == 8
        warp_m = 128 if rows == 256 else (64 if rows == 128 else rows)
        if warp_m_override is not None:
            warp_m = min(rows, warp_m_override)
        if warp_n_override is not None:
            warp_n = warp_n_override
        elif cols == 256:
            warp_n = 64
        elif is_mxfp8 and cols == 64:
            warp_n = 16
        else:
            warp_n = 32
        return warp_m, warp_n, scaled_depth

    def propose(self, problem: TuningProblem) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        if problem.layer_config.a_dtype.num_bits < 16:
            yield from self._propose_low_bit(problem)
        else:
            yield from self._propose_a16(problem)

    def _propose_a16(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        num_sms = device.num_sms

        if shape_m <= 64:
            cover_bm = next(bm for bm in (8, 16, 32, 48, 64) if bm >= shape_m)
            ws_bm = max(16, cover_bm)
            plain_specs: list[tuple] = []
            ws_specs: list[tuple] = []
            if cover_bm <= 16:
                if cover_bm == 16:
                    plain_specs = [
                        (8, 64, 128, 2, 6) if shape_n <= 2048 else (16, 128, 64, 2, 6),
                        (8, 128, 128, 2, 4),
                        (16, 64, 128, 2, 6),
                        (8, 64, 256, 2, 3),
                        (16, 128, 128, 2, 4),
                        (8, 64, 128, 2, 6),
                        (16, 128, 64, 2, 6),
                    ]
                else:
                    plain_specs = [
                        (8, 64, 128, 2, 6),
                        (8, 128, 128, 2, 4),
                        (8, 64, 256, 2, 3),
                        (8, 128, 64, 2, 6),
                        (8, 64, 64, 2, 6),
                    ]
                ws_specs = [(16, 128, 128, 6), (16, 128, 64, 6)]
            else:
                plain_specs = [
                    (32, 64, 64, 2, 6, None, 16),
                    (32, 128, 64, 2, 5),
                    (cover_bm, 128, 128, 1, 3),
                    (cover_bm, 128, 64, 2, 5),
                    (16, 128, 64, 2, 6),
                    (8, 64, 128, 2, 6),
                    (32, 64, 64, 2, 6),
                    (cover_bm, 64, 64, 2, 6),
                ]
                ws_specs = [
                    (32, 128, 128, 5),
                    (32, 256, 64, 6),
                    (ws_bm, 128, 64, 6),
                    (ws_bm, 256, 64, 6),
                ]
            plain = self._plain_tiles(problem, plain_specs)
            ws = self._ws_tiles(problem, ws_specs)
            has_wide_n = math.ceil(shape_n / 128) >= int(0.55 * num_sms)
            if shape_m >= 32 and has_wide_n:
                raw = [ws[0], plain[2], ws[1], plain[1], *plain[:1], *plain[3:], *ws[2:]]
                tiles = self._rank_batch_invariant_tiles(problem, raw, underfill_ratio=0.55)
            else:
                raw = [*plain[:3], *ws[:2], *plain[3:], *ws[2:]]
                tiles = self._rank_batch_invariant_tiles(problem, raw) if shape_m >= 32 else raw
            yield from self._emit_tiles(problem, tiles)
            return

        tiles_64x128 = math.ceil(shape_m / 64) * math.ceil(shape_n / 128)
        if tiles_64x128 < num_sms:
            plain = self._plain_tiles(
                problem,
                [
                    (32, 128, 64, 2, 5),
                    (48, 128, 64, 2, 4),
                    (16, 64, 64, 2, 6),
                    (16, 128, 64, 2, 6),
                    (32, 64, 64, 2, 6),
                    (64, 128, 64, 2, 3),
                    (64, 128, 32, 2, 6),
                ],
            )
            ws = self._ws_tiles(
                problem,
                [
                    (48, 256, 64, 6),
                    (48, 256, 128, 3),
                    (48, 128, 64, 6),
                    (64, 128, 64, 6),
                    (32, 128, 128, 5),
                    (32, 256, 64, 6),
                ],
            )
            raw = [*ws[:3], *plain[:4], *ws[3:], *plain[4:]]
            yield from self._emit_tiles(problem, self._rank_batch_invariant_tiles(problem, raw))
            return

        ws = self._ws_tiles(
            problem,
            [
                (96, 256, 64, 4),
                (96, 256, 128, 2),
                (128, 256, 128, 2),
                (128, 256, 64, 4),
                (48, 256, 64, 6),
                (48, 256, 128, 3),
                (64, 256, 128, 2),
                (64, 128, 64, 6),
                (128, 128, 128, 2),
            ],
        )
        plain = self._plain_tiles(
            problem,
            [
                (64, 128, 64, 2, 3),
                (64, 256, 32, 2, 5),
                (64, 128, 32, 2, 6),
                (64, 64, 64, 2, 6),
            ],
        )
        raw = [*ws[:2], plain[0], plain[1], *ws[2:], *plain[2:]]
        yield from self._emit_tiles(problem, self._rank_batch_invariant_tiles(problem, raw))

    def _propose_low_bit(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        num_sms = device.num_sms
        is_a4 = layer.a_dtype.num_bits == 4
        min_bm = self._min_block_m(problem)

        if shape_m <= 64:
            cover_bm = next(bm for bm in (min_bm, 16, 32, 48, 64) if bm >= shape_m)
            ws_bm = max(16, cover_bm)
            small_bk = 64 if is_a4 else 128
            plain_bm = min_bm if shape_m <= 16 else max(16, min_bm)
            plain_specs: list[tuple] = [
                (plain_bm, 64, small_bk, 2, 4),
                (plain_bm, 64, 256, 1, 2),
                (plain_bm, 64, 64, 2, 6),
                (cover_bm, 128, small_bk, 1 if cover_bm >= 64 else 2, 4),
            ]
            if cover_bm >= 32:
                plain_specs = [
                    (32, 64, 128, 1, 3),
                    (cover_bm, 128, small_bk, 1 if cover_bm >= 64 else 2, 4),
                    (32, 64, 64, 2, 6, None, 16),
                    (16, 64, 256, 1, 2),
                    (16, 64, 64, 2, 6),
                ]
            ws_specs: list[tuple] = [
                (ws_bm, 64, 64, 6, 16),
                (ws_bm, 128, 64, 6, 32),
                (ws_bm, 128, 128, 4, 32),
                (16, 64, 64, 6, 16),
                (16, 128, 64, 6, 32),
                (16, 256, 64, 5, 32),
            ]
            plain = self._plain_tiles(problem, plain_specs)
            ws = self._ws_tiles(problem, ws_specs, reduce_depth=True)
            has_wide_n = math.ceil(shape_n / 128) >= int(0.75 * num_sms)
            if has_wide_n and not is_a4:
                raw = [ws[2], ws[1], plain[0], ws[0], *plain[1:], *ws[3:]]
            elif shape_m >= 32:
                raw = [ws[0], ws[1], plain[0], plain[1], ws[2], *plain[2:], *ws[3:]]
            else:
                raw = [plain[0], ws[1], ws[0], plain[1], *plain[2:], *ws[2:]]
            tiles = (
                self._rank_batch_invariant_tiles(problem, raw, underfill_ratio=0.33) if shape_m >= 32 else raw
            )
            yield from self._emit_tiles(problem, tiles)
            return

        tiles_64x128 = math.ceil(shape_m / 64) * math.ceil(shape_n / 128)
        if tiles_64x128 < num_sms:
            plain = self._plain_tiles(
                problem,
                [
                    (48, 128, 64, 2, 4),
                    (64, 128, 64, 1, 4),
                    (32, 128, 64, 1, 4),
                    (64, 128, 32, 2, 6),
                    (32, 64, 64, 2, 4),
                    (16, 64, 64, 2, 4),
                ],
            )
            ws = self._ws_tiles(
                problem,
                [
                    (64, 128, 64, 6, 32),
                    (128, 64, 64, 4, 16),
                    (64, 128, 64, 6, 16),
                    (48, 256, 64, 4, 32),
                    (48, 256, 32, 5, 32),
                    (128, 128, 64, 4, 32),
                    (128, 128, 32, 6, 32),
                    (64, 256, 64, 3, 32),
                ],
                reduce_depth=True,
            )
            raw = [ws[0], plain[0], ws[1], plain[1], *ws[2:4], *plain[2:], *ws[4:]]
            yield from self._emit_tiles(
                problem, self._rank_batch_invariant_tiles(problem, raw, underfill_ratio=0.50)
            )
            return

        ws = self._ws_tiles(
            problem,
            [
                (96, 256, 64, 3, 32),
                (128, 256, 64, 2, 32),
                (96, 256, 32, 6, 32),
                (128, 256, 32, 4, 32),
                (64, 256, 64, 4, 32),
                (48, 256, 64, 4, 32),
                (128, 128, 64, 4, 32),
                (64, 128, 64, 6, 16),
            ],
            reduce_depth=True,
        )
        plain = self._plain_tiles(
            problem,
            [
                (64, 128, 32, 2, 6),
                (64, 256, 32, 2, 4),
                (64, 128, 64, 2, 3),
                (128, 256, 64, 1, 3),
                (64, 64, 64, 2, 4),
            ],
        )
        raw = [*ws[:2], plain[0], plain[1], *ws[2:], *plain[2:]]
        yield from self._emit_tiles(problem, self._rank_batch_invariant_tiles(problem, raw))
