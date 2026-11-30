import math
from collections.abc import Iterator

from humming import dtypes
from humming.config import GemmType, MmaType, TuningConfig
from humming.config.mma import get_register_budget_error
from humming.tune.candidate import TuningProblem
from humming.tune.strategies.base import Strategy
from humming.utils.math import round_up
from humming.utils.smem import estimate_smem_size_layer

_MAX_SK_SLICES_PER_TILE = 10


class DenseMmaStrategy(Strategy):
    backend = MmaType.MMA
    architectures: tuple[int, ...] = (75, 80, 86, 87, 89)
    max_candidates: int = 16
    middle_stages: int = 4
    deep_k_stages: int = 6

    def is_applicable(self, problem: TuningProblem) -> bool:
        layer, device = problem.layer_config, problem.device
        has_device = (
            device.sm_version == layer.sm_version
            and device.sm_version in self.architectures
            and not device.is_ppu
            and bool(device.num_sms)
        )
        has_dense = problem.gemm_type == GemmType.DENSE and not layer.num_experts
        return (
            has_device
            and has_dense
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
            and not problem.use_batch_invariant
        )

    def _has_supported_dtypes_and_scales(self, problem: TuningProblem) -> bool:
        layer, sm = problem.layer_config, problem.device.sm_version
        a_dtype = layer.a_dtype
        if sm == 75:
            supported_a_dtypes: tuple[dtypes.DataType, ...] = (dtypes.float16, dtypes.int8, dtypes.int4)
        elif sm == 89:
            supported_a_dtypes = (
                dtypes.float16,
                dtypes.bfloat16,
                dtypes.int8,
                dtypes.int4,
                dtypes.float8e4m3,
                dtypes.float8e5m2,
            )
        else:
            supported_a_dtypes = (dtypes.float16, dtypes.bfloat16, dtypes.int8, dtypes.int4)
        if a_dtype not in supported_a_dtypes:
            return False

        is_a16 = a_dtype.num_bits == 16
        has_supported_b_dtype = (
            layer.b_dtype.num_bits < 16 if is_a16 else layer.b_dtype.num_bits <= a_dtype.num_bits
        )
        # Exclude partial-accumulator low-bit group scales, while keeping fused-E8M0 (no partial accum).
        has_no_partial_accum = is_a16 or layer.use_fused_e8m0_scale or not layer.is_group_weight_scale
        has_supported_scales = (
            not layer.is_block_weight_scale and not layer.is_group_input_scale and has_no_partial_accum
        )
        return has_supported_b_dtype and has_supported_scales

    @staticmethod
    def _has_supported_accum(problem: TuningProblem) -> bool:
        if not problem.use_f16_accum:
            return True
        layer = problem.layer_config
        if layer.a_dtype == dtypes.float16:
            return True
        is_fp8_f16_accum = (
            layer.a_dtype == dtypes.float8e4m3
            and layer.c_dtype == dtypes.float16
            and (layer.b_dtype.is_integer_type or layer.b_dtype.exponent_bits <= 4)
        )
        return is_fp8_f16_accum

    @staticmethod
    def _k_scale(problem: TuningProblem) -> int:
        return 16 // problem.layer_config.a_dtype.num_bits

    @classmethod
    def _effective_k(cls, problem: TuningProblem) -> int:
        layer = problem.layer_config
        return (layer.shape_k - layer.pad_shape_k) // cls._k_scale(problem)

    @staticmethod
    def _min_block_m(problem: TuningProblem) -> int:
        a_dtype = problem.layer_config.a_dtype
        # PTX FP8 MMA only exposes m16n8k32 (no m8n8k16).
        return 16 if a_dtype.is_floating_point_type and a_dtype.num_bits < 16 else 8

    def propose(self, problem: TuningProblem) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        if self._is_short_k_small_m(problem):
            yield from self._propose_short_k_small_m(problem)
        elif self._is_bandwidth_decode(problem):
            yield from self._propose_decode(problem)
        elif self._is_large_m(problem):
            yield from self._propose_large_m(problem)
        else:
            yield from self._propose_medium_compute(problem)

    def refine(self, problem: TuningProblem, config: dict) -> Iterator[dict]:
        if not self.is_applicable(problem):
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

        def valid(candidate: dict) -> dict | None:
            key = self._config_key(candidate)
            if key in seen or not self._fits_resources(problem, candidate):
                return None
            if self._has_register_error(problem, candidate):
                return None
            seen.add(key)
            return candidate

        if k_iters > 2 * config["num_stages"] and (m_tiles * n_tiles) % (
            device.num_sms * config["num_ctas_per_sm"]
        ):
            flipped = valid(self._apply_schedule(problem, config, not config["use_stream_k"]))
            if flipped is not None:
                yield flipped

        for delta in (1, -1):
            next_stages = config["num_stages"] + delta
            if 2 <= next_stages <= max(2, k_iters):
                staged = valid(
                    config
                    | {
                        "num_stages": next_stages,
                        "producer_stage_unroll": next_stages,
                        "consumer_stage_unroll": next_stages,
                    }
                )
                if staged is not None:
                    yield staged

        if m_tiles <= 2:
            evicted = valid(config | {"evict_weights_first": not config["evict_weights_first"]})
            if evicted is not None:
                yield evicted

        for next_cta in (1, 2, 3, 4):
            if next_cta == config["num_ctas_per_sm"] or (next_cta > 2 and block_m > 64):
                continue
            cta_cfg = valid(
                self._apply_schedule(problem, config | {"num_ctas_per_sm": next_cta}, config["use_stream_k"])
            )
            if cta_cfg is not None:
                yield cta_cfg

        if m_tiles > 1 and n_tiles > 1:
            for raster in (2, 4):
                if raster <= m_tiles and raster != config.get("raster_group_m", 1):
                    raster_cfg = valid(config | {"raster_group_m": raster})
                    if raster_cfg is not None:
                        yield raster_cfg

    def _is_short_k_small_m(self, problem: TuningProblem) -> bool:
        return problem.shape_m <= 64 and self._effective_k(problem) <= 256

    def _is_bandwidth_decode(self, problem: TuningProblem) -> bool:
        assert problem.device.num_sms is not None
        if problem.shape_m <= 32:
            return True
        if problem.shape_m > 64:
            return False
        shape_n = problem.layer_config.shape_n - problem.layer_config.pad_shape_n
        return math.ceil(shape_n / 128) < problem.device.num_sms

    def _is_large_m(self, problem: TuningProblem) -> bool:
        if not problem.device.num_sms:
            return False
        shape_n = problem.layer_config.shape_n - problem.layer_config.pad_shape_n
        row_tiles = math.ceil(problem.shape_m / 64)
        has_parallelism = row_tiles * math.ceil(shape_n / 256) >= 4 * problem.device.num_sms
        has_little_padding = row_tiles * 64 <= 1.125 * problem.shape_m
        return has_parallelism and has_little_padding

    def _make_tile(
        self,
        problem: TuningProblem,
        rows: int,
        cols: int,
        depth: int,
        ctas: int = 2,
        *,
        stages: int | None = None,
        evict: bool | None = None,
        reduce_depth: bool = False,
    ) -> dict | None:
        rows = max(self._min_block_m(problem), rows)
        k_scale = self._k_scale(problem)
        scaled_depth = depth * k_scale
        if stages is None:
            if depth in (32, 256):
                stages = 3
            elif depth == 128:
                stages = self.deep_k_stages
            else:
                stages = self.middle_stages

        warp_m = 64 if rows == 128 else rows
        if cols == 256:
            warp_n, warp_k = 64, scaled_depth
        elif cols == 128:
            warp_n = 64 if depth == 128 else 32
            warp_k = (64 if depth >= 64 else 32) * k_scale
        else:
            warp_n = 64 if depth >= 128 else 32
            warp_k = 32 * k_scale

        evict_weights = rows >= problem.shape_m if evict is None else evict
        for cur_cta in range(ctas, 0, -1):
            config = {
                "mma_type": "mma",
                "block_shape": (rows, cols, scaled_depth),
                "warp_shape": (warp_m, warp_n, warp_k),
                "num_ctas_per_sm": cur_cta,
                "num_stages": max(2, stages),
                "output_chunk_rows": 0,
                "evict_weights_first": evict_weights,
                "raster_group_m": 1,
            }
            fitted = self._fit_tile(problem, config, reduce_depth=reduce_depth)
            if fitted is not None:
                return fitted
        return None

    def _fit_tile(self, problem: TuningProblem, config: dict, *, reduce_depth: bool) -> dict | None:
        layer = problem.layer_config
        k_scale = self._k_scale(problem)
        min_depth = 32 * k_scale
        if layer.a_dtype.num_bits < 16:
            rows, cols, depth = config["block_shape"]
            warp_m, warp_n, warp_k = config["warp_shape"]
            while depth > min_depth and layer.shape_k % depth != 0:
                depth //= 2
            if layer.shape_k % depth != 0:
                return None
            config["block_shape"] = (rows, cols, depth)
            config["warp_shape"] = (warp_m, warp_n, min(warp_k, depth))

        while not self._fits_resources(problem, config):
            rows, cols, depth = config["block_shape"]
            warp_m, warp_n, _ = config["warp_shape"]
            if not config["output_chunk_rows"]:
                config["output_chunk_rows"] = 32
            elif config["num_stages"] > 2:
                config["num_stages"] -= 1
            elif reduce_depth and cols in (128, 256) and depth == 64 * k_scale:
                config["block_shape"] = (rows, cols, min_depth)
                config["warp_shape"] = (warp_m, warp_n, min_depth)
            else:
                return None

        config["producer_stage_unroll"] = config["consumer_stage_unroll"] = config["num_stages"]
        return None if self._has_register_error(problem, config) else config

    def _fits_resources(self, problem: TuningProblem, config: dict) -> bool:
        device = problem.device
        block, warp = config["block_shape"], config["warp_shape"]
        warps = math.prod(size // part for size, part in zip(block, warp, strict=True))
        if warps * 32 * config["num_ctas_per_sm"] > device.max_threads_per_sm:
            return False
        shared = estimate_smem_size_layer(
            problem.layer_config,
            block,
            GemmType.DENSE,
            config["num_stages"],
            warp_shape=warp,
            output_chunk_rows=config["output_chunk_rows"],
            mma_accum_bits=16 if problem.use_f16_accum else 32,
        )
        resident = (shared + device.reserved_smem_per_block) * config["num_ctas_per_sm"]
        return shared <= device.max_smem_size and resident <= device.resident_smem_size

    def _has_register_error(self, problem: TuningProblem, config: dict) -> bool:
        fields = {key: value for key, value in config.items() if key != "num_sms"}
        error = get_register_budget_error(
            problem.layer_config,
            TuningConfig(**fields),
            use_f16_accum=problem.use_f16_accum,
            registers_per_sm=problem.device.max_registers_per_sm,
        )
        return error is not None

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

    def _get_schedules(
        self, problem: TuningProblem, config: dict, *, prefer_dp: bool = False
    ) -> tuple[bool, ...]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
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
        if effective_k >= 4096:
            sk_fill_limit = 0.80 if waves == 1 else 0.85
        else:
            sk_fill_limit = 0.60 if waves == 1 else 0.75
        use_sk = (tiles / (waves * grid) < sk_fill_limit) and can_amortize
        if prefer_dp:
            use_sk = False
        elif device.sm_version == 80 and use_sk:
            if not (effective_k >= 4096 and tiles < 0.65 * device.num_sms):
                use_sk = False
        return (use_sk, not use_sk)

    def _emit_tiles(
        self,
        problem: TuningProblem,
        raw_tiles: list[dict | None],
        *,
        prefer_dp_fn=None,
        interleave_after: int = 3,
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
                tile["output_chunk_rows"],
                tile["evict_weights_first"],
            )
            if geom in seen_geom:
                continue
            seen_geom.add(geom)

            prefer_dp = prefer_dp_fn(tile) if prefer_dp_fn is not None else False
            schedules = self._get_schedules(problem, tile, prefer_dp=prefer_dp)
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

    def _propose_short_k_small_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        sm, shape_m = device.sm_version, problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        effective_k = self._effective_k(problem)
        min_bm = self._min_block_m(problem)
        cover_bm = next(bm for bm in (min_bm, 16, 32, 48, 64) if bm >= shape_m)
        n_tiles_64 = math.ceil(shape_n / 64)

        def make(bm: int, bn: int, bk: int, ctas: int) -> dict | None:
            return self._make_tile(problem, bm, bn, bk, ctas)

        bms = [cover_bm]
        if cover_bm >= 48 and 2 * n_tiles_64 < device.num_sms // 2:
            bms = [16, 32, cover_bm]
        elif cover_bm >= 48:
            bms.extend([32, 16])
        elif cover_bm == 32:
            bms.append(16)
        elif cover_bm == 16 and min_bm == 8 and n_tiles_64 < device.num_sms // 4:
            bms.append(8)

        tiles: list[dict | None] = []
        for bm in bms:
            tiles.extend(
                [make(bm, 64, 64, 2), make(bm, 128, 64, 2), make(bm, 64, 64, 3), make(bm, 128, 64, 3)]
            )
            if sm == 75 and shape_n >= 4096:
                tiles.append(make(bm, 256, 32, 2))
        tiles.append(make(cover_bm, 64, 64, 4))
        if effective_k >= 128:
            tiles.append(make(cover_bm, 64, 128, 2))
        if shape_n <= 256 and min_bm == 8 and cover_bm > 8:
            tiles.extend([make(8, 64, 64, 3), make(8, 64, 64, 4)])
        yield from self._emit_tiles(problem, tiles)

    def _propose_decode(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        sm, shape_m = device.sm_version, problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        effective_k = self._effective_k(problem)
        min_bm = self._min_block_m(problem)
        cover_bm = next(bm for bm in (min_bm, 16, 32, 48, 64) if bm >= shape_m)
        n_tiles_64 = math.ceil(shape_n / 64)
        has_deep_k = effective_k >= 1024

        def make(bm: int, bn: int, bk: int, ctas: int, **kwargs) -> dict | None:
            return self._make_tile(problem, bm, bn, bk, ctas, **kwargs)

        tiles: list[dict | None] = []
        if cover_bm >= 48:
            if n_tiles_64 >= device.num_sms:
                if sm == 75:
                    tiles.append(make(cover_bm, 128, 64, 2, reduce_depth=True))
                tiles.extend([make(cover_bm, 64, 64, 2), make(cover_bm, 64, 64, 1)])
            elif 2 * n_tiles_64 < device.num_sms // 2:
                tiles.extend([make(16, 64, 128, 2), make(16, 64, 64, 2), make(16, 64, 64, 3)])
                if shape_n <= 256 and min_bm == 8:
                    tiles.extend([make(8, 64, 128, 2), make(8, 64, 64, 3)])
            if sm == 75:
                tiles.extend(
                    [
                        make(32, 128, 64, 2, reduce_depth=True),
                        make(cover_bm, 64, 128, 2),
                        make(cover_bm, 64, 64, 2),
                        make(32, 64, 64, 2),
                        make(16, 64, 128, 2),
                        make(cover_bm, 128, 64, 2, reduce_depth=True),
                        make(16, 64, 64, 2),
                    ]
                )
            else:
                tiles.extend(
                    [
                        make(32, 64, 64, 2),
                        make(32, 64, 64, 3),
                        make(cover_bm, 64, 64, 2),
                        make(cover_bm, 64, 64, 1),
                        make(cover_bm, 64, 128, 2),
                        make(32, 128, 64, 2, reduce_depth=True),
                        make(cover_bm, 128, 64, 2, reduce_depth=True),
                        make(16, 64, 128, 2),
                    ]
                )
            for sbm in [bm for bm in (16, 8) if bm >= min_bm]:
                tiles.extend([make(sbm, 64, 128, 2), make(sbm, 64, 64, 2), make(sbm, 64, 64, 3)])
        else:
            split_limit = device.num_sms if sm in (86, 87, 89) else device.num_sms // 2
            if cover_bm == 32 and n_tiles_64 < split_limit:
                tiles.extend([make(16, 64, 128, 2), make(16, 64, 64, 2), make(16, 64, 64, 3)])
                if shape_n <= 256 and min_bm == 8:
                    tiles.extend([make(8, 64, 128, 2), make(8, 64, 64, 3)])

            if sm == 86 and cover_bm <= 16 and has_deep_k:
                tiles.append(make(cover_bm, 64, 256, 1))
            tiles.append(make(cover_bm, 64, 128, 2))
            if cover_bm <= 16 and has_deep_k:
                tiles.extend([make(cover_bm, 64, 256, 1), make(cover_bm, 64, 256, 2)])
            tiles.extend([make(cover_bm, 64, 64, 2), make(cover_bm, 64, 64, 3)])
            if cover_bm == 16 and min_bm == 8 and n_tiles_64 < device.num_sms // 4:
                tiles.extend([make(8, 64, 128, 2), make(8, 64, 64, 3)])
            tiles.extend([make(cover_bm, 128, 64, 2), make(cover_bm, 128, 128, 2)])
            if shape_n <= 512:
                tiles.append(make(cover_bm, 64, 64, 4))
            for sbm in [bm for bm in (16, 8) if min_bm <= bm < cover_bm]:
                tiles.extend([make(sbm, 64, 128, 2), make(sbm, 64, 64, 3), make(sbm, 64, 64, 2)])
                if shape_n <= 256:
                    tiles.append(make(sbm, 64, 64, 4))

        k_scale = self._k_scale(problem)

        def prefer_dp_decode(cfg: dict) -> bool:
            if sm == 75 or shape_m > 32:
                return False
            bm, bn, bk = cfg["block_shape"]
            return (
                bk >= 128 * k_scale
                and math.ceil(shape_m / bm) * math.ceil(shape_n / bn) >= device.num_sms // 2
            )

        yield from self._emit_tiles(problem, tiles, prefer_dp_fn=prefer_dp_decode)

    def _propose_medium_compute(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        sm, shape_m = device.sm_version, problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        effective_k = self._effective_k(problem)
        tiles_64x64 = math.ceil(shape_m / 64) * math.ceil(shape_n / 64)

        if tiles_64x64 < device.num_sms:
            yield from self._propose_narrow_underfill(problem, tiles_64x64)
            return

        if sm == 80:
            raw: list[dict | None] = [
                self._make_tile(problem, 96, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 80, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 64, 64, 64, 2),
                self._make_tile(problem, 64, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 64, 256, 32, 2),
                self._make_tile(problem, 128, 256, 64, 1, reduce_depth=True),
                self._make_tile(problem, 32, 128, 64, 3),
                self._make_tile(problem, 48, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 128, 128, 64, 1, reduce_depth=True),
            ]
        elif sm == 75:
            raw = [
                self._make_tile(problem, 64, 256, 32, 2),
                self._make_tile(problem, 64, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 128, 256, 32, 1),
                self._make_tile(problem, 48, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 64, 64, 64, 2),
                self._make_tile(problem, 32, 128, 64, 3),
                self._make_tile(problem, 80, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 32, 64, 64, 3),
            ]
        else:
            raw = [
                self._make_tile(problem, 64, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 64, 64, 64, 2),
                self._make_tile(problem, 32, 128, 64, 3),
                self._make_tile(problem, 64, 256, 32, 2),
                self._make_tile(problem, 80, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 48, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 128, 128, 64, 1, reduce_depth=True),
                self._make_tile(problem, 128, 256, 64, 1, reduce_depth=True),
            ]
        if layer.a_dtype.num_bits < 16 and sm != 75 and shape_m >= 128:
            # Low-bit activations occupy 2-4x less SMEM and saturate Tensor Cores earlier.
            lowbit_big = [self._make_tile(problem, 128, 128, 64, 1, reduce_depth=True)]
            if layer.use_flat_weight:
                lowbit_big.append(self._make_tile(problem, 128, 256, 32, 1))
            raw = [*lowbit_big, *raw]
        if problem.use_f16_accum and sm != 75:
            f16_wide = [
                self._make_tile(problem, 80, 256, 32, 2),
                self._make_tile(problem, 96, 256, 32, 2),
            ]
            if shape_m >= 1024 and sm == 89:
                raw = [*f16_wide, *raw]
            else:
                raw.extend(f16_wide)
        if effective_k <= 256:
            raw.append(self._make_tile(problem, 32, 128, 64, 2, reduce_depth=True))

        fitted = [cfg for cfg in raw if cfg is not None]
        if not fitted:
            return
        min_pad = min(self._tile_geometry(problem, cfg)[3] for cfg in fitted)
        underfill_limit = int((0.50 if effective_k >= 4096 else 0.75) * device.num_sms)

        def priority(cfg: dict) -> tuple[bool, bool, bool, bool]:
            count, grid, waves, padding = self._tile_geometry(problem, cfg)
            is_too_wide = shape_n <= 512 and cfg["block_shape"][1] == 256
            is_underfill = count < underfill_limit
            has_padding = padding > 1.13 * min_pad
            has_tail = waves >= 2 and waves < 8 and count < 0.88 * grid * waves
            return is_too_wide, is_underfill, has_padding, has_tail

        fitted.sort(key=priority)
        yield from self._emit_tiles(problem, fitted, interleave_after=3)

    def _propose_narrow_underfill(self, problem: TuningProblem, tiles_64x64: int) -> Iterator[dict]:
        device = problem.device
        assert device.num_sms is not None
        sm, shape_m = device.sm_version, problem.shape_m
        effective_k = self._effective_k(problem)
        is_short_k = effective_k <= 256
        min_bm = self._min_block_m(problem)
        bk128_stg = 4 if self.deep_k_stages > 4 else self.deep_k_stages
        tiles: list[dict | None] = []

        if shape_m >= 1024 and not is_short_k:
            if sm == 75:
                tiles.extend(
                    [
                        self._make_tile(problem, 16, 64, 64, 3),
                        self._make_tile(problem, 32, 64, 64, 3),
                        self._make_tile(problem, 64, 64, 64, 2),
                        self._make_tile(problem, 32, 128, 64, 3),
                        self._make_tile(problem, 16, 128, 64, 2, reduce_depth=True),
                        self._make_tile(problem, 48, 64, 64, 2),
                    ]
                )
            else:
                tiles.extend(
                    [
                        self._make_tile(problem, 16, 128, 64, 2, reduce_depth=True),
                        self._make_tile(problem, 16, 64, 64, 2),
                        self._make_tile(problem, 48, 64, 64, 2),
                        self._make_tile(problem, 64, 64, 64, 2),
                        self._make_tile(problem, 32, 128, 64, 2, reduce_depth=True),
                        self._make_tile(problem, 32, 64, 64, 2),
                        self._make_tile(problem, 16, 64, 128, 2, stages=bk128_stg),
                        self._make_tile(problem, 16, 64, 64, 3),
                    ]
                )
        else:
            if tiles_64x64 >= device.num_sms // 2 and not is_short_k:
                tiles.extend(
                    [self._make_tile(problem, 64, 64, 64, 2), self._make_tile(problem, 32, 64, 64, 2)]
                )
            if is_short_k:
                tiles.extend(
                    [
                        self._make_tile(problem, 16, 64, 64, 3),
                        self._make_tile(problem, 32, 64, 64, 3),
                        self._make_tile(problem, 32, 128, 64, 3),
                        self._make_tile(problem, 16, 128, 64, 2, reduce_depth=True),
                        self._make_tile(problem, 16, 64, 64, 2),
                        self._make_tile(problem, 32, 64, 64, 2),
                    ]
                )
            else:
                tiles.extend(
                    [
                        self._make_tile(problem, 16, 64, 128, 2, stages=bk128_stg),
                        self._make_tile(problem, 16, 64, 64, 3 if sm == 75 else 2),
                        self._make_tile(problem, 32, 64, 64, 3 if sm == 75 else 2),
                        self._make_tile(problem, 16, 128, 64, 2, reduce_depth=True),
                        self._make_tile(problem, 64, 64, 64, 2),
                        self._make_tile(problem, 32, 64, 128, 2, stages=bk128_stg),
                        self._make_tile(problem, 16, 64, 64, 2 if sm == 75 else 3),
                    ]
                )
                if min_bm == 8:
                    tiles.append(self._make_tile(problem, 8, 64, 64, 3))

        fitted = [cfg for cfg in tiles if cfg is not None]
        if not fitted:
            return
        min_pad = min(self._tile_geometry(problem, cfg)[3] for cfg in fitted)
        fitted.sort(key=lambda cfg: self._tile_geometry(problem, cfg)[3] > 1.13 * min_pad)
        yield from self._emit_tiles(problem, fitted, interleave_after=2)

    def _propose_large_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        sm = device.sm_version
        shape_n = layer.shape_n - layer.pad_shape_n
        effective_k = self._effective_k(problem)
        k_scale = self._k_scale(problem)
        big_bk = 32 if sm == 75 else 64

        if problem.use_f16_accum and sm != 75:
            primary_raw: list[dict | None] = [
                self._make_tile(problem, 80, 256, 32, 2),
                self._make_tile(problem, 96, 256, 32, 2),
                self._make_tile(problem, 64, 256, 32, 2),
                self._make_tile(problem, 128, 256, 64, 1, reduce_depth=True),
                self._make_tile(problem, 80, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 64, 128, 64, 2, reduce_depth=True),
            ]
        elif sm == 80:
            primary_raw = [
                self._make_tile(problem, 96, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 80, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 64, 256, 32, 2),
                self._make_tile(problem, 64, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 128, 256, 64, 1, reduce_depth=True),
            ]
        else:
            primary_raw = [
                self._make_tile(problem, 64, 256, 32, 2),
                self._make_tile(problem, 64, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 80, 128, 64, 2, reduce_depth=True),
                self._make_tile(problem, 128, 256, big_bk, 1, reduce_depth=True),
                self._make_tile(problem, 96, 128, 64, 2, reduce_depth=True),
            ]

        if shape_n <= 256 and shape_n % 128:
            primary_raw.append(self._make_tile(problem, 64, 64, 64, 2))

        tiles = [cfg for cfg in primary_raw if cfg is not None]
        if not tiles:
            return
        if shape_n <= 1024:
            tiles.sort(key=lambda cfg: 1 if cfg["block_shape"][1] == 256 else 0)

        min_pad = min(self._tile_geometry(problem, cfg)[3] for cfg in tiles)

        def priority(cfg: dict) -> tuple[bool, bool, bool]:
            count, grid, waves, padding = self._tile_geometry(problem, cfg)
            is_too_wide = shape_n <= 512 and cfg["block_shape"][1] == 256
            has_padding = padding > 1.05 * min_pad
            has_tail = count < 0.90 * grid * waves and waves < 8
            return is_too_wide, has_padding, has_tail

        tiles.sort(key=priority)

        backups = [
            self._make_tile(problem, 64, 256, 32, 2, stages=4),
            self._make_tile(problem, 48, 128, 64, 2, reduce_depth=True),
            self._make_tile(problem, 128, 128, 64, 1, reduce_depth=True),
            self._make_tile(problem, 64, 128, 64, 3),
            self._make_tile(problem, 64, 64, 64, 2),
        ]
        tiles.extend(cfg for cfg in backups if cfg is not None)

        wide_block = (64, 256, 32 * k_scale)
        if sm == 80 and effective_k <= 512:
            s4 = next((c for c in tiles if c["block_shape"] == wide_block and c["num_stages"] == 4), None)
            s3_idx = next(
                (i for i, c in enumerate(tiles) if c["block_shape"] == wide_block and c["num_stages"] == 3),
                None,
            )
            if s4 is not None and s3_idx is not None:
                tiles.remove(s4)
                tiles.insert(min(s3_idx + 1, 2), s4)

        yield from self._emit_tiles(problem, tiles, interleave_after=3)

    @staticmethod
    def _config_key(config: dict) -> tuple:
        return (
            config["block_shape"],
            config["warp_shape"],
            config["num_ctas_per_sm"],
            config["num_stages"],
            config["use_stream_k"],
            config["num_sms"],
            config["output_chunk_rows"],
            config["evict_weights_first"],
            config["raster_group_m"],
        )


class BatchInvariantDenseMmaStrategy(DenseMmaStrategy):
    name = "sm75_sm8x_batch_invariant_mma"
    architectures: tuple[int, ...] = (75, 80, 86, 87, 89)

    def is_applicable(self, problem: TuningProblem) -> bool:
        layer, device = problem.layer_config, problem.device
        has_device = (
            device.sm_version == layer.sm_version
            and device.sm_version in self.architectures
            and not device.is_ppu
            and bool(device.num_sms)
        )
        has_dense = problem.gemm_type == GemmType.DENSE and not layer.num_experts
        return (
            has_device
            and has_dense
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
            and problem.use_batch_invariant
        )

    def _make_bi_tile(
        self,
        problem: TuningProblem,
        rows: int,
        cols: int,
        depth: int,
        ctas: int = 2,
        *,
        stages: int | None = None,
        reduce_depth: bool = False,
    ) -> dict | None:
        sm = problem.device.sm_version
        min_bm = self._min_block_m(problem) if sm == 75 else 16
        rows = max(min_bm, rows)
        k_scale = self._k_scale(problem)
        scaled_depth = depth * k_scale
        if stages is None:
            if sm == 75:
                stages = 3 if depth == 32 else 2
            else:
                stages = 3 if depth == 32 else 4

        if cols == 256:
            warp_m = 64 if rows == 128 else rows
            warp_n = 64
        elif cols == 128:
            warp_m = 64 if rows == 128 else rows
            warp_n = 32
        else:
            warp_m = rows // 2 if rows >= 32 and rows % 32 == 0 else rows
            warp_n = 32

        evict_weights = rows >= problem.shape_m
        for cur_cta in range(ctas, 0, -1):
            config = {
                "mma_type": "mma",
                "block_shape": (rows, cols, scaled_depth),
                "warp_shape": (warp_m, warp_n, scaled_depth),
                "num_ctas_per_sm": cur_cta,
                "num_stages": max(2, stages),
                "output_chunk_rows": 0,
                "evict_weights_first": evict_weights,
                "raster_group_m": 1,
            }
            fitted = self._fit_tile(problem, config, reduce_depth=reduce_depth)
            if fitted is not None:
                return self._apply_schedule(problem, fitted, use_stream_k=False)
        return None

    def propose(self, problem: TuningProblem) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        sm, shape_m = device.sm_version, problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        num_sms = device.num_sms
        min_bm = 8 if sm == 75 else 16
        n_tiles_64 = math.ceil(shape_n / 64)
        n_tiles_128 = math.ceil(shape_n / 128)
        raw: list[dict | None] = []

        if shape_m <= 64:
            cover_bm = next(bm for bm in (min_bm, 16, 32, 48, 64) if bm >= shape_m)
            # Without Stream-K, M*N tiles are the only source of SM parallelism.
            m32_tiles_128 = math.ceil(shape_m / 32) * n_tiles_128
            m32_tiles_64 = math.ceil(shape_m / 32) * n_tiles_64
            m16_tiles_128 = math.ceil(shape_m / 16) * n_tiles_128

            def add_bk128(bm: int, bn: int) -> None:
                c2 = self._make_bi_tile(problem, bm, bn, 128, 2)
                raw.append(c2)
                # On 100KB-SMEM GPUs (SM86/89), c=2 can reduce BK=128 to stages<=3; keep c=1 s=4.
                if sm != 75 and c2 is not None and c2["num_stages"] < 4:
                    raw.append(self._make_bi_tile(problem, bm, bn, 128, 1))

            if n_tiles_128 >= num_sms:
                add_bk128(cover_bm, 128)
                raw.append(self._make_bi_tile(problem, cover_bm, 128, 64, 2, reduce_depth=True))
                add_bk128(min_bm, 128)
                raw.extend(
                    [
                        self._make_bi_tile(problem, min_bm, 128, 64, 2),
                        self._make_bi_tile(problem, cover_bm, 64, 64, 2),
                    ]
                )
                add_bk128(min_bm, 64)
                raw.append(self._make_bi_tile(problem, cover_bm, 256, 32, 2))
            elif cover_bm >= 32 and (m32_tiles_128 >= num_sms // 2 or m32_tiles_64 >= int(0.85 * num_sms)):
                if sm == 75:
                    raw.extend(
                        [
                            self._make_bi_tile(problem, 32, 64, 64, 2),
                            self._make_bi_tile(problem, 32, 128, 64, 2, reduce_depth=True),
                            self._make_bi_tile(problem, cover_bm, 64, 64, 2),
                            self._make_bi_tile(problem, min_bm, 128, 128, 2),
                            self._make_bi_tile(problem, min_bm, 64, 128, 2),
                            self._make_bi_tile(problem, cover_bm, 128, 64, 2, reduce_depth=True),
                            self._make_bi_tile(problem, min_bm, 64, 64, 2),
                        ]
                    )
                else:
                    if cover_bm >= 48 and m32_tiles_128 >= num_sms // 2:
                        raw.append(self._make_bi_tile(problem, 32, 128, 64, 2, reduce_depth=True))
                        add_bk128(16, 128)
                        raw.append(self._make_bi_tile(problem, 16, 128, 64, 3))
                    elif m16_tiles_128 >= num_sms // 2:
                        add_bk128(16, 128)
                        raw.append(self._make_bi_tile(problem, 16, 128, 64, 3))
                        raw.append(self._make_bi_tile(problem, 32, 128, 64, 2, reduce_depth=True))
                    else:
                        raw.append(self._make_bi_tile(problem, 32, 64, 64, 2))
                        add_bk128(16, 64)
                    raw.extend(
                        [
                            self._make_bi_tile(problem, 32, 64, 64, 2),
                            self._make_bi_tile(problem, cover_bm, 64, 64, 2),
                            self._make_bi_tile(problem, cover_bm, 128, 64, 2, reduce_depth=True),
                            self._make_bi_tile(problem, 16, 128, 64, 2),
                        ]
                    )
                    add_bk128(16, 64)
                    raw.append(self._make_bi_tile(problem, 16, 64, 64, 2))
            else:
                add_bk128(min_bm, 64)
                raw.extend(
                    [
                        self._make_bi_tile(problem, min_bm, 64, 64, 4),
                        self._make_bi_tile(problem, min_bm, 64, 64, 2),
                        self._make_bi_tile(problem, cover_bm, 64, 64, 2),
                    ]
                )
                add_bk128(min_bm, 128)
                raw.extend(
                    [
                        self._make_bi_tile(problem, min_bm, 128, 64, 2),
                        self._make_bi_tile(problem, min_bm, 128, 64, 3),
                        self._make_bi_tile(problem, cover_bm, 128, 64, 2, reduce_depth=True),
                    ]
                )
                if cover_bm >= 32:
                    raw.extend(
                        [
                            self._make_bi_tile(problem, 32, 64, 64, 2),
                            self._make_bi_tile(problem, 32, 128, 64, 2, reduce_depth=True),
                        ]
                    )
            if n_tiles_64 < num_sms // 2:
                raw.extend(
                    [
                        self._make_bi_tile(problem, min_bm, 64, 32, 4),
                        self._make_bi_tile(problem, min_bm, 128, 32, 3),
                    ]
                )
        elif not self._is_large_m(problem):
            # Mid-M DP-only: scale BM/BN down whenever 64x128 underfills the SMs.
            tiles_64x128 = math.ceil(shape_m / 64) * n_tiles_128
            if tiles_64x128 < int(0.85 * num_sms):
                if sm == 80 and math.ceil(shape_m / 48) * n_tiles_128 >= int(0.80 * num_sms):
                    raw.append(self._make_bi_tile(problem, 48, 128, 64, 2, reduce_depth=True))
                raw.extend(
                    [
                        self._make_bi_tile(problem, 32, 64, 64, 2),
                        self._make_bi_tile(problem, 16, 64, 64, 3),
                        self._make_bi_tile(problem, 32, 128, 64, 2, reduce_depth=True),
                        self._make_bi_tile(problem, 16, 64, 128, 2),
                        self._make_bi_tile(problem, 32, 128, 32, 2),
                        self._make_bi_tile(problem, 64, 64, 64, 2),
                        self._make_bi_tile(problem, 48, 128, 64, 2, reduce_depth=True),
                        self._make_bi_tile(problem, 64, 128, 64, 2, reduce_depth=True),
                    ]
                )
            else:
                if sm == 80:
                    raw.extend(
                        [
                            self._make_bi_tile(problem, 96, 128, 64, 2, reduce_depth=True),
                            self._make_bi_tile(problem, 80, 128, 64, 2, reduce_depth=True),
                            self._make_bi_tile(problem, 48, 128, 64, 2, reduce_depth=True),
                            self._make_bi_tile(problem, 64, 128, 64, 2, reduce_depth=True),
                            self._make_bi_tile(problem, 32, 128, 64, 2, reduce_depth=True),
                            self._make_bi_tile(problem, 64, 256, 32, 2),
                            self._make_bi_tile(problem, 32, 64, 64, 2),
                            self._make_bi_tile(problem, 64, 128, 32, 2),
                            self._make_bi_tile(problem, 128, 256, 32, 1),
                        ]
                    )
                else:
                    raw.extend(
                        [
                            self._make_bi_tile(problem, 64, 128, 64, 2, reduce_depth=True),
                            self._make_bi_tile(problem, 80, 128, 64, 2, reduce_depth=True),
                            self._make_bi_tile(problem, 48, 128, 64, 2, reduce_depth=True),
                            self._make_bi_tile(problem, 32, 128, 64, 2, reduce_depth=True),
                            self._make_bi_tile(problem, 80, 128, 32, 2),
                            self._make_bi_tile(problem, 96, 128, 64, 2, reduce_depth=True),
                            self._make_bi_tile(problem, 64, 256, 32, 2),
                            self._make_bi_tile(problem, 32, 64, 64, 2),
                            self._make_bi_tile(problem, 64, 128, 32, 2),
                            self._make_bi_tile(problem, 128, 256, 32, 1),
                        ]
                    )
        else:
            if problem.use_f16_accum and sm != 75:
                raw.extend(
                    [
                        self._make_bi_tile(problem, 80, 256, 32, 2),
                        self._make_bi_tile(problem, 96, 256, 32, 2),
                    ]
                )
            if sm == 75:
                raw.extend(
                    [
                        self._make_bi_tile(problem, 64, 256, 32, 2),
                        self._make_bi_tile(problem, 128, 256, 32, 1),
                        self._make_bi_tile(problem, 64, 128, 64, 2, reduce_depth=True),
                        self._make_bi_tile(problem, 96, 128, 64, 2, reduce_depth=True),
                        self._make_bi_tile(problem, 80, 128, 64, 2, reduce_depth=True),
                        self._make_bi_tile(problem, 128, 128, 32, 1),
                        self._make_bi_tile(problem, 32, 128, 64, 2, reduce_depth=True),
                        self._make_bi_tile(problem, 32, 64, 64, 2),
                    ]
                )
            else:
                raw.extend(
                    [
                        self._make_bi_tile(problem, 80, 128, 64, 2, reduce_depth=True),
                        self._make_bi_tile(problem, 96, 128, 64, 2, reduce_depth=True),
                        self._make_bi_tile(problem, 64, 128, 64, 2, reduce_depth=True),
                        self._make_bi_tile(problem, 64, 256, 32, 2),
                        self._make_bi_tile(problem, 80, 128, 32, 2),
                        self._make_bi_tile(problem, 96, 128, 32, 2),
                        self._make_bi_tile(problem, 128, 256, 32, 1),
                        self._make_bi_tile(problem, 128, 128, 32, 1),
                        self._make_bi_tile(problem, 32, 128, 64, 2, reduce_depth=True),
                        self._make_bi_tile(problem, 32, 64, 64, 2),
                    ]
                )

        fitted = [cfg for cfg in raw if cfg is not None]
        if not fitted:
            return
        if shape_m > 64:
            min_pad = min(self._tile_geometry(problem, cfg)[3] for cfg in fitted)

            def priority(cfg: dict) -> tuple[bool, bool, bool, bool]:
                count, grid, waves, padding = self._tile_geometry(problem, cfg)
                is_too_wide = shape_n <= 512 and cfg["block_shape"][1] == 256
                is_underfill = count < int(0.80 * num_sms)
                has_padding = padding > 1.13 * min_pad
                has_tail = waves >= 2 and waves < 8 and count < 0.88 * grid * waves
                return is_too_wide, is_underfill, has_padding, has_tail

            fitted.sort(key=priority)

        seen: set[tuple] = set()
        emitted = 0
        for cfg in fitted:
            key = self._config_key(cfg)
            if key in seen:
                continue
            seen.add(key)
            yield cfg
            emitted += 1
            if emitted >= self.max_candidates:
                break

    def refine(self, problem: TuningProblem, config: dict) -> Iterator[dict]:
        if not self.is_applicable(problem):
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

        def valid(candidate: dict) -> dict | None:
            key = self._config_key(candidate)
            if key in seen or not self._fits_resources(problem, candidate):
                return None
            if self._has_register_error(problem, candidate):
                return None
            seen.add(key)
            return candidate

        for delta in (1, -1):
            next_stages = config["num_stages"] + delta
            if 2 <= next_stages <= max(2, k_iters):
                staged = valid(
                    config
                    | {
                        "num_stages": next_stages,
                        "producer_stage_unroll": next_stages,
                        "consumer_stage_unroll": next_stages,
                    }
                )
                if staged is not None:
                    yield staged

        for next_cta in (1, 2, 3, 4):
            if next_cta == config["num_ctas_per_sm"] or (next_cta > 2 and block_m > 64):
                continue
            cta_cfg = valid(self._apply_schedule(problem, config | {"num_ctas_per_sm": next_cta}, False))
            if cta_cfg is not None:
                yield cta_cfg

        if m_tiles > 1 and n_tiles > 1:
            for raster in (2, 4):
                if raster <= m_tiles and raster != config.get("raster_group_m", 1):
                    raster_cfg = valid(config | {"raster_group_m": raster})
                    if raster_cfg is not None:
                        yield raster_cfg


class Sm75MmaStrategy(DenseMmaStrategy):
    name = "sm75_mma"
    architectures = (75,)
    middle_stages = 2
    deep_k_stages = 2


class Sm8xMmaStrategy(DenseMmaStrategy):
    name = "sm8x_mma"
    architectures = (80, 86, 87, 89)
