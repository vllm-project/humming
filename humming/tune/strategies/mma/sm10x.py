import math
from collections.abc import Iterator

from humming import dtypes
from humming.tune.candidate import TuningProblem
from humming.tune.strategies.mma.base import BatchInvariantTmaMmaStrategy, TmaMmaStrategy


class Sm10xMmaStrategy(TmaMmaStrategy):
    """Dense MMA (mma_type='mma') strategy for Blackwell SM100/103/107/110."""

    name = "sm10x_mma"
    architectures = (100, 103, 107, 110)
    use_multicast = True
    allow_bm8_int8 = False
    ws_reuse_order = ("none", "last_stage", "all_stages")

    def _propose_small_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        effective_k = self._effective_k(problem)
        is_int8 = layer.a_dtype == dtypes.int8
        min_bm = self._min_block_m(problem)
        cover_bm = next(bm for bm in (min_bm, 16, 32, 48, 64) if bm >= shape_m)
        n_tiles_64 = math.ceil(shape_n / 64)
        n_tiles_128 = math.ceil(shape_n / 128)
        has_wide_n = n_tiles_128 >= int(0.80 * device.num_sms)

        # Plain specs: (bm, bn, bk_a16, wn, wk_a16, ctas, stages)
        plain_specs: list[tuple] = []
        if cover_bm <= 16:
            if is_int8:
                plain_specs = [
                    (16, 64, 64, 16, 64, 4, 6),
                    (16, 64, 64, 32, 32, 4, 6),
                    (16, 64, 128, 32, 64, 2, 6),
                    (16, 64, 128, 64, 32, 2, 6),
                    (16, 64, 256, 64, 64, 2, 4),
                    (16, 128, 64, 32, 64, 3, 6),
                ]
            else:
                plain_specs = [
                    (cover_bm, 64, 128, 64, 32, 2, 6),
                    (cover_bm, 64, 64, 32, 32, 4, 6),
                    (cover_bm, 64, 256, 64, 64, 1, 4),
                    (cover_bm, 64, 128, 32, 64, 2, 6),
                    (cover_bm, 128, 64, 32, 64, 4, 6),
                    (cover_bm, 128, 128, 64, 64, 2, 6),
                    (cover_bm, 128, 64, 32, 32, 2, 6),
                ]
                if cover_bm == 16 and n_tiles_64 < device.num_sms:
                    plain_specs.insert(1, (8, 64, 128, 64, 32, 2, 6))
                    plain_specs.insert(3, (8, 64, 64, 32, 32, 4, 6))
            if has_wide_n:
                plain_specs.insert(2, (16 if is_int8 else cover_bm, 128, 64, 32, 64, 4, 6))
                if not is_int8:
                    plain_specs.insert(3, (cover_bm, 128, 128, 64, 64, 2, 6))
        elif cover_bm == 32:
            if not is_int8 and n_tiles_64 < device.num_sms:
                plain_specs = [
                    (16, 64, 256, 64, 64, 1, 4),
                    (16, 64, 64, 32, 32, 4, 6),
                    (32, 64, 128, 64, 32, 1, 6),
                    (32, 64, 128, 32, 64, 2, 6),
                    (32, 64, 64, 32, 32, 3, 6),
                    (16, 64, 128, 64, 32, 2, 6),
                ]
            else:
                plain_specs = [
                    (16, 64, 64, 32, 32, 4, 6),
                    (32, 64, 128, 32, 64, 2, 6),
                    (32, 64, 64, 32, 32, 3, 6),
                    (32, 64, 128, 64, 32, 1, 6),
                    (32, 64, 256, 64, 64, 2, 4),
                    (32, 128, 128, 32, 64, 2, 6),
                ]
                if is_int8:
                    plain_specs.insert(1, (32, 64, 128, 16, 128, 2, 6))
                    plain_specs.insert(2, (16, 64, 64, 16, 64, 4, 6))
                    plain_specs.insert(4, (32, 64, 64, 16, 64, 4, 6))
        else:
            plain_specs = [
                (32, 64, 128, 64, 32, 1, 6),
                (16, 64, 64, 32, 32, 4, 6),
                (32, 64, 128, 32, 64, 2, 6),
                (32, 64, 64, 32, 32, 3, 6),
                (cover_bm, 64, 64, 32, 32, 3, 6),
                (cover_bm, 64, 128, 32, 64, 3, 6),
                (32, 64, 256, 64, 64, 2, 4),
                (cover_bm, 128, 64, 32, 64, 2, 6),
            ]
            if has_wide_n and not is_int8:
                plain_specs.insert(2, (cover_bm, 128, 128, 32, 64, 2, 6))
            if cover_bm == 48 and n_tiles_64 < device.num_sms:
                plain_specs.insert(2, (16, 64, 128, 32, 64, 2, 6))
            if is_int8:
                plain_specs.insert(0, (16, 64, 64, 16, 64, 4, 6))
                plain_specs.insert(2, (32, 64, 64, 16, 64, 4, 6))
                plain_specs.insert(3, (32, 64, 64, 32, 32, 4, 6))
                plain_specs.insert(4, (cover_bm, 64, 64, 16, 64, 4, 6))
                plain_specs.insert(5, (32, 64, 128, 16, 128, 2, 6))

        plain = self._plain_tiles(problem, plain_specs)
        if cover_bm <= 16 and not is_int8 and effective_k >= 8192 and n_tiles_64 < device.num_sms:
            plain.insert(
                2, self._make_ws_tile(problem, cover_bm, 256, 128, ctas=1, stages=5, use_tma_c=False)
            )
            plain.insert(3, self._make_ws_tile(problem, cover_bm, 128, 64, ctas=2, stages=6, use_tma_c=False))

        ws = [
            self._make_ws_tile(problem, cover_bm, 128, 64, ctas=2, stages=7, use_tma_c=True),
            self._make_ws_tile(
                problem,
                cover_bm,
                128,
                128,
                warp_k_a16=128 if is_int8 else 64,
                ctas=1,
                stages=6,
                use_tma_c=False,
            ),
            *self._ws_tiles(
                problem,
                [
                    (cover_bm, 128, 128, 32, 2, 5, False),
                    (cover_bm, 256, 128, 32, 1, 5, False),
                    (cover_bm, 256, 64, 32, 1, 6, True),
                ],
            ),
        ]
        if is_int8:
            ws.insert(
                0, self._make_ws_tile(problem, 16, 64, 64, warp_n=16, ctas=2, stages=7, use_tma_c=False)
            )
            if has_wide_n or cover_bm >= 64:
                ws.insert(0, self._make_ws_tile(problem, cover_bm, 128, 64, ctas=2, stages=7, use_tma_c=True))

        prefer_ws = (
            not is_int8
            and cover_bm >= 64
            and shape_n >= 4096
            and effective_k >= 2048
            and (n_tiles_128 >= int(0.60 * device.num_sms) or effective_k >= 8192)
        )
        if prefer_ws:
            tiles = ws[:2] + plain[:4] + ws[2:] + plain[4:]
        elif has_wide_n and effective_k >= 1024:
            tiles = plain[:3] + ws[:2] + plain[3:] + ws[2:]
        elif effective_k < 512 and shape_n <= 512:
            tiles = plain + ws[:2]
        else:
            tiles = plain[:4] + ws[:2] + plain[4:] + ws[2:]
        yield from self._emit_tiles(problem, tiles)

    def _propose_medium_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        effective_k = self._effective_k(problem)
        is_int8 = layer.a_dtype == dtypes.int8
        tiles_64x128 = math.ceil(shape_m / 64) * math.ceil(shape_n / 128)

        plain_specs: list[tuple] = [
            (32, 64, 64, 32, 32, 2, 6),
            (64, 128, 64, 32, 64, 3, 6),
            (64, 64, 64, 32, 32, 2, 6),
            (32, 128, 64, 32, 64, 3, 6),
            (48, 64, 64, 32, 32, 2, 6),
            (32, 256, 32, 64, 32, 2, 5),
        ]
        if shape_m <= 144 and shape_m % 48 == 0:
            plain_specs.insert(0, (48, 64, 64, 32, 32, 2, 6))
            if shape_m >= 96:
                plain_specs.insert(1, (96, 64, 64, 32, 32, 2, 6))
        elif 128 < shape_m <= 192:
            plain_specs.insert(0, (96, 64, 64, 32, 32, 2, 6))
            plain_specs.insert(1, (48, 128, 64, 32, 64, 3, 6))
            if shape_m == 192 and not is_int8:
                plain_specs.insert(1, (96, 128, 64, 32, 64, 2, 6))
        elif shape_m >= 192 and shape_n >= 2048 and not is_int8:
            plain_specs.insert(0, (64, 128, 64, 32, 64, 3, 6))
        plain_raw = self._plain_tiles(problem, plain_specs)

        wn_i8, c_i8 = (16, 1) if is_int8 else (32, 2)
        ws_specs: list[tuple] = [
            (128, 256, 64, 32, 1, 7, True),
            (128, 128, 64, wn_i8, c_i8, 7, True),
            (64, 256, 64, 32, 1, 7, True),
            (64, 256, 128, 32, 1, 5, True),
            (64, 128, 64, wn_i8, c_i8, 7, True),
            (64, 128, 128, wn_i8, 1, 6, is_int8),
            (128, 256, 128, 32, 1, 5, True),
            (32, 128, 64, 32, 2, 6, True),
            (32, 256, 64, 32, 1, 6, True),
            (96, 256, 64, 32, 1, 6, True),
            (96, 128, 64, 32, 2, 6, True),
            (48, 128, 64, 32, 1, 6, True),
        ]
        if shape_m % 80 == 0 and shape_m <= 400:
            ws_specs.insert(0, (80, 128, 64, 32, 1, 6, True))
        if is_int8:
            ws_specs[0:0] = [(64, 128, 64, 16, 1, 7, True), (32, 128, 64, 32, 2, 6, True)]

        ws_fitted = self._rank_medium_ws(problem, self._ws_tiles(problem, ws_specs))
        if shape_n <= 512 and effective_k <= 512:
            tiles = plain_raw + ws_fitted[:3]
        elif (
            shape_n <= 512 or effective_k < 512 or shape_m <= 160 or tiles_64x128 < int(0.65 * device.num_sms)
        ):
            tiles = plain_raw[:3] + ws_fitted[:4] + plain_raw[3:] + ws_fitted[4:]
        else:
            tiles = ws_fitted[:4] + plain_raw[:2] + ws_fitted[4:] + plain_raw[2:]
        yield from self._emit_tiles(problem, tiles)

    def _propose_large_m(self, problem: TuningProblem) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        effective_k = self._effective_k(problem)
        is_int8 = layer.a_dtype == dtypes.int8
        is_narrow_b = layer.b_dtype.num_bits <= 4
        tiles_128x256 = math.ceil(shape_m / 128) * math.ceil(shape_n / 256)

        ws_specs: list[tuple] = []
        if is_int8:
            ws_specs = [
                (64, 128, 64, 16, 1, 8, True),
                (64, 128, 128, 16, 1, 6, True),
                (128, 128, 64, 16, 1, 7, True),
                (128, 128, 128, 16, 1, 5, True),
                (96, 128, 128, 16, 1, 6, True),
                (128, 256, 64, 32, 1, 6, True),
                (64, 256, 64, 32, 1, 7, True),
                (256, 128, 64, 128, 32, 1, 5, True),
                (128, 256, 128, 32, 1, 4, True),
            ]
        else:
            if is_narrow_b:
                ws_specs.append((128, 256, 128, 32, 1, 5, True))
            ws_specs.extend([(128, 256, 64, 32, 1, 7, True), (128, 128, 64, 32, 2, 6, True)])
            if problem.use_f16_accum or shape_m >= 1024:
                ws_specs.append((256, 128, 64, 128, 32, 1, 6, True))
            if problem.use_f16_accum and shape_m >= 2048:
                ws_specs.append((256, 256, 64, 128, 64, 1, 5, True))
            ws_specs.extend(
                [
                    (96, 128, 64, 32, 2, 6, True),
                    (64, 256, 128, 32, 1, 5, True),
                    (64, 256, 64, 32, 1, 7, True),
                    (128, 256, 128, 32, 1, 5, True),
                    (96, 256, 128, 32, 1, 6, True),
                    (64, 128, 64, 32, 2, 7, True),
                    (192, 128, 64, 96, 32, 1, 6, True),
                    (128, 128, 64, 64, 32, 1, 6, True),
                ]
            )

        ws = self._ws_tiles(problem, ws_specs)
        if not is_int8 and tiles_128x256 >= device.num_sms and shape_n >= 4096:
            mc_depth = 128 if is_narrow_b else 64
            ws.insert(
                4,
                self._make_ws_tile(
                    problem, 128, 256, mc_depth, ctas=1, stages=7, use_tma_c=True, multi_cast_b=2
                ),
            )
        if shape_n % 128 != 0:
            wn_narrow = 16 if is_int8 else 32
            ws.extend(
                self._ws_tiles(
                    problem, [(64, 64, 64, wn_narrow, 2, 7, True), (128, 64, 64, wn_narrow, 1, 7, True)]
                )
            )

        plain = self._plain_tiles(
            problem,
            [
                (64, 128, 64, 32, 64, 2, 6),
                (64, 256, 32, 64, 32, 2, 5),
                (128, 256, 64, 64, 64, 64, 1, 5),
                (64, 64, 64, 32, 32, 2, 6),
            ],
        )

        fitted_ws = [cfg for cfg in ws if cfg is not None]
        if shape_n <= 1024:
            fitted_ws.sort(
                key=lambda cfg: (
                    1 if cfg["block_shape"][0] > 128 else 0,
                    1 if (cfg["block_shape"][1] == 256 and cfg["block_shape"][0] > 96) else 0,
                )
            )
        elif tiles_128x256 < device.num_sms and not is_int8:
            fitted_ws.sort(
                key=lambda cfg: (0 if (cfg["block_shape"][0] <= 96 or cfg["num_ctas_per_sm"] >= 2) else 1,)
            )

        if shape_n <= 512 and effective_k <= 512:
            tiles = plain + fitted_ws
        elif effective_k <= 512:
            tiles = fitted_ws[:3] + plain[:1] + fitted_ws[3:] + plain[1:]
        else:
            tiles = fitted_ws + plain
        yield from self._emit_tiles(problem, tiles)


class BatchInvariantSm10xMmaStrategy(BatchInvariantTmaMmaStrategy):
    """Batch-invariant Dense MMA fallback strategy for Blackwell SM100/103/107/110."""

    name = "sm10x_batch_invariant_mma"
    architectures = (100, 103, 107, 110)
    use_multicast = True
    allow_bm8_int8 = False
    ws_reuse_order = ("none", "last_stage", "all_stages")
    a16_small_bk = 64
    a16_large_ws_bk = 128
    prefer_256x128 = True
    int8_large_wn = 16

    def is_applicable(self, problem: TuningProblem) -> bool:
        from humming.tune.strategies.umma.sm10x import Sm10xUmmaStrategy

        if Sm10xUmmaStrategy._has_supported_dtypes_and_scales(problem):
            return False
        return super().is_applicable(problem)
