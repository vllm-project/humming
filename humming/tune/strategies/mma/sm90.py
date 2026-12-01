import math
from collections.abc import Iterator

from humming import dtypes
from humming.tune.candidate import DeviceProfile, TuningProblem
from humming.tune.strategies.mma.base import BatchInvariantTmaMmaStrategy, TmaMmaStrategy


def _is_h20_device(device: DeviceProfile) -> bool:
    upper_name = device.name.upper()
    return "H20" in upper_name and "H200" not in upper_name


class Sm90MmaStrategy(TmaMmaStrategy):
    """Dense MMA (mma_type='mma') strategy for Hopper SM90 (H100/H200/H800)."""

    name = "sm90_mma"
    architectures = (90,)
    use_multicast = True
    allow_bm8_int8 = True
    prefer_bk128_large_a16 = False
    ws_reuse_order = ("last_stage", "none", "all_stages")

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and not _is_h20_device(device)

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

        # Plain+TMA specs: (bm, bn, bk_a16, wn, wk_a16, ctas, stages)
        ptma_specs: list[tuple] = []
        if is_int8 and layer.use_flat_weight and shape_n >= 4096:
            bm16 = max(16, cover_bm)
            if self.allow_bm8_int8:
                if has_wide_n and layer.b_dtype.num_bits <= 4:
                    ptma_specs = [
                        (cover_bm, 64, 128, 32, 64, 2, 6),
                        (bm16, 128, 64, 32, 64, 4, 5),
                        (cover_bm, 64, 64, 32, 32, 4, 6),
                        (cover_bm, 64, 64, 16, 64, 4, 6),
                    ]
                elif has_wide_n:
                    ptma_specs = [
                        (bm16, 128, 64, 32, 64, 4, 5),
                        (cover_bm, 64, 64, 32, 32, 4, 6),
                        (cover_bm, 64, 64, 16, 64, 4, 6),
                        (cover_bm, 64, 128, 32, 64, 2, 6),
                    ]
                else:
                    ptma_specs = [
                        (cover_bm, 64, 128, 32, 64, 2, 6),
                        (cover_bm, 64, 64, 32, 32, 4, 6),
                        (bm16, 128, 64, 32, 64, 4, 5),
                        (cover_bm, 128, 128, 64, 64, 1, 6),
                    ]
            elif layer.b_dtype.num_bits == 8 and cover_bm <= 16 and has_wide_n:
                ptma_specs = [(16, 128, 64, 32, 64, 4, 4), (16, 64, 64, 32, 32, 4, 6)]
        ptma = self._plain_tiles(problem, ptma_specs, use_tma=True)

        # Plain specs: (bm, bn, bk_a16, wn, wk_a16, ctas, stages)
        plain_specs: list[tuple] = []
        if cover_bm <= 16:
            if is_int8:
                first_bk, first_wn, first_c = (128, 32, 2) if self.allow_bm8_int8 else (64, 16, 4)
                plain_specs = [
                    (cover_bm, 64, first_bk, first_wn, 64, first_c, 6),
                    (cover_bm, 64, 64, 32, 32, 4, 6),
                    (cover_bm, 64, 128, 32, 64, 2, 6),
                    (cover_bm, 64, 128, 64, 32, 2, 6),
                    (cover_bm, 64, 64, 16, 64, 4, 6),
                    (cover_bm, 64, 256, 64, 64, 2, 4),
                    (max(16, cover_bm), 128, 64, 32, 64, 3, 6),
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
            if cover_bm == 16 and min_bm == 8 and n_tiles_64 < device.num_sms:
                plain_specs.insert(1, (8, 64, 128, 32 if is_int8 else 64, 64 if is_int8 else 32, 2, 6))
                plain_specs.insert(3, (8, 64, 64, 16 if is_int8 else 32, 64 if is_int8 else 32, 4, 6))
            if has_wide_n:
                wide_bm = max(16, cover_bm) if is_int8 else cover_bm
                plain_specs.insert(2, (wide_bm, 128, 64, 32, 64, 4, 6))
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
                    if self.allow_bm8_int8 and n_tiles_64 < device.num_sms // 2:
                        plain_specs.insert(1, (8, 64, 128, 32, 64, 2, 6))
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

        ws_bm = max(16, cover_bm) if is_int8 else cover_bm
        ws = [
            self._make_ws_tile(problem, ws_bm, 128, 64, ctas=2, stages=7, use_tma_c=True),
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
            if cover_bm >= 64 and has_wide_n:
                ws.insert(0, self._make_ws_tile(problem, cover_bm, 128, 64, ctas=1, stages=6, use_tma_c=True))
            elif effective_k >= 4096 and self.allow_bm8_int8:
                ws.insert(
                    0, self._make_ws_tile(problem, cover_bm, 128, 128, ctas=1, stages=6, use_tma_c=False)
                )
            elif has_wide_n or cover_bm >= 64:
                ws.insert(0, self._make_ws_tile(problem, ws_bm, 128, 64, ctas=2, stages=7, use_tma_c=True))

        prefer_ws = (
            not is_int8
            and cover_bm >= 64
            and shape_n >= 4096
            and effective_k >= 2048
            and (n_tiles_128 >= int(0.60 * device.num_sms) or effective_k >= 8192)
        )
        if ptma:
            if cover_bm >= 64 and has_wide_n:
                tiles = ws[:2] + ptma[:1] + plain[:1] + ptma[1:] + plain[1:] + ws[2:]
            elif self.allow_bm8_int8 and layer.b_dtype.num_bits == 8:
                tiles = ptma[:2] + plain[:3] + ws[:2] + ptma[2:] + plain[3:] + ws[2:]
            else:
                tiles = plain[:2] + ptma[:2] + ws[:2] + plain[2:5] + ptma[2:] + plain[5:] + ws[2:]
        elif prefer_ws:
            tiles = ws[:2] + plain[:4] + ws[2:] + plain[4:]
        elif is_int8 and effective_k >= 4096 and self.allow_bm8_int8:
            tiles = plain[:2] + ws[:2] + plain[2:5] + ws[2:] + plain[5:]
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
        use_fused_e8m0 = is_int8 and bool(layer.use_fused_e8m0_scale)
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

        wn_e8m0, c_e8m0 = (16, 1) if use_fused_e8m0 else (32, 2)
        ws_specs: list[tuple] = [
            (128, 256, 64, 32, 1, 7, True),
            (128, 128, 64, wn_e8m0, c_e8m0, 7, True),
            (64, 256, 64, 32, 1, 7, True),
            (64, 256, 128, 32, 1, 5, True),
            (64, 128, 64, wn_e8m0, c_e8m0, 7, True),
            (64, 128, 128, wn_e8m0, 1, 6, use_fused_e8m0),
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
            if use_fused_e8m0:
                ws_specs[0:0] = [
                    (64, 128, 64, 16, 1, 7, True),
                    (128, 64, 128, 16, 1, 5, False),
                    (32, 128, 64, 32, 2, 6, True),
                ]
            else:
                ws_specs.insert(1, (128, 256, 64, 64, 64, 1, 6, True))
                ws_specs.insert(2, (128, 128, 64, 64, 32, 1, 6, True))
                if effective_k >= 4096:
                    ws_specs.insert(2, (64, 128, 128, 32, 1, 6, False))
                    ws_specs.insert(3, (32, 128, 128, 32, 1, 6, False))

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
        use_fused_e8m0 = is_int8 and bool(layer.use_fused_e8m0_scale)
        tiles_128x256 = math.ceil(shape_m / 128) * math.ceil(shape_n / 256)

        ws_specs: list[tuple] = []
        if use_fused_e8m0:
            ws_specs = [
                (128, 128, 64, 16, 1, 7, True),
                (64, 128, 64, 16, 1, 8, True),
                (128, 256, 64, 32, 1, 6, True),
                (128, 128, 128, 16, 1, 5, True),
                (64, 128, 128, 16, 1, 6, True),
                (256, 128, 64, 128, 32, 1, 5, True),
                (96, 128, 128, 16, 1, 6, True),
                (64, 256, 64, 32, 1, 7, True),
            ]
        else:
            if not is_int8 and self.prefer_bk128_large_a16 and is_narrow_b:
                ws_specs.append((128, 256, 128, 32, 1, 5, True))
            if is_int8:
                ws_specs.append((128, 256, 64, 64, 64, 1, 6, True))
            ws_specs.extend([(128, 256, 64, 32, 1, 7, True), (128, 128, 64, 32, 2, 6, True)])
            if problem.use_f16_accum or shape_m >= 1024:
                ws_specs.append((256, 128, 64, 128, 32, 1, 6, True))
            if problem.use_f16_accum and shape_m >= 2048:
                ws_specs.append((256, 256, 64, 128, 64, 1, 5, True))

            depth_96 = 128 if (self.prefer_bk128_large_a16 and not is_int8) else 64
            ws_specs.extend(
                [
                    (96, 128, 64, 32, 2, 6, True),
                    (64, 256, 128, 32, 1, 5, True),
                    (64, 256, 64, 32, 1, 7, True),
                    (128, 256, 128, 32, 1, 5, True),
                    (96, 256, depth_96, 32, 1, 6, True),
                    (64, 128, 64, 32, 2, 7, True),
                    (192, 128, 64, 96, 32, 1, 6, True),
                    (128, 128, 64, 64, 32, 1, 6, True),
                ]
            )
            if is_int8:
                ws_specs.extend([(64, 128, 64, 16, 1, 7, True), (32, 128, 64, 32, 2, 6, True)])

        ws = self._ws_tiles(problem, ws_specs)
        if not use_fused_e8m0 and self.use_multicast and tiles_128x256 >= device.num_sms and shape_n >= 4096:
            mc_depth = 128 if (not is_int8 and self.prefer_bk128_large_a16 and is_narrow_b) else 64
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
        elif tiles_128x256 < device.num_sms and not use_fused_e8m0:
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


class Sm90H20MmaStrategy(Sm90MmaStrategy):
    """Dense MMA (mma_type='mma') strategy tuned for Hopper H20 (low-TFLOPS SM90)."""

    name = "sm90_h20_mma"
    use_multicast = False
    allow_bm8_int8 = False
    prefer_bk128_large_a16 = True
    ws_reuse_order = ("none", "last_stage", "all_stages")

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and _is_h20_device(device)


class BatchInvariantSm90MmaStrategy(BatchInvariantTmaMmaStrategy):
    """Batch-invariant Dense MMA strategy for Hopper SM90 (H100/H200/H800)."""

    name = "sm90_batch_invariant_mma"
    architectures = (90,)
    use_multicast = True
    allow_bm8_int8 = True
    ws_reuse_order = ("last_stage", "none", "all_stages")

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and not _is_h20_device(device)

    def is_applicable(self, problem: TuningProblem) -> bool:
        if not super().is_applicable(problem):
            return False
        # Defer to BatchInvariantSm90*WgmmaStrategy when WGMMA supports the layer
        # so BI never mixes WGMMA and MMA across different M values.
        from humming.tune.strategies.wgmma.sm90 import Sm90WgmmaStrategy

        return not (
            Sm90WgmmaStrategy._has_supported_dtypes_and_scales(problem)
            and Sm90WgmmaStrategy._has_supported_accum(problem)
        )


class BatchInvariantSm90H20MmaStrategy(BatchInvariantSm90MmaStrategy):
    """Batch-invariant Dense MMA strategy for Hopper H20 (low-TFLOPS SM90)."""

    name = "sm90_h20_batch_invariant_mma"
    use_multicast = False
    allow_bm8_int8 = False
    ws_reuse_order = ("none", "last_stage", "all_stages")
    a16_small_bk = 128
    a16_large_ws_bk = 128
    prefer_256x128 = False
    int8_large_wn = 32

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version == 90 and _is_h20_device(device)
