import functools
import math
import os

import numpy as np

from humming import dtypes
from humming.config import GemmType, LayerConfig, MmaType, SmemReuseMode, TuningConfig
from humming.config.mma import get_default_mma_type, get_mma_b_dtype, get_register_budget_error
from humming.device import current_device
from humming.tune.base import DeviceHeuristics
from humming.tune.sm8x import Sm80Heuristics
from humming.utils.math import round_up
from humming.utils.smem import estimate_smem_size_layer


class Sm100MmaHeuristics(Sm80Heuristics):
    max_smem_size: int = 227 * 1024
    sm_version: int = 100
    b8_allowed_dtypes: list[dtypes.DataType] = [dtypes.int8, dtypes.float8e4m3, dtypes.float8e5m2]

    @classmethod
    def get_config(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        gemm_type: GemmType = GemmType.DENSE,
        use_m_major_input_scale: bool = False,
    ):
        config = cls._get_default_config(
            layer_config, shape_m, use_f16_accum, use_batch_invariant, gemm_type, use_m_major_input_scale
        )
        if use_batch_invariant:
            return config
        decode_config = cls._select_decode_tile(layer_config, shape_m, config, use_f16_accum, gemm_type)
        return config if decode_config is None else decode_config

    @classmethod
    def _get_default_config(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        use_f16_accum: bool,
        use_batch_invariant: bool,
        gemm_type: GemmType,
        use_m_major_input_scale: bool,
    ):
        """The schedule before the decode tile is considered."""
        config = super().get_config(
            layer_config, shape_m, use_f16_accum, use_batch_invariant, gemm_type, use_m_major_input_scale
        )
        block_m, block_n, _ = config["block_shape"]
        warp_m = config["warp_shape"][0]
        if use_batch_invariant:
            return config

        if block_m > 32:
            is_a16_fp32 = layer_config.a_dtype.num_bits == 16 and not use_f16_accum
            use_long_stream_k = layer_config.shape_k > 4096 and config["use_stream_k"]
            if not is_a16_fp32 or not use_long_stream_k or block_m < 64:
                return config

            # Long K benefits from K-parallel warps and a deeper pipeline after splitting M.
            block_k = config["block_shape"][2]
            warp_k = 32
            if block_m < block_n and block_k < 128 and layer_config.shape_k % 128 == 0:
                block_k = 128
                warp_k = 64
            candidate = config | {
                "block_shape": (block_m, block_n, block_k),
                "warp_shape": (warp_m, min(block_n, 64), warp_k),
                "num_stages": 3,
            }
            num_warps = block_m * block_n * block_k // math.prod(candidate["warp_shape"])
            smem_size = estimate_smem_size_layer(
                layer_config,
                candidate["block_shape"],
                gemm_type,
                3,
                mma_type=MmaType.MMA,
                warp_shape=candidate["warp_shape"],
                output_chunk_rows=config["output_chunk_rows"],
            )
            if (
                num_warps <= 8
                and smem_size * config["num_ctas_per_sm"] <= cls.max_smem_size
                and cls._get_register_budget_error(layer_config, candidate, mma_type=MmaType.MMA) is None
            ):
                return candidate
            return config

        # This four-warp schedule targets small M tiles.
        warp_k = 1024 // layer_config.a_dtype.num_bits
        num_stages = config["num_stages"]
        # Long Stream-K slices can amortize a wider weight tile and a deeper
        # pipeline. Keep four warps, including when the inherited M tile was
        # split between two warps, to avoid extra intra-CTA partitioning.
        candidate_n, candidate_k, candidate_stages = 128, 2 * warp_k, 4
        has_aligned_tile = layer_config.shape_n % candidate_n == 0
        has_aligned_tile = has_aligned_tile and layer_config.shape_k % candidate_k == 0
        if config["use_stream_k"] and block_m <= 32 and has_aligned_tile:
            m_tiles = cls.estimate_num_blocks_m(layer_config, shape_m, block_m)
            output_tiles = m_tiles * (layer_config.shape_n // candidate_n)
            k_iters = layer_config.shape_k // candidate_k
            resident_ctas = config["num_sms"] * 2
            slice_iters = math.ceil(output_tiles * k_iters / resident_ctas)
            if min(slice_iters, k_iters) >= 2 * candidate_stages:
                block_n = candidate_n
                warp_m = block_m
                num_stages = candidate_stages

        if block_m != warp_m:
            return config

        # Small M needs little math parallelism. Use four warps per CTA
        # instead of expanding K to fill a single CTA.
        # Start from the existing M/N grid and Stream-K policy for dense and MoE.
        warp_n = min(64, block_n // 2)
        n_warps = block_n // warp_n
        block_k = (4 // n_warps) * warp_k
        if layer_config.shape_k % block_k:
            return config

        if config["use_stream_k"] and block_n < 128:
            m_tiles = cls.estimate_num_blocks_m(layer_config, shape_m, block_m)
            output_tiles = m_tiles * (layer_config.shape_n // block_n)
            k_iters = layer_config.shape_k // block_k
            resident_ctas = config["num_sms"] * 2
            slice_iters = math.ceil(output_tiles * k_iters / resident_ctas)
            if slice_iters <= num_stages and layer_config.shape_n % (2 * block_n) == 0:
                # Very short Stream-K slices spend much of their time on
                # startup and reduction. Merge adjacent N tiles and shorten
                # the pipeline instead of creating more tiny slices.
                block_n *= 2
                warp_n *= 2
                num_stages = 2

        block_shape = (block_m, block_n, block_k)
        warp_shape = (warp_m, warp_n, warp_k)
        smem_size = estimate_smem_size_layer(
            layer_config,
            block_shape,
            gemm_type,
            num_stages,
            mma_type=MmaType.MMA,
            warp_shape=warp_shape,
            output_chunk_rows=config["output_chunk_rows"],
            mma_accum_bits=16 if use_f16_accum else 32,
        )
        if smem_size * 2 > cls.max_smem_size:
            return config
        config = config | {
            "block_shape": block_shape,
            "warp_shape": warp_shape,
            "num_ctas_per_sm": 2,
            "num_stages": num_stages,
        }
        if not layer_config.num_experts or layer_config.a_dtype.num_bits != 16:
            return config

        # More resident CTAs hide memory latency across small expert tiles.
        num_stages = max(num_stages, min(4, layer_config.shape_k // block_k))
        if config["use_stream_k"]:
            m_tiles = cls.estimate_num_blocks_m(layer_config, shape_m, block_m, gemm_type)
            output_tiles = m_tiles * (layer_config.shape_n // block_n)
            k_iters = layer_config.shape_k // block_k
            slice_iters = math.ceil(output_tiles * k_iters / (config["num_sms"] * 4))
            if min(slice_iters, k_iters) < 2 * num_stages:
                return config
        candidate = config | {"num_ctas_per_sm": 4, "num_stages": num_stages}
        candidates = [candidate]
        can_widen_indexed_tile = gemm_type == GemmType.INDEXED and block_m <= 16 and block_n < 256
        has_aligned_wide_tile = layer_config.shape_n % 256 == 0 and layer_config.shape_k % warp_k == 0
        if can_widen_indexed_tile and has_aligned_wide_tile:
            m_tiles = cls.estimate_num_blocks_m(layer_config, shape_m, block_m, gemm_type)
            wide_output_tiles = m_tiles * (layer_config.shape_n // 256)
            resident_ctas = config["num_sms"] * candidate["num_ctas_per_sm"]
            if wide_output_tiles >= resident_ctas:
                wide_candidate = candidate | {
                    "block_shape": (block_m, 256, warp_k),
                    "warp_shape": (warp_m, 64, warp_k),
                }
                candidates.insert(0, wide_candidate)

        for candidate in candidates:
            tuning = TuningConfig(
                mma_type=MmaType.MMA,
                block_shape=candidate["block_shape"],
                warp_shape=candidate["warp_shape"],
                num_ctas_per_sm=4,
                num_stages=num_stages,
                use_warp_spec=config.get("use_warp_spec", False),
            )
            smem_size = estimate_smem_size_layer(
                layer_config,
                candidate["block_shape"],
                gemm_type,
                num_stages,
                mma_type=MmaType.MMA,
                warp_shape=candidate["warp_shape"],
                output_chunk_rows=config["output_chunk_rows"],
                mma_accum_bits=16 if use_f16_accum else 32,
            )
            fits_registers = get_register_budget_error(layer_config, tuning, use_f16_accum) is None
            if smem_size * 4 <= cls.max_smem_size and fits_registers:
                return candidate
        return config

    @classmethod
    def _select_decode_tile(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        config: dict,
        use_f16_accum: bool,
        gemm_type: GemmType,
    ) -> dict | None:
        """Give each CTA one whole output tile for decode-size A16 GEMMs on B200.

        Stream-K's splits and fixups cost more than these layers take to stream
        their weights: at M=1 a 4096x4096 layer takes 10.1 us with Stream-K and
        6.4 us as one wave of 64-column tiles with int4 weights (FP8 10.6 and
        7.0 us, NVFP4 10.0 and 6.0 us). Each data-parallel CTA reads its whole
        K range, so the grid needs more than K / 128 tiles; narrower layers keep
        Stream-K.
        """
        group_size = layer_config.input_scale_group_size or layer_config.weight_scale_group_size
        shape_n, shape_k = layer_config.shape_n, layer_config.shape_k
        b_dtype = layer_config.b_dtype
        is_dense_a16 = gemm_type == GemmType.DENSE and layer_config.a_dtype.num_bits == 16
        is_4bit_g128 = b_dtype.num_bits == 4 and group_size == 128
        is_nvfp4 = b_dtype == dtypes.float4e2m1 and group_size == 16
        is_fp8 = b_dtype == dtypes.float8e4m3
        has_measured_weights = is_4bit_g128 or is_nvfp4 or is_fp8
        is_decode_size = (shape_m <= 16 and shape_k <= 8192) or (shape_m <= 32 and shape_k <= 5120)
        if is_fp8:
            # FP8 tiles carry twice the bytes of 4-bit tiles; block-scaled ones lost at K = 8192.
            is_decode_size = shape_m <= 32 and shape_k <= 5120
        is_tile_aligned = shape_n % 64 == 0 and shape_k % 256 == 0
        # Measured on B200 only; SM103 and SM110 share this class.
        is_sm100 = layer_config.sm_version == 100
        is_measured_layer = is_sm100 and is_dense_a16 and has_measured_weights
        if not (is_measured_layer and is_decode_size and is_tile_aligned) or use_f16_accum:
            return None

        num_sms = current_device.sm_count
        num_tiles = shape_n // 64
        if num_tiles * 128 <= shape_k:
            return None
        # Wider layers share SMs between CTAs of four warps; FP8 gained there only at M <= 8.
        can_share_sms = num_tiles <= 4 * num_sms and shape_m <= (8 if is_fp8 else 16)
        num_shared_ctas = math.ceil(num_tiles / num_sms)
        if num_tiles <= num_sms:
            # One CTA per SM: eight warps, two along N and four along K.
            num_ctas_per_sm, block_k, warp_n, warp_k = 1, 256, 32, 64
        elif can_share_sms and not is_fp8:
            # Two warps along N and two along K.
            num_ctas_per_sm, block_k, warp_n, warp_k = num_shared_ctas, 256, 32, 128
        elif can_share_sms and not cls._fills_stream_k_waves(config, shape_m, shape_n):
            # FP8 halves the K tile to keep the weight bytes per stage and puts all four warps along K.
            num_ctas_per_sm, block_k, warp_n, warp_k = num_shared_ctas, 128, 64, 32
        else:
            return None

        block_m = 8 if shape_m <= 8 else 16 if shape_m <= 16 else 32
        block_shape = (block_m, 64, block_k)
        warp_shape = (block_m, warp_n, warp_k)
        for num_stages in range(6, 1, -1):
            smem_size = estimate_smem_size_layer(
                layer_config,
                block_shape,
                GemmType.DENSE,
                num_stages,
                mma_type=MmaType.MMA,
                warp_shape=warp_shape,
                output_chunk_rows=config["output_chunk_rows"],
            )
            if smem_size * num_ctas_per_sm <= cls.max_smem_size:
                return config | {
                    "block_shape": block_shape,
                    "warp_shape": warp_shape,
                    "use_stream_k": False,
                    "num_stages": num_stages,
                    "num_ctas_per_sm": num_ctas_per_sm,
                    "num_sms": math.ceil(num_tiles / num_ctas_per_sm),
                }
        return None

    @staticmethod
    def _fills_stream_k_waves(config: dict, shape_m: int, shape_n: int) -> bool:
        """Whether Stream-K splits no tile: its tiles fill whole waves of resident CTAs.

        FP8 layers like that already stream weights at about 5.8 TB/s on B200 and gained
        nothing from 64-column tiles (Qwen2.5-7B gate_up, 37888x3584: 0.99-1.01x).
        """
        block_m, block_n, _ = config["block_shape"]
        num_tiles = math.ceil(shape_m / block_m) * (shape_n // block_n)
        resident_ctas = config["num_sms"] * config["num_ctas_per_sm"]
        return config["use_stream_k"] and num_tiles % resident_ctas == 0


class Sm100UmmaHeuristics(DeviceHeuristics):
    max_smem_size = 227 * 1024
    sm_version = 100
    b16_allowed_dtypes = [dtypes.float16, dtypes.bfloat16]
    b8_allowed_dtypes = [dtypes.int8, dtypes.float8e4m3, dtypes.float8e5m2, dtypes.float8e3m4]
    b4_allowed_dtypes = [dtypes.float4e2m1, dtypes.float4e0m3]

    @staticmethod
    def _has_mixed_raw_weight(layer_config):
        return layer_config.use_raw_weight and layer_config.a_dtype.num_bits != layer_config.b_dtype.num_bits

    @staticmethod
    def _get_tmem_columns(layer_config, block_shape, num_stages, num_ctas_per_sm, cta_group_size=1):
        block_m, block_n, block_k = block_shape
        output_groups = block_n // 128
        operand_columns = 0 if layer_config.use_raw_weight else block_k * layer_config.a_dtype.num_bits // 32
        constant_scale_columns = 0
        if layer_config.use_block_scaled_mma:
            scale_group_size = layer_config.mma_scale_group_size
            scale_words = math.ceil(block_k / (4 * scale_group_size))
            input_scale_stride = max(4, 1 << (math.ceil(block_m / 32) - 1).bit_length())
            if layer_config.is_group_weight_scale:
                operand_columns += scale_words * 4
            if layer_config.is_group_input_scale:
                operand_columns += scale_words * input_scale_stride
            if not layer_config.is_group_input_scale or not layer_config.is_group_weight_scale:
                constant_scale_columns = 16
            operand_columns = round_up(operand_columns, 16)
        accumulator_columns = (
            round_up(block_m, 32) if layer_config.use_raw_weight and cta_group_size == 2 else block_m
        )
        buffers = 1 if layer_config.use_raw_weight else (4 if cta_group_size == 2 else num_stages)
        columns = constant_scale_columns + output_groups * (buffers * operand_columns + accumulator_columns)
        tmem_columns = 1 << (columns - 1).bit_length()
        if not layer_config.use_raw_weight and tmem_columns * num_ctas_per_sm > 512:
            # TS falls back to two operand buffers; SS copies scales on the
            # issuer stream and needs only one, independently of stage count.
            columns = constant_scale_columns + output_groups * (2 * operand_columns + accumulator_columns)
            tmem_columns = 1 << (columns - 1).bit_length()
        return tmem_columns

    @classmethod
    def _fits_resources(
        cls,
        layer_config,
        block_shape,
        num_stages,
        num_ctas_per_sm,
        gemm_type=GemmType.DENSE,
        cta_group_size=1,
        output_chunk_rows=0,
        use_m_major_input_scale=False,
    ):
        tmem_columns = cls._get_tmem_columns(
            layer_config, block_shape, num_stages, num_ctas_per_sm, cta_group_size
        )
        if tmem_columns * num_ctas_per_sm > 512:
            return False
        block_m, _, block_k = block_shape
        if layer_config.a_dtype == dtypes.int8 and block_m > 32 and block_m % 16:
            return False
        smem_size = estimate_smem_size_layer(
            layer_config,
            block_shape,
            gemm_type,
            num_stages,
            mma_type=MmaType.UMMA,
            warp_shape=(block_m, 32, block_k),
            smem_reuse_mode=SmemReuseMode.NONE,
            use_warp_spec=True,
            umma_cta_group_size=cta_group_size,
            output_chunk_rows=output_chunk_rows,
            use_tma_c=gemm_type != GemmType.INDEXED,
            use_m_major_input_scale=use_m_major_input_scale,
        )
        return smem_size * num_ctas_per_sm <= cls.max_smem_size

    @staticmethod
    def _get_stream_k_work(layer_config, output_tiles, k_iters, block_k, num_stages, resident_ctas):
        # Mirror Scheduler's tail-wave selection and scale/stage alignment.
        stream_tiles = output_tiles
        if output_tiles > resident_ctas:
            stream_tiles = output_tiles % resident_ctas
            if stream_tiles and stream_tiles * 10 <= resident_ctas:
                stream_tiles += resident_ctas
        data_parallel_waves = (output_tiles - stream_tiles) // resident_ctas
        scale_group = max(layer_config.input_scale_group_size, layer_config.weight_scale_group_size, 1)
        blocks_per_group = max(scale_group // block_k, 1)
        max_slices = 1 << (layer_config.c_dtype.mantissa_bits // 2)
        min_slice_iters = max(min(k_iters, 2), math.ceil((k_iters - 1) / (max_slices - 1)))
        slice_iters = max(math.ceil(stream_tiles * k_iters / resident_ctas), min_slice_iters)
        slice_iters = round_up(slice_iters, blocks_per_group) if stream_tiles else 0
        return data_parallel_waves * k_iters + slice_iters

    @classmethod
    def _select_m_tile(
        cls, layer_config, shape_m, config, use_batch_invariant, use_m_major_input_scale=False
    ):
        block_m, block_n, block_k = config["block_shape"]
        num_stages = config["num_stages"]
        num_ctas = config["num_ctas_per_sm"]
        num_sms = current_device.sm_count
        resident_ctas = num_sms * num_ctas
        n_blocks = layer_config.shape_n // block_n
        m_blocks = math.ceil(shape_m / block_m)
        if m_blocks * n_blocks >= resident_ctas:
            return config

        k_iters = layer_config.shape_k // block_k
        # Proxy for repeated B traffic: a converted TMEM operand plus its
        # compressed input and, when present, per-K-group scales.
        weight_bits = layer_config.b_dtype.num_bits
        if layer_config.is_group_weight_scale:
            weight_bits += layer_config.bs_dtype.num_bits / layer_config.weight_scale_group_size
        weight_cost = 1 + weight_bits / layer_config.a_dtype.num_bits
        if not layer_config.use_native_dequant and not layer_config.use_fused_e8m0_scale:
            # Software unpacking and conversion add register work to every
            # repeated B tile. This is a coarse cost, not an instruction count.
            weight_cost += 2

        def evaluate(candidate_m):
            tiles = math.ceil(shape_m / candidate_m) * n_blocks
            waves = math.ceil(tiles / resident_ctas)
            work = waves * k_iters
            stream_work = cls._get_stream_k_work(
                layer_config, tiles, k_iters, block_k, num_stages, resident_ctas
            )
            use_stream_k = not use_batch_invariant and stream_work + 2 * num_stages < work
            if use_stream_k:
                work = stream_work + 2 * num_stages
            # TMEM output is processed in 32-row chunks. Penalize repeated B
            # conversion as M tiles multiply, even before the grid is full.
            row_chunks = math.ceil(candidate_m / 32)
            latency = work * (1 + row_chunks / 4) + waves * row_chunks
            weight_work = tiles * k_iters * weight_cost / num_sms
            return latency + weight_work, use_stream_k

        baseline_score, _ = evaluate(block_m)
        best_score = baseline_score
        best = config
        candidate_m = block_m
        while candidate_m > 8:
            candidate_m = round_up(math.ceil(candidate_m / 2), 8)
            shape = (candidate_m, block_n, block_k)
            fits_resources = cls._fits_resources(
                layer_config, shape, num_stages, num_ctas, use_m_major_input_scale=use_m_major_input_scale
            )
            if not fits_resources:
                continue
            score, use_stream_k = evaluate(candidate_m)
            if score < best_score:
                best_score = score
                best = config | {
                    "block_shape": shape,
                    "warp_shape": (candidate_m, 32, block_k),
                    "use_stream_k": use_stream_k,
                }
        # Small predicted differences do not justify additional tiles; retain
        # the baseline on ties and near ties rather than always splitting M.
        return best if best_score < baseline_score * 0.9 else config

    @classmethod
    def _select_low_bit_m_tile(cls, layer_config, shape_m, config, use_m_major_input_scale=False):
        a_dtype = layer_config.a_dtype
        if a_dtype.num_bits == 16:
            return config
        stage_k = 1024 // a_dtype.num_bits
        k_iters = layer_config.shape_k // stage_k
        # Every M tile re-reads the weights; long K keeps the Stream-K tile.
        if layer_config.shape_k % stage_k or k_iters >= 64:
            return config

        def align_m(rows):
            # INT8 UMMA needs M divisible by 16 above M32.
            alignment = 16 if a_dtype == dtypes.int8 and rows > 32 else 8
            return round_up(rows, alignment)

        num_sms = current_device.sm_count
        n_blocks = layer_config.shape_n // 128
        full_m = align_m(math.ceil(shape_m / math.ceil(shape_m / 256)))
        if math.ceil(shape_m / full_m) * n_blocks >= num_sms:
            return config

        # Halve M while one data-parallel wave still holds every tile.
        block_m = full_m
        candidate_m = full_m
        while candidate_m > 16:
            candidate_m = align_m(math.ceil(candidate_m / 2))
            if math.ceil(shape_m / candidate_m) * n_blocks > num_sms:
                break
            block_m = candidate_m

        m_tiles = math.ceil(shape_m / block_m)
        has_sparse_grid = m_tiles * n_blocks * 4 < num_sms
        has_repeated_weights = m_tiles >= 3 and shape_m <= 128
        has_long_stream_k = k_iters >= 48 and config["use_stream_k"]
        should_stream_k = has_long_stream_k and (has_sparse_grid or has_repeated_weights)
        if cls._has_mixed_raw_weight(layer_config) and should_stream_k:
            return config

        # Short stages leave the tensor cores idle between loads: double K when four stages fit.
        stage_choices = [(2 * stage_k, 4), (stage_k, 4), (stage_k, 3), (stage_k, 2)]
        if cls._has_mixed_raw_weight(layer_config):
            stage_choices.insert(0, (2 * stage_k, 5))
        for block_k, num_stages in stage_choices:
            if layer_config.shape_k % block_k:
                continue
            block_shape = (block_m, 128, block_k)
            fits_resources = cls._fits_resources(
                layer_config, block_shape, num_stages, 1, use_m_major_input_scale=use_m_major_input_scale
            )
            if fits_resources:
                return config | {
                    "block_shape": block_shape,
                    "warp_shape": (block_m, 32, block_k),
                    "num_stages": num_stages,
                    "num_ctas_per_sm": 1,
                    "use_stream_k": False,
                    "use_tma": True,
                    "use_tma_a": True,
                    "use_tma_c": True,
                }
        return config

    @classmethod
    def _select_cooperative_ctas(cls, layer_config, shape_m, config, use_m_major_input_scale=False):
        activation_bits = layer_config.a_dtype.num_bits
        is_low_bit = activation_bits < 16
        # Low-bit cooperative instructions take native operands only.
        if is_low_bit and not layer_config.use_raw_weight:
            return config
        block_m, block_n, block_k = config["block_shape"]
        has_cooperative_tile = block_m >= 128 and block_m % 32 == 0
        has_cooperative_tile &= block_n == 128 and block_k == 1024 // activation_bits
        has_cooperative_tile &= layer_config.shape_n % (2 * block_n) == 0
        uses_tma = config["use_tma"] and config["use_tma_a"] and config["use_tma_c"]
        if not has_cooperative_tile or not uses_tma or config["num_ctas_per_sm"] != 1:
            return config
        if layer_config.is_block_weight_scale:
            return config

        # Stream-K balances partial waves across CTA pairs. Without it, retain
        # independent CTAs when cooperative output waves would be underfilled.
        output_tiles = math.ceil(shape_m / block_m) * (layer_config.shape_n // block_n)
        num_sms = current_device.sm_count // 2 * 2
        if not num_sms:
            return config
        scheduled_tiles = math.ceil(output_tiles / num_sms) * num_sms
        if not config["use_stream_k"] and output_tiles < 0.8 * scheduled_tiles:
            return config

        # Wider low-bit stages may not fit six; FP16 keeps its measured depth.
        min_stages = 4 if is_low_bit else 6
        k_iters = layer_config.shape_k // block_k
        pipeline_iters = k_iters
        if is_low_bit and config["use_stream_k"]:
            # An underfilled Stream-K grid gives each CTA only a slice of K.
            pipeline_iters = min(k_iters, output_tiles * k_iters // num_sms)
        for num_stages in range(6, min_stages - 1, -1):
            if pipeline_iters < 4 * num_stages:
                continue
            smem_size = estimate_smem_size_layer(
                layer_config,
                config["block_shape"],
                GemmType.DENSE,
                num_stages,
                mma_type=MmaType.UMMA,
                warp_shape=config["warp_shape"],
                smem_reuse_mode=SmemReuseMode.NONE,
                umma_cta_group_size=2,
                output_chunk_rows=32,
                use_m_major_input_scale=use_m_major_input_scale,
            )
            tmem_columns = cls._get_tmem_columns(layer_config, config["block_shape"], num_stages, 1, 2)
            if smem_size <= cls.max_smem_size and (not is_low_bit or tmem_columns <= 512):
                return config | {
                    "umma_cta_group_size": 2,
                    "output_chunk_rows": 32,
                    "num_stages": num_stages,
                }
        return config

    @classmethod
    def _get_deepest_stages(
        cls, layer_config, block_shape, cta_group_size, max_stages, use_m_major_input_scale
    ):
        output_chunk_rows = 32 if cta_group_size == 2 or block_shape[0] > 32 else 0
        for num_stages in range(max_stages, 1, -1):
            fits_resources = cls._fits_resources(
                layer_config,
                block_shape,
                num_stages,
                1,
                cta_group_size=cta_group_size,
                output_chunk_rows=output_chunk_rows,
                use_m_major_input_scale=use_m_major_input_scale,
            )
            if fits_resources:
                return num_stages
        return 0

    @classmethod
    def _select_mixed_raw_m_tile(cls, layer_config, shape_m, config, use_m_major_input_scale=False):
        if not cls._has_mixed_raw_weight(layer_config) or not 32 < shape_m <= 256:
            return config
        stage_k = 1024 // layer_config.a_dtype.num_bits
        shape_n, shape_k = layer_config.shape_n, layer_config.shape_k
        if shape_n % 128 or shape_k % stage_k:
            return config
        num_sms = current_device.sm_count
        can_pair = shape_n % 256 == 0

        if not config["use_stream_k"]:
            block_m, block_n, _ = config["block_shape"]
            if block_m < 96 or block_n != 128 or not can_pair:
                return config
            # Each CTA needs eight-row alignment; size resources after aligning the pair.
            block_m = round_up(block_m, 16)
            use_stream_k = False
            cta_group_size = 2
        else:
            has_wide_n = shape_n // 128 > num_sms
            if has_wide_n and shape_m < 64:
                return config
            block_m = round_up(shape_m, 16 if has_wide_n else 32)
            k_iters = shape_k // stage_k
            half_m = round_up(math.ceil(shape_m / 2), 32)
            half_pairs = 2 * (shape_n // 256)
            fills_pair_wave = can_pair and 0.8 * (num_sms // 2) <= half_pairs <= num_sms // 2
            if block_m > 128 and half_m >= 128 and fills_pair_wave and k_iters < 96:
                block_m = half_m
            cta_group_size = 2 if block_m >= 128 and can_pair else 1

        block_shape = (block_m, 128, 2 * stage_k)
        num_stages = 0
        if cta_group_size == 2 and block_m <= 128 and shape_k % (2 * stage_k) == 0:
            num_stages = cls._get_deepest_stages(
                layer_config, block_shape, cta_group_size, 4, use_m_major_input_scale
            )
        if num_stages < 4:
            block_shape = (block_m, 128, stage_k)
            num_stages = cls._get_deepest_stages(
                layer_config, block_shape, cta_group_size, 7, use_m_major_input_scale
            )
        if not num_stages:
            return config
        if config["use_stream_k"]:
            block_k = block_shape[2]
            k_iters = shape_k // block_k
            resident_ctas = num_sms // cta_group_size
            output_tiles = math.ceil(shape_m / block_m) * (shape_n // (128 * cta_group_size))
            data_parallel_work = math.ceil(output_tiles / resident_ctas) * k_iters
            stream_k_work = cls._get_stream_k_work(
                layer_config, output_tiles, k_iters, block_k, num_stages, resident_ctas
            )
            use_stream_k = stream_k_work + 2 * num_stages < data_parallel_work

        return config | {
            "block_shape": block_shape,
            "warp_shape": (block_m, 32, block_shape[2]),
            "num_stages": num_stages,
            "num_ctas_per_sm": 1,
            "use_stream_k": use_stream_k,
            "use_tma": True,
            "use_tma_a": True,
            "use_tma_c": True,
            "umma_cta_group_size": cta_group_size,
            "output_chunk_rows": 32 if cta_group_size == 2 or block_m > 32 else 0,
        }

    @staticmethod
    def _has_costly_dequant(layer_config):
        b_dtype = layer_config.b_dtype
        has_wide_integer = b_dtype.is_integer_type and b_dtype.num_bits > layer_config.a_dtype.mantissa_bits
        return layer_config.has_zero_point or has_wide_integer

    @classmethod
    def _select_converted_weight_tile(cls, layer_config, shape_m, config):
        if layer_config.use_raw_weight or layer_config.a_dtype.num_bits != 16:
            return config
        stage_k = 1024 // layer_config.a_dtype.num_bits
        shape_n, shape_k = layer_config.shape_n, layer_config.shape_k
        if shape_n % 128 or shape_k % (2 * stage_k):
            return config
        num_sms = current_device.sm_count
        wide_k_iters = shape_k // (2 * stage_k)
        can_split_m = not cls._has_costly_dequant(layer_config) and wide_k_iters < 96
        min_split_m = 32 if wide_k_iters < 48 else 96

        m_blocks = math.ceil(shape_m / 256)
        selected_tile = None
        for m_splits in range(1, 5):
            block_m = round_up(math.ceil(shape_m / (m_blocks * m_splits)), 16)
            if m_splits > 1 and (not can_split_m or block_m < min_split_m):
                break
            cta_group_size = 2 if block_m >= 96 and shape_n % 256 == 0 else 1
            resident_ctas = num_sms // cta_group_size
            output_tiles = math.ceil(shape_m / block_m) * (shape_n // (128 * cta_group_size))
            if m_splits > 1 and output_tiles > resident_ctas:
                break
            if m_splits == 1 or output_tiles >= 0.75 * resident_ctas:
                selected_tile = (block_m, cta_group_size, output_tiles, resident_ctas)
        block_m, cta_group_size, output_tiles, resident_ctas = selected_tile

        is_short_tile = block_m <= 128
        block_k = 2 * stage_k if is_short_tile else stage_k
        k_iters = shape_k // block_k
        block_shape = (block_m, 128, block_k)
        max_stages = 8 if is_short_tile else 6
        num_stages = cls._get_deepest_stages(layer_config, block_shape, cta_group_size, max_stages, False)
        if num_stages < 2:
            return config
        data_parallel_work = math.ceil(output_tiles / resident_ctas) * k_iters
        stream_k_work = cls._get_stream_k_work(
            layer_config, output_tiles, k_iters, block_k, num_stages, resident_ctas
        )
        candidate = config | {
            "block_shape": block_shape,
            "warp_shape": (block_m, 32, block_k),
            "num_stages": num_stages,
            "num_ctas_per_sm": 1,
            "use_stream_k": stream_k_work + 2 * num_stages < data_parallel_work,
            "use_tma": True,
            "use_tma_a": True,
            "use_tma_c": True,
            "umma_cta_group_size": cta_group_size,
            "output_chunk_rows": 32 if cta_group_size == 2 or block_m > 32 else 0,
        }
        candidate.pop("umma_num_dequant_warpgroups", None)
        candidate = cls._select_dequant_warpgroups(layer_config, shape_m, candidate)
        if get_register_budget_error(layer_config, TuningConfig(**candidate)) is not None:
            return config
        return candidate

    @classmethod
    def _select_stream_k(cls, layer_config, shape_m, config):
        if not config["use_stream_k"]:
            return config
        block_m, block_n, _ = config["block_shape"]
        cta_group_size = config.get("umma_cta_group_size", 1)
        resident_ctas = (current_device.sm_count // cta_group_size) * config["num_ctas_per_sm"]
        output_tiles = math.ceil(shape_m / block_m) * (layer_config.shape_n // (block_n * cta_group_size))
        num_waves = math.ceil(output_tiles / resident_ctas)
        last_wave_tiles = output_tiles % resident_ctas or resident_ctas
        # Many waves with a nearly full tail leave Stream-K little idle time to recover.
        if num_waves > 10 and last_wave_tiles > 0.75 * resident_ctas:
            return config | {"use_stream_k": False}
        return config

    @classmethod
    def _select_dequant_warpgroups(cls, layer_config, shape_m, config):
        # Native conversion keeps up with one warpgroup; register dequantization does not.
        if layer_config.use_raw_weight or layer_config.use_flat_weight or layer_config.use_native_dequant:
            return config
        # Aligned integers convert to FP16/BF16 with one logic op and one subtraction.
        a_dtype, b_dtype = layer_config.a_dtype, layer_config.b_dtype
        is_aligned_integer = b_dtype.is_integer_type and b_dtype.num_bits in (1, 2, 4, 8)
        fits_mantissa = a_dtype.num_bits == 16 and b_dtype.num_bits <= a_dtype.mantissa_bits
        has_stage_scale = layer_config.is_group_weight_scale or layer_config.is_block_weight_scale
        if is_aligned_integer and fits_mantissa and not has_stage_scale:
            return config
        # Two resident CTAs on a single output group already contend for the SM.
        has_narrow_resident_pair = config["block_shape"][1] == 128 and config["num_ctas_per_sm"] == 2
        if has_narrow_resident_pair:
            return config
        return config | {"umma_num_dequant_warpgroups": 2}

    @classmethod
    def get_config(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        gemm_type: GemmType = GemmType.DENSE,
        use_m_major_input_scale: bool = False,
    ):
        if layer_config.num_experts:
            return cls._get_moe_config(
                layer_config, shape_m, use_f16_accum, use_batch_invariant, gemm_type, use_m_major_input_scale
            )
        if gemm_type != GemmType.DENSE:
            raise ValueError("non-dense UMMA requires experts")
        if use_f16_accum:
            raise ValueError("UMMA requires FP32 accumulation")
        if shape_m <= 0:
            raise ValueError("shape_m must be positive")

        # Balance the final M tile before considering additional parallelism.
        m_blocks = math.ceil(shape_m / 256)
        block_m = round_up(math.ceil(shape_m / m_blocks), 8)
        if layer_config.a_dtype == dtypes.int8 and block_m > 32:
            block_m = round_up(block_m, 16)
        shape_n, shape_k = layer_config.shape_n, layer_config.shape_k
        num_sms = current_device.sm_count

        for block_k in (1024 // layer_config.a_dtype.num_bits, 512 // layer_config.a_dtype.num_bits):
            if shape_k % block_k:
                continue
            k_iters = shape_k // block_k
            for block_n in (256, 128):
                if shape_n % block_n:
                    continue
                block_shape = (block_m, block_n, block_k)
                output_tiles = m_blocks * (shape_n // block_n)
                # Narrow short-K grids need more N tiles because splitting K
                # cannot provide enough work for all SMs.
                can_fill_grid = output_tiles * k_iters >= num_sms * 4
                if block_n > 128 and output_tiles < num_sms and not can_fill_grid:
                    continue

                for num_ctas_per_sm in (2, 1):
                    resident_ctas = num_sms * num_ctas_per_sm
                    # Two resident CTAs hide latency with a short pipeline.
                    # With one CTA, wider N provides more work per stage.
                    output_groups = block_n // 128
                    target_stages = 5 - output_groups - (num_ctas_per_sm - 1)
                    if cls._has_mixed_raw_weight(layer_config):
                        if num_ctas_per_sm == 2:
                            continue
                        target_stages = 8 if output_groups == 1 else 5
                    target_stages = min(target_stages, max(2, k_iters))
                    for num_stages in range(target_stages, 1, -1):
                        fits_resources = cls._fits_resources(
                            layer_config,
                            block_shape,
                            num_stages,
                            num_ctas_per_sm,
                            use_m_major_input_scale=use_m_major_input_scale,
                        )
                        if not fits_resources:
                            continue
                        stream_k_work = cls._get_stream_k_work(
                            layer_config, output_tiles, k_iters, block_k, num_stages, resident_ctas
                        )
                        data_parallel_work = math.ceil(output_tiles / resident_ctas) * k_iters
                        use_stream_k = (
                            not use_batch_invariant and stream_k_work + 2 * num_stages < data_parallel_work
                        )
                        if num_ctas_per_sm == 2 and output_tiles < resident_ctas:
                            active_ctas = math.ceil(output_tiles * k_iters / max(stream_k_work, 1))
                            if not use_stream_k or active_ctas <= num_sms:
                                continue
                        # For a single short wave, cp.async avoids TMA setup
                        # without sacrificing overlap across persistent tiles.
                        is_short_wave = output_tiles <= resident_ctas and k_iters <= num_stages
                        use_tma = layer_config.use_raw_weight or layer_config.use_flat_weight
                        use_tma |= not is_short_wave
                        config = {
                            "mma_type": MmaType.UMMA.value,
                            "block_shape": block_shape,
                            "warp_shape": (block_m, 32, block_k),
                            "num_stages": num_stages,
                            "producer_stage_unroll": 4,
                            "consumer_stage_unroll": 4,
                            "num_ctas_per_sm": num_ctas_per_sm,
                            "smem_reuse_mode": SmemReuseMode.NONE.value,
                            "use_warp_spec": True,
                            "use_tma": use_tma,
                            "use_tma_a": use_tma,
                            "use_tma_c": use_tma,
                            "use_stream_k": use_stream_k,
                            "use_pdl": False,
                            "raster_group_m": 1,
                        }
                        config = cls._select_m_tile(
                            layer_config, shape_m, config, use_batch_invariant, use_m_major_input_scale
                        )
                        if not use_batch_invariant:
                            config = cls._select_low_bit_m_tile(
                                layer_config, shape_m, config, use_m_major_input_scale
                            )
                            config = cls._select_mixed_raw_m_tile(
                                layer_config, shape_m, config, use_m_major_input_scale
                            )
                        config = cls._select_cooperative_ctas(
                            layer_config, shape_m, config, use_m_major_input_scale
                        )
                        config = cls._select_stream_k(layer_config, shape_m, config)
                        config = cls._select_dequant_warpgroups(layer_config, shape_m, config)
                        if not use_batch_invariant:
                            config = cls._select_converted_weight_tile(layer_config, shape_m, config)
                        return config

        raise ValueError("no resource-feasible dense UMMA tile for this layer")

    @classmethod
    def _select_grouped_epilogue(
        cls, layer_config, shape_m, config, gemm_type, use_m_major_input_scale=False
    ):
        is_grouped = gemm_type in (GemmType.GROUPED_CONTIGUOUS, GemmType.GROUPED_MASKED)
        has_native_low_bit_weights = layer_config.use_raw_weight and layer_config.a_dtype.num_bits <= 8
        if is_grouped and has_native_low_bit_weights:
            k_iters = layer_config.shape_k // config["block_shape"][2]
            if k_iters <= config["num_stages"] + 1:
                return config | {"use_tma_c": False}

        is_grouped_a16 = gemm_type == GemmType.GROUPED_CONTIGUOUS and layer_config.a_dtype.num_bits == 16
        if not is_grouped_a16 or layer_config.use_raw_weight or layer_config.use_flat_weight:
            return config

        block_m, block_n, block_k = config["block_shape"]
        num_stages = config["num_stages"]
        num_ctas = config["num_ctas_per_sm"]
        is_short_reduction = layer_config.shape_k // block_k <= 3 * num_stages
        m_tiles = cls.estimate_num_blocks_m(layer_config, shape_m, block_m, gemm_type)
        output_tiles = m_tiles * (layer_config.shape_n // block_n)
        has_persistent_work = output_tiles >= 2 * current_device.sm_count * num_ctas
        if not is_short_reduction or not has_persistent_work:
            return config

        output_chunk_rows = 32
        if not cls._fits_resources(
            layer_config,
            config["block_shape"],
            num_stages,
            num_ctas,
            gemm_type,
            output_chunk_rows=output_chunk_rows,
            use_m_major_input_scale=use_m_major_input_scale,
        ):
            return config

        # Small output chunks release accumulators sooner and shorten register live ranges.
        config = config | {
            "output_chunk_rows": output_chunk_rows,
            "producer_stage_unroll": 1,
            "consumer_stage_unroll": 1,
        }
        # Wider N amortizes tile transitions when the reduction has few pipeline turns.
        wider_n = 2 * block_n
        if layer_config.shape_n % wider_n == 0:
            wider_shape = (block_m, wider_n, block_k)
            if cls._fits_resources(
                layer_config,
                wider_shape,
                num_stages,
                num_ctas,
                gemm_type,
                output_chunk_rows=output_chunk_rows,
                use_m_major_input_scale=use_m_major_input_scale,
            ):
                config = config | {"block_shape": wider_shape}
        return config

    @classmethod
    @functools.lru_cache(maxsize=64)
    def _get_moe_candidates(
        cls,
        layer_config: LayerConfig,
        gemm_type: GemmType,
        use_m_major_input_scale: bool = False,
        use_output_chunks: bool = False,
        use_deep_pipeline: bool = False,
    ) -> tuple:
        candidates = []
        indexed = gemm_type == GemmType.INDEXED
        for block_n in (256, 128):
            if layer_config.shape_n % block_n:
                continue
            output_groups = block_n // 128
            preferred_k = 1024 // layer_config.a_dtype.num_bits
            for block_k in (preferred_k,) if layer_config.shape_k % preferred_k == 0 else (preferred_k // 2,):
                if layer_config.shape_k % block_k:
                    continue
                k_iters = layer_config.shape_k // block_k
                residency_choices = (2, 1) if block_n == 256 or layer_config.use_raw_weight else (2,)
                for num_ctas in residency_choices:
                    operand_columns = (
                        0 if layer_config.use_raw_weight else block_k * layer_config.a_dtype.num_bits // 32
                    )
                    max_block_m = min(256, 512 // (output_groups * num_ctas) - 2 * operand_columns)
                    min_stages = min(3, max(2, k_iters))
                    is_native_a8 = layer_config.use_raw_weight and layer_config.a_dtype.num_bits == 8
                    if is_native_a8 and num_ctas == 1:
                        min_stages = min(4, max(2, k_iters))
                    max_stages = min(5 if layer_config.use_raw_weight else 4, max(2, k_iters))
                    can_cooperate = layer_config.use_raw_weight and num_ctas == 1
                    can_cooperate &= layer_config.shape_n % (2 * block_n) == 0
                    for cta_group_size in (1, 2) if can_cooperate else (1,):
                        for block_m in range(8 * cta_group_size, max_block_m + 1, 8 * cta_group_size):
                            use_chunks = use_output_chunks and layer_config.a_dtype.num_bits == 16
                            use_chunks |= layer_config.use_raw_weight
                            use_chunks &= block_m > 32 or cta_group_size == 2
                            output_chunk_rows = 32 if use_chunks else 0
                            shape = (block_m, block_n, block_k)
                            can_split_loads = use_deep_pipeline and cta_group_size == 2 and block_m >= 64
                            candidate_max_stages = 8 if can_split_loads else max_stages
                            for stages in range(candidate_max_stages, min_stages - 1, -1):
                                if not cls._fits_resources(
                                    layer_config,
                                    shape,
                                    stages,
                                    num_ctas,
                                    gemm_type,
                                    cta_group_size,
                                    output_chunk_rows,
                                    use_m_major_input_scale,
                                ):
                                    continue
                                config = {
                                    "mma_type": MmaType.UMMA.value,
                                    "block_shape": shape,
                                    "warp_shape": (block_m, 32, block_k),
                                    "num_stages": stages,
                                    "producer_stage_unroll": 4,
                                    "consumer_stage_unroll": 4,
                                    "num_ctas_per_sm": num_ctas,
                                    "smem_reuse_mode": SmemReuseMode.NONE.value,
                                    "use_warp_spec": True,
                                    "use_tma": True,
                                    "use_tma_a": not indexed,
                                    "use_tma_c": not indexed,
                                    "use_stream_k": False,
                                    "use_pdl": False,
                                    "raster_group_m": 1,
                                    "output_chunk_rows": output_chunk_rows,
                                }
                                if layer_config.use_raw_weight:
                                    config["umma_cta_group_size"] = cta_group_size
                                if can_split_loads and stages > 5:
                                    config["umma_split_async_loads"] = True
                                    config["evict_weights_first"] = True
                                    config["consumer_stage_unroll"] = 8
                                candidates.append(config)
                                # Use the deepest legal pipeline for each tile.
                                break
        return tuple(candidates)

    @classmethod
    def _get_moe_config(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        gemm_type: GemmType = GemmType.INDEXED,
        use_m_major_input_scale: bool = False,
    ) -> dict:
        if not layer_config.num_experts or gemm_type == GemmType.DENSE:
            raise ValueError("UMMA MoE requires an expert GEMM")
        if shape_m <= 0:
            raise ValueError("shape_m must be positive")
        if use_f16_accum:
            raise ValueError("UMMA requires FP32 accumulation")
        # The launcher selects grouped kernels using valid_shape_m when supplied.
        counts = cls._sample_expert_rows(shape_m, layer_config.num_experts, cls.expert_probability_cv)
        num_sms = current_device.sm_count
        activation_columns_per_expert = counts.sum(axis=1) / np.count_nonzero(counts, axis=1)
        activation_columns_per_expert *= layer_config.a_dtype.num_bits / layer_config.b_dtype.num_bits
        issue_headroom = np.maximum(0, 32 - activation_columns_per_expert)
        # Sparse TMA output grids cannot amortize multiple stores per tile.
        minimum_m_tiles = ((counts + 255) // 256).sum(axis=1).mean()
        minimum_output_tiles = minimum_m_tiles * math.ceil(layer_config.shape_n / 256)
        use_output_chunks = gemm_type == GemmType.INDEXED or minimum_output_tiles >= 4 * num_sms
        has_mxfp8_mxfp4_scales = (
            layer_config.a_dtype == dtypes.float8e4m3
            and layer_config.b_dtype == dtypes.float4e2m1
            and layer_config.as_dtype == layer_config.bs_dtype == dtypes.float8e8m0
            and layer_config.input_scale_group_size == layer_config.weight_scale_group_size == 32
            and not layer_config.has_input_scale_2
            and not layer_config.has_zero_point
        )
        is_sm103_indexed_mx = (
            layer_config.sm_version == 103
            and gemm_type == GemmType.INDEXED
            and layer_config.use_raw_weight
            and has_mxfp8_mxfp4_scales
        )
        has_narrow_cooperative_tiles = layer_config.shape_n % 256 == 0 and layer_config.shape_n % 512 != 0
        scale_group_size = layer_config.input_scale_group_size
        has_aligned_scale_words = scale_group_size > 0 and layer_config.shape_k % (4 * scale_group_size) == 0
        has_sustained_expert_work = (
            shape_m >= 32 * layer_config.num_experts
            and layer_config.shape_k >= 2048
            and minimum_output_tiles >= 4 * num_sms
        )
        use_deep_pipeline = (
            is_sm103_indexed_mx
            and has_narrow_cooperative_tiles
            and has_aligned_scale_words
            and has_sustained_expert_work
        )
        best_by_residency = {}
        candidates = cls._get_moe_candidates(
            layer_config, gemm_type, use_m_major_input_scale, use_output_chunks, use_deep_pipeline
        )
        for config in candidates:
            block_m, block_n, block_k = config["block_shape"]
            num_ctas = config["num_ctas_per_sm"]
            cta_group_size = config.get("umma_cta_group_size", 1)
            resident_ctas = (num_sms // cta_group_size) * num_ctas
            m_tiles = ((counts + block_m - 1) // block_m).sum(axis=1)
            tiles = m_tiles * (layer_config.shape_n // (block_n * cta_group_size))
            waves = (tiles + resident_ctas - 1) // resident_ctas

            k_iters = layer_config.shape_k // block_k
            stages = config["num_stages"]
            data_parallel_work = waves * k_iters
            if cta_group_size == 2 and data_parallel_work.mean() < 4 * stages:
                continue
            work = data_parallel_work
            use_stream_k = False
            if not use_batch_invariant:
                stream_work_samples = [
                    cls._get_stream_k_work(
                        layer_config, int(tile_count), k_iters, block_k, stages, resident_ctas
                    )
                    for tile_count in tiles
                ]
                stream_work = np.asarray(stream_work_samples)
                stream_work = stream_work + 2 * stages
                # Reduction and tile transitions are expensive for short slices.
                # Require a substantial saving, and compare M/N with Stream-K
                # already included rather than enabling it after choosing a tile.
                use_stream_k = bool(stream_work.mean() < data_parallel_work.mean() * 0.5)
                if use_stream_k:
                    work = stream_work

            # Cooperative CTAs share the issue overhead of one wider output tile.
            tile_overhead = np.full(waves.shape, 32.0)
            if cls._has_mixed_raw_weight(layer_config) and not config["use_tma_a"]:
                # Only repeated tiles pay handoff costs; short K amortizes them poorly.
                tile_handoff_fraction = (waves - 1) / waves
                tile_overhead += issue_headroom * stages / k_iters * tile_handoff_fraction
            tile_rounds = work / k_iters * (block_n + tile_overhead / cta_group_size)
            # Narrow native tiles still pay fixed issue, scale-copy and barrier costs.
            has_native_scales = layer_config.use_raw_weight and layer_config.use_block_scaled_mma
            compute_rows = max(block_m, 32) if has_native_scales else block_m
            padded_work = tile_rounds * num_ctas * compute_rows
            operand_work = tile_rounds
            if layer_config.use_raw_weight and layer_config.a_dtype.num_bits == 8:
                # Replace the fixed A/issue allowance once valid A rows exceed it.
                activation_columns = counts.sum(axis=1) / m_tiles
                activation_columns *= layer_config.a_dtype.num_bits / layer_config.b_dtype.num_bits
                activation_columns = np.maximum(tile_overhead, activation_columns) / cta_group_size
                operand_work = work / k_iters * (block_n + activation_columns)
            score = float(np.sqrt(operand_work * padded_work).mean())
            pipeline_penalty = 1 + 1 / stages
            has_short_indexed_overlap = (
                is_sm103_indexed_mx and block_m == 8 and stages < k_iters <= 2 * stages
            )
            if has_short_indexed_overlap:
                # The next tile can start loading while the current tile drains.
                pipeline_penalty = 1 + 1 / (stages + 1)
            score *= pipeline_penalty
            config = config | {"use_stream_k": use_stream_k}
            previous = best_by_residency.get(num_ctas)
            if previous is None or score < previous[0]:
                best_by_residency[num_ctas] = (score, config)

        best = best_by_residency.get(2, best_by_residency.get(1))
        single_cta = best_by_residency.get(1)
        # Require a clear improvement before giving up the second resident CTA.
        if best is not None and single_cta is not None and single_cta[0] < best[0] * 0.95:
            best = single_cta
        if best is not None and single_cta is not None and best[1]["num_ctas_per_sm"] == 2:
            resident_config = best[1]
            cooperative_config = single_cta[1]
            block_m, block_n, block_k = cooperative_config["block_shape"]
            resident_m, resident_n, _ = resident_config["block_shape"]
            k_iters = layer_config.shape_k // block_k
            has_full_cooperative_ring = (
                is_sm103_indexed_mx
                and cooperative_config.get("umma_cta_group_size", 1) == 2
                and not cooperative_config["use_stream_k"]
                and block_m == resident_m
                and block_n >= 2 * resident_n
                and resident_config["num_stages"] < k_iters <= cooperative_config["num_stages"]
            )
            # Only the wider tile can hold the whole reduction in its ring.
            # Prefer the wider tile when the traffic estimates remain close;
            # the generic score otherwise overvalues the second resident CTA.
            if has_full_cooperative_ring and single_cta[0] < best[0] * 1.2:
                unroll = 1 << (k_iters - 1).bit_length()
                cooperative_config = cooperative_config | {
                    "producer_stage_unroll": unroll,
                    "consumer_stage_unroll": unroll,
                }
                best = (single_cta[0], cooperative_config)
        if best is None:
            raise ValueError("no resource-feasible UMMA MoE tile for this layer")
        return cls._select_grouped_epilogue(
            layer_config, shape_m, best[1], gemm_type, use_m_major_input_scale
        )


class Sm100Heuristics(Sm100MmaHeuristics):
    b8_allowed_dtypes = [*Sm100MmaHeuristics.b8_allowed_dtypes, dtypes.float8e3m4]
    b4_allowed_dtypes = [dtypes.float4e2m1, dtypes.float4e0m3]

    @classmethod
    def _should_use_mma(cls, layer_config: LayerConfig, shape_m: int) -> bool:
        # INT8 UMMA exists on SM100/SM110 only; other layers without UMMA use MMA.
        if not layer_config.is_umma_supported:
            return True
        # All supported UMMA N tiles are multiples of 128.
        if layer_config.shape_n % 128:
            return True
        a_dtype = layer_config.a_dtype
        if a_dtype.num_bits < 16:
            # FP8/FP4 measurements favor UMMA at every M, dense and MoE,
            # whenever K divides into UMMA stages. INT8 follows FP8.
            return layer_config.shape_k % (512 // a_dtype.num_bits) != 0
        effective_m = float(shape_m)
        if layer_config.num_experts:
            counts = Sm100UmmaHeuristics._sample_expert_rows(
                shape_m, layer_config.num_experts, Sm100UmmaHeuristics.expert_probability_cv
            )
            # Weight experts by their routed work, so empty experts do not
            # make a few large experts look like a small-M workload.
            effective_m = float((counts * counts).sum() / counts.sum())
        # With many experts, UMMA becomes useful sooner than in a sparse
        # dense grid. Keep MMA while the weighted expert load fits M16.
        if layer_config.num_experts:
            max_m = 16
        else:
            # Dense measurements favor MMA through M48 with long K, and
            # through M64 with short K.
            max_m = 64 if layer_config.shape_k <= 512 else 48
        return effective_m <= max_m

    @classmethod
    def get_config(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        gemm_type: GemmType = GemmType.DENSE,
        use_m_major_input_scale: bool = False,
    ):
        if shape_m <= 0:
            raise ValueError("shape_m must be positive")
        default_test_source = "heuristic" if "PYTEST_CURRENT_TEST" in os.environ else ""
        test_sources = os.environ.get("HUMMING_TEST_TUNING_SOURCE", default_test_source).split("+")
        is_heuristic_test = "heuristic" in (source.strip() for source in test_sources)
        prefer_umma = is_heuristic_test and layer_config.is_umma_supported and not use_f16_accum
        prefer_umma &= layer_config.shape_n % 128 == 0
        prefer_umma &= layer_config.shape_k % (512 // layer_config.a_dtype.num_bits) == 0
        if prefer_umma or get_default_mma_type(layer_config) == MmaType.UMMA:
            mma_b_dtype = get_mma_b_dtype(
                layer_config.a_dtype,
                layer_config.b_dtype,
                layer_config.has_zero_point,
                layer_config.sm_version,
            )
            has_hidden_fp8 = dtypes.float8e3m4 in (layer_config.a_dtype, mma_b_dtype)
            requires_umma = layer_config.use_block_scaled_mma or has_hidden_fp8
            has_mixed_raw_weights = layer_config.use_raw_weight and (
                layer_config.a_dtype.num_bits != layer_config.b_dtype.num_bits
            )
            requires_umma |= has_mixed_raw_weights
            if use_f16_accum and has_mixed_raw_weights:
                raise ValueError("native mixed weight layout requires UMMA with FP32 accumulation")
            keep_umma = requires_umma or prefer_umma or not cls._should_use_mma(layer_config, shape_m)
            if not use_f16_accum and keep_umma:
                return Sm100UmmaHeuristics.get_config(
                    layer_config,
                    shape_m,
                    use_f16_accum,
                    use_batch_invariant,
                    gemm_type,
                    use_m_major_input_scale,
                )
        config = Sm100MmaHeuristics.get_config(
            layer_config, shape_m, use_f16_accum, use_batch_invariant, gemm_type, use_m_major_input_scale
        )
        return config | {"mma_type": MmaType.MMA.value}

    @classmethod
    def get_umma_config(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        gemm_type: GemmType,
        use_m_major_input_scale: bool = False,
    ):
        # Explicit UMMA entry point bypasses automatic backend selection.
        return Sm100UmmaHeuristics.get_config(
            layer_config, shape_m, gemm_type=gemm_type, use_m_major_input_scale=use_m_major_input_scale
        )
