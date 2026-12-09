import math
from enum import Enum

import numpy as np

from humming import dtypes
from humming.config import GemmType, LayerConfig
from humming.device import current_device
from humming.tune.base import DeviceHeuristics
from humming.tune.candidate import DeviceProfile, TuningDecision, TuningProblem
from humming.tune.sm90_policies import (
    fit_sm90_tile,
    get_sm90_specialized_config,
    select_sm90_block_m,
    select_sm90_small_m_schedule,
)
from humming.utils.math import ceil_div, round_up
from humming.utils.smem import estimate_smem_size_layer


class Sm90H20Heuristics(DeviceHeuristics):
    max_smem_size: int = 227 * 1024
    b16_allowed_dtypes: list[dtypes.DataType] = [dtypes.float16, dtypes.bfloat16]
    b8_allowed_dtypes: list[dtypes.DataType] = [dtypes.int8, dtypes.float8e4m3, dtypes.float8e5m2]
    b4_allowed_dtypes: list[dtypes.DataType] = []
    sm_version: int = 90

    @classmethod
    def _get_small_m_dense_override(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        block_shape_m: int,
    ) -> dict | None:
        """Pick a small-M dense tile from resource and parallelism estimates."""
        a_bits = layer_config.a_dtype.num_bits
        b_bits = layer_config.b_dtype.num_bits
        shape_n, shape_k = layer_config.shape_n, layer_config.shape_k
        if shape_m > block_shape_m or a_bits not in (8, 16) or shape_n % 128:
            return None
        if a_bits == 8 and (not layer_config.b_dtype.is_integer_type or b_bits > 4):
            return None

        num_sms = current_device.sm_count
        warp_k = 512 // a_bits
        reference_k = 2 * warp_k
        reference_tiles = math.ceil(shape_m / block_shape_m) * (shape_n // 128) * (shape_k // reference_k)
        tiles_per_sm = reference_tiles / num_sms

        def make_config(block_n, block_k, warp_n, warp_k, num_stages, use_tma, overlap=False):
            config = {
                "block_shape": (block_shape_m, block_n, block_k),
                "warp_shape": (block_shape_m, warp_n, warp_k),
                "use_stream_k": True,
                "num_sms": num_sms,
                "num_stages": num_stages,
                "num_ctas_per_sm": 1,
                "use_tma": use_tma,
                "use_warp_spec": use_tma,
            }
            if overlap:
                config["smem_reuse_mode"] = "last_stage"
            return config

        max_output_values = 6 * 1024
        wide_k = 2 * reference_k if a_bits == 16 or b_bits >= 4 else reference_k
        wide_num_iters = math.ceil(shape_m / block_shape_m) * (shape_n // 256) * (shape_k // wide_k)
        stage4_slice = max(4, round_up(ceil_div(wide_num_iters, num_sms), 4))
        stage4_active_ctas = min(num_sms, math.ceil(wide_num_iters / stage4_slice))
        if (
            block_shape_m * 256 <= max_output_values
            and shape_n % 256 == 0
            and shape_k % wide_k == 0
            and shape_k // wide_k >= 4 * 4
            and stage4_active_ctas * 2 >= num_sms
        ):
            block_shape = (block_shape_m, 256, wide_k)
            stage_scores = []
            for num_stages in range(4, 7):
                smem_size = estimate_smem_size_layer(layer_config, block_shape, GemmType.DENSE, num_stages)
                if smem_size > cls.max_smem_size * 0.8:
                    continue
                slice_iters = round_up(ceil_div(wide_num_iters, num_sms), num_stages)
                active_ctas = min(num_sms, math.ceil(wide_num_iters / slice_iters))
                pipeline_gain = 0.05 * min(b_bits, 4) / 4
                stage_scores.append((active_ctas * (1 + pipeline_gain * num_stages), num_stages))
            if stage_scores:
                return make_config(256, wide_k, 64, warp_k, max(stage_scores)[1], True, overlap=True)

        if a_bits != 16 or block_shape_m * 128 > max_output_values:
            return None
        k_pipeline_turns = shape_k // warp_k
        if k_pipeline_turns <= 32:
            return None
        if k_pipeline_turns <= 64 and tiles_per_sm <= 6 and shape_k % warp_k == 0:
            return make_config(128, warp_k, 32, warp_k, 4, False)
        if shape_k % reference_k == 0 and shape_n // 128 <= math.ceil(num_sms / 8):
            return make_config(128, reference_k, 32, reference_k, 4, True)
        return None

    @classmethod
    def _fit_dense_block_m_to_output_grid(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        block_m: int,
        block_n: int,
        block_k: int,
    ) -> int:
        """Expose enough dense output tiles without sacrificing M reuse."""
        num_n_tiles = layer_config.shape_n // block_n
        current_m_tiles = math.ceil(shape_m / block_m)

        # Stream-K slices provide less useful parallelism than distinct output tiles.
        stream_k_grid_gain = 1.0
        current_output_tiles = current_m_tiles * num_n_tiles
        if layer_config.shape_k <= 1024:
            if current_output_tiles >= math.ceil(current_device.sm_count * 0.5):
                return block_m
        else:
            if current_output_tiles >= math.ceil(current_device.sm_count * 0.2):
                return block_m
            stream_k_grid_gain = min(4.5, layer_config.shape_k / (12 * block_k))
        target_wave_fraction = 0.8
        if layer_config.shape_k > 1024:
            target_wave_fraction = max(0.5, 1 - layer_config.shape_k / (8 * 1024))
        target_output_tiles = math.ceil(current_device.sm_count * target_wave_fraction / stream_k_grid_gain)
        if current_output_tiles >= target_output_tiles:
            return block_m

        current_padded_rows = current_m_tiles * block_m
        candidates = []
        padding_safe_candidates = []
        min_stream_k_block_m = 16 if layer_config.shape_k > 1024 and block_m >= 32 else 8
        for candidate_m in range(8, block_m, 8):
            if layer_config.a_dtype == dtypes.int8 and candidate_m > 32 and candidate_m % 16:
                continue
            candidate_m_tiles = math.ceil(shape_m / candidate_m)
            padded_rows = candidate_m_tiles * candidate_m
            if padded_rows > current_padded_rows * 1.05:
                continue
            padding_safe_candidates.append(candidate_m)
            if candidate_m_tiles * num_n_tiles < target_output_tiles:
                continue
            if candidate_m < min_stream_k_block_m:
                continue
            candidates.append(candidate_m)
        if candidates:
            return max(candidates)
        if layer_config.shape_k <= 1024 and padding_safe_candidates:
            return min(padding_safe_candidates)
        if layer_config.shape_k > 1024 and block_m >= 32:
            reuse_candidates = [candidate_m for candidate_m in padding_safe_candidates if candidate_m >= 16]
            if reuse_candidates:
                return max(reuse_candidates)
        return block_m

    @classmethod
    def _tune_long_k_moe_residency(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        gemm_type: GemmType,
        config: dict,
    ) -> None:
        """Trade excess pipeline storage for more resident MoE CTAs."""
        block_m, block_n, block_k = config["block_shape"]
        if layer_config.shape_k <= 1024 or block_m > 32:
            return

        num_stages = 4
        warp_shape = config["warp_shape"]
        smem_size = estimate_smem_size_layer(
            layer_config,
            config["block_shape"],
            gemm_type,
            num_stages,
            warp_shape=warp_shape,
            mma_accum_bits=16 if config["use_f16_accum"] else 32,
        )
        num_threads = math.prod(config["block_shape"]) // math.prod(warp_shape) * 32
        # Cap residency at three CTAs to preserve register headroom.
        estimated_m_blocks = cls.estimate_num_blocks_m(layer_config, shape_m, block_m, gemm_type)
        num_sms_physical = current_device.sm_count

        if layer_config.shape_n >= 1024 and layer_config.shape_n % 512 == 0:
            wide_block_n = 512
        elif layer_config.shape_n >= 512 and layer_config.shape_n % 256 == 0:
            wide_block_n = 256
        else:
            wide_block_n = 0
        wide_block_k = 64
        wide_warp_n = 64
        wide_num_stages = 3
        wide_output_tiles = 0
        if wide_block_n:
            wide_output_tiles = estimated_m_blocks * (layer_config.shape_n // wide_block_n)
        expert_tile_fill = shape_m / (estimated_m_blocks * block_m)
        has_wide_grid = wide_output_tiles >= 2 * num_sms_physical
        underfilled_expert_tiles = expert_tile_fill < 0.5 or (
            expert_tile_fill <= 0.5 and (has_wide_grid or layer_config.b_dtype.num_bits < 4)
        )
        wide_k_tiles = layer_config.shape_k // wide_block_k
        stream_k_grid_gain = min(16, max(4, wide_k_tiles // (2 * wide_num_stages)))
        stream_k_can_fill_grid = (
            layer_config.b_dtype.num_bits <= 4
            and wide_output_tiles * stream_k_grid_gain >= 3 * num_sms_physical
            and wide_k_tiles >= 64
        )
        has_wide_tile = wide_block_n > 0 and block_m * wide_block_n <= 8 * 1024
        wide_n_aligned = wide_block_n > 0 and layer_config.shape_n % wide_block_n == 0
        wide_k_aligned = layer_config.shape_k % wide_block_k == 0
        has_wide_parallelism = has_wide_grid or stream_k_can_fill_grid
        is_wide_tile_legal = has_wide_tile and wide_n_aligned and wide_k_aligned
        use_wide_moe_tile = is_wide_tile_legal and underfilled_expert_tiles and has_wide_parallelism
        if use_wide_moe_tile:
            wide_block_shape = (block_m, wide_block_n, wide_block_k)
            wide_warp_shape = (block_m, wide_warp_n, wide_block_k)
            wide_smem_size = estimate_smem_size_layer(
                layer_config,
                wide_block_shape,
                gemm_type,
                wide_num_stages,
                warp_shape=wide_warp_shape,
                mma_accum_bits=16 if config["use_f16_accum"] else 32,
            )
            wide_num_threads = math.prod(wide_block_shape) // math.prod(wide_warp_shape) * 32
            wide_num_ctas = min(3, cls.max_smem_size // wide_smem_size, 1024 // wide_num_threads)
            if wide_num_ctas >= 1:
                config.update(
                    block_shape=wide_block_shape,
                    warp_shape=wide_warp_shape,
                    num_stages=wide_num_stages,
                    num_ctas_per_sm=wide_num_ctas,
                    num_sms=num_sms_physical,
                )
                return

        num_output_tiles = estimated_m_blocks * (layer_config.shape_n // block_n)
        num_ctas_per_sm = min(3, cls.max_smem_size // smem_size, 1024 // num_threads)
        if num_output_tiles < num_sms_physical:
            num_ctas_per_sm = min(num_ctas_per_sm, 2)
        if num_ctas_per_sm < 1:
            return

        k_tiles = layer_config.shape_k // block_k
        useful_ctas = num_output_tiles * math.ceil(k_tiles / num_stages)
        num_sms = min(num_sms_physical, math.ceil(useful_ctas / num_ctas_per_sm))
        config.update(num_stages=num_stages, num_ctas_per_sm=num_ctas_per_sm, num_sms=max(1, num_sms))

    @classmethod
    def _tune_large_mxfp4_grouped_contiguous(
        cls,
        layer_config: LayerConfig,
        gemm_type: GemmType,
        config: dict,
    ) -> None:
        """Use higher CTA residency once expert tiles are sufficiently full."""
        block_m = config["block_shape"][0]
        has_mxfp4_weights = (
            layer_config.b_dtype == dtypes.float4e2m1
            and layer_config.bs_dtype == dtypes.float8e8m0
            and layer_config.weight_scale_group_size == 32
        )
        if (
            gemm_type != GemmType.GROUPED_CONTIGUOUS
            or layer_config.a_dtype.num_bits != 16
            or not has_mxfp4_weights
            or layer_config.shape_k <= 1024
            or layer_config.shape_n % 128
            or layer_config.shape_k % 64
            or block_m < 48
        ):
            return

        config.update(
            block_shape=(48, 128, 64),
            warp_shape=(48, 32, 64),
            use_stream_k=False,
            num_sms=current_device.sm_count,
            num_stages=4,
            num_ctas_per_sm=3,
        )

    @classmethod
    def get_base_config(
        cls,
        a_dtype: dtypes.DataType,
        b_dtype: dtypes.DataType,
        group_size: int,
        use_f16_accum: bool,
        use_fused_e8m0_scale: bool,
        gemm_type: GemmType,
        shape_k: int,
    ):
        is_moe = gemm_type != GemmType.DENSE
        if a_dtype.num_bits == 16:
            return {
                "block_shape": (64, 256, 512 // a_dtype.num_bits),
                "warp_shape": (64, 64, 512 // a_dtype.num_bits),
                "num_ctas_per_sm": 2,
            }
        elif use_fused_e8m0_scale and not is_moe:
            return {
                "block_shape": (128, 128, 1024 // a_dtype.num_bits),
                "warp_shape": (128, 32, 1024 // a_dtype.num_bits),
                "num_ctas_per_sm": 2,
            }
        elif use_fused_e8m0_scale and is_moe:
            return {
                "block_shape": (64, 128, 1024 // a_dtype.num_bits),
                "warp_shape": (64, 32, 1024 // a_dtype.num_bits),
                "num_ctas_per_sm": 3,
            }
        elif group_size == 0 and not is_moe:
            return {
                "block_shape": (64, 256, 512 // a_dtype.num_bits),
                "warp_shape": (64, 64, 512 // a_dtype.num_bits),
                "num_ctas_per_sm": 2,
            }
        elif group_size == 0 and is_moe:
            return {
                "block_shape": (64, 128, 512 // a_dtype.num_bits),
                "warp_shape": (64, 32, 512 // a_dtype.num_bits),
                "num_ctas_per_sm": 3,
            }
        elif group_size >= 128 and shape_k > 512:
            return {
                "block_shape": (64, 128, 1024 // a_dtype.num_bits),
                "warp_shape": (64, 16, 1024 // a_dtype.num_bits),
                "num_ctas_per_sm": 2,
            }
        else:
            return {
                "block_shape": (64, 128, 512 // a_dtype.num_bits),
                "warp_shape": (64, 32, 512 // a_dtype.num_bits),
                "num_ctas_per_sm": 3 if is_moe else 2,
            }

    @classmethod
    def _select_config(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        gemm_type: GemmType = GemmType.DENSE,
        use_m_major_input_scale: bool = False,
    ):
        shape_m = cls.get_shape_m_sample(layer_config, shape_m)
        specialized_config = get_sm90_specialized_config(
            layer_config,
            shape_m,
            gemm_type,
            use_f16_accum,
            use_batch_invariant,
            is_h20=True,
            use_m_major_input_scale=use_m_major_input_scale,
            expert_probability_cv=cls.expert_probability_cv,
        )
        if specialized_config is not None:
            return specialized_config
        group_size = layer_config.input_scale_group_size or layer_config.weight_scale_group_size
        is_moe = gemm_type != GemmType.DENSE
        a_dtype = layer_config.a_dtype
        config = cls.get_base_config(
            a_dtype,
            layer_config.b_dtype,
            group_size,
            use_f16_accum,
            layer_config.use_fused_e8m0_scale,
            gemm_type,
            layer_config.shape_k,
        )
        block_shape_m, block_shape_n, block_shape_k = config["block_shape"]
        num_ctas_per_sm = config.get("num_ctas_per_sm", 1)
        warp_shape_m, warp_shape_n, warp_shape_k = config["warp_shape"]
        num_stages = 3
        min_warp_shape_n = 32 if a_dtype.num_bits == 16 else 16
        while layer_config.shape_n % block_shape_n:
            block_shape_n //= 2
            warp_shape_n = min(warp_shape_n, block_shape_n // 4)
        assert warp_shape_n >= min_warp_shape_n

        if not layer_config.num_experts:
            if shape_m <= block_shape_m:
                block_shape_m = round_up(shape_m, 8)
            else:
                blocks = [math.ceil(shape_m / ((i + 1) * 8)) for i in range(block_shape_m // 8)]
                block_shape_m = np.argmin(blocks).item() * 8 + 8
            if layer_config.a_dtype == dtypes.int8 and block_shape_m > 32 and block_shape_m % 16 != 0:
                block_shape_m = round_up(block_shape_m, 16)
        else:
            block_shape_m = select_sm90_block_m(
                layer_config, shape_m, block_shape_m, gemm_type, cls.expert_probability_cv
            )
            is_short_k_moe = layer_config.shape_k <= 512
            is_non_mxfp4_a16_moe = a_dtype.num_bits == 16 and layer_config.bs_dtype != dtypes.float8e8m0
            if is_moe and (is_short_k_moe or is_non_mxfp4_a16_moe):
                block_shape_m = min(block_shape_m, 32)
            if gemm_type == GemmType.GROUPED_MASKED:
                max_masked_m = round_up(max(1, math.ceil(shape_m / layer_config.num_experts)), 8)
                if a_dtype == dtypes.int8 and max_masked_m > 32 and max_masked_m % 16 != 0:
                    max_masked_m = round_up(max_masked_m, 16)
                block_shape_m = min(block_shape_m, max_masked_m)

        warp_shape_m = block_shape_m
        num_blocks_n = layer_config.shape_n // block_shape_n
        num_blocks_m = cls.estimate_num_blocks_m(layer_config, shape_m, block_shape_m, gemm_type)

        num_sms = current_device.sm_count
        max_num_stages = 4
        use_stream_k = layer_config.shape_k > 1024 and not use_batch_invariant
        max_small_a8_m = 24 if layer_config.is_block_weight_scale else 16
        has_a8_stream_k_work = (
            layer_config.shape_n // 128 * (layer_config.shape_k // 128) >= num_sms * 2 * max_num_stages
        )
        has_small_a8_tile = (
            not is_moe and a_dtype.num_bits == 8 and block_shape_m <= max_small_a8_m and block_shape_n >= 128
        )
        can_stream_a8_k = layer_config.shape_k % 128 == 0 and use_stream_k and not use_f16_accum
        is_small_dense_a8 = has_small_a8_tile and can_stream_a8_k and has_a8_stream_k_work
        if is_small_dense_a8:
            block_shape_n = 128
            warp_shape_n = 32
            block_shape_k = 128
            warp_shape_k = 128
            num_blocks_n = layer_config.shape_n // block_shape_n
            num_ctas_per_sm = 3 if layer_config.use_fused_e8m0_scale else 2
        can_split_dense_k = not is_moe and a_dtype.num_bits == 16 and not use_f16_accum
        can_split_dense_k = (can_split_dense_k or is_small_dense_a8) and use_stream_k
        has_stream_k_parallelism = False
        while num_blocks_n * num_blocks_m * 2 < num_sms * num_ctas_per_sm:
            if warp_shape_n == 64:
                warp_shape_n = warp_shape_n // 2
                block_shape_n = block_shape_n // 2
                num_blocks_n = num_blocks_n * 2
                if num_ctas_per_sm == 2:
                    num_ctas_per_sm = 3
                continue
            elif num_ctas_per_sm > 1:
                if can_split_dense_k:
                    # Reserve pipeline turns per CTA before reducing residency.
                    widened_k = max(block_shape_k, 2 * warp_shape_k)
                    slice_block_k = block_shape_k if is_small_dense_a8 else widened_k
                    num_k_iters = layer_config.shape_k // slice_block_k
                    total_k_iters = num_blocks_n * num_blocks_m * num_k_iters
                    min_slice_iters = max_num_stages if is_small_dense_a8 else 3 * max_num_stages
                    if total_k_iters >= num_sms * num_ctas_per_sm * min_slice_iters:
                        has_stream_k_parallelism = True
                        break
                num_ctas_per_sm = num_ctas_per_sm - 1
                continue
            else:
                break

        num_warps_m = block_shape_m // warp_shape_m
        num_warps_n = block_shape_n // warp_shape_n
        num_warps_k = block_shape_k // warp_shape_k
        num_warps = num_warps_m * num_warps_n * num_warps_k * num_ctas_per_sm

        if num_warps == 4:
            warp_shape_k = 512 // layer_config.a_dtype.num_bits
            block_shape_k = warp_shape_k * 2

        keep_small_dense_a8_k = is_small_dense_a8 and num_ctas_per_sm > 1
        can_widen_small_m_k = not has_stream_k_parallelism and not keep_small_dense_a8_k
        if num_warps <= 8 and block_shape_m <= 32 and can_widen_small_m_k:
            if is_moe and warp_shape_n == 64:
                warp_shape_n = warp_shape_n // 2
            else:
                num_warps_k = block_shape_k // warp_shape_k
                warp_shape_k = 512 // layer_config.a_dtype.num_bits
                block_shape_k = warp_shape_k * num_warps_k * 2

        if is_moe and layer_config.shape_k <= 512 and layer_config.shape_n >= 2048 and block_shape_m <= 32:
            if block_shape_n == 256:
                warp_shape_n = 32
                block_shape_n = 128
                num_blocks_n = num_blocks_n * 2

            can_use_four_ctas = (
                layer_config.b_dtype.num_bits <= 4 or block_shape_m <= 16 or gemm_type == GemmType.INDEXED
            )
            if can_use_four_ctas and num_blocks_n * num_blocks_m >= num_sms * 4:
                num_ctas_per_sm = 4

        if warp_shape_k == block_shape_k and warp_shape_k == 512 // layer_config.a_dtype.num_bits:
            block_shape = (block_shape_m, block_shape_n, block_shape_k * 2)
            smem_size = estimate_smem_size_layer(layer_config, block_shape, gemm_type, num_stages)
            if smem_size * num_ctas_per_sm < cls.max_smem_size:
                block_shape_k = block_shape_k * 2
                warp_shape_k = warp_shape_k * 2

        for num_stages_new in range(num_stages + 1, max_num_stages + 1):
            block_shape = (block_shape_m, block_shape_n, block_shape_k)
            smem_size = estimate_smem_size_layer(layer_config, block_shape, gemm_type, num_stages_new)
            if smem_size * num_ctas_per_sm < cls.max_smem_size:
                num_stages = num_stages_new

        if not is_moe:
            block_shape_m = cls._fit_dense_block_m_to_output_grid(
                layer_config,
                shape_m,
                block_shape_m,
                block_shape_n,
                block_shape_k,
            )
            warp_shape_m = block_shape_m
            num_blocks_m = math.ceil(shape_m / block_shape_m)

        if use_stream_k and num_ctas_per_sm == 1:
            factor = min(4.5, layer_config.shape_k / (3 * block_shape_k))
            # Keep at least two stage-4 turns per Stream-K slice.
            factor = min(9, max(factor, layer_config.shape_k / (8 * block_shape_k)))
            num_sms = min(num_sms, math.ceil(num_blocks_n * num_blocks_m * factor))

        while layer_config.shape_k % block_shape_k != 0:
            warp_shape_k = 512 // layer_config.a_dtype.num_bits
            block_shape_k = block_shape_k // 2
            assert block_shape_k >= warp_shape_k

        is_long_k_group_a8 = (
            layer_config.a_dtype.num_bits == 8
            and layer_config.input_scale_group_size > 0
            and layer_config.shape_k > 512
        )
        if is_long_k_group_a8 and gemm_type != GemmType.GROUPED_MASKED and shape_m >= 6144:
            num_ctas_per_sm = min(num_ctas_per_sm, 2)

        config = {
            "block_shape": (block_shape_m, block_shape_n, block_shape_k),
            "warp_shape": (warp_shape_m, warp_shape_n, warp_shape_k),
            "use_stream_k": use_stream_k,
            "use_f16_accum": use_f16_accum,
            "num_sms": num_sms,
            "num_stages": num_stages,
            "num_ctas_per_sm": num_ctas_per_sm,
        }

        has_indexed_b_tma = (
            gemm_type == GemmType.INDEXED
            and layer_config.a_dtype.num_bits == 8
            and (shape_m >= 2048 or (layer_config.b_dtype.num_bits == 8 and shape_m >= 512))
        )
        if layer_config.shape_k <= 512 and has_indexed_b_tma and not use_batch_invariant:
            config["use_tma"] = True
            config["use_tma_a"] = False
            config["use_tma_c"] = False

        if layer_config.shape_k <= 512 and is_moe and config["num_ctas_per_sm"] > 1 and shape_m >= 24576:
            # num_sms is a launch grid factor here and may exceed the physical SM count.
            tiles_per_cta = 5
            block_m, block_n, _ = config["block_shape"]
            num_tiles = (layer_config.shape_n // block_n) * (shape_m // block_m)
            sms_target = num_tiles / (config["num_ctas_per_sm"] * tiles_per_cta)
            config["num_sms"] = max(config["num_sms"], 1 << round(math.log2(sms_target)))

        has_tma_tile = block_shape_m >= 48
        has_tma_resources = num_ctas_per_sm <= 2 and num_warps <= 8
        has_tma_pipeline = layer_config.shape_k // block_shape_k >= 24
        use_dense_tma = not is_moe and has_tma_tile and has_tma_resources and has_tma_pipeline
        if use_dense_tma:
            config["use_tma"] = True
            config["use_warp_spec"] = True
            config["num_stages"] = 3
        elif config["num_stages"] == 4 and block_shape_m <= 32:
            block_shape = (block_shape_m, block_shape_n, block_shape_k)
            smem_size = estimate_smem_size_layer(layer_config, block_shape, gemm_type, 5)
            if smem_size * num_ctas_per_sm < cls.max_smem_size and not config["use_stream_k"]:
                config["num_stages"] = 5

        if not is_moe and not use_batch_invariant and not is_small_dense_a8:
            config.update(cls._get_small_m_dense_override(layer_config, shape_m, block_shape_m) or {})
        elif is_moe and not use_batch_invariant:
            cls._tune_long_k_moe_residency(layer_config, shape_m, gemm_type, config)
            cls._tune_large_mxfp4_grouped_contiguous(layer_config, gemm_type, config)

        if use_batch_invariant:
            warp_shape_k = 512 // layer_config.a_dtype.num_bits
            block_shape_k = 512 // layer_config.a_dtype.num_bits
            config["block_shape"] = (block_shape_m, block_shape_n, block_shape_k)
            config["warp_shape"] = (warp_shape_m, warp_shape_n, warp_shape_k)
            # TODO: check if TMA / cp.async affect batch invariance
            config["use_tma"] = False
            config["use_warp_spec"] = False
            config["use_stream_k"] = False

        if layer_config.use_packed_k_layout:
            block_m, block_n, block_k = config["block_shape"]
            warp_m, warp_n, _ = config["warp_shape"]
            config["warp_shape"] = (warp_m, warp_n, 128)
            # A short reduction cannot fill the wider packed pipeline. Keep
            # one K warp there; long reductions retain the wider decode stage.
            has_short_fused_pipeline = (
                layer_config.use_fused_e8m0_scale and block_k * config["num_stages"] > layer_config.shape_k
            )
            keep_single_k_warp = use_batch_invariant or has_short_fused_pipeline
            config["block_shape"] = (block_m, block_n, 128 if keep_single_k_warp else max(block_k, 128))

        is_wna16 = a_dtype.num_bits == 16 and layer_config.b_dtype.num_bits < 16
        can_overlap_output = config.get("use_warp_spec", False) and config["block_shape"][0] >= 32
        if is_wna16 and not is_moe and can_overlap_output:
            # Keep stage addressing static during dequantization while overlapping
            # output with the next tile. Very small M tiles can spill with split waits.
            config["wgmma_split_issue_wait"] = True
            smem_size = estimate_smem_size_layer(
                layer_config,
                config["block_shape"],
                gemm_type,
                config["num_stages"],
                warp_shape=config["warp_shape"],
                smem_reuse_mode="last_stage",
                use_tma=config.get("use_tma", False),
                use_warp_spec=True,
                mma_accum_bits=16 if use_f16_accum else 32,
            )
            if smem_size * config["num_ctas_per_sm"] <= cls.max_smem_size:
                config["smem_reuse_mode"] = "last_stage"

        return config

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
        config = cls._select_config(
            layer_config, shape_m, use_f16_accum, use_batch_invariant, gemm_type, use_m_major_input_scale
        )
        is_moe_a16 = gemm_type != GemmType.DENSE and layer_config.a_dtype.num_bits == 16
        has_aligned_reduction = layer_config.shape_k >= 4096 and layer_config.shape_k % 128 == 0
        can_use_mma = is_moe_a16 and has_aligned_reduction and layer_config.shape_n % 128 == 0
        can_use_mma &= not use_f16_accum and not use_batch_invariant and not layer_config.use_packed_k_layout
        if can_use_mma and config["block_shape"][0] == 8:
            problem = TuningProblem(
                layer_config=layer_config,
                shape_m=cls.get_shape_m_sample(layer_config, shape_m),
                gemm_type=gemm_type,
                device=DeviceProfile(
                    name="sm90_h20",
                    sm_version=cls.sm_version,
                    num_sms=current_device.sm_count,
                    max_smem_size=cls.max_smem_size,
                ),
                use_m_major_input_scale=use_m_major_input_scale,
                expert_probability_cv=cls.expert_probability_cv,
            )
            selected = select_sm90_small_m_schedule(problem, config, is_h20=True)
            config = selected.to_config() if isinstance(selected, TuningDecision) else selected
        is_dense_a16 = gemm_type == GemmType.DENSE and layer_config.a_dtype.num_bits == 16
        can_tune_transfers = is_dense_a16 and layer_config.shape_k >= 4096
        can_tune_transfers &= not use_batch_invariant and not use_f16_accum
        if can_tune_transfers:
            block_shape = config["block_shape"]
            warp_m, warp_n, warp_k = config["warp_shape"]
            num_ctas = config.get("num_ctas_per_sm", 1)
            num_k_warps = block_shape[2] // warp_k
            num_math_warps = math.prod(block_shape) // math.prod(config["warp_shape"])
            accumulator_registers = warp_m * warp_n // 32
            resident_math_warps = num_math_warps * num_ctas
            if num_k_warps >= 4:
                config = config | {"use_tma": True, "use_warp_spec": True}
            elif num_k_warps > 1 and accumulator_registers > 32:
                config = config | {"use_tma": resident_math_warps >= 16, "use_warp_spec": False}
            elif num_math_warps == 4 and accumulator_registers <= 64:
                config = config | {"use_tma": True}
                if accumulator_registers < 64:
                    config = config | {"use_warp_spec": True}
        config = fit_sm90_tile(
            layer_config,
            config,
            use_f16_accum,
            gemm_type=gemm_type,
            use_m_major_input_scale=use_m_major_input_scale,
        )
        return {key: value.value if isinstance(value, Enum) else value for key, value in config.items()}
