import math

from humming import dtypes
from humming.config import GemmType, LayerConfig
from humming.device import current_device
from humming.tune.base import DeviceHeuristics
from humming.utils.math import ceil_div
from humming.utils.smem import estimate_smem_size_layer


class Sm80Heuristics(DeviceHeuristics):
    max_smem_size: int = 163 * 1024
    sm_version: int = 80
    b16_allowed_dtypes: list[dtypes.DataType] = [dtypes.float16, dtypes.bfloat16]
    b8_allowed_dtypes: list[dtypes.DataType] = [dtypes.int8]
    b4_allowed_dtypes: list[dtypes.DataType] = [dtypes.int4]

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
        has_raw_weight = a_dtype.num_bits == b_dtype.num_bits
        if a_dtype.num_bits == 16 or group_size == 0 and has_raw_weight:
            if use_f16_accum:
                return {
                    "block_shape": (128, 256, 1024 // a_dtype.num_bits),
                    "warp_shape": (128, 64, 512 // a_dtype.num_bits),
                }
            else:
                return {
                    "block_shape": (128, 256, 1024 // a_dtype.num_bits),
                    "warp_shape": (64, 64, 1024 // a_dtype.num_bits),
                }
        elif group_size == 0:
            return {
                "block_shape": (128, 256, 1024 // a_dtype.num_bits),
                "warp_shape": (128, 32, 1024 // a_dtype.num_bits),
            }
        elif group_size > 0:
            return {
                "block_shape": (64, 128, 1024 // a_dtype.num_bits),
                "warp_shape": (64, 32, 1024 // a_dtype.num_bits),
                "num_ctas_per_sm": 2,
            }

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
        config = super().get_config(
            layer_config,
            shape_m,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            gemm_type=gemm_type,
            use_m_major_input_scale=use_m_major_input_scale,
        )
        if cls._should_use_decode_tile(layer_config, shape_m, use_f16_accum, use_batch_invariant, gemm_type):
            config = cls._get_decode_tile_config(config, layer_config, shape_m)
        elif cls._should_optimize_moe_tile(
            layer_config, config, use_f16_accum, use_batch_invariant, gemm_type
        ):
            config = cls._get_moe_tile_config(config, layer_config, shape_m, gemm_type)

        tokens_per_expert = shape_m / (layer_config.num_experts or 1)
        block_m = config["block_shape"][0]
        config["evict_weights_first"] = tokens_per_expert <= block_m
        if gemm_type != GemmType.DENSE:
            config["evict_weights_first"] = tokens_per_expert <= block_m * 0.5 <= 8
        return config

    @classmethod
    def _should_use_decode_tile(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        use_f16_accum: bool,
        use_batch_invariant: bool,
        gemm_type: GemmType,
    ) -> bool:
        group_size = layer_config.input_scale_group_size or layer_config.weight_scale_group_size
        shape_k = layer_config.shape_k
        is_dense_w4a16 = gemm_type == GemmType.DENSE and layer_config.a_dtype.num_bits == 16
        is_dense_w4a16 &= layer_config.b_dtype.num_bits == 4 and group_size == 128
        is_decode_size = (shape_m <= 16 and shape_k <= 5120) or (shape_m <= 32 and shape_k <= 4096)
        is_tile_aligned = layer_config.shape_n % 64 == 0 and shape_k % 128 == 0
        uses_default_math = not use_f16_accum and not use_batch_invariant
        is_sm80 = cls.sm_version == 80
        return is_sm80 and is_dense_w4a16 and is_decode_size and is_tile_aligned and uses_default_math

    @classmethod
    def _get_decode_tile_config(cls, config: dict, layer_config: LayerConfig, shape_m: int) -> dict:
        """Give each CTA one whole output tile for decode-size W4A16 GEMMs.

        Stream-K splits a tile's K range across CTAs, and every split adds a
        pipeline refill and a global-memory reduction: about 5 us on A100,
        while the weights of a 4096x4096 layer stream in about 6 us. A
        data-parallel grid of one wave is faster even when some SMs idle.
        Layers with K > 5120 keep Stream-K: their tiles are long enough to
        hide the reduction, and the data-parallel grid lost there.
        """
        num_sms = current_device.sm_count
        num_ctas_per_sm = 2
        max_num_tiles = num_sms * num_ctas_per_sm
        # At M <= 8 a tile is cheap, so fill every SM; at larger M a 128-column
        # tile pays off once it covers 55% of the SMs (56 tiles lost at N=7168).
        min_num_tiles = num_sms if shape_m <= 8 else math.ceil(0.55 * num_sms)

        shape_n = layer_config.shape_n
        one_wave_block_n = [
            block_n for block_n in (128, 64) if shape_n % block_n == 0 and shape_n // block_n <= max_num_tiles
        ]
        filling_block_n = [block_n for block_n in one_wave_block_n if shape_n // block_n >= min_num_tiles]
        if filling_block_n:
            block_n = filling_block_n[0]
        elif one_wave_block_n and shape_m <= 16:
            # Up to M = 16 a 64-column grid wins even when it fills under half the SMs.
            block_n = one_wave_block_n[-1]
        else:
            return config

        block_m = 8 if shape_m <= 8 else 16 if shape_m <= 16 else 32
        warp_n = 64
        block_k = 128
        warp_k = block_k * (block_n // warp_n) // 4
        block_shape = (block_m, block_n, block_k)
        warp_shape = (block_m, warp_n, warp_k)
        num_stages = 6 if block_n == 64 else 4

        smem_size = estimate_smem_size_layer(
            layer_config,
            block_shape,
            GemmType.DENSE,
            num_stages,
            warp_shape=warp_shape,
            output_chunk_rows=config.get("output_chunk_rows", 0),
        )
        if smem_size * num_ctas_per_sm > cls.max_smem_size:
            return config

        config = dict(config)
        config.update(
            block_shape=block_shape,
            warp_shape=warp_shape,
            use_stream_k=False,
            num_stages=num_stages,
            num_ctas_per_sm=num_ctas_per_sm,
            num_sms=ceil_div(shape_n // block_n, num_ctas_per_sm),
        )
        return config

    @classmethod
    def _should_optimize_moe_tile(
        cls,
        layer_config: LayerConfig,
        config: dict,
        use_f16_accum: bool,
        use_batch_invariant: bool,
        gemm_type: GemmType,
    ) -> bool:
        if cls.sm_version != 80 or gemm_type == GemmType.DENSE:
            return False
        if use_f16_accum or use_batch_invariant:
            return False
        if layer_config.a_dtype.num_bits != 16 or layer_config.b_dtype.num_bits >= 16:
            return False
        block_m, block_n, block_k = config["block_shape"]
        if block_m > 64 or layer_config.shape_k % 64 != 0:
            return False
        if block_n == 64 and block_k > 64:
            return False
        if layer_config.shape_k > 4096 and (block_m == 8 or block_k >= 128):
            return False
        return block_n in (64, 128, 256)

    @classmethod
    def _get_moe_tile_config(
        cls,
        config: dict,
        layer_config: LayerConfig,
        shape_m: int,
        gemm_type: GemmType,
    ) -> dict:
        """Prefer 2-CTA/SM 4-warp tiles and data-parallel grids for SM80 A16 MoE.

        On A100 (SM80), halving 256-column 1-CTA tiles to 128-column 2-CTA
        tiles keeps 8 warps/SM while halving accumulator register pressure and
        doubling expert tile granularity. For 64-column shapes (N % 128 != 0,
        block_k <= 64), splitting warps along N avoids 2-warp CTAs. When
        K <= 4096, disabling Stream-K removes SM80 BF16 spinlock reduction
        overhead across multi-wave expert grids.
        """
        block_m, block_n, block_k = config["block_shape"]
        use_stream_k = False if layer_config.shape_k <= 4096 else config["use_stream_k"]

        # At block_m == 8 with 256-col tiles: preserve already-2-CTA 1-wave
        # decode tiles and 8-bit 256-col tiles (only drop Stream-K when K<=4096).
        if (
            block_m == 8
            and block_n == 256
            and (config["num_ctas_per_sm"] >= 2 or layer_config.b_dtype.num_bits >= 8)
        ):
            if use_stream_k == config["use_stream_k"]:
                return config
            updated = dict(config)
            num_blocks_n = layer_config.shape_n // block_n
            max_blocks_m = min(shape_m, math.ceil(shape_m / block_m) + layer_config.num_experts - 1)
            num_sms = min(
                current_device.sm_count,
                ceil_div(num_blocks_n * max_blocks_m, config["num_ctas_per_sm"]),
            )
            updated.update(use_stream_k=use_stream_k, num_sms=num_sms)
            return updated

        target_block_n = min(block_n, 128)
        if layer_config.shape_n % target_block_n != 0:
            return config

        num_ctas_per_sm = 2
        output_chunk_rows = config.get("output_chunk_rows", 0)
        candidates: list[tuple[tuple[int, int, int], tuple[int, int, int], int]] = []
        if target_block_n == 128:
            if block_m == 8:
                if layer_config.b_dtype.num_bits <= 4 and layer_config.shape_k % 128 == 0:
                    candidates.append(((8, 128, 128), (8, 64, 64), 4))
                candidates.append(((8, 128, 64), (8, 64, 32), 5))
            else:
                max_stages = 4 if block_m == 64 else 5
                candidates.append(((block_m, 128, 64), (block_m, 32, 64), max_stages))
        else:
            if block_m <= 32:
                candidates.append(((block_m, 64, 64), (block_m, 32, 32), 5))
            else:
                candidates.append(((64, 64, 64), (32, 64, 32), 4))

        chosen = None
        for block_shape, warp_shape, max_stages in candidates:
            for num_stages in range(max_stages, 1, -1):
                smem_size = estimate_smem_size_layer(
                    layer_config,
                    block_shape,
                    gemm_type,
                    num_stages,
                    warp_shape=warp_shape,
                    output_chunk_rows=output_chunk_rows,
                )
                if smem_size * num_ctas_per_sm <= cls.max_smem_size:
                    chosen = (block_shape, warp_shape, num_stages)
                    break
            if chosen is not None:
                break

        if chosen is None:
            return config

        block_shape, warp_shape, num_stages = chosen
        num_sms = current_device.sm_count
        if not use_stream_k:
            num_blocks_n = layer_config.shape_n // block_shape[1]
            max_blocks_m = min(shape_m, math.ceil(shape_m / block_shape[0]) + layer_config.num_experts - 1)
            num_sms = min(num_sms, ceil_div(num_blocks_n * max_blocks_m, num_ctas_per_sm))

        updated = dict(config)
        updated.update(
            block_shape=block_shape,
            warp_shape=warp_shape,
            use_stream_k=use_stream_k,
            num_stages=num_stages,
            num_ctas_per_sm=num_ctas_per_sm,
            num_sms=num_sms,
        )
        return updated


class Sm86Heuristics(DeviceHeuristics):
    max_smem_size: int = 99 * 1024
    sm_version: int = 86
    b16_allowed_dtypes: list[dtypes.DataType] = [dtypes.float16, dtypes.bfloat16]
    b8_allowed_dtypes: list[dtypes.DataType] = [dtypes.int8]
    b4_allowed_dtypes: list[dtypes.DataType] = [dtypes.int4]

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
        if a_dtype.num_bits == 16 and use_f16_accum:
            num_stages = 3 if b_dtype.num_bits < 8 else 2
            return {
                "block_shape": (128, 256, 64),
                "warp_shape": (64, 64, 64),
                "num_stages": num_stages,
            }
        elif a_dtype.num_bits == 16 and not use_f16_accum:
            num_stages = 3 if b_dtype.num_bits < 8 else 2
            return {
                "block_shape": (128, 256, 64),
                "warp_shape": (64, 64, 64),
                "num_stages": num_stages,
            }
        elif use_fused_e8m0_scale:
            return {
                "block_shape": (128, 128, 512 // a_dtype.num_bits),
                "warp_shape": (128, 32, 512 // a_dtype.num_bits),
                "num_stages": 2,
                "num_warps_per_sm": 2,
            }
        elif group_size == 0 and a_dtype.num_bits == b_dtype.num_bits:
            return {
                "block_shape": (128, 256, 512 // a_dtype.num_bits),
                "warp_shape": (64, 64, 512 // a_dtype.num_bits),
                "num_stages": 2,
            }
        elif group_size == 0:
            return {
                "block_shape": (128, 256, 1024 // a_dtype.num_bits),
                "warp_shape": (128, 32, 1024 // a_dtype.num_bits),
                "num_stages": 2,
            }
        else:
            return {
                "block_shape": (64, 256, 1024 // a_dtype.num_bits),
                "warp_shape": (64, 32, 1024 // a_dtype.num_bits),
                "num_stages": 2,
            }


class Sm87Heuristics(Sm80Heuristics):
    sm_version: int = 87


class Sm89Heuristics(Sm86Heuristics):
    sm_version: int = 89
    b8_allowed_dtypes: list[dtypes.DataType] = [dtypes.int8, dtypes.float8e4m3, dtypes.float8e5m2]
