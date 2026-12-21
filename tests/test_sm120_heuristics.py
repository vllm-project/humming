import json

import pytest

from humming import dtypes
from humming.config import GemmType, LayerConfig, MmaType
from humming.config.mma import get_register_budget_error
from humming.device import DeviceInfo
from humming.testing.tuning import create_tuning_config
from humming.tune.sm100 import Sm100MmaHeuristics
from humming.tune.sm120 import Sm120Heuristics
from humming.tune.sm121 import Sm121Heuristics
from humming.utils.smem import estimate_smem_size_layer


@pytest.fixture(autouse=True)
def _mock_sm120_device(monkeypatch):
    tensorcore_tops = {
        "float16": 419.0,
        "bfloat16": 419.0,
        "int8": 838.0,
        "int4": 1676.0,
        "float8e4m3": 838.0,
        "float8e5m2": 838.0,
        "float4e2m1": 1676.0,
    }
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 170))
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: 120))
    monkeypatch.setattr(DeviceInfo, "max_registers_per_sm", property(lambda self: 65536))
    monkeypatch.setattr(DeviceInfo, "memory_bandwidth_gbps", property(lambda self: 1792.0))
    monkeypatch.setattr(DeviceInfo, "is_ppu", property(lambda self: False))
    monkeypatch.setattr(DeviceInfo, "l2_cache_size", property(lambda self: 96 * 1024 * 1024))
    monkeypatch.setattr(DeviceInfo, "tensorcore_tops", property(lambda self: tensorcore_tops))


@pytest.mark.parametrize(
    ("shape_n", "shape_k", "a_dtype", "scale_dtype", "group_size", "use_batch_invariant", "extra"),
    [
        # Dense M-tile grid fit (previously picked block_m=208 with 1 M-warp at M=1872).
        (
            1280,
            4352,
            dtypes.float8e4m3,
            dtypes.float8e8m0,
            32,
            False,
            dict(pad_shape_n=128, pad_shape_k=32, has_bias=True),
        ),
        (1536, 4096, dtypes.float4e2m1, dtypes.float8e8m0, 32, False, {}),
        (2048, 2048, dtypes.float4e2m1, dtypes.float8e4m3, 16, False, {}),
        # Short-K _rebalance_dense_warps (previously collapsed 2 M-warps to warp_m=192).
        (4096, 128, dtypes.float8e4m3, dtypes.float8e8m0, 32, False, {}),
        (4096, 256, dtypes.float4e2m1, dtypes.float8e8m0, 32, False, {}),
        # Software group-scaled FP8 (1.5x accumulator multiplier; block_m=144 exceeded budget).
        (1280, 4352, dtypes.float8e4m3, dtypes.float32, 128, True, {}),
    ],
    ids=["mxfp8_m_fit", "mxfp4_m_fit", "nvfp4_m_fit", "mxfp8_short_k", "mxfp4_short_k", "fp8_group_bi"],
)
def test_sm120_dense_configs_respect_register_budget(
    shape_n, shape_k, a_dtype, scale_dtype, group_size, use_batch_invariant, extra
):
    layer_config = LayerConfig(
        sm_version=120,
        shape_n=shape_n,
        shape_k=shape_k,
        a_dtype=a_dtype,
        b_dtype=a_dtype,
        c_dtype=dtypes.bfloat16,
        bs_dtype=scale_dtype,
        as_dtype=scale_dtype,
        input_scale_group_size=group_size,
        weight_scale_group_size=group_size,
        **extra,
    )
    configs = Sm120Heuristics.get_configs(
        layer_config, gemm_type=GemmType.DENSE, use_batch_invariant=use_batch_invariant
    )
    for lo, hi, cfg in configs:
        err = get_register_budget_error(
            layer_config, create_tuning_config(cfg), use_f16_accum=cfg.get("use_f16_accum", False)
        )
        assert err is None, f"M in [{lo}, {hi}] {cfg['block_shape']}/{cfg['warp_shape']}: {err}"


def test_sm100_mma_long_k_warp_refit_respects_register_budget(monkeypatch):
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 148))
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: 100))
    layer_config = LayerConfig(
        sm_version=100,
        shape_n=64,
        shape_k=4224,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
    )
    cfg = Sm100MmaHeuristics.get_config(layer_config, shape_m=4144, gemm_type=GemmType.DENSE)
    assert (
        get_register_budget_error(layer_config, create_tuning_config(cfg | {"mma_type": MmaType.MMA})) is None
    )


def _make_blockscale_layer_config(
    shape_n: int,
    shape_k: int,
    a_dtype=dtypes.float4e2m1,
    b_dtype=dtypes.float4e2m1,
    scale_dtype=dtypes.float8e4m3,
    group_size: int = 16,
    sm_version: int = 120,
) -> LayerConfig:
    return LayerConfig(
        sm_version=sm_version,
        shape_n=shape_n,
        shape_k=shape_k,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        c_dtype=dtypes.bfloat16,
        as_dtype=scale_dtype,
        bs_dtype=scale_dtype,
        input_scale_group_size=group_size,
        weight_scale_group_size=group_size,
    )


def test_sm120_blockscale_dense_largeM_scales_with_sms(monkeypatch):
    lc_square = _make_blockscale_layer_config(4096, 4096)

    # On a 188-SM GPU, M=256 has only 32 128x256 tiles (< half a wave) so it
    # uses 128x128 with Stream-K; M=4096 has 512 tiles (90.8% wave util) so it
    # switches to 128x256 data-parallel with L2 rasterization.
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 188))
    monkeypatch.setattr(DeviceInfo, "l2_cache_size", property(lambda self: 128 * 1024 * 1024))

    cfg_m256 = Sm120Heuristics.get_config(lc_square, shape_m=256, gemm_type=GemmType.DENSE)
    assert cfg_m256["block_shape"] == (128, 128, 128)
    assert cfg_m256["warp_shape"] == (64, 32, 128)
    assert cfg_m256["use_stream_k"] is True
    assert cfg_m256["num_stages"] >= 4

    cfg_m4096 = Sm120Heuristics.get_config(lc_square, shape_m=4096, gemm_type=GemmType.DENSE)
    assert cfg_m4096["block_shape"] == (128, 256, 128)
    assert cfg_m4096["warp_shape"] == (64, 64, 128)
    assert cfg_m4096["use_warp_spec"] is False
    assert cfg_m4096["num_stages"] == 3
    assert cfg_m4096["use_stream_k"] is False
    assert "raster_group_m" not in cfg_m4096

    # 5120x5120 M=512 has 160 128x128 tiles on 188 SMs (85.1% single-wave util) -> no Stream-K.
    lc_5120 = _make_blockscale_layer_config(5120, 5120)
    cfg_5120_m512 = Sm120Heuristics.get_config(lc_5120, shape_m=512, gemm_type=GemmType.DENSE)
    assert cfg_5120_m512["block_shape"] == (128, 128, 128)
    assert cfg_5120_m512["use_stream_k"] is False

    # L2-heavy weights at M=512: 128x256 has 79.4% wave util on 188 SMs, while
    # 128x128 has 95.3% wave util without Stream-K so L2 rasterization stays active.
    lc_heavy = _make_blockscale_layer_config(28672, 8192)
    cfg_heavy = Sm120Heuristics.get_config(lc_heavy, shape_m=512, gemm_type=GemmType.DENSE)
    assert cfg_heavy["block_shape"] == (128, 128, 128)
    assert cfg_heavy["use_stream_k"] is False
    assert "raster_group_m" not in cfg_heavy

    # On a 34-SM GPU, M=256 already fills a wave with 128x256 (32/34 = 94.1%).
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 34))
    monkeypatch.setattr(DeviceInfo, "l2_cache_size", property(lambda self: 32 * 1024 * 1024))

    cfg_small_gpu = Sm120Heuristics.get_config(lc_square, shape_m=256, gemm_type=GemmType.DENSE)
    assert cfg_small_gpu["block_shape"] == (128, 256, 128)
    assert cfg_small_gpu["warp_shape"] == (64, 64, 128)
    assert cfg_small_gpu["use_warp_spec"] is False
    assert cfg_small_gpu["use_stream_k"] is False
    assert "raster_group_m" not in cfg_small_gpu

    # N % 256 != 0 (but % 128 == 0) falls back to 256x128 with square 64x64 warps.
    lc_odd_n = _make_blockscale_layer_config(1408, 4096)
    cfg_odd_n = Sm120Heuristics.get_config(lc_odd_n, shape_m=1024, gemm_type=GemmType.DENSE)
    assert cfg_odd_n["block_shape"] == (256, 128, 128)
    assert cfg_odd_n["warp_shape"] == (64, 64, 128)
    assert cfg_odd_n["use_warp_spec"] is False
    assert cfg_odd_n["num_stages"] == 3


def test_sm120_blockscale_dense_mx_families(monkeypatch):
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 188))

    # MXFP4 (group_size=32, e8m0 scales) shares the native FP4 prefill schedule.
    lc_mxfp4 = _make_blockscale_layer_config(
        4096, 4096, dtypes.float4e2m1, dtypes.float4e2m1, dtypes.float8e8m0, 32
    )
    cfg_mxfp4 = Sm120Heuristics.get_config(lc_mxfp4, shape_m=4096, gemm_type=GemmType.DENSE)
    assert cfg_mxfp4["block_shape"] == (128, 256, 128)
    assert cfg_mxfp4["warp_shape"] == (64, 64, 128)
    assert cfg_mxfp4["use_warp_spec"] is False
    assert cfg_mxfp4["num_stages"] == 3
    assert cfg_mxfp4["use_stream_k"] is False

    # A8 MXMMA (MXFP8, MXFP4xMXFP8, MXFP6xMXFP8) uses 5-stage 128x128x64 for mid-M /
    # sparse grids and 112x256x64 without Stream-K at large M.
    for b_dtype in (dtypes.float8e4m3, dtypes.float4e2m1, dtypes.float6e2m3):
        lc_a8 = _make_blockscale_layer_config(17408, 5120, dtypes.float8e4m3, b_dtype, dtypes.float8e8m0, 32)
        cfg_mid = Sm120Heuristics.get_config(lc_a8, shape_m=512, gemm_type=GemmType.DENSE)
        assert cfg_mid["block_shape"] == (128, 128, 64)
        assert cfg_mid["warp_shape"] == (64, 32, 64)
        assert cfg_mid["num_stages"] == 5
        assert cfg_mid["use_stream_k"] is False
        assert "raster_group_m" not in cfg_mid

        cfg_large = Sm120Heuristics.get_config(lc_a8, shape_m=4096, gemm_type=GemmType.DENSE)
        assert cfg_large["block_shape"] == (112, 256, 64)
        assert cfg_large["use_stream_k"] is False
        assert "raster_group_m" not in cfg_large
        assert get_register_budget_error(lc_a8, create_tuning_config(cfg_large)) is None


@pytest.mark.parametrize("use_m_major_input_scale", [False, True])
@pytest.mark.parametrize("sm_count", [34, 188])
@pytest.mark.parametrize(
    ("a_dtype", "b_dtype", "scale_dtype", "group_size"),
    [
        (dtypes.float4e2m1, dtypes.float4e2m1, dtypes.float8e4m3, 16),
        (dtypes.float4e2m1, dtypes.float4e2m1, dtypes.float8e8m0, 32),
        (dtypes.float8e4m3, dtypes.float8e4m3, dtypes.float8e8m0, 32),
        (dtypes.float8e4m3, dtypes.float4e2m1, dtypes.float8e8m0, 32),
        (dtypes.float8e4m3, dtypes.float6e2m3, dtypes.float8e8m0, 32),
    ],
    ids=["nvfp4", "mxfp4", "mxfp8", "w4a8_mx", "w6a8_mx"],
)
@pytest.mark.parametrize(("shape_n", "shape_k"), [(4096, 4096), (1408, 4096), (17408, 5120)])
def test_sm120_blockscale_dense_configs_fit_resource_budgets(
    monkeypatch,
    shape_n,
    shape_k,
    a_dtype,
    b_dtype,
    scale_dtype,
    group_size,
    sm_count,
    use_m_major_input_scale,
):
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: sm_count))
    lc = _make_blockscale_layer_config(shape_n, shape_k, a_dtype, b_dtype, scale_dtype, group_size)
    configs = Sm120Heuristics.get_configs(
        lc, gemm_type=GemmType.DENSE, use_m_major_input_scale=use_m_major_input_scale
    )
    unique_configs = {json.dumps(cfg, sort_keys=True) for _, _, cfg in configs}
    assert len(unique_configs) <= 16
    for lo, hi, cfg in configs:
        err = get_register_budget_error(
            lc, create_tuning_config(cfg), use_f16_accum=cfg.get("use_f16_accum", False)
        )
        assert err is None, f"M in [{lo}, {hi}] {cfg['block_shape']}/{cfg['warp_shape']}: {err}"
        smem = estimate_smem_size_layer(
            lc,
            cfg["block_shape"],
            GemmType.DENSE,
            cfg["num_stages"],
            mma_type=MmaType.MXMMA,
            warp_shape=cfg["warp_shape"],
            smem_reuse_mode=cfg.get("smem_reuse_mode", "all_stages"),
            use_tma=cfg.get("use_tma", False),
            use_warp_spec=cfg.get("use_warp_spec", False),
            use_tma_c=cfg.get("use_tma_c", cfg.get("use_tma", False)),
            raster_group_m=cfg.get("raster_group_m", 1),
            use_m_major_input_scale=use_m_major_input_scale,
            output_chunk_rows=cfg.get("output_chunk_rows", 0),
        )
        assert smem <= Sm120Heuristics.max_smem_size
        if hi >= 128:
            assert smem * cfg.get("num_ctas_per_sm", 1) <= Sm120Heuristics.max_smem_size


def test_sm120_blockscale_dense_exclusions(monkeypatch):
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 188))

    # Short K (<= 1024) preserves existing non-override behavior.
    lc_short_k = _make_blockscale_layer_config(4096, 512)
    cfg_short_k = Sm120Heuristics.get_config(lc_short_k, shape_m=128, gemm_type=GemmType.DENSE)
    assert cfg_short_k["block_shape"][1] == 64

    # Batch-invariant mode and FP16 accumulation are excluded.
    lc_square = _make_blockscale_layer_config(4096, 4096)
    cfg_bi = Sm120Heuristics.get_config(
        lc_square, shape_m=4096, gemm_type=GemmType.DENSE, use_batch_invariant=True
    )
    assert cfg_bi["use_stream_k"] is False
    assert cfg_bi["block_shape"] != (128, 256, 128)

    cfg_f16 = Sm120Heuristics.get_config(
        lc_square, shape_m=4096, gemm_type=GemmType.DENSE, use_f16_accum=True
    )
    assert cfg_f16["block_shape"] != (128, 256, 128)

    # SM121 skips M < 512 (memory-bound on unified memory) and enables the override for M >= 512.
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: 121))
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 48))
    lc_sm121 = _make_blockscale_layer_config(4096, 4096, sm_version=121)
    cfg_sm121_m256 = Sm121Heuristics.get_config(lc_sm121, shape_m=256, gemm_type=GemmType.DENSE)
    assert cfg_sm121_m256["block_shape"] == (256, 128, 128)
    cfg_sm121_m4096 = Sm121Heuristics.get_config(lc_sm121, shape_m=4096, gemm_type=GemmType.DENSE)
    assert cfg_sm121_m4096["block_shape"] == (128, 256, 128)
    assert cfg_sm121_m4096["warp_shape"] == (64, 64, 128)
    assert cfg_sm121_m4096["use_warp_spec"] is False
    assert cfg_sm121_m4096["num_stages"] == 3
    assert cfg_sm121_m4096["use_stream_k"] is False


def test_raster_group_m_for_config_counts_block_scales(monkeypatch):
    from humming.tune.raster import raster_group_m_for_config

    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 188))
    monkeypatch.setattr(DeviceInfo, "l2_cache_size", property(lambda self: 128 * 1024 * 1024))
    # 34816x5120 NVFP4 has 89.1 MB raw weights (<= 0.7 * 128 MB = 89.6 MB), but
    # 100.3 MB including FP8 group-16 scales (> 89.6 MB), so L2 rasterization activates.
    lc = _make_blockscale_layer_config(34816, 5120)
    assert raster_group_m_for_config(lc, (128, 256, 128)) > 1
