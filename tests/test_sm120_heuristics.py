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
    assert len(unique_configs) <= 24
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


def test_sm120_blockscale_dense_boundaries(monkeypatch):
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 188))

    # Batch-invariant mode must keep Stream-K disabled.
    lc_square = _make_blockscale_layer_config(4096, 4096)
    cfg_bi = Sm120Heuristics.get_config(
        lc_square, shape_m=4096, gemm_type=GemmType.DENSE, use_batch_invariant=True
    )
    assert cfg_bi["use_stream_k"] is False

    # SM121 skips M < 512 (memory-bound on unified memory) and activates for M >= 512.
    gb10_tops = {
        "float16": 75.0,
        "bfloat16": 75.0,
        "int8": 150.0,
        "int4": 300.0,
        "float8e4m3": 150.0,
        "float8e5m2": 150.0,
        "float4e2m1": 300.0,
    }
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: 121))
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 48))
    monkeypatch.setattr(DeviceInfo, "memory_bandwidth_gbps", property(lambda self: 273.0))
    monkeypatch.setattr(DeviceInfo, "l2_cache_size", property(lambda self: 24 * 1024 * 1024))
    monkeypatch.setattr(DeviceInfo, "tensorcore_tops", property(lambda self: gb10_tops))
    lc_sm121 = _make_blockscale_layer_config(4096, 4096, sm_version=121)
    cfg_sm121_m256 = Sm121Heuristics.get_config(lc_sm121, shape_m=256, gemm_type=GemmType.DENSE)
    cfg_sm121_m4096 = Sm121Heuristics.get_config(lc_sm121, shape_m=4096, gemm_type=GemmType.DENSE)
    assert cfg_sm121_m256["num_stages"] == 2
    assert cfg_sm121_m4096["num_stages"] >= 3
    assert cfg_sm121_m4096["use_warp_spec"] is False

    # Narrow odd-N at odd M on high-SM GPU must keep M-fitted base tile (not 256x128 with idle SMs).
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: 120))
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 188))
    monkeypatch.setattr(DeviceInfo, "memory_bandwidth_gbps", property(lambda self: 1792.0))
    lc_odd_n = _make_blockscale_layer_config(1408, 4096)
    cfg_odd_m = Sm120Heuristics.get_config(lc_odd_n, shape_m=192, gemm_type=GemmType.DENSE)
    assert cfg_odd_m["block_shape"][0] <= 192


def test_raster_group_m_for_config_counts_block_scales(monkeypatch):
    from humming.tune.raster import raster_group_m_for_config

    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 188))
    monkeypatch.setattr(DeviceInfo, "l2_cache_size", property(lambda self: 128 * 1024 * 1024))
    # 34816x5120 NVFP4 has 85.0 MiB raw weights (<= 0.7 * 128 MiB = 89.6 MiB), but
    # 95.6 MiB including FP8 group-16 scales (> 89.6 MiB), so L2 rasterization activates.
    lc = _make_blockscale_layer_config(34816, 5120)
    assert raster_group_m_for_config(lc, (128, 256, 128)) > 1
