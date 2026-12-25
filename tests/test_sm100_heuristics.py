import pytest

from humming import dtypes
from humming.config import GemmType, LayerConfig
from humming.device import DeviceInfo
from humming.tune.sm100 import Sm100Heuristics


@pytest.fixture(autouse=True)
def _blackwell_device(monkeypatch):
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 148))
    monkeypatch.setattr(DeviceInfo, "l2_cache_size", property(lambda self: 126 * 1024 * 1024))


def _mx_moe_layer(
    shape_n: int,
    shape_k: int,
    num_experts: int,
    a_dtype=dtypes.float8e4m3,
    sm_version: int = 103,
) -> LayerConfig:
    return LayerConfig(
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=num_experts,
        a_dtype=a_dtype,
        b_dtype=dtypes.float4e2m1,
        c_dtype=dtypes.bfloat16,
        as_dtype=dtypes.float8e8m0,
        bs_dtype=dtypes.float8e8m0,
        input_scale_group_size=32,
        weight_scale_group_size=32,
        sm_version=sm_version,
    )


@pytest.mark.parametrize("sm_version", [100, 103])
@pytest.mark.parametrize("a_dtype", [dtypes.float8e4m3, dtypes.float4e2m1])
@pytest.mark.parametrize("gemm_type", [GemmType.INDEXED, GemmType.GROUPED_CONTIGUOUS])
def test_single_tile_moe_evicts_weights_first(sm_version, a_dtype, gemm_type):
    layer = _mx_moe_layer(2560, 1024, num_experts=128, a_dtype=a_dtype, sm_version=sm_version)
    small = Sm100Heuristics.get_config(layer, 256, gemm_type=gemm_type)
    large = Sm100Heuristics.get_config(layer, 32768, gemm_type=gemm_type)

    assert small.get("evict_weights_first", False) is True
    assert large.get("evict_weights_first", False) is False


@pytest.mark.parametrize("sm_version", [100, 103])
def test_very_large_weight_wall_skips_evict_and_wide_k(sm_version):
    layer = _mx_moe_layer(4096, 7168, num_experts=256, a_dtype=dtypes.float8e4m3, sm_version=sm_version)
    decode_tiny = Sm100Heuristics.get_config(layer, 32, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    mid = Sm100Heuristics.get_config(layer, 2048, gemm_type=GemmType.GROUPED_CONTIGUOUS)

    assert decode_tiny.get("evict_weights_first", False) is True
    assert decode_tiny["block_shape"][2] == 256
    assert mid.get("evict_weights_first", False) is False
    assert mid["block_shape"][2] == 128


@pytest.mark.parametrize("sm_version", [100, 103])
def test_grouped_large_m_disables_tma_c_for_wide_n_or_short_k(sm_version):
    w4a8_wide_n = _mx_moe_layer(4096, 4096, num_experts=64, a_dtype=dtypes.float8e4m3, sm_version=sm_version)
    cfg_wide_n = Sm100Heuristics.get_config(w4a8_wide_n, 32768, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert cfg_wide_n["block_shape"][1] == 256
    assert cfg_wide_n["use_tma_c"] is False

    w4a4_short_k = _mx_moe_layer(4096, 2048, num_experts=64, a_dtype=dtypes.float4e2m1, sm_version=sm_version)
    cfg_short_k = Sm100Heuristics.get_config(w4a4_short_k, 32768, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert cfg_short_k["use_tma_c"] is False

    # Long K with narrow N=128 keeps TMA C store on GROUPED_CONTIGUOUS.
    w4a4_long_k = _mx_moe_layer(4096, 4096, num_experts=64, a_dtype=dtypes.float4e2m1, sm_version=sm_version)
    cfg_long_k = Sm100Heuristics.get_config(w4a4_long_k, 32768, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert cfg_long_k["block_shape"][1] == 128
    assert cfg_long_k["use_tma_c"] is True


@pytest.mark.parametrize("sm_version", [100, 103])
def test_wide_k_moe_selection_and_guards(sm_version):
    # MXFP4 uses wide K=512 for both INDEXED and GROUPED_CONTIGUOUS when multi-wave.
    mxfp4_layer = _mx_moe_layer(4096, 4096, num_experts=64, a_dtype=dtypes.float4e2m1, sm_version=sm_version)
    cfg_idx = Sm100Heuristics.get_config(mxfp4_layer, 256, gemm_type=GemmType.INDEXED)
    cfg_gc = Sm100Heuristics.get_config(mxfp4_layer, 256, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert cfg_idx["block_shape"][2] == 512
    assert cfg_gc["block_shape"][2] == 512
    assert cfg_idx["num_ctas_per_sm"] == 1
    assert cfg_idx["num_stages"] >= 4

    # MXFP8 uses wide K=256 only when TMA-A is available (GROUPED), not INDEXED.
    mxfp8_layer = _mx_moe_layer(4096, 4096, num_experts=64, a_dtype=dtypes.float8e4m3, sm_version=sm_version)
    cfg_8_gc = Sm100Heuristics.get_config(mxfp8_layer, 256, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    cfg_8_idx = Sm100Heuristics.get_config(mxfp8_layer, 256, gemm_type=GemmType.INDEXED)
    assert cfg_8_gc["block_shape"][2] == 256
    assert cfg_8_gc["num_stages"] >= 5
    assert cfg_8_idx["block_shape"][2] == 128

    # Single-wave c=2 grid must not drop residency to c=1 for wide K.
    small_grid = _mx_moe_layer(2048, 4096, num_experts=16, a_dtype=dtypes.float8e4m3, sm_version=sm_version)
    cfg_small = Sm100Heuristics.get_config(small_grid, 32, gemm_type=GemmType.GROUPED_MASKED)
    assert cfg_small["num_ctas_per_sm"] == 2
    assert cfg_small["block_shape"][2] == 128


def test_mxfp4_indexed_full_cooperative_ring_is_sm103_only():
    sm103_layer = _mx_moe_layer(2560, 1024, num_experts=128, a_dtype=dtypes.float4e2m1, sm_version=103)
    cfg_103 = Sm100Heuristics.get_config(sm103_layer, 8192, gemm_type=GemmType.INDEXED)
    assert cfg_103["umma_cta_group_size"] == 2
    assert cfg_103["block_shape"][1] == 256
    assert cfg_103["num_ctas_per_sm"] == 1

    sm100_layer = _mx_moe_layer(2560, 1024, num_experts=128, a_dtype=dtypes.float4e2m1, sm_version=100)
    cfg_100 = Sm100Heuristics.get_config(sm100_layer, 8192, gemm_type=GemmType.INDEXED)
    assert cfg_100["num_ctas_per_sm"] == 2
    assert cfg_100["block_shape"][1] == 128
