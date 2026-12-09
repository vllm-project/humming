import pytest

from humming import dtypes
from humming.config import GemmType, LayerConfig, TuningConfig
from humming.device import DeviceInfo
from humming.tune.candidate import get_register_budget_error
from humming.tune.sm90_h20 import Sm90H20Heuristics


@pytest.fixture(autouse=True)
def _h20_num_sms(monkeypatch):
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 78))


def _layer(shape_n: int, shape_k: int, num_experts: int = 0) -> LayerConfig:
    return LayerConfig(
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=num_experts,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.int4,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=0,
        sm_version=90,
    )


def _mxfp4_layer(shape_n: int, shape_k: int, a_dtype=dtypes.bfloat16) -> LayerConfig:
    return LayerConfig(
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=96,
        a_dtype=a_dtype,
        b_dtype=dtypes.float4e2m1,
        c_dtype=a_dtype if a_dtype.num_bits == 16 else dtypes.bfloat16,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
        sm_version=90,
    )


def test_short_k_dense_uses_small_m_tiles_without_tma():
    config = Sm90H20Heuristics.get_config(_layer(512, 512), 64)

    assert config["block_shape"][0] == 8
    assert not config.get("use_tma", False)


@pytest.mark.parametrize(
    ("shape_k", "use_tma"),
    [(1024, False), (1536, True)],
)
def test_dense_tma_requires_enough_pipeline_turns(shape_k, use_tma):
    config = Sm90H20Heuristics.get_config(_layer(8192, shape_k), 256)

    assert config.get("use_tma", False) is use_tma


def test_moderate_stream_k_keeps_four_stages():
    config = Sm90H20Heuristics.get_config(_layer(2048, 2048), 8)

    assert config["use_stream_k"]
    assert config["num_stages"] == 4


def test_long_k_balances_m_reuse_and_stream_k_grid():
    config = Sm90H20Heuristics.get_config(_layer(512, 8192), 32)

    assert config["block_shape"][0] == 16
    assert config["num_stages"] == 4
    assert config["num_sms"] >= 64


@pytest.mark.parametrize("shape_n", [512, 1024])
@pytest.mark.parametrize("gemm_type", [GemmType.INDEXED, GemmType.GROUPED_CONTIGUOUS])
def test_sparse_long_k_moe_uses_mma_without_extra_row_padding(shape_n, gemm_type):
    layer = _layer(shape_n, 7168, num_experts=256)
    sparse = Sm90H20Heuristics.get_config(layer, 8, gemm_type=gemm_type)
    populated = Sm90H20Heuristics.get_config(layer, 1024, gemm_type=gemm_type)

    assert sparse["mma_type"] == "mma"
    assert sparse["block_shape"][0] == sparse["warp_shape"][0] == 8
    assert populated.get("mma_type", "wgmma") == "wgmma"


@pytest.mark.parametrize(
    ("shape_m", "block_shape", "warp_shape", "num_ctas", "use_stream_k"),
    [
        (3072, (40, 256, 64), (40, 64, 64), 2, True),
        (3840, (48, 128, 64), (48, 32, 64), 3, False),
        (12288, (48, 128, 64), (48, 32, 64), 3, False),
        (24576, (48, 128, 64), (48, 32, 64), 3, False),
    ],
)
@pytest.mark.parametrize("a_dtype", [dtypes.float16, dtypes.bfloat16])
def test_mxfp4_grouped_contiguous_selects_residency_for_expert_tiles(
    shape_m, block_shape, warp_shape, num_ctas, use_stream_k, a_dtype
):
    config = Sm90H20Heuristics.get_config(
        _mxfp4_layer(4608, 5120, a_dtype),
        shape_m,
        gemm_type=GemmType.GROUPED_CONTIGUOUS,
    )

    assert config["block_shape"] == block_shape
    assert config["warp_shape"] == warp_shape
    assert config["num_ctas_per_sm"] == num_ctas
    assert config["use_stream_k"] is use_stream_k


@pytest.mark.parametrize("a_dtype", [dtypes.float16, dtypes.bfloat16, dtypes.float8e4m3, dtypes.int8])
def test_small_mxfp4_grouped_contiguous_keeps_small_expert_tiles(a_dtype):
    config = Sm90H20Heuristics.get_config(
        _mxfp4_layer(4608, 5120, a_dtype),
        2048,
        gemm_type=GemmType.GROUPED_CONTIGUOUS,
    )

    assert config["block_shape"][0] == 32


def _packed_mxfp4_layer(shape_n: int, shape_k: int, num_experts: int = 384) -> LayerConfig:
    layer = LayerConfig(
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=num_experts,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float4e2m1,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
        input_scale_group_size=128,
        sm_version=90,
    )
    assert layer.use_packed_k_layout
    return layer


@pytest.mark.parametrize("shape_n", [512, 768, 1024])
@pytest.mark.parametrize("gemm_type", [GemmType.INDEXED, GemmType.GROUPED_CONTIGUOUS])
@pytest.mark.parametrize("shape_m", [1, 6, 8, 16, 24, 32, 64])
def test_packed_mxfp4_sub_wave_decode_avoids_oversized_block_m(shape_n, gemm_type, shape_m):
    layer = _packed_mxfp4_layer(shape_n, 5120, num_experts=384)
    config = Sm90H20Heuristics.get_config(layer, shape_m, gemm_type=gemm_type)

    assert config["block_shape"][0] == 8


def test_packed_mxfp4_indexed_w13_matches_w2_small_m_progression():
    w13 = _packed_mxfp4_layer(768, 5120, num_experts=384)
    w2 = _packed_mxfp4_layer(5120, 384, num_experts=384)

    for shape_m, expected_block_m in [
        (1, 8),
        (6, 8),
        (12, 8),
        (24, 8),
        (32, 8),
        (288, 8),
        (2464, 8),
        (2480, 16),
        (4992, 16),
    ]:
        w13_config = Sm90H20Heuristics.get_config(w13, shape_m, gemm_type=GemmType.INDEXED)
        w2_config = Sm90H20Heuristics.get_config(w2, shape_m, gemm_type=GemmType.INDEXED)
        assert w13_config["block_shape"][0] == expected_block_m
        assert w2_config["block_shape"][0] == expected_block_m

    large_w13 = Sm90H20Heuristics.get_config(w13, 10240, gemm_type=GemmType.INDEXED)
    assert large_w13["block_shape"][0] == 40


def test_packed_mxfp4_grouped_masked_caps_block_m_and_uses_three_ctas_at_m16():
    layer = _packed_mxfp4_layer(4608, 5120, num_experts=48)
    m8 = Sm90H20Heuristics.get_config(layer, 48 * 8, gemm_type=GemmType.GROUPED_MASKED)
    m16 = Sm90H20Heuristics.get_config(layer, 48 * 16, gemm_type=GemmType.GROUPED_MASKED)
    m32 = Sm90H20Heuristics.get_config(layer, 48 * 32, gemm_type=GemmType.GROUPED_MASKED)
    m64 = Sm90H20Heuristics.get_config(layer, 48 * 64, gemm_type=GemmType.GROUPED_MASKED)

    for small in (m8, m16):
        assert small["block_shape"] == (16, 256, 128)
        assert small["warp_shape"] == (16, 64, 128)
        assert small["num_ctas_per_sm"] == 3

    assert m32["block_shape"] == (32, 256, 128)
    assert m32["num_ctas_per_sm"] == 2

    assert m64["block_shape"] == (64, 128, 128)
    assert m64["num_ctas_per_sm"] == 2
    for config in (m8, m16, m32, m64):
        tuning_values = {k: v for k, v in config.items() if k in TuningConfig.get_field_names()}
        assert get_register_budget_error(layer, TuningConfig(**tuning_values), registers_per_sm=65536) is None


def test_packed_mxfp4_grouped_contiguous_uses_three_ctas_on_m16_wide_tile():
    layer = _packed_mxfp4_layer(6144, 3584, num_experts=112)
    config = Sm90H20Heuristics.get_config(layer, 112 * 8, gemm_type=GemmType.GROUPED_CONTIGUOUS)

    assert config["block_shape"] == (16, 256, 128)
    assert config["warp_shape"] == (16, 64, 128)
    assert config["num_ctas_per_sm"] == 3
    tuning_values = {k: v for k, v in config.items() if k in TuningConfig.get_field_names()}
    assert get_register_budget_error(layer, TuningConfig(**tuning_values), registers_per_sm=65536) is None


def test_token_scaled_grouped_contiguous_uses_two_cta_one_warpgroup_overlap_for_fp8():
    fp8_layer = LayerConfig(
        shape_n=4608,
        shape_k=5120,
        num_experts=48,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float4e2m1,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
        input_scale_group_size=0,
        sm_version=90,
    )
    for shape_m in (1536, 3072, 12288):
        config = Sm90H20Heuristics.get_config(fp8_layer, shape_m, gemm_type=GemmType.GROUPED_CONTIGUOUS)
        block_m, block_n, _ = config["block_shape"]
        assert block_m <= 64
        assert config["warp_shape"][1] == block_n // 4
        assert config["num_ctas_per_sm"] == 2
        assert config["use_warp_spec"] is True
        tuning_values = {k: v for k, v in config.items() if k in TuningConfig.get_field_names()}
        error = get_register_budget_error(fp8_layer, TuningConfig(**tuning_values), registers_per_sm=65536)
        assert error is None

    int8_layer = LayerConfig(
        shape_n=4608,
        shape_k=5120,
        num_experts=48,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.float4e2m1,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
        input_scale_group_size=0,
        sm_version=90,
    )
    int8_config = Sm90H20Heuristics.get_config(int8_layer, 1536, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert int8_config["num_ctas_per_sm"] == 1
    assert int8_config["warp_shape"][1] == int8_config["block_shape"][1] // 8

    # High expert count (e.g. E=512) must account for raster_group_m SMEM before selecting 2 CTAs/SM.
    many_expert_layer = LayerConfig(
        shape_n=4096,
        shape_k=2048,
        num_experts=512,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float4e2m1,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
        input_scale_group_size=0,
        sm_version=90,
    )
    many_expert_cfg = Sm90H20Heuristics.get_config(
        many_expert_layer, 65536, gemm_type=GemmType.GROUPED_CONTIGUOUS
    )
    assert many_expert_cfg["num_ctas_per_sm"] == 2
    assert many_expert_cfg["use_warp_spec"] is True

    # Non-e8m0 unpacked group-weight-scale layers avoid the 2-CTA 1-warpgroup register spill path.
    group_scale_layer = LayerConfig(
        shape_n=4608,
        shape_k=5120,
        num_experts=48,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.int4,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=64,
        input_scale_group_size=0,
        use_packed_k_layout=False,
        sm_version=90,
    )
    group_scale_cfg = Sm90H20Heuristics.get_config(
        group_scale_layer, 3072, gemm_type=GemmType.GROUPED_CONTIGUOUS
    )
    assert group_scale_cfg["num_ctas_per_sm"] == 1
    assert group_scale_cfg["warp_shape"][1] == group_scale_cfg["block_shape"][1] // 8
