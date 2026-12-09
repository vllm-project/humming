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
        (3072, (32, 256, 64), (32, 64, 64), 3, True),
        (3840, (48, 128, 64), (48, 32, 64), 3, False),
        (12288, (32, 256, 64), (32, 64, 64), 3, False),
        (24576, (32, 256, 64), (32, 64, 64), 3, False),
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


def _w4a8i_layer(shape_n: int, shape_k: int, num_experts: int) -> LayerConfig:
    return LayerConfig(
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=num_experts,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.int4,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
        input_scale_group_size=0,
        sm_version=90,
    )


def _w8a16_layer(shape_n: int, shape_k: int, num_experts: int) -> LayerConfig:
    return LayerConfig(
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=num_experts,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.float8e4m3,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.float32,
        weight_scale_group_size=128,
        weight_scale_group_size_n=128,
        sm_version=90,
    )


def test_h20_a16_and_w4a8i_grouped_masked_select_high_residency_tiles():
    mx_a16 = _mxfp4_layer(4608, 5120, dtypes.bfloat16)
    w8_a16 = _w8a16_layer(4096, 6144, num_experts=32)
    w4a8i = _w4a8i_layer(4096, 6144, num_experts=32)

    checks = [
        (mx_a16, 96 * 16, (16, 256, 64), 3),
        (mx_a16, 96 * 32, (32, 256, 64), 3),
        (mx_a16, 96 * 64, (32, 256, 64), 3),
        (mx_a16, 96 * 96, (48, 256, 64), 2),
        (w8_a16, 32 * 16, (16, 256, 64), 3),
        (w8_a16, 32 * 32, (32, 256, 64), 3),
        (w8_a16, 32 * 48, (48, 256, 64), 2),
        (w4a8i, 32 * 16, (16, 256, 128), 3),
        (w4a8i, 32 * 24, (24, 256, 128), 2),
        (w4a8i, 32 * 32, (32, 256, 128), 2),
        (w4a8i, 32 * 64, (32, 256, 128), 2),
        (w4a8i, 32 * 96, (48, 256, 128), 2),
    ]
    for layer, shape_m, expected_block, expected_ctas in checks:
        config = Sm90H20Heuristics.get_config(layer, shape_m, gemm_type=GemmType.GROUPED_MASKED)
        assert config["block_shape"] == expected_block
        assert config["num_ctas_per_sm"] == expected_ctas
        assert not config.get("use_warp_spec", False)
        tuning_values = {k: v for k, v in config.items() if k in TuningConfig.get_field_names()}
        assert get_register_budget_error(layer, TuningConfig(**tuning_values), registers_per_sm=65536) is None


def test_h20_w4a8i_grouped_contiguous_and_indexed_mxfp4_residency():
    w4a8i = _w4a8i_layer(4096, 6144, num_experts=32)
    gc_small = Sm90H20Heuristics.get_config(w4a8i, 32 * 16, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    gc_large = Sm90H20Heuristics.get_config(w4a8i, 32 * 64, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert gc_small["block_shape"] == (16, 256, 128)
    assert gc_small["num_ctas_per_sm"] == 3
    assert gc_large["block_shape"] == (32, 256, 128)
    assert gc_large["num_ctas_per_sm"] == 2

    mx_tok = _mxfp4_layer(4608, 5120, dtypes.float8e4m3)
    idx_large = Sm90H20Heuristics.get_config(mx_tok, 96 * 64, gemm_type=GemmType.INDEXED)
    assert idx_large["block_shape"] == (32, 256, 128)
    assert idx_large["num_ctas_per_sm"] == 3
    assert not idx_large.get("use_warp_spec", False)

    mx_a16 = _mxfp4_layer(4608, 5120, dtypes.bfloat16)
    idx_a16 = Sm90H20Heuristics.get_config(mx_a16, 96 * 64, gemm_type=GemmType.INDEXED)
    assert idx_a16["block_shape"] == (32, 256, 64)
    assert idx_a16["num_ctas_per_sm"] == 3

    for layer, config in ((w4a8i, gc_small), (w4a8i, gc_large), (mx_tok, idx_large), (mx_a16, idx_a16)):
        tuning_values = {k: v for k, v in config.items() if k in TuningConfig.get_field_names()}
        assert get_register_budget_error(layer, TuningConfig(**tuning_values), registers_per_sm=65536) is None
