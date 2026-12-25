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


def _assert_fits_registers(layer: LayerConfig, config: dict) -> None:
    tuning_values = {k: v for k, v in config.items() if k in TuningConfig.get_field_names()}
    assert get_register_budget_error(layer, TuningConfig(**tuning_values), registers_per_sm=65536) is None


def _fp8_block_layer(shape_n: int, shape_k: int, num_experts: int = 0) -> LayerConfig:
    return LayerConfig(
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=num_experts,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float8e4m3,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.float32,
        weight_scale_group_size=128,
        weight_scale_group_size_n=128,
        input_scale_group_size=128,
        sm_version=90,
    )


def _dense_w4a8_layer(shape_n: int, shape_k: int) -> LayerConfig:
    layer = LayerConfig(
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=0,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.int4,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        input_scale_group_size=128,
        weight_scale_group_size=128,
        sm_version=90,
    )
    assert layer.use_packed_k_layout
    return layer


def _mxfp4_tok_layer(shape_n: int, shape_k: int, num_experts: int = 0) -> LayerConfig:
    layer = LayerConfig(
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=num_experts,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float4e2m1,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.float8e8m0,
        input_scale_group_size=0,
        weight_scale_group_size=32,
        sm_version=90,
    )
    assert not layer.use_packed_k_layout
    return layer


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


def test_short_k_moe_residency_and_indexed_b_tma():
    fp8_gc = _fp8_block_layer(4096, 128, num_experts=512)
    small_gc = Sm90H20Heuristics.get_config(fp8_gc, 2048, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    large_gc = Sm90H20Heuristics.get_config(fp8_gc, 8192, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert small_gc["block_shape"] == (8, 128, 64) and small_gc["num_ctas_per_sm"] == 4
    assert large_gc["block_shape"] == (24, 128, 128) and large_gc["num_ctas_per_sm"] == 3
    assert not small_gc.get("use_tma", False) and not large_gc.get("use_tma", False)

    fp8_ix = _fp8_block_layer(6144, 256, num_experts=256)
    assert not Sm90H20Heuristics.get_config(fp8_ix, 64, gemm_type=GemmType.INDEXED).get("use_tma", False)
    for rows in (512, 8192):
        cfg = Sm90H20Heuristics.get_config(fp8_ix, rows, gemm_type=GemmType.INDEXED)
        assert cfg["num_ctas_per_sm"] == 4
        assert cfg["use_tma"] is True and cfg["use_tma_a"] is False and cfg["use_tma_c"] is False

    mx_short = _packed_mxfp4_layer(5120, 384, num_experts=384)
    gc_cfg = Sm90H20Heuristics.get_config(mx_short, 8192, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert gc_cfg["block_shape"][0] == 32 and gc_cfg["num_ctas_per_sm"] == 4
    assert not gc_cfg.get("use_tma", False)
    assert not Sm90H20Heuristics.get_config(mx_short, 512, gemm_type=GemmType.INDEXED).get("use_tma", False)
    ix_cfg = Sm90H20Heuristics.get_config(mx_short, 8192, gemm_type=GemmType.INDEXED)
    assert ix_cfg["num_ctas_per_sm"] == 4 and ix_cfg["use_tma"] is True and ix_cfg["use_tma_a"] is False

    a16_non_mx = _layer(4096, 7168, num_experts=48)
    a16_cfg = Sm90H20Heuristics.get_config(a16_non_mx, 2048, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert a16_cfg["block_shape"][0] == 32 and a16_cfg["num_ctas_per_sm"] == 3


def test_small_m_dense_a8_decode_and_packed_w4a8_schedules():
    fp8 = _fp8_block_layer(6144, 6144)
    for shape_m, expected_m in ((1, 8), (16, 16), (24, 24)):
        cfg = Sm90H20Heuristics.get_config(fp8, shape_m, gemm_type=GemmType.DENSE)
        assert cfg["block_shape"] == (expected_m, 128, 128)
        assert cfg["warp_shape"] == (expected_m, 32, 128)
        assert cfg["num_ctas_per_sm"] == 2 and cfg["use_stream_k"] is True
        _assert_fits_registers(fp8, cfg)

    w4a8 = _dense_w4a8_layer(6144, 4096)
    w4a8_m1 = Sm90H20Heuristics.get_config(w4a8, 1, gemm_type=GemmType.DENSE)
    w4a8_m24 = Sm90H20Heuristics.get_config(w4a8, 24, gemm_type=GemmType.DENSE)
    w4a8_m32 = Sm90H20Heuristics.get_config(w4a8, 32, gemm_type=GemmType.DENSE)
    w4a8_m64 = Sm90H20Heuristics.get_config(w4a8, 64, gemm_type=GemmType.DENSE)
    w4a8_m2048 = Sm90H20Heuristics.get_config(w4a8, 2048, gemm_type=GemmType.DENSE)
    assert w4a8_m1["block_shape"] == (8, 128, 128) and w4a8_m1["num_ctas_per_sm"] == 2
    assert w4a8_m24["block_shape"][1] == 256
    assert w4a8_m32["block_shape"] == (32, 128, 128) and w4a8_m32["num_ctas_per_sm"] == 2
    assert w4a8_m32["use_warp_spec"] is True and w4a8_m32["use_stream_k"] is True
    assert w4a8_m64["block_shape"] == (64, 128, 128) and w4a8_m64["num_ctas_per_sm"] == 1
    assert w4a8_m64["use_warp_spec"] is True and w4a8_m64["use_stream_k"] is True
    assert w4a8_m2048["block_shape"] == (64, 128, 128) and w4a8_m2048["num_ctas_per_sm"] == 2
    assert w4a8_m2048["use_warp_spec"] is False and w4a8_m2048["use_stream_k"] is False

    small_w4a8 = _dense_w4a8_layer(2048, 2048)
    assert Sm90H20Heuristics.get_config(small_w4a8, 1)["num_ctas_per_sm"] == 1

    mx_tok = _mxfp4_tok_layer(5120, 5120)
    mx_m1 = Sm90H20Heuristics.get_config(mx_tok, 1)
    assert mx_m1["block_shape"] == (8, 128, 128) and mx_m1["num_ctas_per_sm"] == 3
    assert Sm90H20Heuristics.get_config(_mxfp4_tok_layer(2880, 2880), 1)["block_shape"][1] == 64


def test_fp8_block_scaled_dense_and_grouped_moe():
    wide = _fp8_block_layer(6144, 6144)
    m32 = Sm90H20Heuristics.get_config(wide, 32)
    m64 = Sm90H20Heuristics.get_config(wide, 64)
    m128 = Sm90H20Heuristics.get_config(wide, 128)
    assert m32["block_shape"] == (32, 128, 128) and m32["num_ctas_per_sm"] == 2 and m32["use_stream_k"]
    assert m64["block_shape"] == (64, 128, 128) and m64["use_stream_k"]
    assert m128["block_shape"] == (128, 128, 128) and m128["use_stream_k"]

    narrow = _fp8_block_layer(2048, 6144)
    narrow_large = Sm90H20Heuristics.get_config(narrow, 512)
    assert narrow_large["use_warp_spec"] is True and narrow_large["use_stream_k"] is True
    for layer, cfg in ((wide, m32), (wide, m64), (wide, m128), (narrow, narrow_large)):
        _assert_fits_registers(layer, cfg)

    moe = _fp8_block_layer(4096, 6144, num_experts=32)
    gc_sparse = Sm90H20Heuristics.get_config(moe, 512, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    gc_m32 = Sm90H20Heuristics.get_config(moe, 1024, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert not gc_sparse.get("use_warp_spec", False)
    assert gc_m32["block_shape"] == (32, 128, 128) and gc_m32["num_ctas_per_sm"] == 2
    assert gc_m32["use_warp_spec"] is True and gc_m32["use_stream_k"] is False

    gm16 = Sm90H20Heuristics.get_config(moe, 32 * 16, gemm_type=GemmType.GROUPED_MASKED)
    gm32 = Sm90H20Heuristics.get_config(moe, 32 * 32, gemm_type=GemmType.GROUPED_MASKED)
    gm48 = Sm90H20Heuristics.get_config(moe, 32 * 48, gemm_type=GemmType.GROUPED_MASKED)
    gm64 = Sm90H20Heuristics.get_config(moe, 32 * 64, gemm_type=GemmType.GROUPED_MASKED)
    assert gm16["block_shape"] == (16, 128, 128) and gm16["num_ctas_per_sm"] == 3
    assert gm32["block_shape"] == (32, 128, 128) and gm32["num_ctas_per_sm"] == 2 and gm32["use_warp_spec"]
    assert gm48["block_shape"] == (48, 128, 128)
    assert gm64["block_shape"] == (32, 128, 128) and gm64["num_ctas_per_sm"] == 2
    for cfg in (gc_m32, gm16, gm32, gm48, gm64):
        _assert_fits_registers(moe, cfg)


def test_h20_two_cta_overlap_and_safety_guards():
    dense = _mxfp4_tok_layer(5120, 5120)
    for shape_m, expected_m in ((32, 32), (64, 64), (512, 64), (2048, 64)):
        cfg = Sm90H20Heuristics.get_config(dense, shape_m)
        assert cfg["block_shape"] == (expected_m, 128, 128)
        assert cfg["warp_shape"] == (expected_m, 32, 128)
        assert cfg["num_ctas_per_sm"] == 2 and cfg["use_warp_spec"] is True
        _assert_fits_registers(dense, cfg)

    moe = _mxfp4_tok_layer(4608, 5120, num_experts=48)
    for max_m, expected_m in ((32, 32), (64, 64), (256, 64)):
        cfg = Sm90H20Heuristics.get_config(moe, 48 * max_m, gemm_type=GemmType.GROUPED_MASKED)
        assert cfg["block_shape"][0] == expected_m and cfg["num_ctas_per_sm"] == 2 and cfg["use_warp_spec"]
        _assert_fits_registers(moe, cfg)
    for shape_m in (1536, 3072, 12288):
        cfg = Sm90H20Heuristics.get_config(moe, shape_m, gemm_type=GemmType.GROUPED_CONTIGUOUS)
        block_m, block_n, _ = cfg["block_shape"]
        assert block_m <= 64 and cfg["warp_shape"][1] == block_n // 4 and cfg["num_ctas_per_sm"] == 2
        _assert_fits_registers(moe, cfg)

    # High expert count accounts for raster_group_m SMEM before selecting 2 CTAs/SM.
    many_experts = _mxfp4_tok_layer(4096, 2048, num_experts=512)
    many_cfg = Sm90H20Heuristics.get_config(many_experts, 65536, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert many_cfg["num_ctas_per_sm"] == 2 and many_cfg["use_warp_spec"] is True

    # Non-e8m0 unpacked group-weight-scale layers avoid the 2-CTA 1-warpgroup register spill path.
    group_scale = LayerConfig(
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
    for gemm_type in (GemmType.GROUPED_CONTIGUOUS, GemmType.GROUPED_MASKED):
        cfg = Sm90H20Heuristics.get_config(group_scale, 48 * 64, gemm_type=gemm_type)
        assert cfg["num_ctas_per_sm"] == 1
        assert cfg["warp_shape"][1] == cfg["block_shape"][1] // 8


def test_packed_mxfp4_grouped_and_h20_moe_residency_schedules():
    packed_gm = _packed_mxfp4_layer(4608, 5120, num_experts=48)
    for rows in (48 * 8, 48 * 16):
        cfg = Sm90H20Heuristics.get_config(packed_gm, rows, gemm_type=GemmType.GROUPED_MASKED)
        assert cfg["block_shape"] == (16, 256, 128) and cfg["warp_shape"] == (16, 64, 128)
        assert cfg["num_ctas_per_sm"] == 3
        _assert_fits_registers(packed_gm, cfg)
    packed_gc = _packed_mxfp4_layer(6144, 3584, num_experts=112)
    gc_cfg = Sm90H20Heuristics.get_config(packed_gc, 112 * 8, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert gc_cfg["block_shape"] == (16, 256, 128) and gc_cfg["num_ctas_per_sm"] == 3
    _assert_fits_registers(packed_gc, gc_cfg)

    mx_a16 = _mxfp4_layer(4608, 5120, dtypes.bfloat16)
    w8_a16 = _w8a16_layer(4096, 6144, num_experts=32)
    w4a8i = _w4a8i_layer(4096, 6144, num_experts=32)
    for layer, shape_m, expected_block, expected_ctas in (
        (mx_a16, 96 * 16, (16, 256, 64), 3),
        (mx_a16, 96 * 32, (32, 256, 64), 3),
        (mx_a16, 96 * 48, (24, 256, 64), 3),
        (mx_a16, 96 * 64, (32, 256, 64), 3),
        (mx_a16, 96 * 96, (48, 256, 64), 2),
        (w8_a16, 32 * 16, (16, 256, 64), 3),
        (w8_a16, 32 * 48, (48, 256, 64), 2),
        (w8_a16, 32 * 96, (48, 256, 64), 2),
        (w4a8i, 32 * 16, (16, 256, 128), 3),
        (w4a8i, 32 * 32, (32, 256, 128), 2),
        (w4a8i, 32 * 96, (48, 256, 128), 2),
    ):
        cfg = Sm90H20Heuristics.get_config(layer, shape_m, gemm_type=GemmType.GROUPED_MASKED)
        assert cfg["block_shape"] == expected_block and cfg["num_ctas_per_sm"] == expected_ctas
        assert not cfg.get("use_warp_spec", False)
        _assert_fits_registers(layer, cfg)

    # W8A16 GM at m=64 avoids 48->96 overpadding and takes 64-row overlap cleanly.
    w8_m64 = Sm90H20Heuristics.get_config(w8_a16, 32 * 64, gemm_type=GemmType.GROUPED_MASKED)
    assert w8_m64["block_shape"][0] == 64 and w8_m64["use_warp_spec"] is True
    _assert_fits_registers(w8_a16, w8_m64)

    gc_small = Sm90H20Heuristics.get_config(w4a8i, 32 * 16, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    gc_large = Sm90H20Heuristics.get_config(w4a8i, 32 * 64, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert gc_small["block_shape"] == (16, 256, 128) and gc_small["num_ctas_per_sm"] == 3
    assert gc_large["block_shape"] == (32, 256, 128) and gc_large["num_ctas_per_sm"] == 2

    mx_tok = _mxfp4_layer(4608, 5120, dtypes.float8e4m3)
    idx_tok = Sm90H20Heuristics.get_config(mx_tok, 96 * 64, gemm_type=GemmType.INDEXED)
    idx_a16 = Sm90H20Heuristics.get_config(mx_a16, 96 * 64, gemm_type=GemmType.INDEXED)
    assert idx_tok["block_shape"] == (32, 256, 128) and idx_tok["num_ctas_per_sm"] == 3
    assert idx_a16["block_shape"] == (32, 256, 64) and idx_a16["num_ctas_per_sm"] == 3
    for layer, cfg in ((w4a8i, gc_small), (w4a8i, gc_large), (mx_tok, idx_tok), (mx_a16, idx_a16)):
        _assert_fits_registers(layer, cfg)
