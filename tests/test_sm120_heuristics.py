import pytest

from humming import dtypes
from humming.config import GemmType, LayerConfig, MmaType
from humming.config.mma import get_register_budget_error
from humming.device import DeviceInfo
from humming.testing.tuning import create_tuning_config
from humming.tune.sm100 import Sm100MmaHeuristics
from humming.tune.sm120 import Sm120Heuristics
from humming.tune.sm121 import Sm121Heuristics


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


def _mock_sm121_device(monkeypatch):
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: 121))
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 48))
    monkeypatch.setattr(DeviceInfo, "memory_bandwidth_gbps", property(lambda self: 273.0))


BLOCK_SCALE_TOKEN_INPUT = dict(
    input_scale_group_size=0, weight_scale_type="block", weight_scale_group_size_n=128
)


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
        # Block weight scales with token-wise inputs need the 1.5x accumulator too (previously warp_m=128).
        (4096, 4096, dtypes.float8e4m3, dtypes.float32, 128, False, BLOCK_SCALE_TOKEN_INPUT),
        (24576, 4096, dtypes.float8e4m3, dtypes.float32, 128, False, BLOCK_SCALE_TOKEN_INPUT),
        (
            4096,
            4096,
            dtypes.float8e4m3,
            dtypes.float32,
            128,
            False,
            BLOCK_SCALE_TOKEN_INPUT | {"sm_version": 121},
        ),
    ],
    ids=[
        "mxfp8_m_fit",
        "mxfp4_m_fit",
        "nvfp4_m_fit",
        "mxfp8_short_k",
        "mxfp4_short_k",
        "fp8_group_bi",
        "fp8_block_token",
        "fp8_block_token_wide_n",
        "fp8_block_token_sm121",
    ],
)
def test_sm120_dense_configs_respect_register_budget(
    monkeypatch, shape_n, shape_k, a_dtype, scale_dtype, group_size, use_batch_invariant, extra
):
    layer_kwargs = dict(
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
    )
    layer_config = LayerConfig(**(layer_kwargs | extra))
    heuristics = Sm120Heuristics
    if layer_config.sm_version == 121:
        _mock_sm121_device(monkeypatch)
        heuristics = Sm121Heuristics
    configs = heuristics.get_configs(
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


@pytest.mark.parametrize(
    "shape_n, shape_k", [(1024, 8192), (2048, 6144), (2560, 9216), (3584, 12288), (4096, 4096)]
)
@pytest.mark.parametrize(
    "heuristics, sm_count", [(Sm121Heuristics, 48), (Sm120Heuristics, 170), (Sm120Heuristics, 188)]
)
def test_sm12x_invariant_dense_int4_decode(monkeypatch, shape_n, shape_k, heuristics, sm_count):
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: sm_count))
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: heuristics.sm_version))
    layer = LayerConfig(
        sm_version=heuristics.sm_version,
        shape_n=shape_n,
        shape_k=shape_k,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
    )
    configs = heuristics.get_configs(layer, gemm_type=GemmType.DENSE, use_batch_invariant=True)
    for lo, hi, cfg in configs:
        assert not cfg["use_stream_k"]
        assert cfg["block_shape"][2] == cfg["warp_shape"][2]
        if lo < 32:
            assert hi <= 32
            assert cfg["block_shape"] == (hi, 64, 64)
            assert cfg["num_stages"] == 8
            assert cfg["use_tma"] == (sm_count == 48 and shape_n > 2048)
            assert not cfg["use_tma_c"]
        else:
            assert cfg["block_shape"][2] == 32
        assert get_register_budget_error(layer, create_tuning_config(cfg)) is None


@pytest.mark.parametrize(
    "override",
    [
        {"weight_scale_group_size": 64},
        {"has_zero_point": True},
        {"has_bias": True},
        {"shape_k": 2560},
        {"shape_n": 8192},
        {"shape_n": 512},
        {"a_dtype": dtypes.float16, "c_dtype": dtypes.float16, "bs_dtype": dtypes.float16},
    ],
)
@pytest.mark.parametrize(
    "heuristics, sm_count", [(Sm121Heuristics, 48), (Sm120Heuristics, 170), (Sm120Heuristics, 188)]
)
def test_sm12x_invariant_decode_keeps_other_layers(monkeypatch, override, heuristics, sm_count):
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: sm_count))
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: heuristics.sm_version))
    kwargs = dict(
        sm_version=heuristics.sm_version,
        shape_n=2560,
        shape_k=4096,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
    )
    layer = LayerConfig(**(kwargs | override))
    cfg = heuristics.get_config(layer, shape_m=1, use_batch_invariant=True)
    assert cfg["block_shape"][2] == cfg["warp_shape"][2] == 32
    assert not cfg["use_stream_k"]
