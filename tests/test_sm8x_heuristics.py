import dataclasses
import math

import pytest

from humming import dtypes
from humming.config import GemmType, LayerConfig
from humming.device import DeviceInfo, current_device
from humming.tune.base import DeviceHeuristics
from humming.tune.candidate import DeviceProfile, ScheduleCandidate, TuningProblem, analyze_candidate
from humming.tune.sm8x import Sm80Heuristics, Sm86Heuristics, Sm87Heuristics, Sm89Heuristics
from humming.tune.sm8x_policies import LARGE_M_ROWS_PER_EXPERT, fit_sm8x_int_candidate
from humming.utils.smem import estimate_smem_size_layer


@pytest.fixture(autouse=True)
def _mock_rtx3080_device(monkeypatch):
    monkeypatch.setattr(DeviceInfo, "is_ppu", False)
    monkeypatch.setattr(DeviceInfo, "max_registers_per_sm", 65536)
    _patch_limits(monkeypatch, 99, 1536)
    tensorcore_tops = {
        "float16": 61.1,
        "bfloat16": 61.1,
        "int8": 244.4,
        "int4": 488.8,
        "float8e4m3": 122.2,
        "float8e5m2": 122.2,
    }
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 68))
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: 86))
    monkeypatch.setattr(DeviceInfo, "memory_bandwidth_gbps", property(lambda self: 760.0))
    monkeypatch.setattr(DeviceInfo, "tensorcore_tops", property(lambda self: tensorcore_tops))


@pytest.mark.parametrize(
    "heuristics_cls,a_dtype,b_dtype",
    [
        (heuristics_cls, a_dtype, b_dtype)
        for heuristics_cls in (Sm86Heuristics, Sm89Heuristics)
        for a_dtype in (dtypes.float16, dtypes.bfloat16)
        for b_dtype in (dtypes.int8, dtypes.float8e4m3, dtypes.int4)
    ]
    + [
        (Sm89Heuristics, dtypes.float8e4m3, dtypes.float8e5m2),
        (Sm89Heuristics, dtypes.float8e5m2, dtypes.float8e4m3),
        (Sm89Heuristics, dtypes.float8e5m2, dtypes.uint5),
    ],
)
@pytest.mark.parametrize("weight_scale_group_size", [0, 32, 128])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("shape_m", [1, 1024, 16384])
def test_config_fits_in_smem(heuristics_cls, a_dtype, b_dtype, weight_scale_group_size, has_bias, shape_m):
    param_dtype = a_dtype if a_dtype.num_bits == 16 else dtypes.bfloat16
    layer_config = LayerConfig(
        sm_version=heuristics_cls.sm_version,
        shape_n=4096,
        shape_k=4096,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        c_dtype=param_dtype,
        bs_dtype=param_dtype,
        weight_scale_group_size=weight_scale_group_size,
        has_bias=has_bias,
    )

    config = heuristics_cls.get_config(layer_config, shape_m=shape_m, gemm_type=GemmType.DENSE)

    smem_size = estimate_smem_size_layer(
        layer_config,
        config["block_shape"],
        GemmType.DENSE,
        config["num_stages"],
    )
    assert smem_size * config["num_ctas_per_sm"] <= heuristics_cls.max_smem_size
    if a_dtype.num_bits == b_dtype.num_bits == 8:
        same_type_layer = dataclasses.replace(layer_config, b_dtype=a_dtype)
        same_type_config = heuristics_cls.get_config(same_type_layer, shape_m, gemm_type=GemmType.DENSE)
        assert config == same_type_config


@pytest.fixture
def _mock_a100_device(monkeypatch):
    _patch_limits(monkeypatch, 163, 2048)
    tensorcore_tops = {"float16": 312.0, "bfloat16": 312.0, "int8": 624.0, "int4": 1248.0}
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 108))
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: 80))
    monkeypatch.setattr(DeviceInfo, "memory_bandwidth_gbps", property(lambda self: 2039.0))
    monkeypatch.setattr(DeviceInfo, "tensorcore_tops", property(lambda self: tensorcore_tops))


def _w4a16_layer_config(shape_n, shape_k, b_dtype=dtypes.uint4, sm_version=80):
    return LayerConfig(
        sm_version=sm_version,
        shape_n=shape_n,
        shape_k=shape_k,
        a_dtype=dtypes.bfloat16,
        b_dtype=b_dtype,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
    )


def _without_evict_hint(config):
    # evict_weights_first is set by Sm80Heuristics.get_config on top of the tile choice.
    return {name: value for name, value in config.items() if name != "evict_weights_first"}


def _assert_legal_on_a100(layer_config, shape_m, config):
    device = DeviceProfile(
        name="A100", sm_version=80, num_sms=108, max_smem_size=Sm80Heuristics.max_smem_size
    )
    problem = TuningProblem(
        layer_config=layer_config, shape_m=shape_m, gemm_type=GemmType.DENSE, device=device
    )
    schedule_fields = ("block_shape", "warp_shape", "use_stream_k", "num_stages", "num_ctas_per_sm")
    candidate = ScheduleCandidate.from_config("decode", {name: config[name] for name in schedule_fields})
    analysis = analyze_candidate(problem, candidate)
    assert analysis.legal, analysis.rejection_reasons


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize(
    "shape_n,shape_k,shape_m",
    [
        (6144, 4096, 1),
        (4096, 4096, 8),
        (24576, 4096, 16),
        (5120, 5120, 16),
        (6144, 4096, 32),
        (2560, 4096, 4),
    ],
)
def test_sm80_decode_uses_one_wave_data_parallel_tiles(shape_n, shape_k, shape_m):
    layer_config = _w4a16_layer_config(shape_n, shape_k)

    config = Sm80Heuristics.get_config(layer_config, shape_m=shape_m, gemm_type=GemmType.DENSE)

    block_m, block_n, _ = config["block_shape"]
    num_tiles = shape_n // block_n
    assert not config["use_stream_k"]
    assert block_m >= min(shape_m, 8) and block_m <= 32
    assert block_n in (64, 128)
    assert num_tiles <= config["num_sms"] * config["num_ctas_per_sm"] <= 108 * config["num_ctas_per_sm"]
    _assert_legal_on_a100(layer_config, shape_m, config)
    smem_size = estimate_smem_size_layer(
        layer_config,
        config["block_shape"],
        GemmType.DENSE,
        config["num_stages"],
        warp_shape=config["warp_shape"],
    )
    assert smem_size * config["num_ctas_per_sm"] <= Sm80Heuristics.max_smem_size


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize(
    "shape_n,shape_k,shape_m,b_dtype,kwargs",
    [
        (4096, 12288, 1, dtypes.uint4, {}),
        (6144, 4096, 64, dtypes.uint4, {}),
        (5120, 5120, 32, dtypes.uint4, {}),
        (2560, 4096, 32, dtypes.uint4, {}),
        (28672, 4096, 1, dtypes.uint4, {}),
        (4096, 4096, 1, dtypes.int8, {}),
        (4096, 4096, 1, dtypes.uint4, {"use_batch_invariant": True}),
        (4096, 4096, 1, dtypes.uint4, {"use_f16_accum": True}),
    ],
)
def test_sm80_keeps_heuristic_outside_decode_range(shape_n, shape_k, shape_m, b_dtype, kwargs):
    layer_config = _w4a16_layer_config(shape_n, shape_k, b_dtype)

    config = Sm80Heuristics.get_config(layer_config, shape_m=shape_m, gemm_type=GemmType.DENSE, **kwargs)
    base_config = DeviceHeuristics.get_config.__func__(
        Sm80Heuristics, layer_config, shape_m, gemm_type=GemmType.DENSE, **kwargs
    )
    assert _without_evict_hint(config) == base_config


@pytest.mark.usefixtures("_mock_a100_device")
def test_sm87_keeps_heuristic():
    layer_config = _w4a16_layer_config(6144, 4096, sm_version=87)

    config = Sm87Heuristics.get_config(layer_config, shape_m=1, gemm_type=GemmType.DENSE)
    base_config = DeviceHeuristics.get_config.__func__(
        Sm87Heuristics, layer_config, 1, gemm_type=GemmType.DENSE
    )
    assert _without_evict_hint(config) == base_config


@pytest.mark.usefixtures("_mock_a100_device")
def test_sm80_interval_table_uses_data_parallel_tiles_for_decode():
    layer_config = _w4a16_layer_config(6144, 4096)

    intervals = Sm80Heuristics.get_configs(layer_config, gemm_type=GemmType.DENSE)

    decode_intervals = [config for _, max_shape_m, config in intervals if max_shape_m <= 32]
    larger_intervals = [config for min_shape_m, _, config in intervals if 32 <= min_shape_m < 4096]
    assert decode_intervals and not any(config["use_stream_k"] for config in decode_intervals)
    assert larger_intervals and all(config["use_stream_k"] for config in larger_intervals)


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize(
    "num_sms,shape_n,expected_block_n",
    [(108, 6208, 64), (74, 9536, None), (74, 19008, None), (108, 13888, None), (108, 27712, None)],
)
def test_sm80_decode_uses_only_block_n_dividing_n(monkeypatch, num_sms, shape_n, expected_block_n):
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: num_sms))
    layer_config = _w4a16_layer_config(shape_n, 4096)

    config = Sm80Heuristics.get_config(layer_config, shape_m=1, gemm_type=GemmType.DENSE)

    base_config = DeviceHeuristics.get_config.__func__(
        Sm80Heuristics, layer_config, 1, gemm_type=GemmType.DENSE
    )
    if expected_block_n is None:
        assert _without_evict_hint(config) == base_config
        return
    assert not config["use_stream_k"] and config["block_shape"][1] == expected_block_n
    assert config["num_sms"] * config["num_ctas_per_sm"] >= shape_n // expected_block_n


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize("heuristics_cls,sm_version", [(Sm80Heuristics, 80), (Sm87Heuristics, 87)])
@pytest.mark.parametrize(
    "shape_n,shape_k,shape_m,should_evict",
    [
        (6144, 4096, 1, True),  # SM80 decode tile
        (4096, 12288, 1, True),  # long K keeps the default heuristic
        (6144, 4096, 4096, False),
    ],
)
def test_sm8x_dense_evicts_weights_when_one_m_block(
    heuristics_cls, sm_version, shape_n, shape_k, shape_m, should_evict
):
    layer_config = _w4a16_layer_config(shape_n, shape_k, sm_version=sm_version)

    config = heuristics_cls.get_config(layer_config, shape_m=shape_m, gemm_type=GemmType.DENSE)

    assert config["evict_weights_first"] == should_evict
    assert (shape_m <= config["block_shape"][0]) == should_evict


_SM8X_INT_PROFILES = [
    (Sm80Heuristics, 108, 2048),
    (Sm86Heuristics, 82, 1536),
    (Sm87Heuristics, 16, 1536),
    (Sm89Heuristics, 128, 1536),
]
_SM8X_INT_DTYPE_PAIRS = [
    (activation, activation if bits == activation.num_bits else dtypes.DataType.from_str(f"uint{bits}"))
    for activation in (dtypes.int4, dtypes.int8)
    for bits in range(1, activation.num_bits + 1)
]


def _patch_limits(monkeypatch, smem_kib, threads):
    monkeypatch.setattr(DeviceInfo, "max_smem_size", smem_kib * 1024)
    monkeypatch.setattr(DeviceInfo, "max_threads_per_sm", threads)


@pytest.fixture(params=_SM8X_INT_PROFILES, ids=lambda p: f"sm{p[0].sm_version}")
def int_heuristics(request, monkeypatch):
    heuristics, sms, threads = request.param
    _patch_limits(monkeypatch, heuristics.max_smem_size // 1024, threads)
    monkeypatch.setattr(DeviceInfo, "sm_version", heuristics.sm_version)
    monkeypatch.setattr(DeviceInfo, "sm_count", sms)
    return heuristics


def _int_layer(
    heuristics, activation=dtypes.int8, weight=dtypes.uint4, *, n=4096, k=4096, group=128, **kwargs
):
    return LayerConfig(
        sm_version=heuristics.sm_version,
        shape_n=n,
        shape_k=k,
        a_dtype=activation,
        b_dtype=weight,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.float32 if kwargs.get("weight_scale_group_size_n", 0) > 1 else dtypes.bfloat16,
        weight_scale_group_size=group,
        **kwargs,
    )


def _resident_warps(config):
    warps_per_cta = math.prod(config["block_shape"]) // math.prod(config["warp_shape"])
    return warps_per_cta * config["num_ctas_per_sm"]


@pytest.mark.parametrize("sms,smem_kib,threads", [(16, 163, 2048), (72, 128, 1024), (128, 99, 1536)])
@pytest.mark.parametrize(
    "activation,weight,group,m,experts,invariant",
    [
        (dtypes.int4, dtypes.int4, 0, 1024, 0, False),
        (dtypes.int8, dtypes.uint4, 128, 16, 0, False),
        (dtypes.int8, dtypes.uint2, 32, 1024, 0, False),
        (dtypes.int8, dtypes.int8, 128, 1024, 0, True),
        (dtypes.int4, dtypes.uint3, 128, 8192, 128, False),
    ],
)
def test_sm8x_same_resources_select_same_schedule(
    monkeypatch, sms, smem_kib, threads, activation, weight, group, m, experts, invariant
):
    _patch_limits(monkeypatch, smem_kib, threads)
    monkeypatch.setattr(DeviceInfo, "sm_count", sms)
    gemm = GemmType.INDEXED if experts else GemmType.DENSE
    configs = []
    for heuristics, *_ in _SM8X_INT_PROFILES:
        monkeypatch.setattr(DeviceInfo, "sm_version", heuristics.sm_version)
        layer = _int_layer(heuristics, activation, weight, group=group, num_experts=experts)
        configs.append(heuristics.get_config(layer, m, use_batch_invariant=invariant, gemm_type=gemm))
    assert all(config == configs[0] for config in configs)


def test_sm8x_fit_preserves_residency_before_pipeline_depth(int_heuristics):
    layer = _int_layer(int_heuristics)
    candidate = ScheduleCandidate("group", (64, 128, 128), (64, 32, 128), num_stages=3, num_ctas_per_sm=2)
    problem = int_heuristics._get_candidate_decision(layer, 1024).problem
    two_resident = 2 * analyze_candidate(problem, candidate).smem_size
    for available, threads, ctas, stages in (
        (two_resident - 1, 1536, 2, 2),
        (two_resident, 1536, 2, 3),
        (two_resident, 128, 1, 5),
    ):
        device = dataclasses.replace(problem.device, max_smem_size=available, max_threads_per_sm=threads)
        fitted = fit_sm8x_int_candidate(dataclasses.replace(problem, device=device), candidate)
        assert fitted is not None and fitted.legal
        assert (fitted.candidate.num_ctas_per_sm, fitted.candidate.num_stages) == (ctas, stages)
        assert fitted.smem_size * ctas <= available
        assert fitted.num_threads * ctas <= threads


@pytest.mark.parametrize(
    "activation,weight,group",
    [
        (activation, weight, group)
        for activation, weight in _SM8X_INT_DTYPE_PAIRS
        for group in (0, 32, 64, 128)
        if not group or group >= 256 // activation.num_bits
    ],
)
@pytest.mark.parametrize(
    "m,n,k,experts,gemm",
    [
        (1, 4096, 4096, 0, GemmType.DENSE),
        (48, 192, 384, 0, GemmType.DENSE),
        (1024, 4096, 4096, 0, GemmType.DENSE),
        (1024, 4160, 4096, 0, GemmType.DENSE),
        (8, 1536, 2048, 128, GemmType.GROUPED_CONTIGUOUS),
        (8192, 2048, 768, 128, GemmType.INDEXED),
        (32768, 1536, 2048, 512, GemmType.GROUPED_CONTIGUOUS),
    ],
)
def test_sm8x_integer_tiles_fit_device(int_heuristics, activation, weight, group, m, n, k, experts, gemm):
    layer = _int_layer(int_heuristics, activation, weight, n=n, k=k, group=group, num_experts=experts)
    decision = int_heuristics._get_candidate_decision(layer, m, gemm_type=gemm)
    for analysis in decision.considered:
        assert analysis.legal, analysis.rejection_reasons
        assert analysis.smem_size * analysis.candidate.num_ctas_per_sm <= int_heuristics.max_smem_size
    _, block_n, block_k = decision.selected.block_shape
    assert n % block_n == k % block_k == 0
    if k <= 1024:
        assert not decision.selected.use_stream_k


@pytest.mark.parametrize("activation,weight", _SM8X_INT_DTYPE_PAIRS)
@pytest.mark.parametrize("zero_point", [False, True])
def test_sm8x_grouped_mma_keeps_whole_warp_group(int_heuristics, activation, weight, zero_point):
    has_zero_point = zero_point and weight.num_bits < activation.num_bits
    layer = _int_layer(int_heuristics, activation, weight, has_zero_point=has_zero_point, has_bias=zero_point)
    config = int_heuristics.get_config(layer, 1024)
    # The promotion boundary is warp K even when the CTA spans more groups.
    assert config["warp_shape"][2] == layer.weight_scale_group_size
    assert _resident_warps(config) >= 8


@pytest.mark.parametrize("activation", [dtypes.int4, dtypes.int8])
def test_sm8x_sparse_grid_can_split_k_between_warps(monkeypatch, int_heuristics, activation):
    layer = _int_layer(int_heuristics, activation, dtypes.uint3, n=3072, k=3584)
    monkeypatch.setattr(DeviceInfo, "sm_count", 96)
    sparse = int_heuristics.get_config(layer, 48)
    assert sparse["block_shape"][2] > sparse["warp_shape"][2] == 128
    assert _resident_warps(sparse) >= 8

    # An odd number of groups cannot be split along K. Exercise both
    # a half wave and a grid where all candidates fall below half a wave.
    for m, n in ((32, 4096), (48, 2048), (64, 2048)):
        odd_groups = _int_layer(int_heuristics, activation, dtypes.uint3, n=n, k=1920)
        config = int_heuristics.get_config(odd_groups, m)
        assert config["block_shape"][1:] == (64, 128)
        assert config["warp_shape"][0] < config["block_shape"][0]
        assert config["warp_shape"][2] == 128
        assert _resident_warps(config) >= 8

    monkeypatch.setattr(DeviceInfo, "sm_count", 16)
    full = int_heuristics.get_config(layer, 48)
    assert full["block_shape"][2] == full["warp_shape"][2] == 128


@pytest.mark.parametrize("group", [0, 128])
def test_sm8x_decode_limits_prefetch_to_stream_k_work(monkeypatch, int_heuristics, group):
    monkeypatch.setattr(DeviceInfo, "sm_count", 96)
    layer = _int_layer(int_heuristics, n=3072, k=1792, group=group)
    short = int_heuristics.get_config(layer, 8)
    long = int_heuristics.get_config(dataclasses.replace(layer, shape_k=4096), 8)
    assert short["use_stream_k"] and long["use_stream_k"]
    _, block_n, block_k = short["block_shape"]
    iterations = (layer.shape_n // block_n) * (layer.shape_k // block_k)
    assert short["num_stages"] <= iterations // short["num_sms"]
    assert long["num_stages"] > short["num_stages"]


@pytest.mark.parametrize("heuristics,threads", [(Sm80Heuristics, 2048), (Sm87Heuristics, 1536)])
def test_sm8x_offline_target_uses_its_own_limits(heuristics, threads, monkeypatch):
    # Make the host too small for a second CTA on the target.
    _patch_limits(monkeypatch, 99, 128)
    layer = _int_layer(heuristics)
    offline = heuristics.get_config(layer, 1024)
    monkeypatch.setattr(DeviceInfo, "sm_version", heuristics.sm_version)
    _patch_limits(monkeypatch, 163, threads)
    assert offline == heuristics.get_config(layer, 1024)
    assert offline["num_ctas_per_sm"] == 2


@pytest.mark.parametrize("m,n,k,activation", [(192, 6144, 1152, dtypes.int4), (191, 6400, 1280, dtypes.int8)])
def test_sm8x_grouped_dense_avoids_partial_second_wave(monkeypatch, m, n, k, activation):
    monkeypatch.setattr(DeviceInfo, "sm_count", 82)
    layer = _int_layer(Sm86Heuristics, activation, activation, n=n, k=k)
    decision = Sm86Heuristics._get_candidate_decision(layer, m)
    assert decision.selected_analysis.waves == 1
    assert decision.selected.warp_shape[2] == layer.weight_scale_group_size


@pytest.mark.parametrize("group", [32, 64, 128])
def test_sm8x_m_reuse_avoids_partial_second_wave(int_heuristics, group):
    # Three M tiles nearly fill one wave. Narrowing N would require two.
    n = ((current_device.sm_count - 1) // 3) * 128
    layer = _int_layer(int_heuristics, weight=dtypes.uint6, n=n, group=group)
    decision = int_heuristics._get_candidate_decision(layer, 176)
    assert decision.selected_analysis.waves == 1
    assert decision.selected_analysis.num_math_threads * decision.selected.num_ctas_per_sm >= 8 * 32
    assert decision.selected.warp_shape[2] == max(64, group)


def test_sm8x_sparse_stream_k_limits_splits(monkeypatch):
    monkeypatch.setattr(DeviceInfo, "sm_count", 82)
    layer = _int_layer(Sm86Heuristics, weight=dtypes.uint2, n=5120, k=1152, group=0)
    decision = Sm86Heuristics._get_candidate_decision(layer, 48)
    assert 82 // 2 <= decision.selected_analysis.num_output_tiles < 82
    assert decision.selected.num_ctas_per_sm == 1


def test_sm8x_native_fixed_reduction_reuses_operands(monkeypatch):
    monkeypatch.setattr(DeviceInfo, "sm_count", 108)
    layer = _int_layer(Sm80Heuristics, weight=dtypes.int8, n=4608, k=6400, group=0)
    decision = Sm80Heuristics._get_candidate_decision(layer, 2056, use_batch_invariant=True)
    assert decision.selected_analysis.waves == min(tile.waves for tile in decision.considered)
    assert decision.selected.warp_shape[2] == decision.selected.block_shape[2]


def test_sm8x_partial_input_scale_group(int_heuristics):
    for group in (0, 32, 64):
        layer = _int_layer(int_heuristics, k=1088, group=group, input_scale_group_size=128)
        for invariant in (False, True):
            config = int_heuristics.get_config(layer, 1024, use_batch_invariant=invariant)
            assert layer.shape_k % config["block_shape"][2] == 0
            assert layer.input_scale_group_size % config["warp_shape"][2] == 0

    grouped = _int_layer(int_heuristics, k=1088, group=128, input_scale_group_size=128)
    with pytest.raises(ValueError, match="shape_k=1088.*input scale group=128"):
        int_heuristics.get_config(grouped, 1024)


@pytest.mark.parametrize("weight", [dtypes.uint4, dtypes.int8])
@pytest.mark.parametrize("group", [32, 64])
def test_sm8x_finer_weight_scale_bounds_promotions(int_heuristics, weight, group):
    layer = _int_layer(int_heuristics, weight=weight, group=group, input_scale_group_size=128)
    for invariant in (False, True):
        decision = int_heuristics._get_candidate_decision(layer, 1024, use_batch_invariant=invariant)
        expected_family = "sm8x_int_batch_invariant" if invariant else "sm8x_int_group_scale"
        assert decision.family == expected_family
        warp_m, _, warp_k = decision.selected.warp_shape
        assert warp_k == max(512 // layer.a_dtype.num_bits, group)
        if group < warp_k:
            assert warp_m <= 32


@pytest.mark.parametrize("weight", [dtypes.uint1, dtypes.uint2, dtypes.uint4, dtypes.int8])
@pytest.mark.parametrize("m", [1, 1024])
def test_sm8x_rebalances_warps_after_alignment(int_heuristics, weight, m):
    layer = _int_layer(int_heuristics, weight=weight, n=4160, k=1088, group=64)
    config = int_heuristics.get_config(layer, m)
    assert config["block_shape"][1:] == (64, 64)
    assert math.prod(config["block_shape"]) >= 4 * math.prod(config["warp_shape"])


@pytest.mark.parametrize("activation,weight", [(dtypes.int4, dtypes.int4), (dtypes.int8, dtypes.uint4)])
@pytest.mark.parametrize("experts", [128, 512])
def test_sm8x_expert_padding_and_large_m_table(int_heuristics, activation, weight, experts):
    layer = _int_layer(int_heuristics, activation, weight, n=1536, k=2048, group=0, num_experts=experts)
    gemm = GemmType.GROUPED_CONTIGUOUS
    for rows in (64, 80, 96, 100, 128):
        config = int_heuristics.get_config(layer, rows * experts, gemm_type=gemm)
        # Above 96 rows two 64-row tiles waste less work than two 96s.
        assert config["block_shape"][0] == (96 if rows in (80, 96) else 64)
        assert _resident_warps(config) >= 8
    intervals = int_heuristics.get_configs(layer, gemm_type=gemm)
    boundary = LARGE_M_ROWS_PER_EXPERT * experts
    for m in (boundary - 1, boundary, 2 * boundary):
        matches = [config for lower, upper, config in intervals if lower < m <= upper]
        assert matches == [int_heuristics.get_config(layer, m, gemm_type=gemm)]
        assert matches[0]["block_shape"][0] == (64 if m < boundary else 128)


@pytest.mark.parametrize("group", [0, 128])
def test_sm8x_moe_dispatch_matches_table(int_heuristics, group):
    layer = _int_layer(int_heuristics, n=2048, group=group, num_experts=8)
    gemm = GemmType.GROUPED_CONTIGUOUS
    intervals = int_heuristics.get_configs(layer, gemm_type=gemm)
    # Random routing can exceed 16 rows on individual experts at a mean of 16.
    config = int_heuristics.get_config(layer, 16 * layer.num_experts, gemm_type=gemm)
    assert config["block_shape"][0] > 16
    for rows in (16, 32, 48, 64, 96, 128, 129, 256):
        for offset in (-1, 0, 1):
            m = rows * layer.num_experts + offset
            matches = [cfg for lower, upper, cfg in intervals if lower < m <= upper]
            assert matches == [int_heuristics.get_config(layer, m, gemm_type=gemm)]


def test_sm8x_moe_uses_shared_tile_estimates(int_heuristics, monkeypatch):
    layer = _int_layer(int_heuristics, n=1536, k=2048, num_experts=128)
    for skew, expected in ((0.0, 48), (1.0, 32)):
        monkeypatch.setattr(int_heuristics, "expert_probability_cv", skew)
        decision = int_heuristics._get_candidate_decision(layer, 4096, gemm_type=GemmType.INDEXED)
        assert decision.problem.expert_probability_cv == skew
        assert decision.selected.block_shape[0] == expected


@pytest.mark.parametrize("experts", [0, 512])
@pytest.mark.parametrize("activation,weight", [(dtypes.int4, dtypes.uint3), (dtypes.int8, dtypes.uint4)])
def test_sm8x_dual_scales_with_zero_point(int_heuristics, experts, activation, weight):
    layer = _int_layer(
        int_heuristics,
        activation,
        weight,
        n=1536,
        k=2048,
        num_experts=experts,
        input_scale_group_size=128,
        has_zero_point=True,
    )
    gemm = GemmType.GROUPED_CONTIGUOUS if experts else GemmType.DENSE
    rows = 64 * experts if experts else 1024
    config = int_heuristics.get_config(layer, rows, gemm_type=gemm)
    assert config["block_shape"][0] == 64
    assert config["warp_shape"][2] == 128
    assert _resident_warps(config) >= 8


@pytest.mark.parametrize(
    "activation,weight,group,k,expected_k",
    [
        (dtypes.int8, dtypes.uint4, 128, 4096, 128),
        (dtypes.int8, dtypes.int8, 128, 4096, 128),
        (dtypes.int4, dtypes.int4, 128, 4096, 128),
        (dtypes.int8, dtypes.uint2, 128, 1088, 64),
        (dtypes.int8, dtypes.uint7, 32, 4096, 64),
        (dtypes.int4, dtypes.uint3, 64, 4096, 128),
    ],
)
def test_sm8x_fixed_reduction_is_independent_of_m(int_heuristics, activation, weight, group, k, expected_k):
    layer = _int_layer(int_heuristics, activation, weight, k=k, group=group)
    for m in (1, 48, 1024, 8192):
        config = int_heuristics.get_config(layer, m, use_batch_invariant=True)
        assert config["block_shape"][2] == config["warp_shape"][2] == expected_k
        assert not config["use_stream_k"]
        if m >= 1024:
            assert config["block_shape"][0] >= 64
            assert _resident_warps(config) >= 8


@pytest.mark.parametrize("group", [0, 64, 128])
def test_sm8x_fixed_reduction_does_not_narrow_warp_n_twice(int_heuristics, group):
    # N supports 128 columns but not 256. Folding a wider proposal into
    # the same tile must not silently halve warp N and change residency.
    layer = _int_layer(int_heuristics, dtypes.int4, dtypes.uint3, n=3968, group=group)
    decision = int_heuristics._get_candidate_decision(layer, 2048, use_batch_invariant=True)
    assert decision.selected.block_shape[1] == 128
    assert all(tile.candidate.warp_shape[1] >= 32 for tile in decision.considered)


@pytest.mark.parametrize("activation,weight", [(dtypes.int4, dtypes.uint2), (dtypes.int8, dtypes.uint1)])
@pytest.mark.parametrize("invariant", [False, True])
def test_sm8x_finer_input_scale_flushes_at_warp_boundary(int_heuristics, activation, weight, invariant):
    warp_k = 512 // activation.num_bits
    layer = _int_layer(int_heuristics, activation, weight, group=2 * warp_k, input_scale_group_size=warp_k)
    for m in (1, 128, 1024):
        config = int_heuristics.get_config(layer, m, use_batch_invariant=invariant)
        assert config["warp_shape"][2] == warp_k
    # The same fine group is legal on both operands. Only an earlier
    # input flush would read the unconverted weight scale.
    fine = dataclasses.replace(layer, input_scale_group_size=warp_k // 2, weight_scale_group_size=warp_k)
    with pytest.raises(ValueError, match="minimum warp K"):
        int_heuristics.get_config(fine, 1024, use_batch_invariant=invariant)
    paired = dataclasses.replace(fine, weight_scale_group_size=warp_k // 2)
    assert int_heuristics.get_config(paired, 1024, use_batch_invariant=invariant)


def test_sm8x_int_dispatch_is_isolated(monkeypatch):
    from humming.tune.sm90 import Sm90Heuristics
    from humming.tune.sm120 import Sm120Heuristics

    assert not Sm80Heuristics._uses_sm8x_int_policy(_w4a16_layer_config(4096, 4096))
    for heuristics in (Sm90Heuristics, Sm120Heuristics):
        layer = _int_layer(heuristics, dtypes.int4, dtypes.int4)
        assert not heuristics._uses_sm8x_int_policy(layer)
    monkeypatch.setattr(DeviceInfo, "sm_version", 89)
    fp8 = _int_layer(Sm89Heuristics, dtypes.float8e4m3, dtypes.float8e4m3)
    assert not Sm89Heuristics._uses_sm8x_int_policy(fp8)
    expected = DeviceHeuristics.get_config.__func__(Sm89Heuristics, fp8, 1024)
    assert Sm89Heuristics.get_config(fp8, 1024) == expected


@pytest.mark.parametrize("batch_invariant", [False, True])
@pytest.mark.parametrize(
    "n,k,group_n,group_k", [(1536, 4096, 192, 128), (4096, 768, 64, 192), (1536, 768, 192, 192)]
)
def test_sm8x_block_scale_addressing(int_heuristics, batch_invariant, n, k, group_n, group_k):
    layer = _int_layer(int_heuristics, n=n, k=k, group=group_k, weight_scale_group_size_n=group_n)
    reduction_widths = set()
    for rows in (1, 32, 1024):
        config = int_heuristics.get_config(layer, rows, use_batch_invariant=batch_invariant)
        block_n, block_k = config["block_shape"][1:]
        warp_n, warp_k = config["warp_shape"][1:]
        # G2S selects the first scale by CTA origin. The S2R offset is
        # relative to that origin and must be valid for every warp lane.
        for column in range(0, n, warp_n):
            origin = column // block_n * block_n
            scale = origin // group_n + (column - origin) // group_n
            assert scale == column // group_n == (column + warp_n - 1) // group_n
        assert group_k % block_k == 0 or block_k % group_k == 0
        if batch_invariant:
            assert not config["use_stream_k"]
            assert block_k == warp_k
            reduction_widths.add(warp_k)
    if batch_invariant:
        assert reduction_widths == {64 if group_k == 192 else 128}


@pytest.mark.parametrize("group_size_n", [0, 1])
def test_sm8x_group_tile_preserves_scale_format(int_heuristics, group_size_n):
    layer = _int_layer(int_heuristics, weight_scale_group_size_n=group_size_n)
    scale_format = layer.use_int_weight_scale
    for rows in (128, 1024):
        config = int_heuristics.get_config(layer, rows)
        # The mainloop promotes at warp K even when the CTA spans a full group.
        assert config["warp_shape"][2] == layer.weight_scale_group_size
        assert layer.use_int_weight_scale == scale_format


@pytest.mark.parametrize("group_n", [32, 96])
def test_sm8x_rejects_incompatible_block_scale_columns(int_heuristics, group_n):
    layer = _int_layer(int_heuristics, n=1536, weight_scale_group_size_n=group_n)
    with pytest.raises(ValueError, match="multiple of 64"):
        int_heuristics.get_config(layer, 32)
