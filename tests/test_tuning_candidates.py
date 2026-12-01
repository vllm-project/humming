import dataclasses
import itertools
import random

import pytest

from humming import dtypes
from humming.config import GemmType, LayerConfig
from humming.tune.candidate import (
    DeviceProfile,
    ScheduleCandidate,
    TuningDecision,
    TuningProblem,
    analyze_candidate,
    fit_pipeline_stages,
    get_geometry_rejection_reasons,
    get_problem_rejection_reasons,
)


def _layer(
    *,
    shape_n: int = 512,
    shape_k: int = 256,
    a_dtype=dtypes.bfloat16,
    b_dtype=dtypes.float4e2m1,
    as_dtype=None,
    bs_dtype=dtypes.float8e4m3,
    input_scale_group_size: int = 0,
    weight_scale_group_size: int = 16,
) -> LayerConfig:
    return LayerConfig(
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=8,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        c_dtype=dtypes.bfloat16,
        as_dtype=as_dtype,
        bs_dtype=bs_dtype,
        input_scale_group_size=input_scale_group_size,
        weight_scale_group_size=weight_scale_group_size,
        sm_version=90,
    )


def _problem(
    *,
    layer_config: LayerConfig | None = None,
    max_smem_size: int = 227 * 1024,
    max_threads_per_sm: int = 2048,
) -> TuningProblem:
    return TuningProblem(
        layer_config=layer_config or _layer(),
        shape_m=4,
        gemm_type=GemmType.INDEXED,
        device=DeviceProfile(
            name="H200",
            sm_version=90,
            num_sms=132,
            max_smem_size=max_smem_size,
            max_threads_per_sm=max_threads_per_sm,
        ),
    )


def _candidate(**updates) -> ScheduleCandidate:
    config = {
        "block_shape": (8, 128, 128),
        "warp_shape": (8, 32, 64),
        "use_stream_k": False,
        "num_stages": 3,
        "num_ctas_per_sm": 2,
    }
    config.update(updates)
    return ScheduleCandidate.from_config("indexed_a16", config)


@pytest.mark.parametrize("block_n", [32, 64, 128])
def test_mma_group_scale_packing_limits_block_n(block_n):
    layer = dataclasses.replace(
        _layer(a_dtype=dtypes.float8e4m3, bs_dtype=dtypes.bfloat16, weight_scale_group_size=64),
        sm_version=89,
        use_packed_k_layout=False,
    )
    reasons = get_geometry_rejection_reasons(layer, (64, block_n, 128), (64, 16, 128))
    expected_rejection = block_n < 64 and not layer.should_apply_bs_on_c
    assert ("MMA group scales require block_n >= 64" in reasons) == expected_rejection


def test_schedule_candidate_is_immutable_and_updates_config():
    config = {
        "block_shape": (8, 128, 128),
        "use_stream_k": False,
        "wgmma_use_late_as": False,
        "wgmma_split_issue_wait": False,
        "warp_shape": (8, 32, 64),
    }
    candidate = ScheduleCandidate.from_config("base", config)
    updated = candidate.with_updates(
        candidate_id="three_stage",
        warp_shape=(8, 32, 32),
        num_stages=3,
        wgmma_use_late_as=True,
        wgmma_split_issue_wait=True,
    )

    assert candidate.to_config() == config
    assert updated.to_config() == config | {
        "warp_shape": (8, 32, 32),
        "num_stages": 3,
        "wgmma_use_late_as": True,
        "wgmma_split_issue_wait": True,
    }
    assert updated.candidate_id == "three_stage"
    with pytest.raises(dataclasses.FrozenInstanceError):
        candidate.candidate_id = "mutated"

    direct = ScheduleCandidate(
        candidate_id="direct",
        block_shape=(8, 128, 128),
        warp_shape=(8, 32, 64),
    )
    assert direct.to_config()["block_shape"] == (8, 128, 128)


def test_analysis_reports_resources_grid_and_selected_config():
    problem = _problem()
    candidate = _candidate()
    analysis = analyze_candidate(problem, candidate)
    decision = TuningDecision(
        problem=problem,
        family="indexed_a16",
        selected=candidate,
        considered=(analysis,),
        reason="measured small-M schedule",
    )

    assert analysis.legal
    assert analysis.num_math_threads == 256
    assert analysis.num_load_threads == 256
    assert analysis.num_threads == 256
    assert analysis.smem_size > 0
    assert analysis.num_output_tiles == 16
    assert analysis.thread_smem_cta_limit >= 2
    assert analysis.waves == 1
    assert decision.selected_analysis is analysis
    assert decision.to_config() == candidate.to_config()


def test_pipeline_fit_uses_the_shared_smem_analysis():
    problem = _problem()
    candidate = _candidate(num_stages=4, num_ctas_per_sm=1)
    stage_three = candidate.with_updates(num_stages=3)
    stage_three_smem = analyze_candidate(problem, stage_three).smem_size
    constrained = dataclasses.replace(
        problem,
        device=dataclasses.replace(
            problem.device,
            max_smem_size=stage_three_smem,
        ),
    )

    fitted = fit_pipeline_stages(constrained, candidate)

    assert fitted.num_stages == 3


@pytest.mark.parametrize(
    ("block_shape", "warp_shape"),
    [
        ((8, 0, 64), (8, 32, 64)),
        ((8, 192, 64), (8, 32, 64)),
        ((8, 128, 192), (8, 32, 64)),
        ((8, 128, 96), (8, 32, 64)),
        ((8, 384, 64), (8, 32, 64)),
        ((8, 64, 64), (8, 16, 64)),
    ],
)
def test_geometry_validator_rejects_invalid_shapes(block_shape, warp_shape):
    reasons = get_geometry_rejection_reasons(
        _layer(),
        block_shape,
        warp_shape,
    )

    assert reasons


@pytest.mark.parametrize("warp_k", [64, 128, 256])
def test_packed_k_geometry_requires_k128(warp_k):
    layer = _layer(
        a_dtype=dtypes.float8e4m3,
        bs_dtype=dtypes.bfloat16,
        input_scale_group_size=128,
        weight_scale_group_size=128,
    )
    assert layer.use_packed_k_layout
    reasons = get_geometry_rejection_reasons(layer, (64, 64, 256), (64, 16, warp_k))
    if warp_k == 128:
        assert not reasons
    else:
        assert "use_packed_k_layout requires warp_k=128" in reasons


def test_analysis_rejects_scale_group_that_does_not_nest_tile():
    problem = _problem(layer_config=_layer(weight_scale_group_size=96))
    analysis = analyze_candidate(problem, _candidate())

    assert not analysis.launchable


def test_analysis_checks_device_resource_limits():
    problem = _problem(max_threads_per_sm=256)
    analysis = analyze_candidate(problem, _candidate())

    assert analysis.launchable
    assert not analysis.meets_resource_target
    assert analysis.thread_smem_cta_limit < analysis.candidate.num_ctas_per_sm


def test_analysis_treats_per_cta_smem_overflow_as_hard_violation():
    analysis = analyze_candidate(_problem(max_smem_size=1024), _candidate())

    assert not analysis.launchable


def test_geometry_rejects_partial_input_scale_group():
    layer = _layer(
        shape_n=2880,
        shape_k=2880,
        a_dtype=dtypes.float8e4m3,
        as_dtype=dtypes.float32,
        bs_dtype=dtypes.float8e8m0,
        input_scale_group_size=128,
        weight_scale_group_size=32,
    )

    reasons = get_problem_rejection_reasons(layer)

    assert reasons


def test_geometry_rejects_e8m0_scales_on_wgmma():
    layer = _layer(
        a_dtype=dtypes.float8e4m3,
        as_dtype=dtypes.float8e8m0,
        bs_dtype=dtypes.float8e8m0,
        input_scale_group_size=32,
        weight_scale_group_size=32,
    )

    reasons = get_problem_rejection_reasons(layer)

    assert reasons


def test_problem_rejects_scale_groups_smaller_than_mma_k():
    layer = _layer(
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.uint4,
        as_dtype=dtypes.float32,
        bs_dtype=dtypes.float32,
        input_scale_group_size=16,
        weight_scale_group_size=16,
    )

    reasons = get_problem_rejection_reasons(layer)

    assert len(reasons) == 2


def test_geometry_allows_integer_wgmma_warp_m_eight():
    layer = _layer(
        a_dtype=dtypes.int8,
        b_dtype=dtypes.uint4,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=64,
    )

    reasons = get_geometry_rejection_reasons(
        layer,
        block_shape=(8, 128, 64),
        warp_shape=(8, 32, 64),
    )

    assert not reasons


def test_analysis_rejects_more_than_1024_threads():
    analysis = analyze_candidate(
        _problem(),
        _candidate(
            block_shape=(64, 512, 256),
            warp_shape=(8, 32, 64),
            num_ctas_per_sm=1,
        ),
    )

    assert analysis.num_threads > 1024
    assert not analysis.launchable


@pytest.mark.parametrize(
    "updates",
    [
        {
            "num_stages": 2,
            "use_warp_spec": True,
            "use_tma": True,
        },
        {"multi_cast_size_a": 2},
        {
            "block_shape": (8, 128, 64),
            "warp_shape": (8, 32, 16),
            "use_warp_spec": True,
            "use_tma": True,
        },
    ],
    ids=["pipeline-depth", "indexed-multicast", "warp-iterations"],
)
def test_analysis_rejects_invalid_pipeline_and_transfer_modes(updates):
    analysis = analyze_candidate(_problem(), _candidate(**updates))

    assert not analysis.launchable


def test_decision_rejects_an_illegal_selection():
    problem = _problem()
    candidate = _candidate(block_shape=(8, 64, 128))
    analysis = analyze_candidate(problem, candidate)

    with pytest.raises(ValueError):
        TuningDecision(
            problem=problem,
            family="indexed_a16",
            selected=candidate,
            considered=(analysis,),
            reason="invalid",
        )


@pytest.mark.parametrize(
    "sm_version,a_dtype,b_dtype,group_size,scale_dtype,packed_k,use_f16_accum,has_zero_point,expected",
    (
        (90, "bfloat16", "uint4", 128, "bfloat16", False, False, False, {"mma", "wgmma"}),
        (90, "float8e4m3", "uint4", 128, "bfloat16", True, False, False, {"wgmma"}),
        (90, "int4", "int4", 0, "bfloat16", False, False, False, {"mma"}),
        (103, "bfloat16", "uint4", 128, "bfloat16", False, False, False, {"mma", "umma"}),
        (103, "float8e4m3", "float8e4m3", 0, "bfloat16", False, False, False, {"mma", "umma"}),
        (103, "float8e4m3", "float4e2m1", 32, "float8e8m0", False, False, False, {"umma"}),
        (100, "float8e3m4", "float3e1m1", 0, "bfloat16", False, False, False, {"umma"}),
        (103, "float8e3m4", "float3e2m0", 0, "bfloat16", False, False, False, {"umma"}),
        (103, "float8e4m3", "float3e1m1", 0, "bfloat16", False, False, False, {"mma", "umma"}),
        (100, "int8", "uint4", 0, "bfloat16", False, False, False, {"mma", "umma"}),
        (100, "int8", "uint4", 0, "bfloat16", False, False, True, {"mma", "umma"}),
        (110, "int8", "uint7", 0, "bfloat16", False, False, True, {"mma", "umma"}),
        (103, "int8", "uint4", 0, "bfloat16", False, False, False, {"mma"}),
        (103, "float16", "uint4", 128, "float16", False, True, False, {"mma"}),
        (120, "float4e2m1", "float4e2m1", 32, "float8e8m0", False, False, False, {"mxmma"}),
        (100, "float8e3m4", "uint5", 32, "float8e8m0", False, False, True, {"umma"}),
        (103, "float8e4m3", "uint4", 32, "float8e8m0", False, False, True, {"umma"}),
        (103, "float8e5m2", "uint3", 32, "float8e8m0", False, False, True, {"umma"}),
        (103, "float8e4m3", "uint4", 0, "bfloat16", False, False, True, {"mma", "umma"}),
        (100, "float4e2m1", "uint2", 16, "float8e4m3", False, False, True, {"umma"}),
        (103, "float4e2m1", "uint2", 32, "float8e8m0", False, False, True, {"umma"}),
        (120, "float4e0m3", "uint3", 16, "float8e4m3", False, False, True, {"mxmma"}),
        (90, "float8e4m3", "float8e5m2", 0, "bfloat16", False, False, False, {"mma", "wgmma"}),
        (90, "float8e5m2", "uint5", 0, "bfloat16", False, False, False, {"mma", "wgmma"}),
        (100, "float8e5m2", "uint6", 0, "bfloat16", False, False, False, {"umma"}),
        (100, "float8e5m2", "uint5", 0, "bfloat16", False, False, True, {"umma"}),
        (100, "float8e4m3", "float8e3m4", 0, "bfloat16", False, False, False, {"umma"}),
        (120, "float8e5m2", "uint5", 0, "bfloat16", False, False, False, {"mxmma"}),
        (120, "float8e5m2", "uint5", 64, "bfloat16", False, False, True, {"mma"}),
        (120, "float8e4m3", "float8e5m2", 0, "bfloat16", False, False, False, {"mxmma"}),
        (120, "float4e2m1", "float4e0m3", 16, "float8e8m0", False, False, False, {"mxmma"}),
    ),
)
def test_sampled_backends_match_fixed_layout(
    sm_version,
    a_dtype,
    b_dtype,
    group_size,
    scale_dtype,
    packed_k,
    use_f16_accum,
    has_zero_point,
    expected,
    monkeypatch,
):
    from humming.config import ComputeConfig
    from humming.device import DeviceInfo, current_device
    from humming.kernel.humming import HummingKernel
    from humming.testing import tuning

    if current_device.sm_version != sm_version:
        pytest.skip(f"Requires SM{sm_version}, got SM{current_device.sm_version}")

    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 132))
    monkeypatch.setattr(DeviceInfo, "is_ppu", property(lambda self: False))
    monkeypatch.setattr(DeviceInfo, "max_registers_per_sm", property(lambda self: 65536))
    monkeypatch.setattr(HummingKernel, "_instances", {})
    monkeypatch.setattr(HummingKernel, "prepare", lambda self: None)
    monkeypatch.setattr(HummingKernel, "register_kernel", lambda self: None)
    layer = LayerConfig(
        sm_version=sm_version,
        shape_n=512,
        shape_k=512,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        c_dtype="float16" if use_f16_accum else "bfloat16",
        bs_dtype=scale_dtype,
        weight_scale_group_size=group_size,
        use_packed_k_layout=packed_k,
        has_zero_point=has_zero_point,
    )
    compute = ComputeConfig(gemm_type=GemmType.DENSE, use_f16_accum=use_f16_accum)
    configs = tuning.sample_test_tuning_configs(layer, compute, sample_size=20)
    assert len(configs) == 20
    assert {config["mma_type"] for config in configs} == expected
    assert {config["evict_weights_first"] for config in configs} == {False, True}
    assert "mma_type" not in layer.to_dict()
    for config in configs:
        # Exercise the real kernel validators and code generation without compiling.
        tuning_values = tuning.create_tuning_config(config).to_dict()
        kernel = HummingKernel(**(layer.to_dict() | compute.to_dict() | tuning_values))
        assert kernel.mma_type.value == config["mma_type"]
        assert kernel.use_raw_weight == layer.use_raw_weight
        assert kernel.evict_weights_first == config["evict_weights_first"]


@pytest.mark.parametrize("sample_size", (None, 32))
def test_sampled_umma_covers_cooperative_and_dequant_options(sample_size):
    from humming.config import ComputeConfig
    from humming.device import current_device
    from humming.testing import tuning

    if current_device.sm_version != 103:
        pytest.skip(f"Requires SM103, got SM{current_device.sm_version}")

    layer = LayerConfig(
        sm_version=103,
        shape_n=512,
        shape_k=512,
        a_dtype="bfloat16",
        b_dtype="uint4",
        c_dtype="bfloat16",
        weight_scale_group_size=128,
    )
    compute = ComputeConfig(gemm_type=GemmType.INDEXED, use_batch_invariant=True)
    layer = dataclasses.replace(layer, num_experts=4)
    sample_options = {} if sample_size is None else {"sample_size": sample_size}
    configs = tuning.sample_test_tuning_configs(layer, compute, **sample_options)
    assert tuning.NUM_SAMPLED_TUNING_CONFIGS == 100
    assert len(configs) == (sample_size or tuning.NUM_SAMPLED_TUNING_CONFIGS)
    umma_configs = [config for config in configs if config["mma_type"] == "umma"]
    for name in ("umma_cta_group_size", "umma_num_dequant_warpgroups", "output_chunk_rows"):
        assert {config[name] for config in umma_configs} == set(tuning.SAMPLED_TUNING_VALUES[name])
    assert {config["use_tma_b"] for config in umma_configs} == {False, True}
    assert {config["evict_weights_first"] for config in umma_configs} == {False, True}
    assert any(config["block_shape"][2] == 32 for config in umma_configs)
    assert {3, 5} <= {config["num_stages"] for config in umma_configs}
    for config in configs:
        assert not config["use_stream_k"]
        assert not config["use_tma_a"] and not config["use_tma_c"]
        assert config["block_shape"][2] == config["warp_shape"][2]
    assert configs == tuning.sample_test_tuning_configs(layer, compute, **sample_options)


@pytest.mark.parametrize("output_chunk_rows", (-32, 8, 16, 24, 48, 288))
def test_output_chunk_rows_rejects_invalid_heights(output_chunk_rows):
    from humming.config import TuningConfig

    with pytest.raises(AssertionError, match="multiple of 32"):
        TuningConfig(
            block_shape=(64, 128, 128),
            warp_shape=(32, 32, 64),
            output_chunk_rows=output_chunk_rows,
        )


@pytest.mark.parametrize("sm_version", (100, 103, 107, 110))
@pytest.mark.parametrize(
    "a_dtype,b_dtype,small_m_backend,shape_n",
    (
        (dtypes.bfloat16, dtypes.uint4, "mma", 256),
        (dtypes.float16, dtypes.uint4, "mma", 256),
        (dtypes.int8, dtypes.int8, "mma", 256),
        (dtypes.float8e4m3, dtypes.float8e4m3, "umma", 256),
        (dtypes.float8e4m3, dtypes.float4e2m1, "umma", 256),
        (dtypes.float4e2m1, dtypes.float4e2m1, "umma", 256),
        (dtypes.float8e3m4, dtypes.float8e3m4, "umma", 256),
        (dtypes.float8e3m4, dtypes.float6e2m3, "umma", 256),
        (dtypes.float8e4m3, dtypes.float8e5m2, "mma", 192),
        (dtypes.float8e5m2, dtypes.float8e4m3, "mma", 192),
        (dtypes.float8e5m2, dtypes.float5e0m4, "mma", 192),
        (dtypes.float8e5m2, dtypes.uint5, "mma", 192),
    ),
)
def test_umma_architecture_selection(sm_version, a_dtype, b_dtype, small_m_backend, shape_n, monkeypatch):
    from humming.config import MmaType
    from humming.config.mma import get_default_mma_type
    from humming.device import current_device
    from humming.tune.sm100 import Sm100Heuristics

    if current_device.sm_version != sm_version:
        pytest.skip(f"Requires SM{sm_version}, got SM{current_device.sm_version}")

    scale_config = {}
    if a_dtype == dtypes.float4e2m1:
        scale_config = dict(
            as_dtype=dtypes.float8e4m3,
            bs_dtype=dtypes.float8e4m3,
            input_scale_group_size=16,
            weight_scale_group_size=16,
            input_quant_mode="dynamic_group",
        )
    config = LayerConfig(
        sm_version=sm_version,
        shape_n=shape_n,
        shape_k=256,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        c_dtype=a_dtype if a_dtype.num_bits == 16 else dtypes.bfloat16,
        **scale_config,
    )
    expected = MmaType.MMA if a_dtype == dtypes.int8 and sm_version in (103, 107) else MmaType.UMMA
    assert get_default_mma_type(config) == expected

    monkeypatch.delenv("HUMMING_TEST_TUNING_SOURCE", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    if a_dtype == dtypes.int8:
        small_m_backend = expected.value
    large_m_backend = expected.value if shape_n % 128 == 0 else "mma"
    for shape_m, backend in ((17, small_m_backend), (257, large_m_backend)):
        tuning = Sm100Heuristics.get_config(config, shape_m)
        assert tuning["mma_type"] == backend


@pytest.mark.parametrize(
    "sm_version,a_dtype,shape_n,use_f16_accum,expected",
    (
        (103, "bfloat16", 256, False, "umma"),
        (103, "float16", 256, False, "umma"),
        (103, "float16", 256, True, "mma"),
        (103, "bfloat16", 192, False, "mma"),
        (90, "bfloat16", 256, False, "wgmma"),
        (80, "bfloat16", 256, False, "mma"),
    ),
)
@pytest.mark.parametrize("tuning_source", ("heuristic", "heuristic+batch_invariant"))
def test_heuristic_tests_prefer_available_backend(
    sm_version, a_dtype, shape_n, use_f16_accum, expected, monkeypatch, tuning_source
):
    from humming.config import ComputeConfig
    from humming.device import DeviceInfo, current_device
    from humming.testing import tuning
    from humming.tune import get_heuristics_class
    from humming.tune.sm90 import Sm90Heuristics

    if current_device.sm_version != sm_version:
        pytest.skip(f"Requires SM{sm_version}, got SM{current_device.sm_version}")

    monkeypatch.setenv("HUMMING_TEST_TUNING_SOURCE", tuning_source)
    monkeypatch.setattr(DeviceInfo, "is_ppu", property(lambda self: False))
    layer = LayerConfig(
        shape_n=shape_n,
        shape_k=1024,
        sm_version=sm_version,
        a_dtype=a_dtype,
        b_dtype="uint4",
        c_dtype=a_dtype,
        weight_scale_group_size=128,
    )
    compute = ComputeConfig(gemm_type=GemmType.DENSE, use_f16_accum=use_f16_accum)
    configs = tuning.generate_heuristics_configs(layer, compute, (1, 17, 257))
    expected_backends = {expected}
    if get_heuristics_class() is Sm90Heuristics:
        expected_backends.add("mma")
    assert {config["mma_type"] for config in configs} == expected_backends


@pytest.mark.parametrize("a_dtype,expected", [("int4", "mma"), ("int8", "wgmma"), ("bfloat16", "wgmma")])
def test_sm90_default_backend_supports_activation(a_dtype, expected):
    from humming.config.mma import get_default_mma_type

    layer = LayerConfig(
        sm_version=90,
        shape_n=256,
        shape_k=256,
        a_dtype=a_dtype,
        b_dtype="uint4",
        c_dtype="bfloat16",
    )
    assert get_default_mma_type(layer).value == expected


@pytest.mark.parametrize("registers_per_sm,expected", [(65536, False), (131072, True)])
def test_device_register_budget(registers_per_sm, expected, monkeypatch):
    from humming.config import ComputeConfig, TuningConfig
    from humming.config.mma import get_register_budget_error
    from humming.device import DeviceInfo
    from humming.testing import tuning

    monkeypatch.setattr(DeviceInfo, "max_registers_per_sm", property(lambda self: registers_per_sm))
    monkeypatch.setattr(DeviceInfo, "max_threads_per_sm", property(lambda self: 2048))
    monkeypatch.setattr(tuning, "fits_device_smem", lambda *args: True)
    layer = LayerConfig(
        sm_version=80,
        shape_n=1024,
        shape_k=1024,
        a_dtype="int8",
        b_dtype="int8",
        c_dtype="float16",
    )
    config = TuningConfig(
        mma_type="mma",
        block_shape=(64, 128, 128),
        warp_shape=(64, 32, 64),
        num_ctas_per_sm=4,
        use_warp_spec=False,
        use_tma=False,
    )
    assert (get_register_budget_error(layer, config) is None) == expected
    assert tuning._fits_device_resources(layer, ComputeConfig(), (config.to_dict(), {})) == expected

    problem = _problem(layer_config=layer)
    problem = dataclasses.replace(
        problem,
        device=dataclasses.replace(problem.device, max_registers_per_sm=registers_per_sm),
    )
    schedule = _candidate(
        mma_type="mma",
        block_shape=config.block_shape,
        warp_shape=config.warp_shape,
        num_ctas_per_sm=config.num_ctas_per_sm,
    )
    analysis = analyze_candidate(problem, schedule)
    has_register_error = any(
        reason.startswith("register budget exceeded:") for reason in analysis.rejection_reasons
    )
    assert has_register_error == (not expected)


@pytest.mark.parametrize("num_ctas,expected", [(3, True), (4, False)])
def test_sampled_wgmma_register_headroom(num_ctas, expected, monkeypatch):
    from humming.config import ComputeConfig, TuningConfig
    from humming.config.mma import get_register_budget_error
    from humming.device import DeviceInfo
    from humming.testing import tuning

    monkeypatch.setattr(DeviceInfo, "max_registers_per_sm", property(lambda self: 65536))
    monkeypatch.setattr(DeviceInfo, "max_threads_per_sm", property(lambda self: 2048))
    monkeypatch.setattr(tuning, "fits_device_smem", lambda *args: True)
    layer = _layer(a_dtype=dtypes.float8e4m3)
    config = TuningConfig(
        mma_type="wgmma",
        block_shape=(192, 256, 128),
        warp_shape=(192, 64, 128),
        num_stages=4,
        num_ctas_per_sm=num_ctas,
        use_warp_spec=False,
    )
    assert get_register_budget_error(layer, config) is None
    assert tuning._fits_device_resources(layer, ComputeConfig(), (config.to_dict(), {})) == expected


@pytest.mark.parametrize("sm_version", (120, 121))
@pytest.mark.parametrize("compiler_version", ((13, 0), (13, 1)))
@pytest.mark.parametrize(
    "a_dtype,b_dtype,input_group,weight_group,scale_dtype,requires_13_1",
    (
        ("float4e2m1", "float4e2m1", 16, 16, "float8e8m0", True),
        ("float4e0m3", "float4e0m3", 16, 16, "float8e8m0", True),
        ("float4e2m1", "float4e0m3", 16, 16, "float8e8m0", True),
        ("float4e0m3", "float4e2m1", 16, 16, "float8e4m3", False),
        ("float4e2m1", "float4e0m3", 16, 16, "float8e4m3", False),
        ("float4e2m1", "float4e2m1", 32, 32, "float8e8m0", False),
        ("float8e4m3", "float4e2m1", 32, 32, "float8e8m0", False),
        ("float4e0m3", "float4e0m3", 16, 0, "float8e8m0", True),
        ("float4e0m3", "float4e0m3", 0, 16, "float8e4m3", False),
        ("float4e2m1", "float4e2m1", 0, 0, "float8e8m0", False),
        ("float4e0m3", "float4e0m3", 0, 0, "float8e8m0", True),
        ("float4e2m1", "float4e0m3", 0, 0, "float8e8m0", True),
    ),
)
def test_mxmma_compiler_version_matches_scale_format(
    sm_version,
    compiler_version,
    a_dtype,
    b_dtype,
    input_group,
    weight_group,
    scale_dtype,
    requires_13_1,
    monkeypatch,
):
    import humming.kernel.humming as kernel_module
    import humming.testing.runner as runner_module
    from humming.config import ComputeConfig, TuningConfig
    from humming.device import current_device
    from humming.kernel.humming import HummingKernel
    from humming.testing import KernelTestCase, KernelTestRunner, skip_if_unsupported

    if current_device.sm_version != sm_version:
        pytest.skip(f"Requires SM{sm_version}, got SM{current_device.sm_version}")

    monkeypatch.setattr(kernel_module, "_cuda_compiler_version", lambda _: compiler_version)
    monkeypatch.setattr(runner_module, "_cuda_compiler_version", lambda _: compiler_version)
    monkeypatch.setattr(HummingKernel, "_instances", {})
    prepared = []
    monkeypatch.setattr(HummingKernel, "prepare", lambda self: prepared.append(self))
    monkeypatch.setattr(HummingKernel, "register_kernel", lambda self: None)
    layer = LayerConfig(
        sm_version=sm_version,
        shape_n=256,
        shape_k=256,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        c_dtype="bfloat16",
        as_dtype=scale_dtype if input_group else None,
        bs_dtype=scale_dtype if weight_group else "bfloat16",
        input_scale_group_size=input_group,
        weight_scale_group_size=weight_group,
    )
    compute = ComputeConfig(gemm_type=GemmType.DENSE)
    tuning = TuningConfig(
        mma_type="mxmma",
        block_shape=(32, 64, 128),
        warp_shape=(32, 32, 128),
        num_stages=2,
        use_stream_k=False,
    )
    kernel_args = layer.to_dict() | compute.to_dict() | tuning.to_dict()
    should_reject = requires_13_1 and compiler_version < (13, 1)
    message = "scale_vec::4X and UE8M0 scales requires CUDA 13.1"
    if should_reject:
        with pytest.raises(AssertionError, match=message):
            HummingKernel(**kernel_args)
        assert not prepared
    else:
        kernel = HummingKernel(**kernel_args)
        assert prepared == [kernel]
        if requires_13_1:
            assert "kind::mxf4nvf4.block_scale.scale_vec::4X" in kernel.code
            assert ".f32.e2m1.e2m1.f32.ue8m0" in kernel.code

    # Hardware-only checks must not reject every E0M3 configuration on SM121.
    skip_if_unsupported(a_dtype=layer.a_dtype, mma_type="mxmma")
    monkeypatch.setattr(KernelTestRunner, "prepare_weight", lambda self: None)
    monkeypatch.setenv("HUMMING_TEST_TUNING_SOURCE", "sampled")

    def stop_before_sampling(*args, **kwargs):
        raise RuntimeError("reached tuning generation")

    monkeypatch.setattr(runner_module, "sample_test_tuning_configs", stop_before_sampling)
    case = KernelTestCase(name="mxmma-version", layer_config=layer, compute_config=compute)
    runner = KernelTestRunner(case)
    if should_reject:
        with pytest.raises(pytest.skip.Exception, match=message):
            runner.prepare_kernels((1,))
    else:
        with pytest.raises(RuntimeError, match="reached tuning generation"):
            runner.prepare_kernels((1,))


@pytest.mark.parametrize("seed", [0, 17, 2026])
@pytest.mark.parametrize("max_count", [None, 0, 1, 4, 100])
def test_pairwise_selection_covers_pairs_within_budget(seed, max_count):
    from humming.testing.tuning import _get_covered_pairs, _select_pairwise

    fields = ("mma_type", "use_stream_k", "num_ctas_per_sm", "output_chunk_rows")
    values = itertools.product(("mma", "umma"), (False, True), (1, 2), (None, 32))
    signatures = (dict(zip(fields, item, strict=True)) for item in values)
    candidates = [({"index": index}, signature) for index, signature in enumerate(signatures)]
    selected = _select_pairwise(candidates, random.Random(seed), max_count=max_count)

    assert selected == _select_pairwise(candidates, random.Random(seed), max_count=max_count)
    assert len({config["index"] for config, _ in selected}) == len(selected)
    if max_count is not None:
        assert len(selected) <= max_count
    if max_count is None or max_count >= len(candidates):
        available = set().union(*(_get_covered_pairs(candidate) for candidate in candidates))
        covered = set().union(*(_get_covered_pairs(candidate) for candidate in selected))
        assert covered == available


def test_pairwise_selection_without_pairs():
    from humming.testing.tuning import _select_pairwise

    assert _select_pairwise([], random.Random(0)) == []
    candidates = [({}, {}), ({"num_stages": 2}, {"num_stages": 2})]
    assert _select_pairwise(candidates, random.Random(0)) == []


def test_sampled_pool_bounds_work_without_losing_parameter_values(monkeypatch):
    from humming.config import MmaType
    from humming.testing import tuning

    def group(name, count):
        return [({}, {"mma_type": "mma", name: value}) for value in range(count)]

    sizes = {"geometry": 40, "transfer": 12, "scheduling": 24}
    for name, count in sizes.items():
        candidates = group(name, count)
        monkeypatch.setattr(tuning, f"_generate_{name}_candidates", lambda *args, rows=candidates: rows)
    monkeypatch.setattr(tuning, "_get_seed", lambda *args: 2026)
    attempts = 0

    def combine(layer, compute, items):
        nonlocal attempts
        attempts += 1
        signature = {}
        for _, values in items:
            signature.update(values)
        if signature["geometry"] % 4 == signature["scheduling"] % 4:
            return None
        return signature, signature

    monkeypatch.setattr(tuning, "_try_combine_candidate", combine)
    pool = tuning._enumerate_backend_candidates(None, None, MmaType.MMA, sample_size=20)
    assert len(pool) == 512
    assert attempts < 5000  # The reduced Cartesian product has over 100,000 combinations.
    assert len({tuple(sorted(signature.items())) for _, signature in pool}) == len(pool)
    for name, count in sizes.items():
        assert {signature[name] for _, signature in pool} == set(range(count))
    assert all(config["geometry"] % 4 != config["scheduling"] % 4 for config, _ in pool)


def _device_profile(
    name: str,
    sm_version: int,
    num_sms: int,
    *,
    max_smem_size: int = 232448,
    l2_cache_size: int = 60 * 1024 * 1024,
    is_ppu: bool = False,
) -> DeviceProfile:
    return DeviceProfile(
        name=name,
        sm_version=sm_version,
        num_sms=num_sms,
        max_smem_size=max_smem_size,
        max_threads_per_sm=2048,
        max_registers_per_sm=65536,
        l2_cache_size=l2_cache_size,
        is_ppu=is_ppu,
    )


@pytest.mark.parametrize(
    ("device_name", "sm_version", "num_sms", "expected_names"),
    [
        ("NVIDIA H100 80GB HBM3", 90, 132, ["sm90_wgmma", "sm90_mma"]),
        ("NVIDIA H200", 90, 132, ["sm90_wgmma", "sm90_mma"]),
        ("NVIDIA L20X", 90, 132, ["sm90_wgmma", "sm90_mma"]),
        ("NVIDIA H20", 90, 78, ["sm90_h20_wgmma", "sm90_h20_mma"]),
        ("NVIDIA B200", 100, 148, ["sm10x_umma", "sm10x_mma"]),
        ("NVIDIA B300 SXM6 AC", 103, 148, ["sm10x_umma", "sm10x_mma"]),
        ("NVIDIA Thor", 110, 80, ["sm10x_umma", "sm10x_mma"]),
    ],
)
def test_default_mma_strategies_match_hopper_and_blackwell_devices(
    device_name, sm_version, num_sms, expected_names
):
    from humming.tune.strategies import get_default_strategies

    device = _device_profile(device_name, sm_version, num_sms)
    layer = LayerConfig(
        sm_version=sm_version,
        shape_n=4096,
        shape_k=4096,
        a_dtype=dtypes.float16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.float16,
        weight_scale_group_size=128,
    )
    problem = TuningProblem(
        layer_config=layer,
        shape_m=16,
        gemm_type=GemmType.DENSE,
        device=device,
    )
    matching = [strategy.name for strategy in get_default_strategies() if strategy.is_applicable(problem)]
    assert matching == expected_names


@pytest.mark.parametrize(
    "sm_version,device_name,num_sms",
    [(90, "NVIDIA H200", 132), (90, "NVIDIA H20", 78), (103, "NVIDIA B300 SXM6 AC", 148)],
)
def test_sm90_and_sm10x_mma_applicability_scope(sm_version, device_name, num_sms):
    from humming.tune.strategies.mma import Sm10xMmaStrategy, Sm90H20MmaStrategy, Sm90MmaStrategy

    strategy = (
        Sm10xMmaStrategy()
        if sm_version >= 100
        else (
            Sm90H20MmaStrategy() if "H20" in device_name and "H200" not in device_name else Sm90MmaStrategy()
        )
    )
    device = _device_profile(device_name, sm_version, num_sms)

    def make_problem(layer_kwargs: dict, **prob_kwargs) -> TuningProblem:
        layer = LayerConfig(sm_version=sm_version, shape_n=4096, shape_k=4096, **layer_kwargs)
        defaults = {"shape_m": 64, "gemm_type": GemmType.DENSE, "device": device}
        return TuningProblem(layer_config=layer, **(defaults | prob_kwargs))

    # Supported A16 & INT8 dense configurations
    assert strategy.is_applicable(
        make_problem(dict(a_dtype="float16", b_dtype="uint4", c_dtype="float16", weight_scale_group_size=128))
    )
    assert strategy.is_applicable(
        make_problem(
            dict(a_dtype="float16", b_dtype="uint4", c_dtype="float16", weight_scale_group_size=128),
            use_f16_accum=True,
        )
    )
    assert strategy.is_applicable(
        make_problem(
            dict(
                a_dtype="bfloat16",
                b_dtype="uint4",
                c_dtype="bfloat16",
                weight_scale_group_size=32,
                has_zero_point=True,
                is_fp_zero_point=True,
                has_bias=True,
            )
        )
    )
    assert strategy.is_applicable(make_problem(dict(a_dtype="int8", b_dtype="int8", c_dtype="float16")))
    assert strategy.is_applicable(make_problem(dict(a_dtype="int8", b_dtype="uint2", c_dtype="float16")))
    assert strategy.is_applicable(
        make_problem(
            dict(
                a_dtype="int8",
                b_dtype="float4e2m1",
                c_dtype="float16",
                bs_dtype="float8e8m0",
                weight_scale_group_size=32,
                use_fused_e8m0_scale=True,
            )
        )
    )

    assert strategy.is_applicable(make_problem(dict(a_dtype="int4", b_dtype="int4", c_dtype="float16")))
    assert strategy.is_applicable(
        make_problem(
            dict(
                a_dtype="int4",
                b_dtype="int4",
                c_dtype="float16",
                weight_scale_group_size=128,
            )
        )
    )
    assert strategy.is_applicable(
        make_problem(
            dict(
                a_dtype="int4",
                b_dtype="int4",
                c_dtype="float16",
                weight_scale_group_size=64,
                input_scale_group_size=64,
            )
        )
    )
    assert strategy.is_applicable(
        make_problem(
            dict(
                a_dtype="int4",
                b_dtype="int4",
                c_dtype="float16",
                weight_scale_group_size=128,
                weight_scale_group_size_n=128,
                input_scale_group_size=128,
            )
        )
    )

    # Excluded dtypes, accumulators, layouts, and execution modes
    assert not strategy.is_applicable(
        make_problem(dict(a_dtype="float16", b_dtype="uint4", c_dtype="float16"), use_batch_invariant=True)
    )
    assert not strategy.is_applicable(
        make_problem(dict(a_dtype="int8", b_dtype="int4", c_dtype="float16"), use_batch_invariant=True)
    )
    assert not strategy.is_applicable(
        make_problem(dict(a_dtype="float8e4m3", b_dtype="float8e4m3", c_dtype="bfloat16"))
    )
    assert not strategy.is_applicable(
        make_problem(dict(a_dtype="int4", b_dtype="int4", c_dtype="float16", weight_scale_group_size=32))
    )
    assert not strategy.is_applicable(
        make_problem(dict(a_dtype="bfloat16", b_dtype="uint4", c_dtype="bfloat16"), use_f16_accum=True)
    )
    assert not strategy.is_applicable(
        make_problem(dict(a_dtype="int8", b_dtype="int8", c_dtype="float16"), use_f16_accum=True)
    )
    assert not strategy.is_applicable(
        make_problem(
            dict(a_dtype="float16", b_dtype="uint4", c_dtype="float16", num_experts=4),
            gemm_type=GemmType.INDEXED,
        )
    )
    assert not strategy.is_applicable(
        make_problem(dict(a_dtype="int8", b_dtype="uint4", c_dtype="float16", weight_scale_group_size=128))
    )


@pytest.mark.parametrize(
    ("strategy_cls_name", "device"),
    [
        ("Sm90MmaStrategy", _device_profile("NVIDIA L20X", 90, 132, l2_cache_size=60 * 1024 * 1024)),
        ("Sm90H20MmaStrategy", _device_profile("NVIDIA H20", 90, 78, l2_cache_size=60 * 1024 * 1024)),
        (
            "Sm10xMmaStrategy",
            _device_profile("NVIDIA B300 SXM6 AC", 103, 148, l2_cache_size=126 * 1024 * 1024),
        ),
    ],
)
def test_sm90_and_sm10x_mma_proposals_and_refinement_invariants(strategy_cls_name, device):
    from humming.tune.strategies import mma as mma_mod

    strategy = getattr(mma_mod, strategy_cls_name)()
    cases = [
        (
            dict(
                shape_n=4096,
                shape_k=4096,
                a_dtype="float16",
                b_dtype="uint4",
                c_dtype="float16",
                weight_scale_group_size=128,
            ),
            [1, 16, 64, 160, 768, 4096],
        ),
        (
            dict(shape_n=14336, shape_k=4096, a_dtype="int8", b_dtype="uint4", c_dtype="float16"),
            [8, 64, 256, 4096],
        ),
        (
            dict(shape_n=4096, shape_k=4096, a_dtype="int8", b_dtype="uint2", c_dtype="float16"),
            [16, 768, 3072],
        ),
        (
            dict(
                shape_n=4096,
                shape_k=4096,
                a_dtype="int8",
                b_dtype="float4e2m1",
                c_dtype="float16",
                bs_dtype="float8e8m0",
                weight_scale_group_size=32,
                use_fused_e8m0_scale=True,
            ),
            [16, 256, 4096],
        ),
        (
            dict(
                shape_n=576,
                shape_k=512,
                a_dtype="float16",
                b_dtype="uint4",
                c_dtype="float16",
                weight_scale_group_size=128,
            ),
            [1, 64, 1024],
        ),
        (
            dict(
                shape_n=4096,
                shape_k=4096,
                pad_shape_n=64,
                a_dtype="float16",
                b_dtype="uint4",
                c_dtype="float16",
                weight_scale_group_size=128,
            ),
            [16, 1024],
        ),
        (
            dict(
                shape_n=4096,
                shape_k=4096,
                a_dtype="int4",
                b_dtype="int4",
                c_dtype="float16",
                weight_scale_group_size=128,
            ),
            [1, 32, 256, 4096],
        ),
        (
            dict(
                shape_n=4096,
                shape_k=4096,
                a_dtype="int4",
                b_dtype="int4",
                c_dtype="float16",
                weight_scale_group_size=64,
                input_scale_group_size=64,
            ),
            [16, 1024],
        ),
    ]

    for layer_kwargs, shape_ms in cases:
        layer = LayerConfig(sm_version=device.sm_version, **layer_kwargs)
        for shape_m in shape_ms:
            problem = TuningProblem(
                layer_config=layer,
                shape_m=shape_m,
                gemm_type=GemmType.DENSE,
                device=device,
            )
            proposals = list(strategy.propose(problem))
            assert 1 <= len(proposals) <= strategy.max_candidates
            for cfg in proposals:
                assert cfg["mma_type"] == "mma"
                assert strategy._fits_config(problem, cfg)
                mc_a = cfg.get("multi_cast_size_a", 1)
                mc_b = cfg.get("multi_cast_size_b", 1)
                assert mc_a * mc_b <= 2
                if strategy_cls_name == "Sm90H20MmaStrategy":
                    assert mc_a == 1 and mc_b == 1
                if cfg.get("use_warp_spec", False):
                    assert cfg["producer_stage_unroll"] == 1
                    assert cfg["consumer_stage_unroll"] == cfg["num_stages"]
                else:
                    assert cfg["producer_stage_unroll"] == cfg["num_stages"]
                    assert cfg["consumer_stage_unroll"] == cfg["num_stages"]
                    if strategy_cls_name == "Sm10xMmaStrategy" and layer.a_dtype != dtypes.int4:
                        assert not cfg.get("use_tma", False)
                if layer.a_dtype == dtypes.int8 and strategy_cls_name != "Sm90MmaStrategy":
                    assert cfg["block_shape"][0] >= 16

            refined = list(strategy.refine(problem, proposals[0]))
            for ref_cfg in refined:
                assert ref_cfg["mma_type"] == "mma"
                assert strategy._fits_config(problem, ref_cfg)
                if strategy_cls_name == "Sm90H20MmaStrategy":
                    assert ref_cfg.get("multi_cast_size_a", 1) == 1
                    assert ref_cfg.get("multi_cast_size_b", 1) == 1

    # Architecture-specific INT8 hooks
    int8_u2_layer = LayerConfig(
        sm_version=device.sm_version,
        shape_n=4096,
        shape_k=4096,
        a_dtype="int8",
        b_dtype="uint2",
        c_dtype="float16",
    )
    int8_u2_top4 = list(
        strategy.propose(
            TuningProblem(layer_config=int8_u2_layer, shape_m=3072, gemm_type=GemmType.DENSE, device=device)
        )
    )[:4]
    if strategy_cls_name == "Sm10xMmaStrategy":
        assert any(cfg["warp_shape"][1] == 16 for cfg in int8_u2_top4)
    else:
        assert any(cfg["warp_shape"][1] == 32 for cfg in int8_u2_top4)

    # Evict weights default threshold (>30% L2) at small M
    heavy_layer = LayerConfig(
        sm_version=device.sm_version,
        shape_n=14336,
        shape_k=4096,
        a_dtype="float16",
        b_dtype="uint8",
        c_dtype="float16",
        weight_scale_group_size=128,
    )
    heavy_small_m = list(
        strategy.propose(
            TuningProblem(layer_config=heavy_layer, shape_m=16, gemm_type=GemmType.DENSE, device=device)
        )
    )
    assert heavy_small_m[0]["evict_weights_first"] is True

    light_layer = LayerConfig(
        sm_version=device.sm_version,
        shape_n=4096,
        shape_k=4096,
        a_dtype="float16",
        b_dtype="uint4",
        c_dtype="float16",
        weight_scale_group_size=128,
    )
    light_small_m = list(
        strategy.propose(
            TuningProblem(layer_config=light_layer, shape_m=16, gemm_type=GemmType.DENSE, device=device)
        )
    )
    assert light_small_m[0]["evict_weights_first"] is False


@pytest.mark.parametrize(
    ("device_name", "sm_version", "num_sms", "l2_mb"),
    [
        ("NVIDIA RTX PRO 6000", 120, 188, 128),
        ("NVIDIA GB10", 121, 48, 24),
    ],
)
def test_sm12x_mma_raster_and_evict_rules(device_name, sm_version, num_sms, l2_mb):
    from humming.tune.strategies.mma import Sm12xMmaStrategy

    strategy = Sm12xMmaStrategy()
    device = _device_profile(
        device_name, sm_version, num_sms, max_smem_size=101376, l2_cache_size=l2_mb * 1024 * 1024
    )

    # Light weights fit inside L2 -> no eviction and raster_group_m == 1
    light_layer = LayerConfig(
        sm_version=sm_version,
        shape_n=2048,
        shape_k=2048,
        a_dtype="float16",
        b_dtype="uint4",
        c_dtype="float16",
        weight_scale_group_size=128,
    )
    light_small_prob = TuningProblem(
        layer_config=light_layer, shape_m=16, gemm_type=GemmType.DENSE, device=device
    )
    light_small = list(strategy.propose(light_small_prob))
    assert light_small and light_small[0]["evict_weights_first"] is False

    # Heavy weights exceed L2 -> evict_weights_first=True at M=16, raster_group_m > 1 at M=2048
    heavy_layer = LayerConfig(
        sm_version=sm_version,
        shape_n=16384,
        shape_k=8192,
        a_dtype="float16",
        b_dtype="uint8",
        c_dtype="float16",
        weight_scale_group_size=128,
    )
    heavy_small_prob = TuningProblem(
        layer_config=heavy_layer, shape_m=16, gemm_type=GemmType.DENSE, device=device
    )
    heavy_small = list(strategy.propose(heavy_small_prob))
    assert heavy_small and heavy_small[0]["evict_weights_first"] is True
    heavy_small_refined = list(strategy.refine(heavy_small_prob, heavy_small[0]))
    assert any(cfg["evict_weights_first"] is False for cfg in heavy_small_refined)

    heavy_large_prob = TuningProblem(
        layer_config=heavy_layer, shape_m=2048, gemm_type=GemmType.DENSE, device=device
    )
    heavy_large = list(strategy.propose(heavy_large_prob))
    assert heavy_large and heavy_large[0]["evict_weights_first"] is False
    assert heavy_large[0]["raster_group_m"] > 1
    heavy_large_refined = list(strategy.refine(heavy_large_prob, heavy_large[0]))
    assert any(cfg["raster_group_m"] != heavy_large[0]["raster_group_m"] for cfg in heavy_large_refined)


def test_mma_raster_group_m_is_m_independent_for_heavy_weights():
    import json

    from humming.tune.strategies import get_default_strategies

    cases = [
        (
            _device_profile("NVIDIA H200", 90, 132, max_smem_size=232448, l2_cache_size=50 * 1024 * 1024),
            LayerConfig(
                sm_version=90,
                shape_n=14336,
                shape_k=4096,
                a_dtype="float16",
                b_dtype="uint8",
                c_dtype="float16",
                weight_scale_group_size=128,
            ),
        ),
        (
            _device_profile("NVIDIA B300", 103, 160, max_smem_size=232448, l2_cache_size=126 * 1024 * 1024),
            LayerConfig(
                sm_version=103,
                shape_n=8192,
                shape_k=8192,
                a_dtype="int8",
                b_dtype="uint8",
                c_dtype="float16",
                weight_scale_group_size=0,
                input_scale_group_size=0,
            ),
        ),
    ]
    strategies = get_default_strategies()
    for device, layer in cases:
        unique_cubins = set()
        for shape_m in (16, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192):
            prob = TuningProblem(layer_config=layer, shape_m=shape_m, gemm_type=GemmType.DENSE, device=device)
            for strategy in strategies:
                if not strategy.is_applicable(prob):
                    continue
                for cfg in list(strategy.propose(prob))[:4]:
                    compile_cfg = {k: v for k, v in cfg.items() if k != "num_sms"}
                    unique_cubins.add(json.dumps(compile_cfg, sort_keys=True, default=str))
        # Without M-clamping on raster_group_m, the entire M sweep reuses a compact set of CUBINs.
        assert len(unique_cubins) <= 64


def test_mma_refine_rasters_skips_redundant_effective_groups():
    from humming.tune.strategies.mma import Sm90MmaStrategy

    strategy = Sm90MmaStrategy()
    device = _device_profile("NVIDIA H200", 90, 132, max_smem_size=232448, l2_cache_size=50 * 1024 * 1024)
    layer = LayerConfig(
        sm_version=90,
        shape_n=14336,
        shape_k=4096,
        a_dtype="float16",
        b_dtype="uint8",
        c_dtype="float16",
        weight_scale_group_size=128,
    )
    prob = TuningProblem(layer_config=layer, shape_m=512, gemm_type=GemmType.DENSE, device=device)
    cfg = list(strategy.propose(prob))[0]
    block_m, block_n, _ = cfg["block_shape"]
    m_groups = (prob.shape_m + block_m - 1) // block_m
    n_groups = (layer.shape_n + block_n - 1) // block_n
    rasters = strategy._iter_refine_rasters(prob, cfg, m_groups=m_groups, n_groups=n_groups)
    effective_values = [min(cfg["raster_group_m"], m_groups), *(min(r, m_groups) for r in rasters)]
    assert len(effective_values) == len(set(effective_values))


def test_build_range_grid_adapts_step_to_nk_and_moe():
    from humming.tune.experimental.search import SearchOptions, build_range_grid

    device = _device_profile(
        "NVIDIA RTX PRO 6000", 120, 188, max_smem_size=101376, l2_cache_size=128 * 1024 * 1024
    )
    options = SearchOptions()

    def make_prob(shape_n: int, shape_k: int, num_experts: int = 0) -> TuningProblem:
        layer = LayerConfig(
            sm_version=120,
            shape_n=shape_n,
            shape_k=shape_k,
            num_experts=num_experts,
            a_dtype="float16",
            b_dtype="uint4",
            c_dtype="float16",
            weight_scale_group_size=128,
        )
        gemm_type = GemmType.INDEXED if num_experts else GemmType.DENSE
        return TuningProblem(layer_config=layer, shape_m=1, gemm_type=gemm_type, device=device)

    grid_n4k4 = build_range_grid(make_prob(4096, 4096), 1, 8192, options)
    grid_n14k4 = build_range_grid(make_prob(14336, 4096), 1, 8192, options)
    grid_n28k4 = build_range_grid(make_prob(28672, 4096), 1, 8192, options)
    grid_n8k2 = build_range_grid(make_prob(8192, 2048), 1, 8192, options)
    grid_n8k8 = build_range_grid(make_prob(8192, 8192), 1, 8192, options)
    grid_moe = build_range_grid(make_prob(4096, 4096, num_experts=64), 1, 65536, options)

    assert grid_n4k4[0] == 1 and grid_n4k4[-1] == 8192
    assert len(grid_n28k4) < len(grid_n14k4) < len(grid_n4k4)
    assert len(grid_n8k8) < len(grid_n8k2)
    assert len(grid_moe) <= 300

    anchored = build_range_grid(make_prob(14336, 4096), 1, 8192, options, anchors=[333, 5555])
    assert 333 in anchored and 5555 in anchored

    uniform = build_range_grid(make_prob(4096, 4096), 16, 64, SearchOptions(adaptive_step=False, min_step=16))
    assert uniform == [16, 32, 48, 64]


def test_tune_range_boundary_swap_and_wide_gap_sharpening():
    from humming.tune.experimental.search import SearchOptions, Tuner
    from humming.tune.strategies.base import Strategy

    cfg_a = {"mma_type": "mma", "tag": "A"}
    cfg_b = {"mma_type": "mma", "tag": "B"}
    cfg_blip = {"mma_type": "mma", "tag": "BLIP"}

    class _MockStrategy(Strategy):
        name = "mock"

        def is_applicable(self, problem: TuningProblem) -> bool:
            return True

        def propose(self, problem: TuningProblem):
            # Intentionally omit cfg_b at M == 64 even though cfg_b is faster there,
            # and inject a noisy single-point blip at M == 32.
            if problem.shape_m == 32:
                return [cfg_blip, cfg_a]
            if problem.shape_m <= 64:
                return [cfg_a]
            return [cfg_b]

        def refine(self, problem: TuningProblem, config: dict):
            return []

    def measure(problem: TuningProblem, config: dict) -> float:
        m = problem.shape_m
        tag = config["tag"]
        if m == 32:
            # Blip is only 1% faster than cfg_a (within 3% tolerance) -> should be absorbed.
            return 0.99 if tag == "BLIP" else (1.00 if tag == "A" else 1.50)
        if m < 64:
            return 1.0 if tag == "A" else 1.5
        if m == 64:
            # cfg_b beats cfg_a by 20% at M == 64 -> boundary swap must move M == 64 to cfg_b.
            return 0.8 if tag == "B" else 1.0
        if m <= 192:
            # On the wide gap (64..256), midpoint 160 prefers cfg_b while 256 prefers cfg_b.
            return 0.8 if tag == "B" else 1.2
        return 0.7 if tag == "B" else 1.2

    device = _device_profile(
        "NVIDIA RTX PRO 6000", 120, 188, max_smem_size=101376, l2_cache_size=128 * 1024 * 1024
    )
    layer = LayerConfig(
        sm_version=120,
        shape_n=14336,
        shape_k=4096,
        a_dtype="float16",
        b_dtype="uint4",
        c_dtype="float16",
        weight_scale_group_size=128,
    )
    prob = TuningProblem(layer_config=layer, shape_m=1, gemm_type=GemmType.DENSE, device=device)
    tuner = Tuner(
        prob,
        measure,
        strategies=[_MockStrategy()],
        options=SearchOptions(relative_tolerance=0.03, refine=False),
        normalize=lambda _p, c: dict(c),
    )
    intervals = tuner.tune_range(1, 256)

    assert intervals[0][0] == 0 and intervals[-1][1] == 256
    assert all(intervals[i][1] == intervals[i + 1][0] for i in range(len(intervals) - 1))
    # Blip at M=32 was absorbed into cfg_a, and boundary swap moved M=64 to cfg_b.
    assert len(intervals) == 2
    assert intervals[0][2]["tag"] == "A" and intervals[0][1] < 64
    assert intervals[1][2]["tag"] == "B" and intervals[1][0] < 64


def test_cupti_benchmark_overlaps_compile_with_measurement(monkeypatch):
    import threading
    import time

    from humming.kernel.humming import HummingKernel
    from humming.tune.experimental.benchmark import CuptiBenchmark
    from humming.tune.experimental.search import CandidateRejected

    device = _device_profile(
        "NVIDIA RTX PRO 6000", 120, 188, max_smem_size=101376, l2_cache_size=128 * 1024 * 1024
    )
    layer = LayerConfig(
        sm_version=120,
        shape_n=4096,
        shape_k=4096,
        a_dtype="float16",
        b_dtype="uint4",
        c_dtype="float16",
        weight_scale_group_size=128,
    )
    prob_fast = TuningProblem(layer_config=layer, shape_m=16, gemm_type=GemmType.DENSE, device=device)
    prob_slow = TuningProblem(layer_config=layer, shape_m=1024, gemm_type=GemmType.DENSE, device=device)
    fast_cfg_1 = {"block_shape": (16, 128, 64), "num_sms": 16}
    fast_cfg_2 = {"block_shape": (16, 128, 64), "num_sms": 32}
    slow_cfg = {"block_shape": (128, 256, 128), "num_sms": 188}
    bad_cfg = {"block_shape": (64, 256, 128), "num_sms": 188}

    monkeypatch.setattr(
        HummingKernel,
        "estimate_compile_cost",
        staticmethod(lambda cfg: 100.0 if cfg["block_shape"][0] >= 128 else 1.0),
    )

    slow_done = threading.Event()
    measured_before_slow_done: list[int] = []
    compile_calls: list[tuple] = []
    compile_lock = threading.Lock()

    def prepare_many(_problem, configs):
        for cfg in configs:
            with compile_lock:
                compile_calls.append(cfg["block_shape"])
            if cfg["block_shape"][0] == 64:
                raise CandidateRejected("mock compile failure")
            if cfg["block_shape"][0] >= 128:
                time.sleep(0.2)
                slow_done.set()
            else:
                time.sleep(0.01)

    benchmark = object.__new__(CuptiBenchmark)
    benchmark.prepare = lambda _p, cfg: lambda: cfg
    benchmark.prepare_many = prepare_many
    benchmark.check = None
    benchmark.max_jobs_per_session = 96
    benchmark.overlap_compile = True

    def fake_measure_chunk(chunk, all_results, *, record_last_samples):
        for req_idx, jobs in chunk:
            if not slow_done.is_set():
                measured_before_slow_done.append(req_idx)
            for cfg_idx, _ in jobs:
                all_results[req_idx][cfg_idx] = 0.1 + 0.01 * req_idx + 0.001 * cfg_idx

    benchmark._measure_session_chunk = fake_measure_chunk  # type: ignore[method-assign]

    requests = [
        (prob_fast, [fast_cfg_1, fast_cfg_2]),
        (prob_slow, [slow_cfg, bad_cfg]),
    ]
    all_results: list[list[float | CandidateRejected]] = [
        [CandidateRejected("not measured") for _ in cfgs] for _, cfgs in requests
    ]
    used_overlap = benchmark._measure_with_overlapped_compile(requests, all_results)

    assert used_overlap is True
    # Fast request (idx 0) was measured while the slow straggler was still compiling.
    assert 0 in measured_before_slow_done
    # fast_cfg_1 and fast_cfg_2 differ only by num_sms -> compiled only once.
    assert compile_calls.count((16, 128, 64)) == 1
    assert isinstance(all_results[0][0], float) and isinstance(all_results[0][1], float)
    assert isinstance(all_results[1][0], float)
    assert isinstance(all_results[1][1], CandidateRejected)


@pytest.mark.parametrize(
    ("strategy_mod_name", "strategy_cls_name", "expected_name", "device"),
    [
        (
            "wgmma",
            "BatchInvariantSm90WgmmaStrategy",
            "sm90_batch_invariant_wgmma",
            _device_profile("NVIDIA H200", 90, 132, l2_cache_size=60 * 1024 * 1024),
        ),
        (
            "wgmma",
            "BatchInvariantSm90H20WgmmaStrategy",
            "sm90_h20_batch_invariant_wgmma",
            _device_profile("NVIDIA H20", 90, 78, l2_cache_size=60 * 1024 * 1024),
        ),
        (
            "umma",
            "BatchInvariantSm10xUmmaStrategy",
            "sm10x_batch_invariant_umma",
            _device_profile("NVIDIA B300 SXM6 AC", 103, 148, l2_cache_size=126 * 1024 * 1024),
        ),
        (
            "mma",
            "BatchInvariantSm90MmaStrategy",
            "sm90_batch_invariant_mma",
            _device_profile("NVIDIA H200", 90, 132, l2_cache_size=60 * 1024 * 1024),
        ),
        (
            "mma",
            "BatchInvariantSm90H20MmaStrategy",
            "sm90_h20_batch_invariant_mma",
            _device_profile("NVIDIA H20", 90, 78, l2_cache_size=60 * 1024 * 1024),
        ),
        (
            "mma",
            "BatchInvariantSm10xMmaStrategy",
            "sm10x_batch_invariant_mma",
            _device_profile("NVIDIA B300 SXM6 AC", 103, 148, l2_cache_size=126 * 1024 * 1024),
        ),
        (
            "mma",
            "BatchInvariantSm12xMmaStrategy",
            "sm12x_batch_invariant_mma",
            _device_profile(
                "NVIDIA RTX PRO 6000", 120, 188, max_smem_size=101376, l2_cache_size=128 * 1024 * 1024
            ),
        ),
        (
            "mma",
            "BatchInvariantSm12xMmaStrategy",
            "sm12x_batch_invariant_mma",
            _device_profile("NVIDIA GB10", 121, 48, max_smem_size=101376, l2_cache_size=24 * 1024 * 1024),
        ),
    ],
)
def test_batch_invariant_mma_strategies_sm90_sm10x_sm12x(
    strategy_mod_name, strategy_cls_name, expected_name, device
):
    from humming.tune.strategies import get_default_strategies
    from humming.tune.strategies import mma as mma_mod
    from humming.tune.strategies import umma as umma_mod
    from humming.tune.strategies import wgmma as wgmma_mod

    mod = {"mma": mma_mod, "wgmma": wgmma_mod, "umma": umma_mod}[strategy_mod_name]
    strategy = getattr(mod, strategy_cls_name)()
    is_sm90_mma_fallback = strategy_mod_name == "mma" and device.sm_version == 90
    is_sm10x_mma_fallback = strategy_mod_name == "mma" and device.sm_version in (100, 103, 107, 110)

    if is_sm90_mma_fallback:
        # SM90 MMA BI exclusively owns non-WGMMA fallbacks (int4, shape_n % 128 != 0 on A16, etc.).
        cases = [
            (
                dict(
                    shape_n=576,
                    shape_k=512,
                    a_dtype="float16",
                    b_dtype="uint4",
                    c_dtype="float16",
                    weight_scale_group_size=128,
                ),
                False,
                [1, 64, 1024],
            ),
            (
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="int4",
                    b_dtype="int4",
                    c_dtype="float16",
                    weight_scale_group_size=128,
                ),
                False,
                [1, 16, 64, 256, 1024, 4096],
            ),
        ]
    elif is_sm10x_mma_fallback:
        # SM10x MMA BI owns non-UMMA fallbacks (f16_accum, int8 on SM103, int4, shape_n % 128 != 0).
        cases = [
            (
                dict(
                    shape_n=1024,
                    shape_k=4096,
                    a_dtype="float16",
                    b_dtype="uint4",
                    c_dtype="float16",
                    weight_scale_group_size=128,
                ),
                True,
                [1, 64, 128, 512, 4096],
            ),
            (
                dict(shape_n=14336, shape_k=4096, a_dtype="int8", b_dtype="int4", c_dtype="float16"),
                False,
                [1, 32, 128, 512, 4096],
            ),
            (
                dict(
                    shape_n=576,
                    shape_k=512,
                    a_dtype="float16",
                    b_dtype="uint4",
                    c_dtype="float16",
                    weight_scale_group_size=128,
                ),
                False,
                [1, 64, 1024],
            ),
            (
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="int4",
                    b_dtype="int4",
                    c_dtype="float16",
                    weight_scale_group_size=128,
                ),
                False,
                [1, 16, 64, 256, 1024, 4096],
            ),
        ]
    elif strategy_mod_name == "umma":
        cases = [
            (
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="float16",
                    b_dtype="uint4",
                    c_dtype="float16",
                    weight_scale_group_size=128,
                ),
                False,
                [1, 16, 64, 256, 1024, 4096],
            ),
            (
                dict(
                    shape_n=4096, shape_k=4096, a_dtype="float8e4m3", b_dtype="float8e4m3", c_dtype="bfloat16"
                ),
                False,
                [1, 64, 256, 4096],
            ),
            (
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="float4e2m1",
                    b_dtype="float4e2m1",
                    c_dtype="bfloat16",
                    as_dtype="float8e4m3",
                    bs_dtype="float8e4m3",
                    input_scale_group_size=16,
                    weight_scale_group_size=16,
                ),
                False,
                [1, 64, 256, 4096],
            ),
            (
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="float8e4m3",
                    b_dtype="float8e4m3",
                    c_dtype="bfloat16",
                    as_dtype="float8e8m0",
                    bs_dtype="float8e8m0",
                    input_scale_group_size=32,
                    weight_scale_group_size=32,
                ),
                False,
                [1, 64, 256, 4096],
            ),
        ]
    elif strategy_mod_name == "wgmma":
        cases = [
            (
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="float16",
                    b_dtype="uint4",
                    c_dtype="float16",
                    weight_scale_group_size=128,
                ),
                False,
                [1, 16, 64, 256, 1024, 4096],
            ),
            (
                dict(
                    shape_n=1024,
                    shape_k=4096,
                    a_dtype="float16",
                    b_dtype="uint4",
                    c_dtype="float16",
                    weight_scale_group_size=128,
                ),
                True,
                [1, 64, 256, 4096],
            ),
            (
                dict(
                    shape_n=4096, shape_k=4096, a_dtype="float8e4m3", b_dtype="float8e4m3", c_dtype="bfloat16"
                ),
                False,
                [1, 64, 256, 4096],
            ),
            (
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="float8e4m3",
                    b_dtype="float8e4m3",
                    c_dtype="bfloat16",
                    bs_dtype="float32",
                    weight_scale_group_size=128,
                    weight_scale_group_size_n=128,
                    input_scale_group_size=128,
                ),
                False,
                [1, 64, 256, 4096],
            ),
            (
                dict(shape_n=14336, shape_k=4096, a_dtype="int8", b_dtype="uint4", c_dtype="float16"),
                False,
                [1, 64, 256, 4096],
            ),
        ]
    else:
        cases = [
            (
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="float16",
                    b_dtype="uint4",
                    c_dtype="float16",
                    weight_scale_group_size=128,
                ),
                False,
                [1, 16, 32, 64, 128, 256, 512, 1024, 4096],
            ),
            (
                dict(
                    shape_n=1024,
                    shape_k=4096,
                    a_dtype="float16",
                    b_dtype="uint4",
                    c_dtype="float16",
                    weight_scale_group_size=128,
                ),
                True,
                [1, 64, 128, 512, 4096],
            ),
            (
                dict(shape_n=14336, shape_k=4096, a_dtype="int8", b_dtype="int4", c_dtype="float16"),
                False,
                [1, 32, 128, 512, 4096],
            ),
            (
                dict(
                    shape_n=576,
                    shape_k=512,
                    a_dtype="float16",
                    b_dtype="uint4",
                    c_dtype="float16",
                    weight_scale_group_size=128,
                ),
                False,
                [1, 64, 1024],
            ),
            (
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="float4e2m1",
                    b_dtype="float4e2m1",
                    c_dtype="bfloat16",
                    bs_dtype="float8e8m0",
                    as_dtype="float8e8m0",
                    input_scale_group_size=32,
                    weight_scale_group_size=32,
                ),
                False,
                [1, 32, 128, 1024, 4096],
            ),
            (
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="float8e4m3",
                    b_dtype="float8e4m3",
                    c_dtype="bfloat16",
                ),
                False,
                [1, 64, 256, 1024],
            ),
            (
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="int8",
                    b_dtype="int8",
                    c_dtype="float16",
                    bs_dtype="float32",
                    weight_scale_group_size=128,
                    weight_scale_group_size_n=128,
                    input_scale_group_size=128,
                ),
                False,
                [1, 64, 256, 1024],
            ),
        ]

    for layer_kwargs, use_f16_accum, shape_ms in cases:
        layer = LayerConfig(sm_version=device.sm_version, **layer_kwargs)
        for shape_m in shape_ms:
            problem = TuningProblem(
                layer_config=layer,
                shape_m=shape_m,
                gemm_type=GemmType.DENSE,
                device=device,
                use_f16_accum=use_f16_accum,
                use_batch_invariant=True,
            )
            matching = [s.name for s in get_default_strategies() if s.is_applicable(problem)]
            assert matching == [expected_name]
            non_bi_problem = TuningProblem(
                layer_config=layer,
                shape_m=shape_m,
                gemm_type=GemmType.DENSE,
                device=device,
                use_f16_accum=use_f16_accum,
                use_batch_invariant=False,
            )
            assert not strategy.is_applicable(non_bi_problem)

            proposals = list(strategy.propose(problem))
            assert 1 <= len(proposals) <= strategy.max_candidates
            for cfg in proposals:
                assert not cfg["use_stream_k"]
                assert cfg["warp_shape"][2] == cfg["block_shape"][2]
                assert strategy._fits_config(problem, cfg)
                disallows_multicast = strategy_cls_name in (
                    "BatchInvariantSm90H20MmaStrategy",
                    "BatchInvariantSm90H20WgmmaStrategy",
                    "BatchInvariantSm10xUmmaStrategy",
                    "BatchInvariantSm12xMmaStrategy",
                )
                if disallows_multicast:
                    assert cfg.get("multi_cast_size_a", 1) == 1
                    assert cfg.get("multi_cast_size_b", 1) == 1

            for ref_cfg in strategy.refine(problem, proposals[0]):
                assert not ref_cfg["use_stream_k"]
                assert ref_cfg["warp_shape"][2] == ref_cfg["block_shape"][2]
                assert strategy._fits_config(problem, ref_cfg)

    # Wave-aware ordering check: narrow N=1024 at M=128 avoids SM-underfilling large BM tiles.
    if not is_sm90_mma_fallback and not is_sm10x_mma_fallback:
        narrow_layer = LayerConfig(
            sm_version=device.sm_version,
            shape_n=1024,
            shape_k=4096,
            a_dtype="float16",
            b_dtype="uint4",
            c_dtype="float16",
            weight_scale_group_size=128,
        )
        narrow_problem = TuningProblem(
            layer_config=narrow_layer,
            shape_m=128,
            gemm_type=GemmType.DENSE,
            device=device,
            use_batch_invariant=True,
        )
        narrow_top = list(strategy.propose(narrow_problem))
        max_narrow_bm = 48 if (device.num_sms or 0) <= 64 else 32
        assert narrow_top[0]["block_shape"][0] <= max_narrow_bm

    if device.sm_version == 120:
        # Wide N=14336 at M=512 uses high-occupancy wide tiles rather than tiny decode tiles.
        wide_layer = LayerConfig(
            sm_version=device.sm_version,
            shape_n=14336,
            shape_k=4096,
            a_dtype="float16",
            b_dtype="uint4",
            c_dtype="float16",
            weight_scale_group_size=128,
        )
        wide_problem = TuningProblem(
            layer_config=wide_layer,
            shape_m=512,
            gemm_type=GemmType.DENSE,
            device=device,
            use_batch_invariant=True,
        )
        wide_top4 = [cfg["block_shape"][:2] for cfg in list(strategy.propose(wide_problem))[:4]]
        assert any(bm >= 64 and bn >= 128 for bm, bn in wide_top4)

        fp8_layer = LayerConfig(
            sm_version=device.sm_version,
            shape_n=4096,
            shape_k=4096,
            a_dtype="float8e4m3",
            b_dtype="float8e4m3",
            c_dtype="bfloat16",
        )
        fp8_problem = TuningProblem(
            layer_config=fp8_layer,
            shape_m=4096,
            gemm_type=GemmType.DENSE,
            device=device,
            use_batch_invariant=True,
        )
        fp8_top4 = [cfg["block_shape"][:2] for cfg in list(strategy.propose(fp8_problem))[:4]]
        assert (128, 256) in fp8_top4


@pytest.mark.parametrize(
    "device",
    [
        DeviceProfile(
            name="NVIDIA Tesla T4",
            sm_version=75,
            num_sms=40,
            max_smem_size=65536,
            max_threads_per_sm=1024,
            max_registers_per_sm=65536,
            l2_cache_size=4 * 1024 * 1024,
        ),
        _device_profile(
            "NVIDIA A800-SXM4-80GB", 80, 108, max_smem_size=166912, l2_cache_size=40 * 1024 * 1024
        ),
        DeviceProfile(
            name="NVIDIA GeForce RTX 3090",
            sm_version=86,
            num_sms=82,
            max_smem_size=101376,
            max_threads_per_sm=1536,
            max_registers_per_sm=65536,
            l2_cache_size=6 * 1024 * 1024,
        ),
        DeviceProfile(
            name="NVIDIA GeForce RTX 4090 D",
            sm_version=89,
            num_sms=114,
            max_smem_size=101376,
            max_threads_per_sm=1536,
            max_registers_per_sm=65536,
            l2_cache_size=72 * 1024 * 1024,
        ),
    ],
)
def test_sm75_sm8x_group_scale_a8_and_a4_strategies(device):
    from humming.tune.strategies import get_default_strategies
    from humming.tune.strategies.mma import (
        BatchInvariantSm75Sm8xMmaStrategy,
        Sm8xMmaStrategy,
        Sm75MmaStrategy,
    )

    is_sm75 = device.sm_version == 75
    normal_strategy = Sm75MmaStrategy() if is_sm75 else Sm8xMmaStrategy()
    bi_strategy = BatchInvariantSm75Sm8xMmaStrategy()
    expected_normal = "sm75_mma" if is_sm75 else "sm8x_mma"
    expected_bi = "sm75_sm8x_batch_invariant_mma"
    cases = [
        dict(
            shape_n=4096,
            shape_k=4096,
            a_dtype="int8",
            b_dtype="uint4",
            c_dtype="float16",
            weight_scale_group_size=128,
        ),
        dict(
            shape_n=4096,
            shape_k=4096,
            a_dtype="int8",
            b_dtype="uint4",
            c_dtype="float16",
            weight_scale_group_size=64,
            input_scale_group_size=64,
        ),
        dict(
            shape_n=4096,
            shape_k=4096,
            a_dtype="int8",
            b_dtype="uint4",
            c_dtype="float16",
            weight_scale_group_size=128,
            has_zero_point=True,
        ),
        dict(
            shape_n=4096,
            shape_k=4096,
            a_dtype="int8",
            b_dtype="int8",
            c_dtype="float16",
            weight_scale_group_size=128,
            weight_scale_group_size_n=128,
            input_scale_group_size=128,
        ),
        dict(
            shape_n=4096,
            shape_k=4096,
            a_dtype="int4",
            b_dtype="int4",
            c_dtype="float16",
            weight_scale_group_size=128,
        ),
        dict(
            shape_n=4096,
            shape_k=4096,
            a_dtype="int4",
            b_dtype="int4",
            c_dtype="float16",
            weight_scale_group_size=64,
            input_scale_group_size=64,
        ),
    ]
    if device.sm_version == 89:
        cases.extend(
            [
                dict(
                    shape_n=4096, shape_k=4096, a_dtype="float8e4m3", b_dtype="float8e4m3", c_dtype="bfloat16"
                ),
                dict(
                    shape_n=14336,
                    shape_k=4096,
                    a_dtype="float8e4m3",
                    b_dtype="float8e4m3",
                    c_dtype="bfloat16",
                ),
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="float8e4m3",
                    b_dtype="float8e4m3",
                    c_dtype="bfloat16",
                    bs_dtype="float32",
                    weight_scale_group_size=128,
                    weight_scale_group_size_n=128,
                    input_scale_group_size=128,
                ),
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="float8e4m3",
                    b_dtype="uint4",
                    c_dtype="bfloat16",
                    weight_scale_group_size=128,
                ),
                dict(
                    shape_n=4096,
                    shape_k=4096,
                    a_dtype="float8e4m3",
                    b_dtype="float4e2m1",
                    c_dtype="bfloat16",
                    bs_dtype="float8e8m0",
                    weight_scale_group_size=32,
                    use_fused_e8m0_scale=True,
                ),
            ]
        )

    for layer_kwargs in cases:
        layer = LayerConfig(sm_version=device.sm_version, **layer_kwargs)
        for use_bi, strategy, expected_name in (
            (False, normal_strategy, expected_normal),
            (True, bi_strategy, expected_bi),
        ):
            for shape_m in (1, 16, 64, 256, 1024, 4096):
                problem = TuningProblem(
                    layer_config=layer,
                    shape_m=shape_m,
                    gemm_type=GemmType.DENSE,
                    device=device,
                    use_batch_invariant=use_bi,
                )
                matching = [s.name for s in get_default_strategies() if s.is_applicable(problem)]
                assert matching == [expected_name]
                proposals = list(strategy.propose(problem))
                assert 1 <= len(proposals) <= strategy.max_candidates
                for cfg in proposals:
                    assert cfg["mma_type"] == "mma"
                    assert strategy._fits_resources(problem, cfg)
                    assert not strategy._has_register_error(problem, cfg)
                    assert strategy._is_depth_aligned_to_scales(problem, cfg["block_shape"][2])
                    if use_bi:
                        assert not cfg["use_stream_k"]
                        assert cfg["warp_shape"][2] == cfg["block_shape"][2]
                        if strategy._has_partial_accum(problem):
                            assert bi_strategy._bi_partial_accum_depth_ok(problem, cfg["block_shape"][2])
                for ref_cfg in strategy.refine(problem, proposals[0]):
                    assert strategy._fits_resources(problem, ref_cfg)
                    assert not strategy._has_register_error(problem, ref_cfg)
                    if use_bi:
                        assert not ref_cfg["use_stream_k"]
                        assert ref_cfg["warp_shape"][2] == ref_cfg["block_shape"][2]

    if device.sm_version == 75:
        w4a8_large = TuningProblem(
            layer_config=LayerConfig(
                sm_version=75,
                shape_n=4096,
                shape_k=4096,
                a_dtype="int8",
                b_dtype="uint4",
                c_dtype="float16",
                weight_scale_group_size=128,
            ),
            shape_m=512,
            gemm_type=GemmType.DENSE,
            device=device,
        )
        assert any(
            cfg["block_shape"][0] >= 64
            and cfg["block_shape"][1] >= 128
            and cfg["block_shape"][2] in (64, 128)
            for cfg in list(normal_strategy.propose(w4a8_large))[:4]
        )
    elif device.sm_version == 86:
        w4a4_large = TuningProblem(
            layer_config=LayerConfig(
                sm_version=86,
                shape_n=4096,
                shape_k=4096,
                a_dtype="int4",
                b_dtype="int4",
                c_dtype="float16",
                weight_scale_group_size=128,
            ),
            shape_m=1024,
            gemm_type=GemmType.DENSE,
            device=device,
        )
        assert any(
            cfg["block_shape"][0] >= 64
            and cfg["block_shape"][1] == 128
            and cfg["block_shape"][2] == 128
            and cfg["num_ctas_per_sm"] >= 2
            for cfg in list(normal_strategy.propose(w4a4_large))[:4]
        )
    elif device.sm_version == 89:
        fp8_f16 = TuningProblem(
            layer_config=LayerConfig(
                sm_version=89,
                shape_n=4096,
                shape_k=4096,
                a_dtype="float8e4m3",
                b_dtype="float8e4m3",
                c_dtype="float16",
            ),
            shape_m=512,
            gemm_type=GemmType.DENSE,
            device=device,
            use_f16_accum=True,
        )
        assert normal_strategy.is_applicable(fp8_f16)
        assert any(
            cfg["block_shape"] == (80, 256, 64) and cfg["num_ctas_per_sm"] == 1
            for cfg in list(normal_strategy.propose(fp8_f16))[:4]
        )
        fp8_wide = TuningProblem(
            layer_config=LayerConfig(
                sm_version=89,
                shape_n=14336,
                shape_k=4096,
                a_dtype="float8e4m3",
                b_dtype="float8e4m3",
                c_dtype="bfloat16",
            ),
            shape_m=256,
            gemm_type=GemmType.DENSE,
            device=device,
        )
        assert any(
            cfg["block_shape"] == (128, 256, 64) and cfg["num_ctas_per_sm"] == 1
            for cfg in list(normal_strategy.propose(fp8_wide))[:4]
        )

    # Invalid group-scale configurations are rejected cleanly.
    invalid_layers = [
        dict(
            shape_n=4096,
            shape_k=4096,
            a_dtype="float16",
            b_dtype="uint4",
            c_dtype="float16",
            weight_scale_group_size=8,
        ),
        dict(
            shape_n=4096,
            shape_k=4096,
            a_dtype="int8",
            b_dtype="uint4",
            c_dtype="float16",
            weight_scale_group_size=16,
        ),
        dict(
            shape_n=4096,
            shape_k=4096,
            a_dtype="int4",
            b_dtype="int4",
            c_dtype="float16",
            weight_scale_group_size=32,
        ),
        dict(
            shape_n=4096,
            shape_k=4096,
            a_dtype="int8",
            b_dtype="uint4",
            c_dtype="float16",
            weight_scale_group_size=128,
            weight_scale_group_size_n=128,
            has_zero_point=True,
        ),
        dict(
            shape_n=4096,
            shape_k=4096,
            a_dtype="int8",
            b_dtype="int8",
            c_dtype="float16",
            weight_scale_group_size=128,
            weight_scale_group_size_n=128,
            input_scale_group_size=64,
        ),
    ]
    for layer_kwargs in invalid_layers:
        layer = LayerConfig(sm_version=device.sm_version, **layer_kwargs)
        problem = TuningProblem(layer_config=layer, shape_m=64, gemm_type=GemmType.DENSE, device=device)
        assert not normal_strategy.is_applicable(problem)
        assert not bi_strategy.is_applicable(
            TuningProblem(
                layer_config=layer,
                shape_m=64,
                gemm_type=GemmType.DENSE,
                device=device,
                use_batch_invariant=True,
            )
        )


@pytest.mark.parametrize(
    ("strategy_cls_name", "expected_name", "device", "is_h20"),
    [
        (
            "Sm90WgmmaStrategy",
            "sm90_wgmma",
            _device_profile("NVIDIA L20X", 90, 132, l2_cache_size=60 * 1024 * 1024),
            False,
        ),
        (
            "Sm90H20WgmmaStrategy",
            "sm90_h20_wgmma",
            _device_profile("NVIDIA H20", 90, 78, l2_cache_size=60 * 1024 * 1024),
            True,
        ),
    ],
)
def test_sm90_wgmma_strategies_applicability_proposals_and_refinement(
    strategy_cls_name, expected_name, device, is_h20
):
    from humming.tune.strategies import get_default_strategies
    from humming.tune.strategies import wgmma as wgmma_mod

    strategy = getattr(wgmma_mod, strategy_cls_name)()
    assert strategy.name == expected_name

    def make_problem(layer_kwargs: dict, **prob_kwargs) -> TuningProblem:
        layer = LayerConfig(sm_version=90, **layer_kwargs)
        defaults = {"shape_m": 64, "gemm_type": GemmType.DENSE, "device": device}
        return TuningProblem(layer_config=layer, **(defaults | prob_kwargs))

    # int4, BI, MoE, and unsupported accumulators remain excluded from non-BI WGMMA.
    excluded_problems = [
        make_problem(dict(shape_n=4096, shape_k=4096, a_dtype="int4", b_dtype="int4", c_dtype="float16")),
        make_problem(
            dict(shape_n=4096, shape_k=4096, a_dtype="float16", b_dtype="uint4", c_dtype="float16"),
            use_batch_invariant=True,
        ),
        make_problem(
            dict(shape_n=4096, shape_k=4096, a_dtype="bfloat16", b_dtype="uint4", c_dtype="bfloat16"),
            use_f16_accum=True,
        ),
        make_problem(
            dict(shape_n=4096, shape_k=4096, a_dtype="float8e4m3", b_dtype="float8e4m3", c_dtype="bfloat16"),
            use_f16_accum=True,
        ),
        make_problem(
            dict(
                shape_n=4096,
                shape_k=4096,
                a_dtype="float16",
                b_dtype="uint4",
                c_dtype="float16",
                num_experts=4,
            ),
            gemm_type=GemmType.INDEXED,
        ),
    ]
    for excluded in excluded_problems:
        assert not strategy.is_applicable(excluded)

    # Hopper group/block-scale A8 and packed-K are now unlocked on WGMMA.
    hopper_gs_a8 = make_problem(
        dict(
            shape_n=4096,
            shape_k=4096,
            a_dtype="float8e4m3",
            b_dtype="float8e4m3",
            c_dtype="bfloat16",
            bs_dtype="float32",
            weight_scale_group_size=128,
            weight_scale_group_size_n=128,
            input_scale_group_size=128,
        )
    )
    assert [s.name for s in get_default_strategies() if s.is_applicable(hopper_gs_a8)] == [expected_name]
    hopper_packed_k = make_problem(
        dict(
            shape_n=4096,
            shape_k=4096,
            a_dtype="int8",
            b_dtype="uint4",
            c_dtype="float16",
            weight_scale_group_size=128,
            has_zero_point=True,
            use_packed_k_layout=True,
        )
    )
    assert [s.name for s in get_default_strategies() if s.is_applicable(hopper_packed_k)] == [expected_name]
    assert all(cfg["warp_shape"][2] == 128 for cfg in strategy.propose(hopper_packed_k))

    cases = [
        (
            dict(
                shape_n=4096,
                shape_k=4096,
                a_dtype="float16",
                b_dtype="uint4",
                c_dtype="float16",
                weight_scale_group_size=128,
            ),
            False,
            [1, 16, 64, 256, 1024, 4096],
        ),
        (
            dict(
                shape_n=4096,
                shape_k=1024,
                a_dtype="float16",
                b_dtype="uint4",
                c_dtype="float16",
                weight_scale_group_size=128,
            ),
            True,
            [1, 64, 512, 4096],
        ),
        (
            dict(shape_n=4096, shape_k=4096, a_dtype="int8", b_dtype="uint4", c_dtype="float16"),
            False,
            [1, 32, 128, 256, 1024, 4096],
        ),
        (
            dict(shape_n=4096, shape_k=4096, a_dtype="int8", b_dtype="int8", c_dtype="float16"),
            False,
            [1, 64, 512, 4096],
        ),
        (
            dict(shape_n=14336, shape_k=4096, a_dtype="float8e4m3", b_dtype="float8e4m3", c_dtype="bfloat16"),
            False,
            [1, 32, 256, 1024, 4096],
        ),
        (
            dict(shape_n=4096, shape_k=4096, a_dtype="float8e4m3", b_dtype="float8e4m3", c_dtype="float16"),
            True,
            [16, 256, 4096],
        ),
        (
            dict(
                shape_n=4096,
                shape_k=4096,
                a_dtype="float8e4m3",
                b_dtype="float4e2m1",
                c_dtype="bfloat16",
                bs_dtype="float8e8m0",
                weight_scale_group_size=32,
                use_fused_e8m0_scale=True,
            ),
            False,
            [1, 64, 256, 4096],
        ),
    ]

    for layer_kwargs, use_f16_accum, shape_ms in cases:
        layer = LayerConfig(sm_version=90, **layer_kwargs)
        a_bits = layer.a_dtype.num_bits
        for shape_m in shape_ms:
            problem = TuningProblem(
                layer_config=layer,
                shape_m=shape_m,
                gemm_type=GemmType.DENSE,
                device=device,
                use_f16_accum=use_f16_accum,
            )
            assert strategy.is_applicable(problem)
            proposals = list(strategy.propose(problem))
            assert 1 <= len(proposals) <= strategy.max_candidates
            for cfg in proposals:
                assert cfg["mma_type"] == "wgmma"
                assert cfg["num_stages"] >= 3
                assert strategy._fits_config(problem, cfg)
                block_k_bits = cfg["block_shape"][2] * a_bits
                swizzle_bits = 1024 if block_k_bits >= 1024 else 512
                assert cfg["warp_shape"][2] * a_bits <= swizzle_bits
                if layer.a_dtype == dtypes.int8:
                    warp_m = cfg["warp_shape"][0]
                    assert warp_m <= 32 or warp_m % 16 == 0
                if is_h20:
                    assert cfg.get("multi_cast_size_a", 1) == 1
                    assert cfg.get("multi_cast_size_b", 1) == 1

            for ref_cfg in strategy.refine(problem, proposals[0]):
                assert ref_cfg["mma_type"] == "wgmma"
                assert ref_cfg["num_stages"] >= 3
                assert strategy._fits_config(problem, ref_cfg)
                if is_h20:
                    assert ref_cfg.get("multi_cast_size_a", 1) == 1
                    assert ref_cfg.get("multi_cast_size_b", 1) == 1

    if not is_h20:
        fp8_large = make_problem(
            dict(shape_n=4096, shape_k=4096, a_dtype="float8e4m3", b_dtype="float8e4m3", c_dtype="bfloat16"),
            shape_m=4096,
        )
        fp8_top4 = [cfg["block_shape"] for cfg in list(strategy.propose(fp8_large))[:4]]
        assert (256, 128, 128) in fp8_top4

        rs_med = make_problem(
            dict(shape_n=4096, shape_k=4096, a_dtype="int8", b_dtype="uint4", c_dtype="float16"),
            shape_m=256,
        )
        rs_top4 = list(strategy.propose(rs_med))[:4]
        assert any(
            cfg["block_shape"][1] == 128
            and cfg["warp_shape"][1] == 16
            and cfg.get("wgmma_split_issue_wait", False)
            for cfg in rs_top4
        )


def test_sm10x_umma_strategy_applicability_proposals_and_refinement():
    from humming.tune.sm100 import Sm100UmmaHeuristics
    from humming.tune.strategies import get_default_strategies
    from humming.tune.strategies.umma import Sm10xUmmaStrategy

    strategy = Sm10xUmmaStrategy()
    b200 = _device_profile("NVIDIA B200", 100, 148, l2_cache_size=126 * 1024 * 1024)
    b300 = DeviceProfile(
        name="NVIDIA B300 SXM6 AC",
        sm_version=103,
        num_sms=148,
        max_smem_size=232448,
        max_smem_per_sm=232448,
        max_threads_per_sm=2048,
        max_registers_per_sm=65536,
        l2_cache_size=126 * 1024 * 1024,
        reserved_smem_per_block=1024,
    )
    h200 = _device_profile("NVIDIA H200", 90, 132, l2_cache_size=60 * 1024 * 1024)

    # INT8 UMMA is valid on SM100/110 and excluded on SM103/107.
    int8_b200 = TuningProblem(
        layer_config=LayerConfig(
            sm_version=100, shape_n=4096, shape_k=4096, a_dtype="int8", b_dtype="int8", c_dtype="float16"
        ),
        shape_m=256,
        gemm_type=GemmType.DENSE,
        device=b200,
    )
    int8_b300 = TuningProblem(
        layer_config=LayerConfig(
            sm_version=103, shape_n=4096, shape_k=4096, a_dtype="int8", b_dtype="int8", c_dtype="float16"
        ),
        shape_m=256,
        gemm_type=GemmType.DENSE,
        device=b300,
    )
    assert strategy.is_applicable(int8_b200)
    assert not strategy.is_applicable(int8_b300)
    assert [s.name for s in get_default_strategies() if s.is_applicable(int8_b200)] == [
        "sm10x_umma",
        "sm10x_mma",
    ]
    assert [s.name for s in get_default_strategies() if s.is_applicable(int8_b300)] == ["sm10x_mma"]

    # Exclusions: f16_accum, BI, int4, fused E8M0, non-SM10x device.
    assert not strategy.is_applicable(
        TuningProblem(
            layer_config=LayerConfig(
                sm_version=103,
                shape_n=4096,
                shape_k=4096,
                a_dtype="float16",
                b_dtype="uint4",
                c_dtype="float16",
            ),
            shape_m=64,
            gemm_type=GemmType.DENSE,
            device=b300,
            use_f16_accum=True,
        )
    )
    assert not strategy.is_applicable(
        TuningProblem(
            layer_config=LayerConfig(
                sm_version=103,
                shape_n=4096,
                shape_k=4096,
                a_dtype="float16",
                b_dtype="uint4",
                c_dtype="float16",
            ),
            shape_m=64,
            gemm_type=GemmType.DENSE,
            device=b300,
            use_batch_invariant=True,
        )
    )
    assert not strategy.is_applicable(
        TuningProblem(
            layer_config=LayerConfig(
                sm_version=103, shape_n=4096, shape_k=4096, a_dtype="int4", b_dtype="int4", c_dtype="float16"
            ),
            shape_m=64,
            gemm_type=GemmType.DENSE,
            device=b300,
        )
    )
    assert not strategy.is_applicable(
        TuningProblem(
            layer_config=LayerConfig(
                sm_version=90,
                shape_n=4096,
                shape_k=4096,
                a_dtype="float16",
                b_dtype="uint4",
                c_dtype="float16",
            ),
            shape_m=64,
            gemm_type=GemmType.DENSE,
            device=h200,
        )
    )

    cases = [
        (
            dict(
                shape_n=4096,
                shape_k=4096,
                a_dtype="float16",
                b_dtype="uint4",
                c_dtype="float16",
                weight_scale_group_size=128,
            ),
            [1, 16, 64, 256, 512, 4096],
        ),
        (
            dict(
                shape_n=4096,
                shape_k=1024,
                a_dtype="float16",
                b_dtype="uint4",
                c_dtype="float16",
                weight_scale_group_size=128,
                has_zero_point=True,
            ),
            [1, 64, 512, 4096],
        ),
        (
            dict(shape_n=14336, shape_k=4096, a_dtype="float8e4m3", b_dtype="float8e4m3", c_dtype="bfloat16"),
            [1, 32, 256, 4096],
        ),
        (
            dict(
                shape_n=4096,
                shape_k=4096,
                a_dtype="float8e4m3",
                b_dtype="float4e2m1",
                c_dtype="bfloat16",
                as_dtype="float8e8m0",
                bs_dtype="float8e8m0",
                input_scale_group_size=32,
                weight_scale_group_size=32,
            ),
            [1, 64, 512, 4096],
        ),
        (
            dict(
                shape_n=14336,
                shape_k=4096,
                a_dtype="float4e2m1",
                b_dtype="float4e2m1",
                c_dtype="bfloat16",
                as_dtype="float8e8m0",
                bs_dtype="float8e8m0",
                input_scale_group_size=32,
                weight_scale_group_size=32,
            ),
            [1, 64, 512, 1024, 4096],
        ),
        (
            dict(
                shape_n=4096,
                shape_k=4096,
                a_dtype="float4e2m1",
                b_dtype="float4e2m1",
                c_dtype="bfloat16",
                as_dtype="float8e4m3",
                bs_dtype="float8e4m3",
                input_scale_group_size=16,
                weight_scale_group_size=16,
            ),
            [1, 64, 512, 4096],
        ),
        (
            dict(shape_n=4096, shape_k=4096, a_dtype="float8e4m3", b_dtype="uint4", c_dtype="bfloat16"),
            [1, 16, 128, 4096],
        ),
    ]

    for layer_kwargs, shape_ms in cases:
        layer = LayerConfig(sm_version=103, **layer_kwargs)
        for shape_m in shape_ms:
            problem = TuningProblem(
                layer_config=layer, shape_m=shape_m, gemm_type=GemmType.DENSE, device=b300
            )
            assert strategy.is_applicable(problem)
            proposals = list(strategy.propose(problem))
            assert 1 <= len(proposals) <= strategy.max_candidates
            for cfg in proposals:
                assert cfg["mma_type"] == "umma"
                bm, bn, bk = cfg["block_shape"]
                assert cfg["warp_shape"] == (bm, 32, bk)
                assert bn in (128, 256, 512)
                assert cfg["num_stages"] >= 2
                cg = cfg["umma_cta_group_size"]
                tmem = Sm100UmmaHeuristics._get_tmem_columns(
                    layer, cfg["block_shape"], cfg["num_stages"], cfg["num_ctas_per_sm"], cg
                )
                assert tmem * cfg["num_ctas_per_sm"] <= 512
                if cg == 2:
                    assert bm % 16 == 0
                    assert layer.shape_n % (2 * bn) == 0
                    assert cfg["num_ctas_per_sm"] == 1
                    assert cfg["num_sms"] % 2 == 0
                assert strategy._fits_config(problem, cfg)

            for ref_cfg in strategy.refine(problem, proposals[0]):
                assert ref_cfg["mma_type"] == "umma"
                assert strategy._fits_config(problem, ref_cfg)

    # Verify MXFP4 256x128x512 g=2 fits with 3 stages (exact 232448-byte opt-in SMEM, no 1KB double-count).
    mxfp4_large = TuningProblem(
        layer_config=LayerConfig(
            sm_version=103,
            shape_n=14336,
            shape_k=4096,
            a_dtype="float4e2m1",
            b_dtype="float4e2m1",
            c_dtype="bfloat16",
            as_dtype="float8e8m0",
            bs_dtype="float8e8m0",
            input_scale_group_size=32,
            weight_scale_group_size=32,
        ),
        shape_m=4096,
        gemm_type=GemmType.DENSE,
        device=b300,
    )
    mxfp4_top4 = list(strategy.propose(mxfp4_large))[:4]
    assert any(
        cfg["block_shape"] == (256, 128, 512) and cfg["umma_cta_group_size"] == 2 and cfg["num_stages"] == 3
        for cfg in mxfp4_top4
    )
