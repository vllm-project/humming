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


def test_build_range_grid_step_progression():
    from humming.tune.candidate import DeviceProfile, TuningProblem
    from humming.tune.experimental.search import SearchOptions, build_range_grid

    device = DeviceProfile(
        name="RTX6000",
        sm_version=120,
        num_sms=188,
        max_smem_size=99 * 1024,
        max_smem_per_sm=100 * 1024,
        max_threads_per_sm=1536,
        max_registers_per_sm=65536,
        l2_cache_size=128 * 1024 * 1024,
    )
    layer = LayerConfig(
        sm_version=120,
        shape_n=4096,
        shape_k=4096,
        a_dtype=dtypes.float16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
        weight_scale_group_size=128,
        has_zero_point=True,
    )
    problem = TuningProblem(layer_config=layer, shape_m=1, gemm_type=GemmType.DENSE, device=device)
    grid = build_range_grid(problem, 1, 8192, SearchOptions())
    assert grid[:12] == [1, 2, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128]
    assert [m for m in grid if 128 < m <= 256] == list(range(144, 257, 16))
    assert [m for m in grid if 256 < m <= 512] == list(range(288, 513, 32))
    assert [m for m in grid if 512 < m <= 2048] == list(range(576, 2049, 64))
    assert [m for m in grid if 2048 < m <= 4096] == list(range(2176, 4097, 128))
    assert [m for m in grid if 4096 < m <= 8192] == list(range(4352, 8193, 256))

    moe_layer = dataclasses.replace(layer, num_experts=128)
    moe_problem = TuningProblem(layer_config=moe_layer, shape_m=1, gemm_type=GemmType.INDEXED, device=device)
    moe_grid_32k = build_range_grid(moe_problem, 1, 32768, SearchOptions())
    moe_grid_64k = build_range_grid(moe_problem, 1, 65536, SearchOptions())
    assert 35 <= len(moe_grid_32k) <= 45
    assert 38 <= len(moe_grid_64k) <= 50
    for expected_m in (1, 16, 128, 1024, 4096, 8192, 16384, 32768):
        assert expected_m in moe_grid_32k
    assert 65536 in moe_grid_64k


def test_worst_padding_probe_m_targets_post_multiple_cliff():
    from humming.tune.candidate import DeviceProfile, TuningProblem
    from humming.tune.experimental.search import _worst_padding_probe_m

    device = DeviceProfile(
        name="RTX6000",
        sm_version=120,
        num_sms=188,
        max_smem_size=99 * 1024,
        max_smem_per_sm=100 * 1024,
        max_threads_per_sm=1536,
        max_registers_per_sm=65536,
        l2_cache_size=128 * 1024 * 1024,
    )
    moe_layer = LayerConfig(
        sm_version=120,
        shape_n=4096,
        shape_k=4096,
        a_dtype=dtypes.float16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
        weight_scale_group_size=128,
        num_experts=64,
    )
    moe_problem = TuningProblem(layer_config=moe_layer, shape_m=1, gemm_type=GemmType.INDEXED, device=device)
    # bm=80, E=64 -> m_unit=5120, offset=1280 -> 2*5120 + 1280 = 11520 (tpe=180) inside (8192, 16384)
    assert _worst_padding_probe_m(moe_problem, {"block_shape": (80, 256, 64)}, 8192, 16384) == 11520
    # Narrow interval -> None
    assert _worst_padding_probe_m(moe_problem, {"block_shape": (80, 256, 64)}, 8192, 8208) is None

    dense_layer = dataclasses.replace(moe_layer, num_experts=0)
    dense_problem = TuningProblem(
        layer_config=dense_layer, shape_m=1, gemm_type=GemmType.DENSE, device=device
    )
    pad_dense = _worst_padding_probe_m(dense_problem, {"block_shape": (80, 128, 64)}, 512, 1024)
    assert pad_dense is not None and 512 < pad_dense < 1024
    assert pad_dense % 80 == 16


def test_tuner_absorbs_short_islands_and_deduplicates_refine():
    from humming.tune.candidate import DeviceProfile, TuningProblem
    from humming.tune.experimental.search import SearchOptions, Tuner

    device = DeviceProfile(
        name="RTX6000",
        sm_version=120,
        num_sms=188,
        max_smem_size=99 * 1024,
        max_smem_per_sm=100 * 1024,
        max_threads_per_sm=1536,
        max_registers_per_sm=65536,
        l2_cache_size=128 * 1024 * 1024,
    )
    layer = LayerConfig(
        sm_version=120,
        shape_n=4096,
        shape_k=4096,
        a_dtype=dtypes.float16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
        weight_scale_group_size=128,
        has_zero_point=True,
    )
    problem = TuningProblem(layer_config=layer, shape_m=1, gemm_type=GemmType.DENSE, device=device)

    cfg_a = {"mma_type": "mma", "block_shape": (64, 128, 64), "warp_shape": (32, 64, 64), "tag": "a"}
    cfg_b = {"mma_type": "mma", "block_shape": (64, 128, 64), "warp_shape": (32, 64, 64), "tag": "b"}
    cfg_a_noisy = cfg_a | {"tag": "a_noisy"}
    cfg_a_fast = cfg_a | {"tag": "a_fast"}

    refine_calls = []

    class FakeStrategy:
        name = "fake"

        def is_applicable(self, _prob):
            return True

        def propose(self, prob):
            # Force a 2-point island of cfg_b around M in [288, 320] within tolerance of cfg_a.
            if 288 <= prob.shape_m <= 320:
                return [cfg_b]
            return [cfg_a]

        def refine(self, prob, cfg):
            refine_calls.append((prob.shape_m, cfg["tag"]))
            if cfg["tag"] == "a":
                return [cfg_a_noisy, cfg_a_fast]
            return []

    def measure(prob, cfg):
        tag = cfg["tag"]
        if tag == "b":
            return 0.99 if 288 <= prob.shape_m <= 320 else 1.50
        if tag == "a":
            return 1.00
        if tag == "a_noisy":
            # Only 0.2% faster (< 0.5% min refine gain)
            return 0.998
        if tag == "a_fast":
            # 2% faster (>= 0.5% min refine gain)
            return 0.98
        return 2.0

    tuner = Tuner(
        problem,
        measure,
        strategies=[FakeStrategy()],
        options=SearchOptions(relative_tolerance=0.03, refine=True),
        normalize=lambda _p, c: dict(c),
    )
    intervals = tuner.tune_range(256, 512)
    # 2-point island cfg_b (1% faster, within 3% tolerance) is absorbed into cfg_a,
    # and cfg_a is refined once into cfg_a_fast (2% gain).
    assert len(intervals) == 1
    assert intervals[0][0] == 255 and intervals[0][1] == 512
    assert intervals[0][2]["tag"] == "a_fast"
    assert len(refine_calls) == 1

    # Also verify <0.5% refine noise does not replace winner_key.
    def measure_noisy(_prob, cfg):
        return 0.998 if cfg["tag"] == "a_noisy" else (1.0 if cfg["tag"] == "a" else 1.5)

    tuner_noisy = Tuner(
        problem,
        measure_noisy,
        strategies=[FakeStrategy()],
        options=SearchOptions(relative_tolerance=0.03, refine=True),
        normalize=lambda _p, c: dict(c),
    )
    intervals_noisy = tuner_noisy.tune_range(256, 512)
    assert len(intervals_noisy) == 1
    assert intervals_noisy[0][2]["tag"] == "a"


def test_dense_integer_wave_boundary_probes_exact_wave_cliff():
    from humming.tune.candidate import DeviceProfile, TuningProblem
    from humming.tune.experimental.search import SearchOptions, Tuner, _dense_integer_wave_boundary

    # 188 SMs, N=4096, bn=256 => n_groups=16, 1-wave capacity = 188 // 16 = 11 M-tiles.
    # For bm=80, sk=0: exact 1-wave cliff is 11 * 80 = 880 (strictly inside grid gap (832, 896)).
    device = DeviceProfile(
        name="RTX6000",
        sm_version=120,
        num_sms=188,
        max_smem_size=99 * 1024,
        max_smem_per_sm=100 * 1024,
        max_threads_per_sm=1536,
        max_registers_per_sm=65536,
        l2_cache_size=128 * 1024 * 1024,
    )
    layer = LayerConfig(
        sm_version=120,
        shape_n=4096,
        shape_k=4096,
        a_dtype=dtypes.float16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
        weight_scale_group_size=128,
        has_zero_point=True,
    )
    problem = TuningProblem(layer_config=layer, shape_m=1, gemm_type=GemmType.DENSE, device=device)

    cfg_80 = {
        "mma_type": "mma",
        "block_shape": (80, 256, 128),
        "warp_shape": (80, 32, 128),
        "use_stream_k": False,
        "num_ctas_per_sm": 1,
    }
    cfg_96 = {
        "mma_type": "mma",
        "block_shape": (96, 256, 128),
        "warp_shape": (96, 32, 128),
        "use_stream_k": False,
        "num_ctas_per_sm": 1,
    }
    assert _dense_integer_wave_boundary(problem, cfg_80, 832) == 880
    assert _dense_integer_wave_boundary(problem, cfg_80, 880) == 880
    assert _dense_integer_wave_boundary(problem, cfg_96, 896) == 1056

    class WaveStrategy:
        name = "wave"

        def is_applicable(self, _prob):
            return True

        def propose(self, _prob):
            return [cfg_80, cfg_96]

        def refine(self, _prob, _cfg):
            return []

    def measure(prob, cfg):
        # cfg_80 is fastest through its exact 1-wave cliff (<= 880), then jumps to 2 waves (> 880).
        bm = cfg["block_shape"][0]
        if bm == 80:
            return 0.90 if prob.shape_m <= 880 else 1.80
        return 1.00

    tuner = Tuner(
        problem,
        measure,
        strategies=[WaveStrategy()],
        options=SearchOptions(refine=False),
        normalize=lambda _p, c: dict(c),
    )
    intervals = tuner.tune_range(704, 1024)
    assert len(intervals) == 2
    assert intervals[0][0] == 703 and intervals[0][1] == 880 and intervals[0][2]["block_shape"][0] == 80
    assert intervals[1][0] == 880 and intervals[1][1] == 1024 and intervals[1][2]["block_shape"][0] == 96
    assert 880 in tuner.probe_ms


def test_tuning_cache_roundtrip_and_metadata(tmp_path):
    import json

    from humming.tune.experimental.cache import TuningCache, get_cuda_code_id
    from humming.tune.experimental.search import SearchOptions, Tuner

    cuda_dir = tmp_path / "cuda_include"
    cuda_dir.mkdir()
    (cuda_dir / "kernel.cuh").write_text("// v1\n", encoding="utf-8")
    cache_dir = tmp_path / "tune_cache"

    device = DeviceProfile(
        name="RTX PRO 6000",
        sm_version=120,
        num_sms=188,
        max_smem_size=101376,
        max_threads_per_sm=1536,
    )
    layer = LayerConfig(
        sm_version=120,
        shape_n=4096,
        shape_k=4096,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
    )
    problem = TuningProblem(
        layer_config=layer,
        shape_m=1,
        gemm_type=GemmType.DENSE,
        device=device,
    )
    cfg = {
        "mma_type": "mma",
        "block_shape": (64, 128, 64),
        "warp_shape": (64, 32, 64),
        "use_stream_k": False,
        "num_ctas_per_sm": 1,
    }

    class DummyStrategy:
        name = "dummy"

        def is_applicable(self, _prob):
            return True

        def propose(self, _prob):
            return [cfg]

        def refine(self, _prob, _cfg):
            return []

    calls = 0

    def measure(_prob, _cfg):
        nonlocal calls
        calls += 1
        return 1.0

    cache = TuningCache(cache_dir=cache_dir, cuda_include_dir=cuda_dir)
    tuner1 = Tuner(
        problem,
        measure,
        strategies=[DummyStrategy()],
        options=SearchOptions(refine=False),
        normalize=lambda _p, c: dict(c),
        cache=cache,
    )
    intervals1 = tuner1.tune_range(1, 128)
    point1 = tuner1.tune(32)
    assert calls > 0
    assert intervals1[0][2]["block_shape"] == (64, 128, 64)
    assert point1.config["block_shape"] == (64, 128, 64)

    cache_files = sorted(cache_dir.glob("*.json"))
    assert len(cache_files) == 2
    expected_cuda_id = get_cuda_code_id(cuda_dir)
    for cache_file in cache_files:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        assert payload["cuda_code_id"] == expected_cuda_id
        assert payload["layer_config"]["shape_n"] == 4096
        assert payload["compute_config"]["gemm_type"] == "dense"
        assert payload["device"]["name"] == "RTX PRO 6000"
        assert payload["device"]["sm_version"] == 120
        assert payload["device"]["num_sms"] == 188

    # Second tuner must hit disk cache with zero measurements.
    calls_before = calls
    tuner2 = Tuner(
        problem,
        measure,
        strategies=[DummyStrategy()],
        options=SearchOptions(refine=False),
        normalize=lambda _p, c: dict(c),
        cache=cache,
    )
    intervals2 = tuner2.tune_range(1, 128)
    point2 = tuner2.tune(32)
    assert calls == calls_before
    assert intervals2 == intervals1
    assert point2.config == point1.config


def test_tuning_cache_cuda_hash_invalidation_and_force_load_env(tmp_path, monkeypatch):
    from humming.tune.experimental.cache import (
        TUNE_CACHE_DIR_ENV,
        TUNE_CACHE_IGNORE_CUDA_HASH_ENV,
        TuningCache,
        get_cuda_code_id,
        get_tune_cache_dir,
    )

    cuda_dir = tmp_path / "cuda_include"
    cuda_dir.mkdir()
    cuh_file = cuda_dir / "gemm.cuh"
    cuh_file.write_text("// version 1\n", encoding="utf-8")

    custom_dir = tmp_path / "custom_env_cache"
    monkeypatch.setenv(TUNE_CACHE_DIR_ENV, str(custom_dir))
    monkeypatch.delenv(TUNE_CACHE_IGNORE_CUDA_HASH_ENV, raising=False)
    assert get_tune_cache_dir() == custom_dir
    assert get_tune_cache_dir(tmp_path / "explicit") == tmp_path / "explicit"

    device = DeviceProfile(
        name="H100",
        sm_version=90,
        num_sms=132,
        max_smem_size=227 * 1024,
        max_threads_per_sm=2048,
    )
    layer = LayerConfig(
        sm_version=90,
        shape_n=4096,
        shape_k=4096,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
    )
    problem = TuningProblem(
        layer_config=layer,
        shape_m=1,
        gemm_type=GemmType.DENSE,
        device=device,
    )
    sample_intervals = [
        (0, 128, {"mma_type": "wgmma", "block_shape": (64, 128, 64), "warp_shape": (64, 128, 64)})
    ]

    cache = TuningCache(cuda_include_dir=cuda_dir)
    hash_v1 = get_cuda_code_id(cuda_dir)
    cache.save_range(problem, 1, 128, sample_intervals)
    assert cache.load_range(problem, 1, 128) == sample_intervals

    # Editing CUDA code changes cuda_code_id and invalidates normal cache load.
    cuh_file.write_text("// version 2 with different kernel code\n", encoding="utf-8")
    hash_v2 = get_cuda_code_id(cuda_dir)
    assert hash_v2 != hash_v1
    assert cache.load_range(problem, 1, 128) is None

    # Setting HUMMING_TUNE_CACHE_IGNORE_CUDA_HASH=1 force-loads the cached entry.
    monkeypatch.setenv(TUNE_CACHE_IGNORE_CUDA_HASH_ENV, "1")
    assert cache.load_range(problem, 1, 128) == sample_intervals


def test_blended_strategies_regime_allocation_limit_and_refine_routing():
    from humming.tune.strategies import Sm10xStrategy, Sm90H20Strategy, Sm90Strategy

    h200 = DeviceProfile(
        name="NVIDIA H200",
        sm_version=90,
        num_sms=132,
        max_smem_size=227 * 1024,
        max_threads_per_sm=2048,
    )
    h20 = DeviceProfile(
        name="NVIDIA H20",
        sm_version=90,
        num_sms=78,
        max_smem_size=227 * 1024,
        max_threads_per_sm=2048,
    )
    b300 = DeviceProfile(
        name="NVIDIA B300",
        sm_version=103,
        num_sms=148,
        max_smem_size=227 * 1024,
        max_threads_per_sm=2048,
    )

    for dev, strat, fast_be in (
        (h200, Sm90Strategy(), "wgmma"),
        (h20, Sm90H20Strategy(), "wgmma"),
        (b300, Sm10xStrategy(), "umma"),
    ):
        layer = LayerConfig(
            sm_version=dev.sm_version,
            shape_n=4096,
            shape_k=4096,
            a_dtype=dtypes.float16,
            b_dtype=dtypes.uint4,
            c_dtype=dtypes.float16,
            bs_dtype=dtypes.float16,
            weight_scale_group_size=128,
        )
        # Small WNA16: MMA leads rank #1, blended limit is 1.5x (4 -> 6).
        prob_small = TuningProblem(layer_config=layer, shape_m=4, gemm_type=GemmType.DENSE, device=dev)
        assert strat.candidate_limit(prob_small, 4) == 6
        small_top6 = list(strat.propose(prob_small))[:6]
        assert small_top6[0]["mma_type"] == "mma"
        assert sum(c["mma_type"] == "mma" for c in small_top6) >= 4
        assert any(c["mma_type"] == fast_be for c in small_top6)

        # Large WNA16: fast backend (WGMMA/UMMA) dominates 100% and uses base limit 4.
        prob_large = TuningProblem(layer_config=layer, shape_m=1024, gemm_type=GemmType.DENSE, device=dev)
        assert strat.candidate_limit(prob_large, 4) == 4
        large_top4 = list(strat.propose(prob_large))[:4]
        assert all(c["mma_type"] == fast_be for c in large_top4)

        # Batch-invariant mode defers MMA to WGMMA/UMMA, so single-backend limit is 4.
        prob_bi = TuningProblem(
            layer_config=layer,
            shape_m=4,
            gemm_type=GemmType.DENSE,
            use_batch_invariant=True,
            device=dev,
        )
        assert strat.candidate_limit(prob_bi, 4) == 4
        assert all(c["mma_type"] == fast_be for c in list(strat.propose(prob_bi))[:4])

        # Refine routes strictly by config["mma_type"] to the owning backend strategy.
        mma_seed = next(c for c in small_top6 if c["mma_type"] == "mma")
        fast_seed = large_top4[0]
        assert list(strat.refine(prob_small, mma_seed)) == list(
            strat.mma_strategy.refine(prob_small, mma_seed)
        )
        assert list(strat.refine(prob_large, fast_seed)) == list(
            strat.fast_strategy.refine(prob_large, fast_seed)
        )
