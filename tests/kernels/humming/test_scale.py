import pytest
import torch

from humming import dtypes
from humming.config import (
    ComputeConfig,
    GemmType,
    LayerConfig,
    WeightScale2Type,
    WeightScaleType,
)
from humming.config.mma import get_default_mma_type, get_dtype_compatibility_error
from humming.device import current_device
from humming.forward import humming_forward
from humming.layer import HummingLayer
from humming.testing import (
    KernelTestCase,
    KernelTestRunner,
    assert_kernel_test_shape_coverage,
    skip_if_unsupported,
)
from humming.transform import transform_humming_tensors


def _case(name: str, **layer_values) -> KernelTestCase:
    c_dtype = layer_values.pop("c_dtype", dtypes.bfloat16)
    return KernelTestCase(
        name=name,
        layer_config=LayerConfig(
            shape_n=1024,
            shape_k=1024,
            c_dtype=c_dtype,
            **layer_values,
        ),
        compute_config=ComputeConfig(gemm_type=GemmType.DENSE),
        seed=2026,
    )


GROUP_SCALE_DTYPES = (
    dtypes.float16,
    dtypes.bfloat16,
    dtypes.float8e4m3,
    dtypes.float8e5m2,
    dtypes.float8e5m3,
    dtypes.float8e8m0,
)

ACTIVATION_DTYPES = (
    dtypes.float16,
    dtypes.bfloat16,
    dtypes.float8e4m3,
    dtypes.float8e5m2,
    dtypes.float8e3m4,
    dtypes.int8,
    dtypes.int4,
)

SECONDARY_SCALE_TYPES = (
    WeightScale2Type.CHANNEL,
    WeightScale2Type.TENSOR,
)


def _output_dtype(a_dtype, bs_dtype):
    if a_dtype.num_bits == 16:
        c_dtype = a_dtype
    elif bs_dtype in (dtypes.float16, dtypes.bfloat16):
        c_dtype = bs_dtype
    else:
        c_dtype = dtypes.bfloat16

    if get_dtype_compatibility_error(a_dtype, c_dtype, bs_dtype) is not None:
        return None
    return c_dtype


def _bs2_case(bs_dtype, scale_2_type):
    param_dtype = bs_dtype if bs_dtype.num_bits == 16 else dtypes.bfloat16
    return _case(
        f"group64-{bs_dtype}-secondary-{scale_2_type.value}",
        a_dtype=param_dtype,
        b_dtype=dtypes.uint4,
        c_dtype=param_dtype,
        bs_dtype=bs_dtype,
        weight_scale_group_size=64,
        weight_scale_2_type=scale_2_type,
    )


BS_DTYPE_CASES = tuple(
    _case(
        f"group64-{a_dtype}-bs-{bs_dtype}",
        a_dtype=a_dtype,
        b_dtype=dtypes.uint3,
        c_dtype=c_dtype,
        bs_dtype=bs_dtype,
        input_scale_group_size=0 if a_dtype.num_bits == 16 else 64,
        weight_scale_group_size=64,
        use_int_weight_scale=False,
        use_fused_e8m0_scale=False,
    )
    for a_dtype in ACTIVATION_DTYPES
    for bs_dtype in GROUP_SCALE_DTYPES
    if (c_dtype := _output_dtype(a_dtype, bs_dtype)) is not None
)

BS2_CASES = tuple(
    _bs2_case(bs_dtype, scale_2_type)
    for bs_dtype in GROUP_SCALE_DTYPES
    for scale_2_type in SECONDARY_SCALE_TYPES
)

SCALE_CASES = (
    *(
        _case(
            f"mixed-e5m2-{b_dtype}-group{group_size}",
            a_dtype=dtypes.float8e5m2,
            b_dtype=b_dtype,
            bs_dtype=dtypes.float8e8m0 if group_size == 32 else dtypes.bfloat16,
            input_scale_group_size=group_size,
            weight_scale_group_size=group_size,
        )
        for b_dtype in (dtypes.uint5, dtypes.float5e0m4, dtypes.float8e4m3)
        for group_size in (32, 64)
    ),
    *(
        _case(
            f"e0m-group64-{a_dtype}-bs-{bs_dtype}",
            a_dtype=a_dtype,
            b_dtype=dtypes.float8e0m7,
            c_dtype=a_dtype,
            bs_dtype=bs_dtype,
            weight_scale_group_size=64,
        )
        for a_dtype in (dtypes.float16, dtypes.bfloat16)
        for bs_dtype in (a_dtype, dtypes.float8e8m0)
    ),
    _case(
        "e0m-fp8-group32",
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float5e0m4,
        bs_dtype=dtypes.float8e8m0,
        input_scale_group_size=32,
        weight_scale_group_size=32,
    ),
    _case(
        "e0m-fp4-group16",
        a_dtype=dtypes.float4e2m1,
        b_dtype=dtypes.float3e0m2,
        bs_dtype=dtypes.float8e4m3,
        input_scale_group_size=16,
        weight_scale_group_size=16,
    ),
    _case(
        "channel-bfloat16",
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        bs_dtype=dtypes.bfloat16,
    ),
    _case(
        "channel-e8m0-bias",
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        bs_dtype=dtypes.float8e8m0,
        has_bias=True,
    ),
    _case(
        "channel-e4m3-bias",
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        bs_dtype=dtypes.float8e4m3,
        has_bias=True,
    ),
    _case(
        "secondary-channel-bias",
        a_dtype=dtypes.float16,
        c_dtype=dtypes.float16,
        b_dtype=dtypes.uint4,
        weight_scale_group_size=128,
        weight_scale_2_type=WeightScale2Type.CHANNEL,
        has_bias=True,
    ),
    _case(
        "secondary-tensor-bias",
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        weight_scale_group_size=128,
        weight_scale_2_type=WeightScale2Type.TENSOR,
        has_bias=True,
    ),
    *(
        _case(
            f"channel-{a_dtype}-bs-{bs_dtype}",
            a_dtype=a_dtype,
            c_dtype=a_dtype,
            b_dtype=dtypes.uint4,
            bs_dtype=bs_dtype,
        )
        for a_dtype in (dtypes.float16, dtypes.bfloat16)
        for bs_dtype in (dtypes.float8e4m3, dtypes.float8e5m2, dtypes.float8e5m3, dtypes.float8e8m0)
    ),
    *BS_DTYPE_CASES,
    *(
        _case(
            f"raw-fp8-group64-bs-{bs_dtype}",
            a_dtype=dtypes.float8e4m3,
            b_dtype=dtypes.float8e4m3,
            bs_dtype=bs_dtype,
            input_scale_group_size=64,
            weight_scale_group_size=64,
            use_int_weight_scale=False,
            use_fused_e8m0_scale=False,
        )
        for bs_dtype in (dtypes.bfloat16, dtypes.float8e4m3)
    ),
    _case(
        "tensor-float32",
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        bs_dtype=dtypes.float32,
        weight_scale_type=WeightScaleType.TENSOR,
    ),
    _case(
        "block64x64-float32",
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        bs_dtype=dtypes.float32,
        weight_scale_group_size=64,
        weight_scale_group_size_n=64,
        weight_scale_type=WeightScaleType.BLOCK,
    ),
    *BS2_CASES,
    _case(
        "fp8-input-group64-weight-group64",
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.uint4,
        bs_dtype=dtypes.bfloat16,
        input_scale_group_size=64,
        weight_scale_group_size=64,
    ),
    _case(
        "fp8-input-group256-weight-group256",
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.uint4,
        bs_dtype=dtypes.bfloat16,
        input_scale_group_size=256,
        weight_scale_group_size=256,
        use_packed_k_layout=True,
        sm_version=90,
    ),
)


@pytest.mark.parametrize("test_case", SCALE_CASES, ids=str)
def test_scale_config(test_case):
    config = test_case.layer_config
    skip_if_unsupported(a_dtype=config.a_dtype, mma_type=get_default_mma_type(config).value)
    results = KernelTestRunner(test_case).run()
    assert_kernel_test_shape_coverage(results)


@pytest.mark.parametrize("sm_version", [80, 90, 100])
@pytest.mark.parametrize("a_dtype", [dtypes.bfloat16, dtypes.float8e4m3, dtypes.int8])
def test_group_scale_layout_is_independent_of_device(sm_version, a_dtype):
    config = LayerConfig(
        shape_n=1024,
        shape_k=1024,
        a_dtype=a_dtype,
        b_dtype=dtypes.uint3,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=64,
        use_int_weight_scale=False,
        use_fused_e8m0_scale=False,
        sm_version=sm_version,
    )
    assert config.should_apply_bs_on_c == (current_device.is_ppu and a_dtype.num_bits != 16)


def test_scale_config_case_coverage():
    configs = [case.layer_config for case in SCALE_CASES]
    assert {config.weight_scale_type for config in configs} == set(WeightScaleType)
    assert {config.bs_dtype for config in configs} == {*GROUP_SCALE_DTYPES, dtypes.float32}
    assert any(config.input_scale_group_size for config in configs)

    bs_configs = [case.layer_config for case in BS_DTYPE_CASES]
    output_dtypes = {(config.a_dtype, config.bs_dtype): config.c_dtype for config in bs_configs}
    assert len(output_dtypes) == len(BS_DTYPE_CASES)
    for a_dtype in ACTIVATION_DTYPES:
        for bs_dtype in GROUP_SCALE_DTYPES:
            expected = _output_dtype(a_dtype, bs_dtype)
            if expected is None:
                assert (a_dtype, bs_dtype) not in output_dtypes
            else:
                assert output_dtypes[a_dtype, bs_dtype] == expected

    bs2_configs = [case.layer_config for case in BS2_CASES]
    secondary_scale_pairs = {(config.bs_dtype, config.weight_scale_2_type) for config in bs2_configs}
    assert len(secondary_scale_pairs) == len(BS2_CASES)
    for bs_dtype in GROUP_SCALE_DTYPES:
        for scale_type in SECONDARY_SCALE_TYPES:
            assert (bs_dtype, scale_type) in secondary_scale_pairs


def _int4_group_layer(group_size: int, has_zero_point: bool) -> HummingLayer:
    weight_config = {
        "quant_method": "humming",
        "dtype": "uint4",
        "group_size": group_size,
        "has_zero_point": has_zero_point,
    }
    return HummingLayer(
        shape_n=256, shape_k=768, weight_config=weight_config, torch_dtype=torch.bfloat16
    ).cuda()


@pytest.mark.parametrize("has_zero_point", [False, True])
@pytest.mark.parametrize("group_size", [48, 96, 192])
def test_non_power_of_two_group_size(group_size, has_zero_point):
    """Groups that straddle K tiles must match the same scales split into power-of-two groups."""
    torch.manual_seed(2026)
    layer = _int4_group_layer(group_size, has_zero_point)
    layer.load_from_unquantized(torch.randn(256, 768, device="cuda", dtype=torch.bfloat16))

    split_size = group_size & -group_size
    tensors = {name: tensor.clone() for name, tensor in layer.state_dict().items()}
    for name in ("weight_scale", "zero_point"):
        if name in tensors:
            tensors[name] = tensors[name].repeat_interleave(group_size // split_size, -1)
    ref_layer = _int4_group_layer(split_size, has_zero_point)
    ref_layer.load_from_tensors(tensors)

    with pytest.warns(UserWarning, match="not a power of two"):
        layer.transform()
    ref_layer.transform()
    for shape_m in (1, 64):
        inputs = torch.randn(shape_m, 768, device="cuda", dtype=torch.bfloat16)
        outputs = layer(inputs).float()
        ref_outputs = ref_layer(inputs).float()
        assert ((outputs - ref_outputs).norm() / ref_outputs.norm()).item() < 1e-2


def test_unsplittable_group_size_raises():
    layer = _int4_group_layer(24, has_zero_point=False)
    layer.load_from_unquantized(torch.randn(256, 768, device="cuda", dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="below the minimum of 16"):
        layer.transform()


@pytest.mark.parametrize("num_experts", [0, 2], ids=["dense", "moe"])
def test_block_weight_scale_unaligned_n(num_experts):
    """Block weight scales with N not divisible by group_size_n must use ceil_div stride."""
    skip_if_unsupported(a_dtype=dtypes.float8e4m3)
    shape_m, shape_n, shape_k, group_size = 16, 192, 256, 128
    config = LayerConfig(
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=num_experts,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float8e4m3,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.float32,
        input_scale_group_size=group_size,
        weight_scale_group_size=group_size,
        weight_scale_group_size_n=group_size,
        weight_scale_type=WeightScaleType.BLOCK,
    )
    mma_type = get_default_mma_type(config)
    skip_if_unsupported(a_dtype=config.a_dtype, mma_type=mma_type.value)

    torch.manual_seed(2026)
    inputs = (torch.randn(shape_m, shape_k, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    input_scale = torch.ones(shape_m, shape_k // group_size, device="cuda", dtype=torch.float32)

    is_moe = num_experts > 0
    weight_shape = (num_experts, shape_n, shape_k) if is_moe else (shape_n, shape_k)
    weight_fp8 = (torch.randn(weight_shape, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    scale_values = [[1.0, 2.0], [3.0, 4.0]]
    if is_moe:
        scale_values = [scale_values, [[5.0, 6.0], [7.0, 8.0]]]
    bs_kn = torch.tensor(scale_values, device="cuda", dtype=torch.float32)
    bs_nk = bs_kn.transpose(-1, -2).contiguous()
    tensors = transform_humming_tensors(
        config,
        {"weight": weight_fp8.view(torch.int32), "weight_scale": bs_nk},
        already_padded=True,
    )

    half_m = shape_m // 2
    expert_layout = torch.tensor([0, half_m, shape_m], dtype=torch.int64, device="cuda") if is_moe else None
    gemm_type = GemmType.GROUPED_CONTIGUOUS if is_moe else GemmType.DENSE
    tuning_config = {
        "mma_type": mma_type.value,
        "block_shape": [16, 64, 128],
        "warp_shape": [16, 16, 128],
        "num_stages": 3,
        "use_stream_k": False,
    }
    outputs = humming_forward(
        config,
        inputs,
        **tensors,
        input_scale=input_scale,
        expert_layout=expert_layout,
        compute_config={"gemm_type": gemm_type.value},
        tuning_config=tuning_config,
    )

    scale_full = bs_nk.repeat_interleave(group_size, dim=-2)[..., :shape_n, :]
    scale_full = scale_full.repeat_interleave(group_size, dim=-1)
    weight_ref = weight_fp8.float() * scale_full
    if is_moe:
        ref_0 = inputs[:half_m].float() @ weight_ref[0].T
        ref_1 = inputs[half_m:].float() @ weight_ref[1].T
        expected = torch.cat([ref_0, ref_1], dim=0).to(torch.bfloat16)
    else:
        expected = (inputs.float() @ weight_ref.T).to(torch.bfloat16)

    torch.testing.assert_close(outputs[:, :group_size], expected[:, :group_size], rtol=0.01, atol=0.05)
    torch.testing.assert_close(outputs[:, group_size:], expected[:, group_size:], rtol=0.01, atol=0.05)
