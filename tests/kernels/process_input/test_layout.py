import pytest
import torch

from humming import dtypes
from humming.config import ActivationType, InputQuantizationMode, ProcessInputProblemConfig
from humming.ops.input import process_input
from humming.testing.process_input import (
    ACTIVATION_TYPE_IMPL_TEST_MAP,
    assert_process_input_close,
    process_input_ref,
    skip_if_process_input_unsupported,
)


@pytest.mark.parametrize(
    "quant_mode,group_scale_dtype,use_m_major_input_scale",
    [
        ("none", "float32", False),
        ("static_tensor", "float32", False),
        ("dynamic_token", "float32", False),
        ("dynamic_group", "float32", False),
        ("dynamic_group", "float32", True),
        ("dynamic_group", "float8e8m0", True),
        ("static_tensor_dynamic_group", "float8e4m3", True),
        ("dynamic_group_token", "float8e4m3", False),
        ("dynamic_group_token", "float8e4m3", True),
    ],
)
@pytest.mark.parametrize("zero_invalid", [False, True])
def test_scatter_layout(quant_mode, group_scale_dtype, use_m_major_input_scale, zero_invalid):
    quant_mode = InputQuantizationMode(quant_mode)
    quant_dtype = "int8" if quant_mode.should_quantize else None
    skip_if_process_input_unsupported(quant_dtype, group_scale_dtype)
    torch.manual_seed(0)

    inputs = torch.randn(4, 768, device="cuda")
    index_dtype = torch.int32
    if zero_invalid:
        index_dtype = torch.int64
    scatter_idx = torch.tensor(
        [[5, -1, 1], [3, 0, 12], [4, 20, 2], [-1, -1, -1]],
        device="cuda",
        dtype=index_dtype,
    )
    num_valid_tokens = torch.tensor([4], device="cuda", dtype=index_dtype)
    in_range = (scatter_idx >= 0) & (scatter_idx < scatter_idx.numel())
    valid_rows = scatter_idx[in_range].long()
    if not zero_invalid:
        valid_rows = valid_rows[valid_rows < num_valid_tokens]

    static_tensor_scale = None

    if quant_mode.has_tensor_scale:
        static_tensor_scale = torch.tensor([0.5], device="cuda")

    options = dict(
        quant_mode=quant_mode.value,
        quant_dtype=quant_dtype,
        quant_group_size=128,
        group_scale_dtype=group_scale_dtype,
        layout="scatter",
        scatter_idx=scatter_idx,
        num_valid_tokens=num_valid_tokens,
        zero_invalid=zero_invalid,
        use_m_major_input_scale=use_m_major_input_scale,
    )

    expected = process_input_ref(inputs, static_tensor_scale=static_tensor_scale, **options)
    actual = process_input(inputs, token_scales=static_tensor_scale, **options)

    assert_process_input_close(
        actual,
        expected,
        quant_mode=quant_mode,
        quant_dtype=quant_dtype,
        group_scale_dtype=group_scale_dtype,
        quant_group_size=128,
        use_m_major_input_scale=use_m_major_input_scale,
        valid_rows=valid_rows,
    )

    if zero_invalid:
        zero_rows = scatter_idx[in_range & (scatter_idx >= num_valid_tokens)].long()
        output_bytes = actual[0].view(torch.uint8)
        assert torch.count_nonzero(output_bytes[zero_rows]) == 0


@pytest.mark.parametrize("zero_invalid", [False, True])
@pytest.mark.parametrize("quant_mode", ["none", "dynamic_group", "dynamic_token", "dynamic_group_token"])
@pytest.mark.parametrize("activation_type", ["none", "unary", "binary_split", "binary_interleaved"])
@pytest.mark.parametrize("layout", ["normal", "grouped_mask"])
def test_masked_layout(quant_mode, zero_invalid, activation_type, layout):
    quant_mode = InputQuantizationMode(quant_mode)
    quant_dtype = "int8" if quant_mode.should_quantize else None
    group_scale_dtype = "float8e4m3" if quant_mode == InputQuantizationMode.DynamicGroupToken else "float32"
    skip_if_process_input_unsupported(quant_dtype, group_scale_dtype)
    torch.manual_seed(0)

    inputs = torch.randn(14, 256, device="cuda")
    expert_tokens = torch.tensor([3, 1], device="cuda", dtype=torch.int64)
    num_valid_tokens = None
    if layout == "normal":
        expert_tokens = None
        num_valid_tokens = torch.tensor([3], device="cuda", dtype=torch.int32)
        valid_rows = torch.arange(inputs.size(0), device="cuda") < num_valid_tokens
    else:
        rows_per_expert = inputs.size(0) // expert_tokens.numel()
        local_rows = torch.arange(rows_per_expert, device="cuda")
        valid_rows = (local_rows[None, :] < expert_tokens[:, None]).flatten()

    activation_impl = ACTIVATION_TYPE_IMPL_TEST_MAP[ActivationType(activation_type)]["impl"]
    options = dict(
        quant_mode=quant_mode.value,
        quant_dtype=quant_dtype,
        quant_group_size=128,
        group_scale_dtype=group_scale_dtype,
        activation_type=activation_type,
        layout=layout,
        expert_tokens=expert_tokens,
        num_valid_tokens=num_valid_tokens,
        zero_invalid=zero_invalid,
    )

    expected = process_input_ref(inputs, **options)
    actual = process_input(inputs, activation_impl=activation_impl, **options)

    assert_process_input_close(
        actual,
        expected,
        quant_mode=quant_mode,
        quant_dtype=quant_dtype,
        group_scale_dtype=group_scale_dtype,
        quant_group_size=128,
        valid_rows=valid_rows,
        zero_invalid=zero_invalid,
    )


@pytest.mark.parametrize("preallocate_outputs", [False, True])
@pytest.mark.parametrize(
    "quant_mode,quant_dtype,quant_group_size,group_scale_dtype,use_m_major_input_scale,activation_type",
    [
        ("static_tensor", "float8e4m3", None, "float32", False, "none"),
        ("dynamic_token", "int8", None, "float32", False, "none"),
        ("dynamic_group", "float8e4m3", 128, "float32", False, "none"),
        ("dynamic_group", "float4e2m1", 32, "float8e8m0", True, "none"),
        ("dynamic_group_token", "int8", 128, "float8e4m3", True, "none"),
        ("dynamic_group_token", "float4e2m1", 16, "float8e4m3", True, "none"),
        ("none", None, None, "float32", False, "binary_split"),
        ("none", None, None, "float32", False, "binary_interleaved"),
        ("dynamic_group", "int8", 128, "float32", False, "binary_split"),
    ],
)
def test_empty_batch_quantization_and_activation(
    quant_mode,
    quant_dtype,
    quant_group_size,
    group_scale_dtype,
    use_m_major_input_scale,
    activation_type,
    preallocate_outputs,
):
    quant_mode = InputQuantizationMode(quant_mode)
    activation_type = ActivationType(activation_type)
    skip_if_process_input_unsupported(quant_dtype, group_scale_dtype if quant_mode.has_group_scale else None)

    hidden_size = 256
    input_width = hidden_size * (2 if activation_type.is_binary else 1)
    activation_impl = ACTIVATION_TYPE_IMPL_TEST_MAP[activation_type]["impl"] or None
    inputs = torch.empty((0, input_width), device="cuda", dtype=torch.bfloat16)
    problem = ProcessInputProblemConfig(
        input_dtype=dtypes.bfloat16,
        hidden_size=hidden_size,
        quant_mode=quant_mode,
        quant_dtype=quant_dtype,
        quant_group_size=quant_group_size,
        group_scale_dtype=group_scale_dtype if quant_mode.has_group_scale else None,
        use_m_major_input_scale=use_m_major_input_scale,
        activation_type=activation_type,
        activation_impl=activation_impl,
    )

    preallocated = None
    if preallocate_outputs:
        preallocated = torch.empty(
            (0, problem.output_row_size),
            device="cuda",
            dtype=problem.output_torch_dtype,
        )
    static_tensor_scale = torch.tensor([0.5], device="cuda") if quant_mode.has_tensor_scale else None

    outputs, group_scales, token_scales = process_input(
        inputs,
        outputs=preallocated,
        quant_mode=quant_mode.value,
        quant_dtype=quant_dtype,
        quant_group_size=quant_group_size,
        group_scale_dtype=group_scale_dtype if quant_mode.has_group_scale else None,
        token_scales=static_tensor_scale,
        activation_type=activation_type.value,
        activation_impl=activation_impl,
        use_m_major_input_scale=use_m_major_input_scale,
    )

    if preallocated is not None:
        assert outputs is preallocated
    assert outputs.shape == (0, problem.output_row_size)
    assert outputs.dtype == problem.output_torch_dtype

    if quant_mode.has_group_scale:
        assert group_scales is not None
        assert group_scales.shape == problem.get_group_scale_shape(0)
        assert group_scales.dtype == problem.group_scale_torch_dtype
    else:
        assert group_scales is None

    if quant_mode.has_token_scale:
        assert token_scales is not None
        expected_token_shape = (1, 0) if use_m_major_input_scale else (0, 1)
        assert token_scales.shape == expected_token_shape
        assert token_scales.dtype == torch.float32
    elif quant_mode.has_tensor_scale:
        assert token_scales is static_tensor_scale
    else:
        assert token_scales is None


@pytest.mark.parametrize("quant_mode", ["none", "dynamic_group"])
@pytest.mark.parametrize("preallocated_rows", [None, 8])
def test_empty_batch_scatter_layout(quant_mode, preallocated_rows):
    quant_mode = InputQuantizationMode(quant_mode)
    quant_dtype = "int8" if quant_mode.should_quantize else None
    skip_if_process_input_unsupported(quant_dtype)

    hidden_size = 256
    inputs = torch.empty((0, hidden_size), device="cuda", dtype=torch.bfloat16)
    scatter_idx = torch.empty((0, 2), device="cuda", dtype=torch.int32)
    num_valid_tokens = torch.tensor([0], device="cuda", dtype=torch.int32)
    output_dtype = torch.int8 if quant_mode.should_quantize else torch.bfloat16
    preallocated = (
        torch.empty((preallocated_rows, hidden_size), device="cuda", dtype=output_dtype)
        if preallocated_rows is not None
        else None
    )

    outputs, group_scales, token_scales = process_input(
        inputs,
        outputs=preallocated,
        quant_mode=quant_mode.value,
        quant_dtype=quant_dtype,
        quant_group_size=128 if quant_mode.has_group_scale else None,
        layout="scatter",
        scatter_idx=scatter_idx,
        num_valid_tokens=num_valid_tokens,
    )

    expected_rows = preallocated_rows if preallocated_rows is not None else 0
    assert outputs.shape == (expected_rows, hidden_size)
    assert outputs.dtype == output_dtype
    if quant_mode.has_group_scale:
        assert group_scales is not None
        assert group_scales.shape == (expected_rows, 2)
    else:
        assert group_scales is None
    assert token_scales is None


@pytest.mark.parametrize("quant_mode", ["none", "dynamic_group"])
def test_empty_batch_grouped_mask_layout(quant_mode):
    quant_mode = InputQuantizationMode(quant_mode)
    quant_dtype = "int8" if quant_mode.should_quantize else None
    skip_if_process_input_unsupported(quant_dtype)

    hidden_size = 256
    inputs = torch.empty((0, hidden_size), device="cuda", dtype=torch.bfloat16)
    expert_tokens = torch.zeros(4, device="cuda", dtype=torch.int32)

    outputs, group_scales, token_scales = process_input(
        inputs,
        quant_mode=quant_mode.value,
        quant_dtype=quant_dtype,
        quant_group_size=128 if quant_mode.has_group_scale else None,
        layout="grouped_mask",
        expert_tokens=expert_tokens,
    )

    expected_dtype = torch.int8 if quant_mode.should_quantize else torch.bfloat16
    assert outputs.shape == (0, hidden_size)
    assert outputs.dtype == expected_dtype
    if quant_mode.has_group_scale:
        assert group_scales is not None
        assert group_scales.shape == (0, 2)
    else:
        assert group_scales is None
    assert token_scales is None


@pytest.mark.parametrize("activation_type", ["none", "unary", "binary_split", "binary_interleaved"])
@pytest.mark.parametrize(
    "quant_mode,group_scale_dtype",
    [
        ("none", "float32"),
        ("static_tensor", "float32"),
        ("dynamic_token", "float32"),
        ("dynamic_group", "float8e8m0"),
        ("static_tensor_dynamic_group", "float8e4m3"),
        ("dynamic_group_token", "float8e4m3"),
    ],
)
@pytest.mark.parametrize(
    "column_offset,row_padding",
    # Aligned rows are read in place, a misaligned row stride is copied.
    [(0, 64), (64, 64), (0, 1)],
)
def test_strided_inputs(quant_mode, group_scale_dtype, activation_type, column_offset, row_padding):
    quant_mode = InputQuantizationMode(quant_mode)
    quant_dtype = "int8" if quant_mode.should_quantize else None
    skip_if_process_input_unsupported(quant_dtype, group_scale_dtype)
    torch.manual_seed(0)

    hidden_size = 768
    row_size = hidden_size * (2 if activation_type.startswith("binary") else 1)
    buffer_width = column_offset + row_size + row_padding
    activation_impl = None
    if activation_type != "none":
        activation_impl = ACTIVATION_TYPE_IMPL_TEST_MAP[ActivationType(activation_type)]["impl"]
    static_tensor_scale = None
    if quant_mode.has_tensor_scale:
        static_tensor_scale = torch.tensor([0.5], device="cuda")

    options = dict(
        quant_mode=quant_mode.value,
        quant_dtype=quant_dtype,
        quant_group_size=128,
        group_scale_dtype=group_scale_dtype,
        token_scales=static_tensor_scale,
        activation_type=activation_type,
        activation_impl=activation_impl,
    )
    # Few and many rows, which select different tuning configs.
    for shape_m in (1, 5, 2048):
        buffer = torch.randn(shape_m, buffer_width, device="cuda", dtype=torch.bfloat16)
        inputs = buffer[:, column_offset : column_offset + row_size]
        actual = process_input(inputs, **options)
        expected = process_input(inputs.contiguous(), **options)
        for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
            assert (actual_tensor is None) == (expected_tensor is None)
            if actual_tensor is not None:
                assert torch.equal(actual_tensor, expected_tensor)


@pytest.mark.parametrize("layout", ["scatter", "grouped_mask"])
def test_strided_inputs_expert_layouts(layout):
    inputs = torch.randn(4, 320, device="cuda", dtype=torch.bfloat16)[:, :256]
    options = dict(quant_mode="dynamic_token", quant_dtype="int8", layout=layout, zero_invalid=True)
    if layout == "scatter":
        options["scatter_idx"] = torch.tensor([[5, 1], [3, 0], [4, 2], [7, 6]], device="cuda")
    else:
        options["expert_tokens"] = torch.tensor([2, 1], device="cuda")
    outputs, _, token_scales = process_input(inputs, **options)
    expected = process_input(inputs.contiguous(), **options)
    valid_rows = [0, 1, 2] if layout == "grouped_mask" else slice(None)
    assert torch.equal(outputs, expected[0])
    assert torch.equal(token_scales[valid_rows], expected[2][valid_rows])


def test_transposed_inputs():
    inputs = torch.randn(256, 64, device="cuda", dtype=torch.bfloat16).t()
    outputs, _, token_scales = process_input(inputs, quant_mode="dynamic_token", quant_dtype="int8")
    expected = process_input(inputs.contiguous(), quant_mode="dynamic_token", quant_dtype="int8")
    assert torch.equal(outputs, expected[0])
    assert torch.equal(token_scales, expected[2])


def test_inplace_rejects_strided_inputs():
    inputs = torch.randn(4, 320, device="cuda", dtype=torch.float16)[:, :256]
    with pytest.raises(RuntimeError, match="outputs must be contiguous"):
        process_input(inputs, outputs=inputs, hadamard_block_size=32)


@pytest.mark.parametrize("shape_m", [0, 4])
def test_inplace_validation_guards(shape_m):
    skip_if_process_input_unsupported("int8")

    hidden_size = 256
    inputs = torch.randn(shape_m, hidden_size, device="cuda", dtype=torch.float16)

    outputs, group_scales, token_scales = process_input(
        inputs,
        outputs=inputs,
        hadamard_block_size=32,
    )
    assert outputs is inputs
    assert group_scales is None
    assert token_scales is None

    with pytest.raises(RuntimeError, match="inplace does not support quantization"):
        process_input(
            inputs,
            outputs=inputs,
            quant_mode="dynamic_group",
            quant_dtype="int8",
            quant_group_size=128,
        )

    binary_inputs = torch.randn(shape_m, hidden_size * 2, device="cuda", dtype=torch.float16)
    binary_impl = ACTIVATION_TYPE_IMPL_TEST_MAP[ActivationType.BinarySplit]["impl"]
    with pytest.raises(RuntimeError, match="inplace does not support binary activation"):
        process_input(
            binary_inputs,
            outputs=binary_inputs,
            activation_type="binary_split",
            activation_impl=binary_impl,
        )

    scatter_idx = torch.zeros((shape_m, 1), device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="inplace supports normal and grouped-mask layouts only"):
        process_input(
            inputs,
            outputs=inputs,
            layout="scatter",
            scatter_idx=scatter_idx,
        )

    if shape_m > 0:
        aliased_quant_outputs = (
            inputs.view(torch.int8).reshape(-1)[: shape_m * hidden_size].view(shape_m, hidden_size)
        )
        with pytest.raises(RuntimeError, match="inplace does not support quantization"):
            process_input(
                inputs,
                outputs=aliased_quant_outputs,
                quant_mode="dynamic_group",
                quant_dtype="int8",
                quant_group_size=128,
            )

        aliased_binary_outputs = binary_inputs.reshape(-1)[: shape_m * hidden_size].view(shape_m, hidden_size)
        with pytest.raises(RuntimeError, match="inplace does not support binary activation"):
            process_input(
                binary_inputs,
                outputs=aliased_binary_outputs,
                activation_type="binary_split",
                activation_impl=binary_impl,
            )

        with pytest.raises(RuntimeError, match="inplace supports normal and grouped-mask layouts only"):
            process_input(
                inputs,
                outputs=inputs.view_as(inputs),
                layout="scatter",
                scatter_idx=scatter_idx,
            )
    else:
        # Empty slices sharing the same backing buffer have equal data_ptr but zero elements.
        backing = torch.randn(4, hidden_size, device="cuda", dtype=torch.float16)
        empty_inputs = backing[:0]
        empty_outputs = backing.view(torch.int8).reshape(-1)[:0].view(0, hidden_size)
        assert empty_inputs.data_ptr() == empty_outputs.data_ptr()
        outputs, group_scales, token_scales = process_input(
            empty_inputs,
            outputs=empty_outputs,
            quant_mode="dynamic_group",
            quant_dtype="int8",
            quant_group_size=128,
        )
        assert outputs is empty_outputs
        assert group_scales is not None and group_scales.shape == (0, 2)
        assert token_scales is None


@pytest.mark.parametrize("zero_invalid", [False, True])
@pytest.mark.parametrize("fill_mode", ["all_zero", "sparse"])
@pytest.mark.parametrize(
    "quant_mode,group_scale_dtype,hadamard_block_size,activation_type",
    [
        ("dynamic_group", "float32", 1, "none"),
        ("dynamic_group", "float32", 128, "none"),
        ("dynamic_group", "float32", 1, "binary_split"),
        ("dynamic_group_token", "float8e4m3", 1, "none"),
    ],
)
def test_grouped_mask_sparse_early_exit(
    zero_invalid,
    fill_mode,
    quant_mode,
    group_scale_dtype,
    hadamard_block_size,
    activation_type,
):
    quant_mode = InputQuantizationMode(quant_mode)
    activation_type = ActivationType(activation_type)
    quant_dtype = "int8" if quant_mode == InputQuantizationMode.DynamicGroupToken else "float8e4m3"
    skip_if_process_input_unsupported(quant_dtype, group_scale_dtype)
    torch.manual_seed(2)

    num_experts = 8
    rows_per_expert = 16
    hidden_size = 512
    input_width = hidden_size * (2 if activation_type.is_binary else 1)
    inputs = torch.randn(num_experts * rows_per_expert, input_width, device="cuda", dtype=torch.bfloat16)
    if fill_mode == "all_zero":
        expert_tokens = torch.zeros(num_experts, device="cuda", dtype=torch.int32)
    else:
        expert_tokens = torch.tensor([0, 3, 0, 0, 5, 0, 1, 0], device="cuda", dtype=torch.int32)
    local_rows = torch.arange(rows_per_expert, device="cuda")
    valid_rows = (local_rows[None, :] < expert_tokens[:, None]).flatten()

    activation_impl = ACTIVATION_TYPE_IMPL_TEST_MAP[activation_type]["impl"]
    options = dict(
        quant_mode=quant_mode.value,
        quant_dtype=quant_dtype,
        quant_group_size=128,
        group_scale_dtype=group_scale_dtype,
        activation_type=activation_type.value,
        hadamard_block_size=hadamard_block_size,
        layout="grouped_mask",
        expert_tokens=expert_tokens,
        zero_invalid=zero_invalid,
    )

    expected = process_input_ref(inputs, **options)
    actual = process_input(inputs, activation_impl=activation_impl, **options)

    assert_process_input_close(
        actual,
        expected,
        quant_mode=quant_mode,
        quant_dtype=quant_dtype,
        group_scale_dtype=group_scale_dtype,
        quant_group_size=128,
        valid_rows=valid_rows,
        zero_invalid=zero_invalid,
    )


@pytest.mark.parametrize("zero_invalid", [False, True])
def test_grouped_mask_staged_group_token_sparse_early_exit(zero_invalid):
    """Exercise the two-stage finalize_group_token_scales_kernel early-exit path."""
    skip_if_process_input_unsupported("int8", "float8e4m3")
    torch.manual_seed(3)

    num_experts = 4
    rows_per_expert = 8
    hidden_size = 18432
    inputs = torch.randn(num_experts * rows_per_expert, hidden_size, device="cuda", dtype=torch.bfloat16)
    expert_tokens = torch.tensor([0, 2, 0, 1], device="cuda", dtype=torch.int32)
    local_rows = torch.arange(rows_per_expert, device="cuda")
    valid_rows = (local_rows[None, :] < expert_tokens[:, None]).flatten()

    options = dict(
        quant_mode="dynamic_group_token",
        quant_dtype="int8",
        quant_group_size=16,
        group_scale_dtype="float8e4m3",
        layout="grouped_mask",
        expert_tokens=expert_tokens,
        zero_invalid=zero_invalid,
    )
    expected = process_input_ref(inputs, **options)
    actual = process_input(inputs, **options)
    assert_process_input_close(
        actual,
        expected,
        quant_mode=InputQuantizationMode.DynamicGroupToken,
        quant_dtype="int8",
        group_scale_dtype="float8e4m3",
        quant_group_size=16,
        valid_rows=valid_rows,
        zero_invalid=zero_invalid,
    )
