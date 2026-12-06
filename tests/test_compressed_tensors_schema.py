import pytest
import torch

from humming.schema.compressed_tensors import CompressedTensorsWeightSchema


@pytest.mark.parametrize(
    (
        "quant_format",
        "quant_type",
        "num_bits",
        "strategy",
        "group_size",
        "block_structure",
        "expected_weight_dtype",
        "expected_packed_factor",
        "expected_scale_attrs",
    ),
    [
        (
            "pack-quantized",
            "int",
            4,
            "group",
            128,
            None,
            torch.int32,
            8.0,
            {"scale_type": "group", "input_dim": 1, "output_dim": 0},
        ),
        (
            "pack-quantized",
            "int",
            4,
            "tensor_group",
            128,
            None,
            torch.int32,
            8.0,
            {"scale_type": "group", "input_dim": 1, "output_dim": 0},
        ),
        (
            "pack-quantized",
            "int",
            4,
            "channel",
            None,
            None,
            torch.int32,
            8.0,
            {"scale_type": "channel", "output_dim": 0},
        ),
        (
            "pack-quantized",
            "int",
            4,
            "tensor",
            None,
            None,
            torch.int32,
            8.0,
            {"scale_type": "tensor"},
        ),
        (
            "pack-quantized",
            "int",
            4,
            "block",
            None,
            (128, 128),
            torch.int32,
            8.0,
            {"scale_type": "block", "input_dim": 1, "output_dim": 0},
        ),
        (
            "pack-quantized",
            "int",
            8,
            "channel",
            None,
            None,
            torch.int32,
            4.0,
            {"scale_type": "channel", "output_dim": 0},
        ),
        (
            "nvfp4-pack-quantized",
            "float",
            4,
            "tensor_group",
            16,
            None,
            torch.uint8,
            2.0,
            {"scale_type": "group", "input_dim": 1, "output_dim": 0},
        ),
        (
            "mxfp4-pack-quantized",
            "float",
            4,
            "group",
            32,
            None,
            torch.uint8,
            2.0,
            {"scale_type": "group", "input_dim": 1, "output_dim": 0},
        ),
    ],
)
def test_packed_formats_attach_packed_attrs_to_weight_not_scale(
    quant_format: str,
    quant_type: str,
    num_bits: int,
    strategy: str,
    group_size: int | None,
    block_structure: tuple[int, int] | None,
    expected_weight_dtype: torch.dtype,
    expected_packed_factor: float,
    expected_scale_attrs: dict[str, object],
) -> None:
    schema = CompressedTensorsWeightSchema(
        format=quant_format,
        type=quant_type,
        num_bits=num_bits,
        strategy=strategy,
        group_size=group_size,
        block_structure=block_structure,
    )

    tensors_attrs = schema.get_tensors_attrs(shape_n=256, shape_k=256, param_dtype=torch.bfloat16)

    weight_attrs = tensors_attrs["weight_packed"]
    assert weight_attrs["dtype"] == expected_weight_dtype
    assert weight_attrs["extra_attrs"] == {
        "input_dim": 1,
        "output_dim": 0,
        "packed_dim": 1,
        "packed_factor": expected_packed_factor,
    }

    scale_attrs = tensors_attrs["weight_scale"]["extra_attrs"]
    assert "packed_dim" not in scale_attrs
    assert "packed_factor" not in scale_attrs
    assert scale_attrs == expected_scale_attrs


@pytest.mark.parametrize("strategy", ["group", "channel"])
def test_asymmetric_pack_quantized_attrs(strategy: str) -> None:
    group_size = 128 if strategy == "group" else None
    schema = CompressedTensorsWeightSchema(
        format="pack-quantized",
        type="int",
        num_bits=4,
        strategy=strategy,
        symmetric=False,
        group_size=group_size,
    )

    tensors_attrs = schema.get_tensors_attrs(shape_n=256, shape_k=256, param_dtype=torch.bfloat16)

    assert tensors_attrs["weight_packed"]["extra_attrs"] == {
        "input_dim": 1,
        "output_dim": 0,
        "packed_dim": 1,
        "packed_factor": 8.0,
    }
    assert "packed_dim" not in tensors_attrs["weight_scale"]["extra_attrs"]
    assert "packed_factor" not in tensors_attrs["weight_scale"]["extra_attrs"]
    assert tensors_attrs["weight_zero_point"]["extra_attrs"] == {
        "input_dim": 1,
        "output_dim": 0,
        "packed_dim": 0,
        "packed_factor": 8.0,
    }


def test_packed_formats_shift_expert_dims_on_weight_packed() -> None:
    schema = CompressedTensorsWeightSchema(
        format="pack-quantized",
        type="int",
        num_bits=4,
        strategy="channel",
    )

    tensors_attrs = schema.get_tensors_attrs(
        shape_n=256,
        shape_k=256,
        param_dtype=torch.bfloat16,
        num_experts=4,
    )

    assert tensors_attrs["weight_packed"]["shape"] == (4, 256, 32)
    assert tensors_attrs["weight_packed"]["extra_attrs"] == {
        "input_dim": 2,
        "output_dim": 1,
        "packed_dim": 2,
        "packed_factor": 8.0,
    }
    assert tensors_attrs["weight_scale"]["shape"] == (4, 256, 1)
    assert tensors_attrs["weight_scale"]["extra_attrs"] == {
        "scale_type": "channel",
        "output_dim": 1,
    }


@pytest.mark.parametrize(
    ("quant_format", "quant_type", "strategy", "block_structure", "expected_scale_attrs"),
    [
        (
            "naive-quantized",
            "int",
            "channel",
            None,
            {"scale_type": "channel", "output_dim": 0},
        ),
        (
            "int-quantized",
            "int",
            "channel",
            None,
            {"scale_type": "channel", "output_dim": 0},
        ),
        (
            "float-quantized",
            "float",
            "tensor",
            None,
            {"scale_type": "tensor"},
        ),
        (
            "float-quantized",
            "float",
            "block",
            (128, 128),
            {"scale_type": "block", "input_dim": 1, "output_dim": 0},
        ),
    ],
)
def test_non_packed_formats_omit_packed_attrs(
    quant_format: str,
    quant_type: str,
    strategy: str,
    block_structure: tuple[int, int] | None,
    expected_scale_attrs: dict[str, object],
) -> None:
    schema = CompressedTensorsWeightSchema(
        format=quant_format,
        type=quant_type,
        num_bits=8,
        strategy=strategy,
        block_structure=block_structure,
    )

    tensors_attrs = schema.get_tensors_attrs(shape_n=256, shape_k=256, param_dtype=torch.bfloat16)

    weight_attrs = tensors_attrs["weight"]["extra_attrs"]
    assert weight_attrs == {"input_dim": 1, "output_dim": 0}
    assert "packed_dim" not in weight_attrs
    assert "packed_factor" not in weight_attrs

    scale_attrs = tensors_attrs["weight_scale"]["extra_attrs"]
    assert "packed_dim" not in scale_attrs
    assert "packed_factor" not in scale_attrs
    assert scale_attrs == expected_scale_attrs
