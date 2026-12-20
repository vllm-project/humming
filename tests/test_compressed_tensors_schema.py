import pytest
import torch

from humming import dtypes
from humming.config.enum import InputQuantizationMode
from humming.schema import BaseInputSchema


def _input_activations(quant_type: str, dynamic: bool, strategy: str, group_size: int | None) -> dict:
    # Same shape as `input_activations` written by llm-compressor; per-token and per-tensor
    # schemes store `"group_size": null`.
    return {
        "dynamic": dynamic,
        "group_size": group_size,
        "num_bits": 8,
        "strategy": strategy,
        "symmetric": True,
        "type": quant_type,
    }


@pytest.mark.parametrize(
    "quant_format, input_activations, expected",
    [
        pytest.param(
            "int-quantized",
            _input_activations("int", True, "token", None),
            (dtypes.int8, InputQuantizationMode.DynamicToken, 0),
            id="w8a8",
        ),
        pytest.param(
            "float-quantized",
            _input_activations("float", True, "token", None),
            (dtypes.float8e4m3, InputQuantizationMode.DynamicToken, 0),
            id="fp8_dynamic",
        ),
        pytest.param(
            "pack-quantized",
            _input_activations("int", True, "token", None),
            (dtypes.int8, InputQuantizationMode.DynamicToken, 0),
            id="w4a8",
        ),
        pytest.param(
            "float-quantized",
            _input_activations("float", False, "tensor", None),
            (dtypes.float8e4m3, InputQuantizationMode.StaticTensor, 0),
            id="fp8_static",
        ),
        pytest.param(
            "float-quantized",
            _input_activations("float", True, "group", 128),
            (dtypes.float8e4m3, InputQuantizationMode.DynamicGroup, 128),
            id="fp8_block",
        ),
    ],
)
def test_input_schema_from_llm_compressor_config(quant_format, input_activations, expected):
    config = {"quant_method": "compressed-tensors", "format": quant_format, **input_activations}
    schema = BaseInputSchema.from_config(config).to_humming_schema(torch.bfloat16)
    assert (schema.a_dtype, schema.input_quant_mode, schema.input_scale_group_size) == expected
