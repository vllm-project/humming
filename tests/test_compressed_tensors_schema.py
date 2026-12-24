import pytest
import torch

from humming import dtypes, ops
from humming.config.enum import InputQuantizationMode
from humming.layer import HummingLayer
from humming.schema import BaseInputSchema, BaseWeightSchema


def _input_activations(
    quant_type: str, dynamic: bool | str, strategy: str, group_size: int | None, num_bits: int = 8
) -> dict:
    # Same shape as `input_activations` written by llm-compressor; per-token and per-tensor
    # schemes store `"group_size": null`.
    return {
        "dynamic": dynamic,
        "group_size": group_size,
        "num_bits": num_bits,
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
            "int-quantized",
            _input_activations("int", True, "tensor", None),
            (dtypes.int8, InputQuantizationMode.DynamicToken, 0),
            id="dynamic_tensor",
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
        pytest.param(
            "mxfp4-pack-quantized",
            _input_activations("float", True, "group", 32, num_bits=4),
            (dtypes.float4e2m1, InputQuantizationMode.DynamicGroup, 32),
            id="mxfp4",
        ),
        pytest.param(
            "nvfp4-pack-quantized",
            _input_activations("float", "local", "tensor_group", 16, num_bits=4),
            (dtypes.float4e2m1, InputQuantizationMode.StaticTensorDynamicGroup, 16),
            id="nvfp4",
        ),
        pytest.param(
            "nvfp4-pack-quantized",
            _input_activations("float", True, "tensor_group", 16, num_bits=4),
            (dtypes.float4e2m1, InputQuantizationMode.DynamicGroupToken, 16),
            id="nvfp4_dynamic",
        ),
    ],
)
def test_input_schema_from_llm_compressor_config(quant_format, input_activations, expected):
    config = {"quant_method": "compressed-tensors", "format": quant_format, **input_activations}
    schema = BaseInputSchema.from_config(config).to_humming_schema(torch.bfloat16)
    assert (schema.a_dtype, schema.input_quant_mode, schema.input_scale_group_size) == expected

    # Configs may omit an inferred strategy.
    del config["strategy"]
    assert BaseInputSchema.from_config(config).to_humming_schema(torch.bfloat16) == schema


@pytest.mark.parametrize(
    "dynamic, strategy, group_size",
    [(True, "channel", None), (False, "channel", None), (False, "token", None), (False, "group", 128)],
)
def test_input_schema_rejects_unsupported_strategy(dynamic, strategy, group_size):
    config = {
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
        **_input_activations("int", dynamic, strategy, group_size),
    }
    with pytest.raises(ValueError, match=f"strategy='{strategy}' and dynamic={dynamic}"):
        BaseInputSchema.from_config(config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("num_bits", [4, 8])
def test_packed_zero_point_with_unaligned_output_width(num_bits):
    # Checkpoints pad the zero points, packed along N, to whole int32 words.
    shape_n, shape_k = 1001, 256
    generator = torch.Generator("cuda").manual_seed(2026)
    codes = torch.randint(
        0, 2**num_bits, (shape_n, shape_k), generator=generator, device="cuda", dtype=torch.uint8
    )
    zero_point = torch.randint(
        0, 2**num_bits, (1, shape_n), generator=generator, device="cuda", dtype=torch.uint8
    )
    scale = torch.full((shape_n, 1), 2.0**-num_bits, device="cuda", dtype=torch.bfloat16)
    num_words = -(-shape_n * num_bits // 32)
    packed_zero_point = ops.pack_weight(torch.nn.functional.pad(zero_point, (0, -shape_n % 32)), num_bits)

    layer = HummingLayer(
        shape_n=shape_n,
        shape_k=shape_k,
        weight_config={
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "type": "int",
            "num_bits": num_bits,
            "strategy": "channel",
            "symmetric": False,
        },
        pad_n_to_multiple=256,
        pad_k_to_multiple=128,
        torch_dtype=torch.bfloat16,
    ).cuda()
    layer.load_from_tensors(
        {
            "weight_packed": ops.pack_weight(codes, num_bits),
            "weight_scale": scale,
            "weight_zero_point": packed_zero_point[:, :num_words].T.contiguous(),
            "weight_shape": torch.tensor([shape_n, shape_k], device="cuda"),
        }
    )
    layer.transform()
    inputs = torch.randn(17, shape_k, generator=generator, device="cuda", dtype=torch.bfloat16)
    expected = inputs.float() @ ((codes.float() - zero_point.T.float()) * scale.float()).T
    torch.testing.assert_close(layer(inputs).float(), expected, rtol=0.02, atol=0.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("quant_format", ["int-quantized", "naive-quantized"])
def test_int8_weight_keeps_signed_values(quant_format):
    # Both formats store signed int8 weights.
    config = {
        "quant_method": "compressed-tensors",
        "format": quant_format,
        "type": "int",
        "num_bits": 8,
        "strategy": "channel",
    }
    schema = BaseWeightSchema.from_config(config)
    weight = torch.tensor([-128, -3, -1, 0, 1, 5, 64, 127], dtype=torch.int8, device="cuda").repeat(64, 16)
    weight_scale = torch.ones(64, 1, dtype=torch.bfloat16, device="cuda")

    humming_schema, tensors = schema.convert_humming(
        {"weight": weight, "weight_scale": weight_scale}, [64], [128], torch.bfloat16
    )
    dequantized = humming_schema.dequant_tensors(tensors)
    torch.testing.assert_close(dequantized.float(), weight.float(), rtol=0, atol=0)
