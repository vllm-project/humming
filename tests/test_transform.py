import pytest
import torch

from humming.forward import humming_forward
from humming.ops import get_stream_k_locks_numel
from humming.schema import HummingWeightSchema
from humming.testing.device import skip_if_unsupported
from humming.transform import prepare_and_transform_humming_tensors


@pytest.mark.parametrize("dtype", ["float4e2m1", "float8e4m3"])
@pytest.mark.parametrize("weight_std", [1e-1, 1e-3, 1e-5])
def test_fp16_e8m0_scale_range(dtype, weight_std):
    """Small E8M0 scales fall below FP16's exponent range without a secondary tensor scale."""
    skip_if_unsupported(a_dtype=torch.float16)
    torch.manual_seed(2026)
    schema = HummingWeightSchema.from_config(
        {"quant_method": "humming", "dtype": dtype, "group_size": 32, "scale_dtype": "float8e8m0"}
    )
    weight = torch.randn(256, 256, device="cuda") * weight_std
    tensors = HummingWeightSchema.quant_tensor(weight, schema, torch.float16)
    reference_weight = schema.dequant_tensors(tensors).float()
    config, tensors = prepare_and_transform_humming_tensors(
        tensors, shape_n=256, shape_k=256, weight_schema=schema, torch_dtype=torch.float16
    )

    # Keep the outputs far from FP16's own underflow.
    inputs = (torch.randn(17, 256, device="cuda") / 16 / weight_std).clamp(-6e4, 6e4).half()
    expected = inputs.float() @ reference_weight.T
    locks = torch.zeros(get_stream_k_locks_numel(), dtype=torch.int32, device="cuda")
    outputs = humming_forward(config, inputs, locks=locks, **tensors)
    torch.testing.assert_close(outputs.float(), expected, rtol=0.01, atol=0.02)
