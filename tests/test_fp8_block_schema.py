import pytest
import torch

from humming.layer import HummingLayer
from humming.schema.base import expand_block_scale_rows
from humming.schema.compressed_tensors import CompressedTensorsWeightSchema
from humming.schema.fp8 import Fp8WeightSchema
from humming.testing.device import skip_if_unsupported
from humming.utils.math import ceil_div

FP8_CONFIG = {"quant_method": "fp8", "weight_block_size": [128, 128]}
COMPRESSED_TENSORS_CONFIG = {
    "quant_method": "compressed-tensors",
    "format": "float-quantized",
    "type": "float",
    "num_bits": 8,
    "strategy": "block",
    "block_structure": [128, 128],
}


@pytest.mark.parametrize(
    "schema_cls,weight_config,scale_name",
    [
        (Fp8WeightSchema, FP8_CONFIG, "weight_scale_inv"),
        (CompressedTensorsWeightSchema, COMPRESSED_TENSORS_CONFIG, "weight_scale"),
    ],
)
@pytest.mark.parametrize("shape_n,shape_k", [(256, 1024), (1000, 1088), (100, 96)])
@pytest.mark.parametrize("a_dtype", [None, "float8e4m3"])
def test_partial_blocks(schema_cls, weight_config, scale_name, shape_n, shape_k, a_dtype):
    skip_if_unsupported(a_dtype=a_dtype or torch.bfloat16)
    torch.manual_seed(2026)
    num_blocks = (ceil_div(shape_n, 128), ceil_div(shape_k, 128))
    schema = schema_cls.from_config(weight_config)
    attrs = schema.get_tensors_attrs(shape_n, shape_k, torch.bfloat16)
    assert attrs[scale_name]["shape"] == num_blocks

    weight = torch.randn(shape_n, shape_k, device="cuda").to(torch.float8_e4m3fn)
    # Distinct powers of two make a wrong block visible and stay exact in BF16.
    scale = torch.exp2(-torch.randint(3, 8, num_blocks, device="cuda").float())
    expanded_scale = scale.repeat_interleave(128, 0)[:shape_n].repeat_interleave(128, 1)[:, :shape_k]
    reference_weight = weight.float() * expanded_scale

    layer = HummingLayer(
        shape_n=shape_n,
        shape_k=shape_k,
        weight_config=weight_config,
        input_config={"quant_method": "humming", "dtype": a_dtype} if a_dtype else None,
        pad_n_to_multiple=256,
        pad_k_to_multiple=128,
        torch_dtype=torch.bfloat16,
    ).cuda()
    layer.load_from_tensors({"weight": weight, scale_name: scale.to(attrs[scale_name]["dtype"])})
    layer.transform()
    for shape_m in (1, 129):
        inputs = torch.randn(shape_m, shape_k, device="cuda", dtype=torch.bfloat16)
        expected = inputs.float() @ reference_weight.T
        error = (layer(inputs).float() - expected).norm() / expected.norm()
        assert error < (0.04 if a_dtype else 0.01)


def test_expand_block_scale_rows_per_stack():
    # The first shard ends in a partial block, so the second starts a new block mid-row.
    scale = torch.tensor([[1.0], [2.0], [3.0]])
    rows = expand_block_scale_rows(scale, 128, [200, 100])
    expected = torch.cat([torch.full((n, 1), value) for n, value in ((128, 1.0), (72, 2.0), (100, 3.0))])
    torch.testing.assert_close(rows, expected, rtol=0, atol=0)
