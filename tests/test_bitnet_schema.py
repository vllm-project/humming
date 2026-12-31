import json

import pytest
import safetensors.torch
import torch

from humming.layer import HummingLayer


@pytest.mark.parametrize("linear_class", [None, "autobitlinear"])
def test_from_safetensors(tmp_path, linear_class):
    torch.manual_seed(2026)
    shape_n, shape_k, scale = 128, 256, 2.0
    ternary_weight = torch.randint(-1, 2, (shape_n, shape_k))

    # Each byte of a BitNet checkpoint holds rows i, i + N/4, i + N/2 and i + 3N/4.
    codes = (ternary_weight + 1).to(torch.uint8).view(4, shape_n // 4, shape_k)
    packed_weight = codes[0] | codes[1] << 2 | codes[2] << 4 | codes[3] << 6

    quantization_config = {"quant_method": "bitnet"}
    if linear_class is not None:
        quantization_config["linear_class"] = linear_class
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": quantization_config}))
    tensors = {
        "proj.weight": packed_weight,
        "proj.weight_scale": torch.tensor([scale], dtype=torch.bfloat16),
    }
    safetensors.torch.save_file(tensors, str(tmp_path / "model.safetensors"))

    layer = HummingLayer.from_safetensors(str(tmp_path), prefix="proj", torch_dtype=torch.bfloat16).cuda()
    layer.transform()
    inputs = torch.randn(16, shape_k, dtype=torch.bfloat16, device="cuda")
    outputs = layer(inputs).float()

    # AutoBitLinear multiplies by the stored scale, while BitLinear (the default) divides by it.
    weight_scale = scale if linear_class == "autobitlinear" else 1 / scale
    expected = inputs.float() @ (ternary_weight.cuda().float() * weight_scale).T
    error = (outputs - expected).norm() / expected.norm()
    assert error < 0.01
