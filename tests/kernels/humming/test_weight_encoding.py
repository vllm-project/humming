"""Encoded weights (humming.encoding) with 16-bit activations."""

import pytest
import torch

from humming import dtypes, ops
from humming.config import ComputeConfig, GemmType, LayerConfig, WeightEncoding
from humming.config.mma import get_default_mma_type
from humming.encoding import WEIGHT_ENCODINGS
from humming.encoding.prq import LCG_ADD, LCG_MUL, PRQ2, PRQ3
from humming.testing import (
    KernelTestCase,
    KernelTestRunner,
    assert_kernel_test_shape_coverage,
    skip_if_unsupported,
)
from humming.transform import transform_humming_weight

SPECS = list(WEIGHT_ENCODINGS.values())


@pytest.mark.parametrize("spec", [PRQ2, PRQ3], ids=lambda spec: spec.encoding.value)
def test_prq_seeds(spec):
    torch.manual_seed(0)
    weight = spec.random_weight((3,), 64, "cpu")
    assert weight.shape == (3, 64 * spec.storage_bits // 32)
    seeds = spec.unpack_seeds(weight)
    assert torch.equal(spec.unpack_seeds(spec.pack_seeds(seeds)), seeds)

    codes = spec.decode_codes(weight).view(3, -1, spec.codes_per_seed)
    for row, index in ((0, 0), (1, 5), (2, seeds.size(-1) - 1)):
        word = (LCG_MUL * int(seeds[row, index]) + LCG_ADD) % (1 << 32)
        expected = [(word >> (4 * i)) & 15 for i in range(spec.codes_per_seed)]
        assert codes[row, index].tolist() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.encoding.value)
@pytest.mark.parametrize("num_experts", [0, 2])
def test_decoder_matches_plain_layout(spec, num_experts):
    """The emulated kernel decoder yields the plain kernel layout of the decoded codes."""
    torch.manual_seed(1)
    shape_n, shape_k = 192, 96
    shape = (num_experts, shape_n) if num_experts else (shape_n,)
    weight = spec.random_weight(shape, shape_k, "cuda")

    codes = spec.decode_codes(weight).to(torch.int32)
    packed_codes = ops.pack_weight(codes, spec.code_dtype.num_bits)
    expected = transform_humming_weight(packed_codes, spec.code_dtype, dtypes.bfloat16, packed=True)
    repacked = spec.repack(weight, shape_n)
    assert repacked.shape[-2:] == (shape_k // 16, shape_n * 16 * spec.storage_bits // 32)
    assert torch.equal(spec.expand_repacked(repacked), expected)


def _case(
    encoding: WeightEncoding,
    *,
    dtype=dtypes.bfloat16,
    group_size: int = 128,
    gemm_type: GemmType = GemmType.DENSE,
    weight_scale_2_type: str | None = None,
    shape_n: int = 1024,
    shape_k: int = 1024,
) -> KernelTestCase:
    is_dense = gemm_type == GemmType.DENSE
    name = f"{encoding.value}-{dtype}-g{group_size}-{gemm_type.name.lower()}"
    if weight_scale_2_type:
        name += f"-scale2_{weight_scale_2_type}"
    return KernelTestCase(
        name=name,
        layer_config=LayerConfig(
            shape_n=shape_n,
            shape_k=shape_k,
            num_experts=0 if is_dense else 8,
            a_dtype=dtype,
            b_dtype=WEIGHT_ENCODINGS[encoding].code_dtype,
            c_dtype=dtype,
            bs_dtype=dtypes.float8e4m3,
            weight_scale_group_size=group_size,
            weight_scale_2_type=weight_scale_2_type,
            weight_encoding=encoding,
        ),
        compute_config=ComputeConfig(gemm_type=gemm_type),
        top_k=1 if is_dense else 2,
        seed=2026,
    )


PRQ_ENCODINGS = (WeightEncoding.PRQ2, WeightEncoding.PRQ3)
ACTIVATION_DTYPES = (dtypes.bfloat16, dtypes.float16)
PRQ_CASES = [
    *(_case(encoding, dtype=dtype) for encoding in PRQ_ENCODINGS for dtype in ACTIVATION_DTYPES),
    *(_case(encoding, group_size=group_size) for encoding in PRQ_ENCODINGS for group_size in (16, 32, 256)),
    *(_case(encoding, gemm_type=GemmType.INDEXED) for encoding in PRQ_ENCODINGS),
    _case(WeightEncoding.PRQ2, weight_scale_2_type="tensor"),
    _case(WeightEncoding.PRQ3, group_size=32, shape_n=640, shape_k=1056),
]


@pytest.mark.parametrize("test_case", PRQ_CASES, ids=str)
def test_prq_kernel(test_case):
    skip_if_unsupported(
        a_dtype=test_case.layer_config.a_dtype,
        b_dtype=test_case.layer_config.a_dtype,
        mma_type=get_default_mma_type(test_case.layer_config).value,
    )
    results = KernelTestRunner(test_case).run()
    assert_kernel_test_shape_coverage(results)
