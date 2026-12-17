import json

import pytest
import torch

from humming import dtypes, ops
from humming.config import ComputeConfig, GemmType, LayerConfig
from humming.config.mma import get_default_mma_type
from humming.device import current_device
from humming.kernel.humming import HummingKernel
from humming.testing import (
    KernelTestCase,
    KernelTestRunner,
    assert_kernel_test_shape_coverage,
    skip_if_unsupported,
)
from humming.testing.data import generate_random_tensor, generate_random_topk_ids
from humming.tune import get_heuristics_config

SHAPE_N = 1024
SHAPE_K = 1024
NUM_EXPERTS = 8
TOP_K = 2
BLOCK_SCALED_SM_VERSION = (
    current_device.sm_version if current_device.sm_version // 10 in (10, 11, 12) else 120
)


def _case(
    name: str,
    gemm_type: GemmType,
    *,
    use_m_major_input_scale: bool = False,
    expert_max_tokens: int | None = None,
    shape_k: int = SHAPE_K,
    shape_n: int = SHAPE_N,
    **layer_values,
) -> KernelTestCase:
    defaults = {
        "a_dtype": dtypes.bfloat16,
        "b_dtype": dtypes.uint4,
        "c_dtype": dtypes.bfloat16,
        "bs_dtype": dtypes.bfloat16,
    }
    return KernelTestCase(
        name=name,
        layer_config=LayerConfig(
            shape_n=shape_n,
            shape_k=shape_k,
            num_experts=NUM_EXPERTS,
            **(defaults | layer_values),
        ),
        compute_config=ComputeConfig(
            gemm_type=gemm_type,
            use_m_major_input_scale=use_m_major_input_scale,
        ),
        top_k=TOP_K,
        expert_max_tokens=expert_max_tokens,
        seed=2026,
        input_std_scale=0.5,
        weight_std_scale=0.5,
        bias_std_scale=0.5,
        atol=0.5 if use_m_major_input_scale else 0.2,
    )


MOE_CASES = (
    *(
        _case(
            f"partial-nk-{gemm_type.value}-{weight_mode}",
            gemm_type,
            shape_n=256,
            pad_shape_n=64,
            shape_k=256,
            pad_shape_k=160 if weight_mode in ("fused", "group-zp-a8") else 64,
            **layer_values,
        )
        for gemm_type in (GemmType.INDEXED, GemmType.GROUPED_CONTIGUOUS, GemmType.GROUPED_MASKED)
        for weight_mode, layer_values in (
            ("group-zp", dict(weight_scale_group_size=32, has_zero_point=True)),
            ("secondary", dict(weight_scale_group_size=32, weight_scale_2_type="channel", has_bias=True)),
            ("raw", dict(a_dtype=dtypes.float8e4m3, b_dtype=dtypes.float8e4m3)),
            (
                "group-zp-a8",
                dict(
                    a_dtype=dtypes.float8e4m3,
                    b_dtype=dtypes.uint3,
                    weight_scale_group_size=32,
                    has_zero_point=True,
                ),
            ),
            (
                "fused",
                dict(
                    a_dtype=dtypes.int8,
                    b_dtype=dtypes.float4e2m1,
                    bs_dtype=dtypes.float8e8m0,
                    weight_scale_group_size=32,
                    use_fused_e8m0_scale=True,
                ),
            ),
            (
                "mx",
                dict(
                    a_dtype=dtypes.float4e2m1,
                    b_dtype=dtypes.float4e2m1,
                    bs_dtype=dtypes.float8e8m0,
                    input_scale_group_size=32,
                    weight_scale_group_size=32,
                ),
            ),
        )
    ),
    _case("indexed-pad-nk", GemmType.INDEXED, pad_shape_n=96, pad_shape_k=352),
    _case(
        "grouped-contiguous-fp8-pad-nk",
        GemmType.GROUPED_CONTIGUOUS,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float8e4m3,
        pad_shape_n=96,
        pad_shape_k=352,
    ),
    _case(
        "m-major-raw-fp8-group128",
        GemmType.GROUPED_CONTIGUOUS,
        use_m_major_input_scale=True,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float8e4m3,
        input_scale_group_size=128,
        weight_scale_group_size=128,
        sm_version=90,
    ),
    _case(
        "m-major-raw-fp8-block128",
        GemmType.GROUPED_MASKED,
        use_m_major_input_scale=True,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float8e4m3,
        bs_dtype=dtypes.float32,
        input_scale_group_size=128,
        weight_scale_group_size=128,
        weight_scale_group_size_n=128,
        weight_scale_type="block",
        sm_version=90,
    ),
    _case(
        "indexed-uint8-zp",
        GemmType.INDEXED,
        b_dtype=dtypes.uint8,
        weight_scale_group_size=64,
        has_zero_point=True,
    ),
    _case(
        "indexed-w4a8-channel-zp",
        GemmType.INDEXED,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.uint4,
        has_zero_point=True,
    ),
    _case("grouped-masked-fp6", GemmType.GROUPED_MASKED, b_dtype=dtypes.float6e3m2),
    _case("grouped-contiguous-fp8", GemmType.GROUPED_CONTIGUOUS, b_dtype=dtypes.float8e3m4),
    _case(
        "grouped-contiguous-nvfp4",
        GemmType.GROUPED_CONTIGUOUS,
        b_dtype=dtypes.float4e2m1,
        bs_dtype=dtypes.float8e4m3,
        weight_scale_group_size=16,
        weight_scale_2_type="tensor",
    ),
    _case(
        "indexed-mxfp4",
        GemmType.INDEXED,
        b_dtype=dtypes.float4e2m1,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
    ),
    _case(
        "grouped-masked-block-scale",
        GemmType.GROUPED_MASKED,
        bs_dtype=dtypes.float32,
        weight_scale_type="block",
        weight_scale_group_size=64,
        weight_scale_group_size_n=64,
    ),
    _case(
        "indexed-secondary-channel",
        GemmType.INDEXED,
        b_dtype=dtypes.uint3,
        weight_scale_group_size=64,
        weight_scale_2_type="channel",
        has_bias=True,
    ),
    _case(
        "grouped-contiguous-fp-zp",
        GemmType.GROUPED_CONTIGUOUS,
        weight_scale_group_size=64,
        has_zero_point=True,
        is_fp_zero_point=True,
    ),
    _case("indexed", GemmType.INDEXED, weight_scale_group_size=128),
    _case(
        "indexed-static-input",
        GemmType.INDEXED,
        a_dtype=dtypes.float8e4m3,
        input_quant_mode="static_tensor",
    ),
    _case(
        "indexed-static-group-input",
        GemmType.INDEXED,
        a_dtype=dtypes.float4e2m1,
        b_dtype=dtypes.float4e2m1,
        as_dtype=dtypes.float8e4m3,
        input_scale_group_size=16,
        input_quant_mode="static_tensor_dynamic_group",
        sm_version=BLOCK_SCALED_SM_VERSION,
    ),
    _case(
        "indexed-dynamic-group-token",
        GemmType.INDEXED,
        a_dtype=dtypes.float4e2m1,
        b_dtype=dtypes.float4e2m1,
        as_dtype=dtypes.float8e4m3,
        input_scale_group_size=16,
        input_quant_mode="dynamic_group_token",
        sm_version=BLOCK_SCALED_SM_VERSION,
    ),
    _case("indexed-partial-k-tile", GemmType.INDEXED, shape_k=96),
    _case("grouped-contiguous", GemmType.GROUPED_CONTIGUOUS),
    _case(
        "grouped-contiguous-short-k-zp",
        GemmType.GROUPED_CONTIGUOUS,
        shape_k=192,
        weight_scale_group_size=64,
        has_zero_point=True,
    ),
    _case(
        "grouped-contiguous-dynamic-group-token",
        GemmType.GROUPED_CONTIGUOUS,
        use_m_major_input_scale=True,
        a_dtype=dtypes.float4e2m1,
        b_dtype=dtypes.float4e2m1,
        as_dtype=dtypes.float8e4m3,
        input_scale_group_size=16,
        input_quant_mode="dynamic_group_token",
        sm_version=BLOCK_SCALED_SM_VERSION,
    ),
    _case("grouped-masked", GemmType.GROUPED_MASKED),
    _case(
        "grouped-masked-dynamic-group-token",
        GemmType.GROUPED_MASKED,
        use_m_major_input_scale=True,
        a_dtype=dtypes.float4e2m1,
        b_dtype=dtypes.float4e2m1,
        as_dtype=dtypes.float8e4m3,
        input_scale_group_size=16,
        input_quant_mode="dynamic_group_token",
        sm_version=BLOCK_SCALED_SM_VERSION,
    ),
    _case(
        "indexed-bias-pad-k",
        GemmType.INDEXED,
        has_bias=True,
        pad_shape_k=32,
    ),
    _case(
        "indexed-mxfp4-mxfp8",
        GemmType.INDEXED,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float4e2m1,
        as_dtype=dtypes.float8e8m0,
        bs_dtype=dtypes.float8e8m0,
        input_quant_mode="dynamic_group",
        input_scale_group_size=32,
        weight_scale_group_size=32,
        sm_version=BLOCK_SCALED_SM_VERSION,
    ),
    _case(
        "indexed-mxfp4-mxfp8-short-k",
        GemmType.INDEXED,
        shape_k=256,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float4e2m1,
        as_dtype=dtypes.float8e8m0,
        bs_dtype=dtypes.float8e8m0,
        input_quant_mode="dynamic_group",
        input_scale_group_size=32,
        weight_scale_group_size=32,
        sm_version=BLOCK_SCALED_SM_VERSION,
    ),
    _case(
        "indexed-mxfp4-mxfp8-two-ring-k",
        GemmType.INDEXED,
        shape_k=640,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float4e2m1,
        as_dtype=dtypes.float8e8m0,
        bs_dtype=dtypes.float8e8m0,
        input_quant_mode="dynamic_group",
        input_scale_group_size=32,
        weight_scale_group_size=32,
        sm_version=BLOCK_SCALED_SM_VERSION,
    ),
    _case(
        # 30 real input-scale groups leave half of the last packed word unused.
        "indexed-mxfp4-mxfp8-bias-pad-k",
        GemmType.INDEXED,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float4e2m1,
        as_dtype=dtypes.float8e8m0,
        bs_dtype=dtypes.float8e8m0,
        input_quant_mode="dynamic_group",
        input_scale_group_size=32,
        weight_scale_group_size=32,
        has_bias=True,
        pad_shape_k=64,
        sm_version=BLOCK_SCALED_SM_VERSION,
    ),
    _case(
        "grouped-contiguous-pad-n",
        GemmType.GROUPED_CONTIGUOUS,
        pad_shape_n=24,
    ),
    _case(
        "grouped-masked-bias-pad-nk",
        GemmType.GROUPED_MASKED,
        has_bias=True,
        pad_shape_n=24,
        pad_shape_k=32,
    ),
    _case(
        "m-major-input-scale-grouped-masked",
        GemmType.GROUPED_MASKED,
        use_m_major_input_scale=True,
        a_dtype=dtypes.float8e4m3,
        input_scale_group_size=64,
        weight_scale_group_size=64,
    ),
    _case(
        "m-major-input-scale-grouped-contiguous",
        GemmType.GROUPED_CONTIGUOUS,
        use_m_major_input_scale=True,
        a_dtype=dtypes.float8e4m3,
        input_scale_group_size=64,
        weight_scale_group_size=64,
    ),
    _case(
        # Unpadded K 288 ends in a padded K slab; pad 96 also leaves a whole padded K block.
        "indexed-fp8-mxfp4-k288-pad32",
        GemmType.INDEXED,
        shape_k=320,
        pad_shape_k=32,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float4e2m1,
        as_dtype=dtypes.float32,
        bs_dtype=dtypes.float8e8m0,
        input_quant_mode="dynamic_token",
        weight_scale_group_size=32,
    ),
    _case(
        "indexed-fp8-mxfp4-k288-pad96",
        GemmType.INDEXED,
        shape_k=384,
        pad_shape_k=96,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float4e2m1,
        as_dtype=dtypes.float32,
        bs_dtype=dtypes.float8e8m0,
        input_quant_mode="dynamic_token",
        weight_scale_group_size=32,
    ),
) + tuple(
    # FP8 GS128 x MXFP4 whose unpadded K (576, a TP-split MoE intermediate)
    # ends in a partial input-scale group.
    _case(
        f"{name}-fp8-gs128-mxfp4-partial-input-group",
        gemm_type,
        use_m_major_input_scale=use_m_major_input_scale,
        shape_k=640,
        pad_shape_k=64,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float4e2m1,
        as_dtype=dtypes.float32,
        bs_dtype=dtypes.float8e8m0,
        input_quant_mode="dynamic_group",
        input_scale_group_size=128,
        weight_scale_group_size=32,
    )
    for name, gemm_type, use_m_major_input_scale in (
        ("indexed", GemmType.INDEXED, False),
        ("grouped-contiguous", GemmType.GROUPED_CONTIGUOUS, False),
        ("m-major-grouped-contiguous", GemmType.GROUPED_CONTIGUOUS, True),
        ("grouped-masked", GemmType.GROUPED_MASKED, False),
    )
)


@pytest.mark.parametrize("test_case", MOE_CASES, ids=str)
def test_moe(test_case):
    config = test_case.layer_config
    assert config.num_experts == NUM_EXPERTS
    assert test_case.compute_config.gemm_type != GemmType.DENSE
    skip_if_unsupported(a_dtype=config.a_dtype, mma_type=get_default_mma_type(config).value)
    results = KernelTestRunner(test_case).run()
    if test_case.compute_config.gemm_type == GemmType.INDEXED:
        assert all(not result.tuning_config.use_tma_as for result in results)
        assert all(not result.tuning_config.use_tma_as2 for result in results)
    assert_kernel_test_shape_coverage(results)


SPLIT_ASYNC_LOAD_CASE_NAMES = {
    "indexed-mxfp4-mxfp8",
    "indexed-mxfp4-mxfp8-short-k",
    "indexed-mxfp4-mxfp8-two-ring-k",
    "indexed-mxfp4-mxfp8-bias-pad-k",
    "indexed-fp8-mxfp4-k288-pad32",
    "partial-nk-indexed-raw",
    "grouped-contiguous-fp8-pad-nk",
    "partial-nk-indexed-mx",
    "indexed-static-group-input",
    "indexed-dynamic-group-token",
    "grouped-contiguous-dynamic-group-token",
    "grouped-masked-dynamic-group-token",
    "indexed",
    "indexed-uint8-zp",
    "indexed-static-input",
    "indexed-secondary-channel",
    "indexed-bias-pad-k",
    "grouped-contiguous-fp-zp",
}

SPLIT_ASYNC_LOAD_CASES = (
    *(case for case in MOE_CASES if case.name in SPLIT_ASYNC_LOAD_CASE_NAMES),
    _case(
        "indexed-bf16-fp8",
        GemmType.INDEXED,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.float8e4m3,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
    ),
    _case(
        "indexed-fp4-uint2-zp",
        GemmType.INDEXED,
        a_dtype=dtypes.float4e2m1,
        b_dtype=dtypes.uint2,
        as_dtype=dtypes.float8e8m0,
        bs_dtype=dtypes.float8e8m0,
        input_quant_mode="dynamic_group",
        input_scale_group_size=32,
        weight_scale_group_size=32,
        has_zero_point=True,
        sm_version=BLOCK_SCALED_SM_VERSION,
    ),
    _case(
        "indexed-mxfp8-raw",
        GemmType.INDEXED,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float8e4m3,
        as_dtype=dtypes.float8e8m0,
        bs_dtype=dtypes.float8e8m0,
        input_quant_mode="dynamic_group",
        input_scale_group_size=32,
        weight_scale_group_size=32,
        sm_version=BLOCK_SCALED_SM_VERSION,
    ),
    _case(
        "indexed-mxfp8-mxfp6",
        GemmType.INDEXED,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float6e3m2,
        as_dtype=dtypes.float8e8m0,
        bs_dtype=dtypes.float8e8m0,
        input_quant_mode="dynamic_group",
        input_scale_group_size=32,
        weight_scale_group_size=32,
        sm_version=BLOCK_SCALED_SM_VERSION,
    ),
)


@pytest.mark.parametrize("cta_group_size", [1, 2])
@pytest.mark.parametrize("test_case", SPLIT_ASYNC_LOAD_CASES, ids=str)
def test_moe_split_async_loads(test_case, cta_group_size, monkeypatch):
    import humming.testing.runner as runner_module
    from humming.tune.sm100 import Sm100UmmaHeuristics

    layer = test_case.layer_config
    compute = test_case.compute_config
    skip_if_unsupported(a_dtype=layer.a_dtype, mma_type="umma")
    if not layer.supports_umma_split_async_loads:
        pytest.skip("Layer does not support UMMA split async loads")

    config = get_heuristics_config(
        layer,
        shape_m=512,
        gemm_type=compute.gemm_type,
        use_m_major_input_scale=compute.use_m_major_input_scale,
    )
    block_m = (128 if not layer.use_raw_weight else 112) if cta_group_size == 2 else 32
    block_k = 64 if layer.a_dtype.num_bits == 16 or layer.shape_k % 128 != 0 else 128
    stages = 8 if cta_group_size == 2 else 3
    while not Sm100UmmaHeuristics._fits_resources(
        layer,
        (block_m, 128, block_k),
        stages,
        1,
        compute.gemm_type,
        cta_group_size,
        32,
        compute.use_m_major_input_scale,
    ):
        stages -= 1
        assert stages >= 2
    config.update(
        mma_type="umma",
        block_shape=(block_m, 128, block_k),
        warp_shape=(block_m, 32, block_k),
        num_stages=stages,
        num_ctas_per_sm=1,
        use_warp_spec=True,
        use_tma=True,
        use_tma_a=False,
        umma_cta_group_size=cta_group_size,
        umma_split_async_loads=True,
        use_stream_k=cta_group_size == 1,
        output_chunk_rows=32,
        consumer_stage_unroll=8,
        evict_weights_first=True,
    )
    if compute.gemm_type == GemmType.INDEXED:
        config["use_tma_c"] = False
        config["use_tma_as"] = False
    monkeypatch.setenv("HUMMING_TEST_TUNING_SOURCE", "sampled1")
    monkeypatch.setattr(runner_module, "sample_test_tuning_configs", lambda *_args, **_kwargs: [config])
    results = KernelTestRunner(test_case).run()
    assert all(result.tuning_config.umma_split_async_loads for result in results)
    assert_kernel_test_shape_coverage(results)


def test_umma_split_async_loads_validation():
    base_kwargs = dict(
        shape_n=256,
        shape_k=256,
        num_experts=NUM_EXPERTS,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        sm_version=103,
    )
    assert LayerConfig(**base_kwargs, weight_scale_group_size=128).supports_umma_split_async_loads
    assert LayerConfig(
        **base_kwargs, weight_scale_group_size=128, has_zero_point=True
    ).supports_umma_split_async_loads
    assert not LayerConfig(**base_kwargs, has_zero_point=True).supports_umma_split_async_loads
    assert not LayerConfig(**(base_kwargs | {"sm_version": 90})).supports_umma_split_async_loads

    if current_device.sm_version // 10 not in (10, 11):
        return
    device_kwargs = base_kwargs | {"sm_version": current_device.sm_version}
    layer_group = LayerConfig(**device_kwargs, weight_scale_group_size=128)
    common = dict(
        gemm_type=GemmType.INDEXED,
        mma_type="umma",
        block_shape=(32, 128, 64),
        warp_shape=(32, 32, 64),
        num_stages=2,
        use_warp_spec=True,
        use_tma=True,
        use_tma_a=False,
        use_tma_c=False,
        umma_split_async_loads=True,
    )
    with pytest.raises(AssertionError, match="non-TMA activation"):
        HummingKernel(
            **layer_group.to_dict(),
            **(common | {"gemm_type": GemmType.GROUPED_CONTIGUOUS, "use_tma_a": True}),
        )
    with pytest.raises(AssertionError, match="TMA weight"):
        HummingKernel(**layer_group.to_dict(), **(common | {"use_tma_bs": False}))
    layer_channel_zp = LayerConfig(**device_kwargs, has_zero_point=True)
    with pytest.raises(AssertionError, match="unsupported"):
        HummingKernel(**layer_channel_zp.to_dict(), **common)


def test_moe_case_coverage():
    assert {case.compute_config.gemm_type for case in MOE_CASES} == {
        GemmType.INDEXED,
        GemmType.GROUPED_CONTIGUOUS,
        GemmType.GROUPED_MASKED,
    }
    assert any(case.layer_config.has_bias for case in MOE_CASES)
    assert any(case.layer_config.pad_shape_n for case in MOE_CASES)
    assert any(case.layer_config.pad_shape_k for case in MOE_CASES)
    assert {
        case.compute_config.gemm_type for case in MOE_CASES if case.compute_config.use_m_major_input_scale
    } == {
        GemmType.GROUPED_CONTIGUOUS,
        GemmType.GROUPED_MASKED,
    }


@pytest.mark.parametrize("raster_group_m", [1, 8])
@pytest.mark.parametrize("use_stream_k", [False, True])
@pytest.mark.parametrize("offset_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("gemm_type", [GemmType.GROUPED_CONTIGUOUS, GemmType.GROUPED_MASKED])
def test_grouped_skips_unused_capacity(use_stream_k, offset_dtype, raster_group_m, gemm_type):
    """Graph replay uses live expert offsets and leaves unused rows untouched."""
    skip_if_unsupported(a_dtype=dtypes.bfloat16)
    layer = LayerConfig(
        shape_n=512,
        shape_k=256,
        num_experts=4,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.float4e2m1,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
    )
    compute = ComputeConfig(gemm_type=gemm_type)
    runner = KernelTestRunner(
        KernelTestCase(
            name="grouped-unused-capacity",
            layer_config=layer,
            compute_config=compute,
            seed=2026,
            weight_std_scale=256**-0.5,
        )
    )
    tuning = get_heuristics_config(layer, shape_m=64, gemm_type=compute.gemm_type)
    tuning["use_stream_k"] = use_stream_k
    tuning["raster_group_m"] = raster_group_m
    kernel = HummingKernel.prepare_kernels(
        layer.to_str(), compute.to_str(), tuning, device=torch.device("cuda", 0)
    )
    is_masked = gemm_type == GemmType.GROUPED_MASKED
    capacity = 64
    input_rows = capacity * layer.num_experts if is_masked else capacity
    inputs = torch.empty(input_rows, 256, device="cuda", dtype=torch.bfloat16)
    output = torch.empty(input_rows, 512, device="cuda", dtype=torch.bfloat16)
    layout_size = layer.num_experts if is_masked else layer.num_experts + 1
    expert_layout = torch.zeros(layout_size, device="cuda", dtype=offset_dtype)
    locks = torch.zeros(1024, device="cuda", dtype=torch.int32)

    def launch():
        ops.launch_kernel(
            configs=kernel,
            inputs=inputs,
            outputs=output,
            expert_layout=expert_layout,
            valid_shape_m=input_rows,
            locks=locks,
            **runner.kernel_tensors,
        )

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for counts in ([0, 0, 0, 0], [0, 0, 0, 7], [13, 0, 5, 0], [3, 17, 0, 21], [16, 16, 16, 16]):
        offsets = [0, *torch.tensor(counts).cumsum(0).tolist()]
        expert_layout.copy_(torch.tensor(counts if is_masked else offsets, dtype=offset_dtype))
        inputs.normal_()
        valid_rows = torch.zeros(input_rows, device="cuda", dtype=torch.bool)
        for expert, count in enumerate(counts):
            start = expert * capacity if is_masked else offsets[expert]
            valid_rows[start : start + count] = True
        inputs[~valid_rows] = float("nan")
        output.fill_(-123)
        graph.replay()
        for expert, count in enumerate(counts):
            start = expert * capacity if is_masked else offsets[expert]
            expert_input = inputs[start : start + count].float()
            reference = (expert_input @ runner.weight_ref[expert].float().T).bfloat16()
            torch.testing.assert_close(output[start : start + count], reference, atol=0.01, rtol=0.01)
        assert (output[~valid_rows] == -123).all()


@pytest.mark.parametrize("use_pdl", [False, True])
def test_grouped_reuses_output_descriptors(use_pdl):
    if current_device.sm_version != 120:
        pytest.skip("Regression uses SM120 warp-specialized MMA launch geometries")
    shape_m = 4096
    compute = ComputeConfig(gemm_type=GemmType.GROUPED_CONTIGUOUS)
    launches, references, runners = [], [], []
    for shape_n in (512, 1024):
        layer = LayerConfig(
            shape_n=shape_n,
            shape_k=4096,
            num_experts=8,
            a_dtype=dtypes.bfloat16,
            b_dtype=dtypes.uint4,
            c_dtype=dtypes.bfloat16,
            bs_dtype=dtypes.bfloat16,
            weight_scale_group_size=128,
            has_bias=True,
        )
        test_case = KernelTestCase(
            name="grouped-pdl-descriptors", layer_config=layer, compute_config=compute, top_k=2, seed=219
        )
        runner = KernelTestRunner(test_case)
        torch.manual_seed(test_case.seed + shape_m)
        inputs = generate_random_tensor((shape_m, layer.shape_k), dtype=layer.param_dtype, device="cuda")
        topk_ids = generate_random_topk_ids(shape_m, layer.num_experts, test_case.top_k, device="cuda")
        routed, routing, _ = runner._prepare_problem(shape_m, inputs, topk_ids, 128)
        _, inputs, input_scale, input_scale_2 = runner.prepare_inputs(routed)
        outputs = torch.empty((routed.shape[0], shape_n), dtype=layer.param_dtype, device="cuda")
        is_narrow_output = shape_n == 512
        tuning = dict(
            mma_type="mma",
            block_shape=[128, 128 if is_narrow_output else 256, 64],
            warp_shape=[128, 32, 32 if is_narrow_output else 64],
            num_stages=4 if is_narrow_output else 3,
            use_stream_k=not is_narrow_output,
            use_pdl=use_pdl,
            use_tma=True,
            use_warp_spec=True,
            evict_weights_first=False,
        )
        launch_args = dict(
            layer_config=runner.layer_config.to_str(),
            compute_config=compute.to_str(),
            tuning_config=json.dumps(tuning),
            inputs=inputs,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=outputs,
            locks=torch.zeros(2048, dtype=torch.int32, device="cuda"),
            top_k=test_case.top_k,
            valid_shape_m=shape_m * test_case.top_k,
            **routing,
            **runner.kernel_tensors,
        )

        def launch(launch_args=launch_args):
            return ops.humming_gemm(**launch_args)

        references.append(launch().clone())
        torch.cuda.synchronize()
        launches.append(launch)
        runners.append(runner)

    # Alternate descriptors with different output strides and addresses. A host
    # synchronization between launches would hide reuse of an in-flight descriptor.
    for _ in range(20):
        for _ in range(20):
            narrow_output = launches[0]()
            wide_output = launches[1]()
        torch.cuda.synchronize()
        runners[0]._assert_close(narrow_output, references[0], use_stream_k=False)
        runners[1]._assert_close(wide_output, references[1], use_stream_k=True)


@pytest.mark.parametrize("use_warp_spec", [False, True])
def test_indexed_pdl_waits_for_routing_metadata(use_warp_spec):
    if current_device.sm_version < 90:
        pytest.skip("PDL requires SM90+")
    skip_if_unsupported(a_dtype=dtypes.bfloat16)

    shape_m = 64
    layer = LayerConfig(
        shape_n=512,
        shape_k=512,
        num_experts=8,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
    )
    compute = ComputeConfig(gemm_type=GemmType.INDEXED)
    test_case = KernelTestCase(
        name="indexed-pdl-routing-metadata",
        layer_config=layer,
        compute_config=compute,
        top_k=2,
        seed=230,
    )
    runner = KernelTestRunner(test_case)
    if current_device.sm_version == 120:
        tuning = dict(
            mma_type="mma",
            block_shape=[64, 128, 64],
            warp_shape=[64, 32, 64],
            num_stages=3,
            num_ctas_per_sm=1,
            use_stream_k=False,
            use_pdl=True,
            use_tma=True,
            use_tma_a=False,
            use_tma_c=False,
            use_warp_spec=use_warp_spec,
        )
    else:
        if use_warp_spec:
            pytest.skip("Explicit warp-spec toggle is covered on SM120")
        tuning = get_heuristics_config(layer, shape_m=shape_m, gemm_type=compute.gemm_type)
        tuning["use_pdl"] = True

    kernel = HummingKernel.prepare_kernels(
        layer.to_str(), compute.to_str(), tuning, device=torch.device("cuda", 0)
    )
    torch.manual_seed(test_case.seed + shape_m)
    inputs_orig = generate_random_tensor((shape_m, layer.shape_k), dtype=layer.param_dtype, device="cuda")
    topk_ids = generate_random_topk_ids(shape_m, layer.num_experts, test_case.top_k, device="cuda")
    block_m = tuning["block_shape"][0]
    routed, routing, _ = runner._prepare_problem(shape_m, inputs_orig, topk_ids, block_m)
    _, inputs, input_scale, input_scale_2 = runner.prepare_inputs(routed)
    outputs = torch.empty((shape_m * test_case.top_k, layer.shape_n), dtype=layer.param_dtype, device="cuda")
    locks = torch.zeros(2048, dtype=torch.int32, device="cuda")

    valid_expert_ids = routing["expert_ids"].clone()
    valid_num_tokens_padded = routing["num_tokens_padded"].clone()
    live_routing = dict(routing)
    live_routing["expert_ids"] = valid_expert_ids.clone()
    live_routing["num_tokens_padded"] = valid_num_tokens_padded.clone()

    def launch():
        ops.launch_kernel(
            configs=kernel,
            inputs=inputs,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=outputs,
            locks=locks,
            top_k=test_case.top_k,
            valid_shape_m=shape_m * test_case.top_k,
            **live_routing,
            **runner.kernel_tensors,
        )

    launch()
    torch.cuda.synchronize()
    reference = outputs.clone()

    # Overwrite routing metadata with sentinel values and restore them immediately
    # before the PDL-enabled indexed MoE kernel inside a CUDA Graph. Reading
    # expert_ids=-1 before griddepcontrol.wait triggers an illegal memory access.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        live_routing["expert_ids"].fill_(-1)
        live_routing["num_tokens_padded"].zero_()
        live_routing["expert_ids"].copy_(valid_expert_ids)
        live_routing["num_tokens_padded"].copy_(valid_num_tokens_padded)
        launch()

    for _ in range(500):
        graph.replay()
    torch.cuda.synchronize()
    runner._assert_close(outputs, reference, use_stream_k=tuning.get("use_stream_k", False))


_E2M1_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _dequantize_mxfp4(weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """Canonical uint8 [E, N, K / 2] and E8M0 [E, N, K / 32] -> float32 [E, N, K]."""
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2).long()
    values = torch.tensor(_E2M1_VALUES, device=weight.device)[codes]
    scales = torch.exp2(weight_scale.float() - 127).repeat_interleave(32, dim=-1)
    return values * scales


@pytest.mark.parametrize("use_pair_aligned", [False, True])
@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize("use_stream_k", [False, True])
@pytest.mark.parametrize("block_m", [8, 16])
@pytest.mark.parametrize(("shape_n", "shape_k"), [(1024, 1024), (8192, 4096)])
def test_grouped_gathered_k(block_m, shape_n, shape_k, use_stream_k, use_pdl, use_pair_aligned):
    """Gathered K reads only each expert's listed K rows and matches the masked dense product."""
    skip_if_unsupported(a_dtype=dtypes.bfloat16)
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("gathered K targets SM90")
    from humming.gathered import (
        compact_inputs_reference,
        pack_gathered_weight,
        pack_gathered_weight_scale,
        pair_align_rows,
    )

    num_experts = 4
    layer = LayerConfig(
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=num_experts,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.float4e2m1,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=32,
    )
    compute = ComputeConfig(
        gemm_type=GemmType.GROUPED_CONTIGUOUS, use_gathered_k=True, use_gathered_pair_aligned=use_pair_aligned
    )
    tuning = {
        "mma_type": "mma",
        "block_shape": (block_m, 128, 64),
        "warp_shape": (block_m, 64, 32),
        "num_stages": 4,
        "num_ctas_per_sm": 2,
        "use_stream_k": use_stream_k,
        "use_pdl": use_pdl,
        "use_tma": False,
        "use_warp_spec": False,
    }
    kernel = HummingKernel.prepare_kernels(
        layer.to_str(), compute.to_str(), tuning, device=torch.device("cuda", 0)
    )

    generator = torch.Generator(device="cuda").manual_seed(2026)
    weight = torch.randint(
        0, 256, (num_experts, shape_n, shape_k // 2), device="cuda", dtype=torch.uint8, generator=generator
    )
    weight_scale = torch.randint(
        118, 124, (num_experts, shape_n, shape_k // 32), device="cuda", dtype=torch.uint8, generator=generator
    )
    weight_ref = _dequantize_mxfp4(weight, weight_scale)
    packed_weight = pack_gathered_weight(weight)
    packed_scale = pack_gathered_weight_scale(weight_scale)

    capacity = 32
    inputs = torch.empty(capacity, shape_k, device="cuda", dtype=torch.bfloat16)
    compact = torch.empty_like(inputs)
    output = torch.empty(capacity, shape_n, device="cuda", dtype=torch.bfloat16)
    expert_layout = torch.zeros(num_experts + 1, device="cuda", dtype=torch.int32)
    rows = torch.zeros(num_experts, shape_k, device="cuda", dtype=torch.int16)
    counts = torch.zeros(num_experts, device="cuda", dtype=torch.int32)
    locks = torch.zeros(1024, device="cuda", dtype=torch.int32)

    def launch():
        ops.launch_kernel(
            configs=kernel,
            inputs=compact,
            weight=packed_weight,
            weight_scale=packed_scale,
            outputs=output,
            sorted_ids=rows,
            expert_ids=counts,
            expert_layout=expert_layout,
            valid_shape_m=capacity,
            locks=locks,
        )

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()

    # (rows per expert, listed K rows per expert): single rows, an expert spanning two
    # M tiles, an expert with rows but no listed K, all K listed, and empty experts.
    cases = [
        ([1, 0, 3, 13], [7, 0, shape_k // 3, shape_k]),
        ([2, 5, 0, 1], [0, 33, 0, 1]),
        ([0, 0, 0, 9], [0, 0, 0, shape_k // 8 + 5]),
        # Stream-K splits each tile's rows when all active experts list many rows.
        ([1, 2, 0, 0], [shape_k // 2 + 3, shape_k, 5, 0]),
        # More tiles than CTAs: later tiles use row lists prefetched by earlier ones.
        ([9, 9, 9, 5], [shape_k // 4 + 1, 77, shape_k, 3]),
    ]
    for token_counts, k_counts in cases:
        offsets = [0, *torch.tensor(token_counts).cumsum(0).tolist()]
        expert_layout.copy_(torch.tensor(offsets, dtype=torch.int32))
        rows.zero_()
        listed_rows = []
        list_counts = []
        for expert, k_count in enumerate(k_counts):
            listed = torch.randperm(shape_k, device="cuda", generator=generator)[:k_count].sort().values
            listed_rows.append(listed.long())
            if use_pair_aligned:
                listed = pair_align_rows(listed)
            list_count = listed.numel()
            list_counts.append(list_count)
            rows[expert, :list_count] = listed.short()
            if list_count:
                rows[expert, list_count:] = rows[expert, list_count - 1]
        counts.copy_(torch.tensor(list_counts, dtype=torch.int32))
        inputs.normal_(generator=generator)
        compact.copy_(compact_inputs_reference(inputs, expert_layout, rows, counts))
        output.fill_(-123)
        graph.replay()
        for expert, token_count in enumerate(token_counts):
            start = offsets[expert]
            if not token_count:
                continue
            columns = listed_rows[expert]
            expert_input = inputs[start : start + token_count].float()[:, columns]
            reference = expert_input @ weight_ref[expert][:, columns].T
            tolerance = 0.02 * max(reference.abs().max().item(), 1.0)
            torch.testing.assert_close(
                output[start : start + token_count].float(),
                reference.bfloat16().float(),
                atol=tolerance,
                rtol=0.02,
            )
        assert (output[offsets[-1] :] == -123).all()


# The first two take the per-CTA prep, the last (>= 128 rows) the cooperative one.
@pytest.mark.parametrize("token_counts", [[3, 1, 0, 9], [1, 1, 0, 0], [40, 1, 0, 130, 7, 0, 2, 600]])
@pytest.mark.parametrize("shape_k", [1024, 4096])
def test_prepare_gathered_relu2_inputs(token_counts, shape_k):
    """The prep's lists and compacted ReLU^2 inputs match pair_align_rows and
    compact_inputs_reference on the expert's nonzero channels."""
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("gathered K targets SM90")
    from humming.gathered import (
        compact_inputs_reference,
        gathered_prep_workspace_size,
        pair_align_rows,
        prepare_gathered_relu2_inputs,
    )

    num_experts, block_k = len(token_counts), 128
    generator = torch.Generator(device="cuda").manual_seed(0)
    # Mostly negative (ReLU^2 keeps ~10% of channels), a block that squares to zero, and
    # an all-negative row.
    inputs = torch.randn(sum(token_counts), shape_k, device="cuda", generator=generator) - 1.3
    inputs[0, :64] = 1e-30
    inputs[token_counts[0]] = -1.0
    inputs = inputs.bfloat16()
    acts = (inputs.float().clamp_min(0) ** 2).bfloat16()
    offsets = torch.tensor([0, *torch.tensor(token_counts).cumsum(0).tolist()], device="cuda")
    rows = torch.full((num_experts, shape_k), -1, dtype=torch.int16, device="cuda")
    counts = torch.full((num_experts,), -1, dtype=torch.int32, device="cuda")
    compact = torch.full_like(acts, float("nan"))
    workspace_size = gathered_prep_workspace_size(num_experts, shape_k)
    workspace = torch.zeros(workspace_size, dtype=torch.int32, device="cuda")
    for _ in range(2):  # the second call checks the workspace was left zero
        prepare_gathered_relu2_inputs(inputs, offsets, block_k, rows, counts, compact, workspace)
    assert not workspace.any()
    expected_rows = torch.zeros_like(rows)
    for expert in range(num_experts):
        start, end = offsets[expert].item(), offsets[expert + 1].item()
        listed = pair_align_rows(torch.nonzero(acts[start:end].ne(0).any(0))[:, 0])
        count = listed.numel()
        assert counts[expert].item() == count
        if end == start:
            continue
        padded = max(1, -(-count // block_k)) * block_k
        expected_rows[expert, :count] = listed.short()
        expected_rows[expert, count:padded] = listed[-1] if count else 0
        assert torch.equal(rows[expert, :padded], expected_rows[expert, :padded])
    reference = compact_inputs_reference(acts, offsets, expected_rows, counts)
    for expert in range(num_experts):
        start, end = offsets[expert].item(), offsets[expert + 1].item()
        padded = max(1, -(-counts[expert].item() // block_k)) * block_k
        assert torch.equal(compact[start:end, :padded], reference[start:end, :padded])
