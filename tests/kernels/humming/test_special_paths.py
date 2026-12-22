import re

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

from humming import dtypes, ops
from humming.config import ComputeConfig, GemmType, LayerConfig, MmaType, WeightScale2Type
from humming.config.mma import get_default_mma_type
from humming.device import current_device
from humming.forward import humming_forward
from humming.kernel.humming import HummingKernel
from humming.testing import (
    KernelTestCase,
    KernelTestRunner,
    assert_kernel_test_shape_coverage,
    skip_if_unsupported,
)
from humming.testing.data import generate_random_tensor
from humming.tune import get_heuristics_config

SHAPE_N = 1024
SHAPE_K = 1024
GROUPED_INPUT_SIZE = 128


SPECIAL_FEATURES = {
    "use_int_weight_scale",
    "use_fused_e8m0_scale",
    "use_packed_k_layout",
}


def _layer_config(**kwargs) -> LayerConfig:
    return LayerConfig(
        shape_n=SHAPE_N,
        shape_k=SHAPE_K,
        c_dtype=dtypes.bfloat16,
        **kwargs,
    )


def _kernel_case(
    required_features: tuple[str, ...],
    name: str,
    layer_config: LayerConfig,
    gemm_type: GemmType = GemmType.DENSE,
) -> tuple[tuple[str, ...], KernelTestCase]:
    is_dense = gemm_type == GemmType.DENSE
    test_case = KernelTestCase(
        name=name,
        layer_config=layer_config,
        compute_config=ComputeConfig(gemm_type=gemm_type),
        top_k=1 if is_dense else 2,
        seed=2026,
    )
    return required_features, test_case


SPECIAL_WEIGHT_CASES = (
    _kernel_case(
        required_features=(),
        name="nvfp4-a16-dense",
        layer_config=_layer_config(
            a_dtype=dtypes.bfloat16,
            b_dtype=dtypes.float4e2m1,
            bs_dtype=dtypes.float8e4m3,
            weight_scale_group_size=16,
            weight_scale_2_type=WeightScale2Type.TENSOR,
        ),
    ),
    _kernel_case(
        required_features=(),
        name="nvfp4-a16-indexed",
        layer_config=_layer_config(
            a_dtype=dtypes.bfloat16,
            b_dtype=dtypes.float4e2m1,
            bs_dtype=dtypes.float8e4m3,
            weight_scale_group_size=16,
            weight_scale_2_type=WeightScale2Type.TENSOR,
            num_experts=8,
        ),
        gemm_type=GemmType.INDEXED,
    ),
    _kernel_case(
        required_features=("use_int_weight_scale",),
        name="int-weight-scale-int8",
        layer_config=_layer_config(
            a_dtype=dtypes.int8,
            b_dtype=dtypes.uint4,
            bs_dtype=dtypes.bfloat16,
            weight_scale_group_size=64,
            weight_scale_group_size_n=1,
        ),
    ),
    _kernel_case(
        required_features=("use_int_weight_scale",),
        name="int-weight-scale-int4",
        layer_config=_layer_config(
            a_dtype=dtypes.int4,
            b_dtype=dtypes.uint3,
            bs_dtype=dtypes.bfloat16,
            weight_scale_group_size=64,
            weight_scale_group_size_n=1,
        ),
    ),
    _kernel_case(
        required_features=("use_int_weight_scale",),
        name="odd-bit-packed-k-fallback",
        layer_config=_layer_config(
            a_dtype=dtypes.int8,
            b_dtype=dtypes.uint5,
            bs_dtype=dtypes.bfloat16,
            weight_scale_group_size=128,
            weight_scale_group_size_n=1,
            sm_version=90,
        ),
    ),
    _kernel_case(
        required_features=("use_fused_e8m0_scale",),
        name="fused-e8m0-tensor-secondary-grouped-input",
        layer_config=_layer_config(
            a_dtype=dtypes.float8e4m3,
            b_dtype=dtypes.float4e2m1,
            bs_dtype=dtypes.float8e8m0,
            input_scale_group_size=GROUPED_INPUT_SIZE,
            weight_scale_group_size=64,
        ),
    ),
    _kernel_case(
        required_features=("use_fused_e8m0_scale",),
        name="fused-e8m0-channel-secondary",
        layer_config=_layer_config(
            a_dtype=dtypes.float8e4m3,
            b_dtype=dtypes.float4e2m1,
            bs_dtype=dtypes.float8e8m0,
            weight_scale_group_size=64,
            weight_scale_2_type=WeightScale2Type.CHANNEL,
        ),
    ),
    _kernel_case(
        required_features=("use_packed_k_layout",),
        name="packed-k-fp8-grouped-input",
        layer_config=_layer_config(
            a_dtype=dtypes.float8e4m3,
            b_dtype=dtypes.uint4,
            bs_dtype=dtypes.bfloat16,
            input_scale_group_size=GROUPED_INPUT_SIZE,
            weight_scale_group_size=128,
            sm_version=90,
        ),
    ),
    _kernel_case(
        required_features=("use_int_weight_scale", "use_packed_k_layout"),
        name="packed-k-int8-with-int-scale",
        layer_config=_layer_config(
            a_dtype=dtypes.int8,
            b_dtype=dtypes.uint2,
            bs_dtype=dtypes.bfloat16,
            weight_scale_group_size=128,
            weight_scale_group_size_n=1,
            sm_version=90,
        ),
    ),
    _kernel_case(
        required_features=("use_packed_k_layout",),
        name="packed-k-zero-point",
        layer_config=_layer_config(
            a_dtype=dtypes.float8e4m3,
            b_dtype=dtypes.uint4,
            bs_dtype=dtypes.bfloat16,
            weight_scale_group_size=128,
            has_zero_point=True,
            sm_version=90,
        ),
    ),
    *(
        _kernel_case(
            required_features=("use_packed_k_layout", "use_fused_e8m0_scale"),
            name=f"packed-k-fused-e8m0-{a_dtype}-gs{group_size}-as{input_group_size}-{gemm_type.value}",
            layer_config=_layer_config(
                a_dtype=a_dtype,
                b_dtype=dtypes.float4e2m1,
                bs_dtype=dtypes.float8e8m0,
                input_scale_group_size=input_group_size,
                weight_scale_group_size=group_size,
                weight_scale_2_type=WeightScale2Type.CHANNEL
                if input_group_size == 0
                else WeightScale2Type.TENSOR,
                num_experts=0 if gemm_type == GemmType.DENSE else 8,
                sm_version=90,
                use_packed_k_layout=True,
            ),
            gemm_type=gemm_type,
        )
        for a_dtype in (dtypes.float8e4m3, dtypes.int8)
        for group_size in (32, 64, 128)
        for input_group_size in (0, 128)
        for gemm_type in (GemmType.DENSE, GemmType.GROUPED_CONTIGUOUS)
    ),
)


@pytest.mark.filterwarnings(r"ignore:`torch\.jit\.script_method` is deprecated\. ")
@pytest.mark.parametrize("a_dtype", [dtypes.bfloat16, dtypes.int8], ids=str)
def test_forward_fullgraph(a_dtype):
    """Catch graph breaks in the forward path, including input quantization, and
    reuse the graph across token counts."""
    torch._dynamo.reset()
    skip_if_unsupported(a_dtype=a_dtype)
    config = _layer_config(
        a_dtype=a_dtype,
        b_dtype=dtypes.uint4,
        bs_dtype=dtypes.bfloat16,
    )
    runner = KernelTestRunner(
        KernelTestCase(
            name="fullgraph",
            layer_config=config,
            compute_config=ComputeConfig(gemm_type=GemmType.DENSE),
        )
    )
    compute_config = runner.compute_config.to_str()
    locks = torch.zeros(1024, device="cuda", dtype=torch.int32)

    def forward(inputs):
        return humming_forward(
            config,
            inputs,
            **runner.kernel_tensors,
            locks=locks,
            compute_config=compute_config,
            tuning_config={},
        )

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(forward, backend=counter, fullgraph=True, dynamic=True)
    for shape_m in (17, 257):
        torch.manual_seed(runner.test_case.seed + shape_m)
        # Match the numerical range used by KernelTestRunner: Stream-K stores
        # partial sums in the output dtype, so absolute error scales with inputs.
        inputs = generate_random_tensor((shape_m, SHAPE_K), dtype=torch.bfloat16, device="cuda")
        expected = (inputs.float() @ runner.weight_ref.T).to(torch.bfloat16)
        torch.testing.assert_close(forward(inputs), expected, rtol=0.01, atol=0.05)
        torch.testing.assert_close(compiled(inputs), expected, rtol=0.01, atol=0.05)
    assert counter.frame_count == 1


@pytest.mark.parametrize(
    "required_features,test_case",
    SPECIAL_WEIGHT_CASES,
    ids=[case.name for _, case in SPECIAL_WEIGHT_CASES],
)
def test_special_weight_path(required_features, test_case):
    config = test_case.layer_config
    if "use_fused_e8m0_scale" in required_features and get_default_mma_type(config) == MmaType.MXMMA:
        pytest.skip("fused E8M0 scale is not supported by MXMMA")

    for feature in required_features:
        assert getattr(config, feature) is True
    if "use_int_weight_scale" in required_features or "use_fused_e8m0_scale" in required_features:
        assert config.weight_scale_2_type != WeightScale2Type.NONE

    skip_if_unsupported(a_dtype=config.a_dtype, mma_type=get_default_mma_type(config).value)
    results = KernelTestRunner(test_case).run()
    assert_kernel_test_shape_coverage(results)


def test_special_weight_path_coverage():
    assert {feature for features, _ in SPECIAL_WEIGHT_CASES for feature in features} == SPECIAL_FEATURES

    configs_by_feature = {feature: [] for feature in SPECIAL_FEATURES}
    for features, case in SPECIAL_WEIGHT_CASES:
        for feature in features:
            configs_by_feature[feature].append(case.layer_config)

    int_scale_configs = configs_by_feature["use_int_weight_scale"]
    fused_configs = configs_by_feature["use_fused_e8m0_scale"]
    packed_k_configs = configs_by_feature["use_packed_k_layout"]
    assert {config.a_dtype for config in int_scale_configs} == {dtypes.int4, dtypes.int8}
    assert {config.weight_scale_2_type.name for config in fused_configs} == {"CHANNEL", "TENSOR"}
    assert {config.a_dtype for config in packed_k_configs} == {dtypes.float8e4m3, dtypes.int8}
    assert any(config.use_int_weight_scale for config in packed_k_configs)

    odd_bit_fallback = next(case.layer_config for _, case in SPECIAL_WEIGHT_CASES if "odd-bit" in case.name)
    assert odd_bit_fallback.b_dtype.num_bits % 2 == 1
    assert odd_bit_fallback.use_packed_k_layout is False


@pytest.mark.parametrize(
    "mma_type,block_m,chunk_rows,shape_n,gemm_type,use_tma,cta_group_size",
    (
        ("mma", 128, 96, 512, GemmType.DENSE, True, 1),
        ("mma", 128, 96, 504, GemmType.DENSE, True, 1),
        ("mma", 64, 32, 512, GemmType.INDEXED, False, 1),
        ("mma", 128, 96, 512, GemmType.GROUPED_CONTIGUOUS, True, 1),
        ("mma", 128, 96, 504, GemmType.GROUPED_MASKED, True, 1),
        ("mma", 64, 128, 512, GemmType.DENSE, True, 1),
        ("wgmma", 128, 0, 512, GemmType.DENSE, True, 1),
        ("wgmma", 128, 0, 512, GemmType.GROUPED_CONTIGUOUS, True, 1),
        ("wgmma", 128, 0, 504, GemmType.GROUPED_MASKED, True, 1),
        ("wgmma", 128, 96, 512, GemmType.DENSE, True, 1),
        ("wgmma", 128, 96, 504, GemmType.GROUPED_CONTIGUOUS, True, 1),
        ("umma", 48, 32, 512, GemmType.DENSE, True, 2),
        ("umma", 80, 64, 504, GemmType.DENSE, True, 1),
        ("umma", 80, 64, 512, GemmType.GROUPED_CONTIGUOUS, True, 1),
        ("umma", 48, 32, 504, GemmType.GROUPED_MASKED, True, 2),
        ("umma", 80, 64, 512, GemmType.INDEXED, False, 1),
        ("umma", 24, 64, 512, GemmType.DENSE, True, 1),
        ("umma", 48, 0, 512, GemmType.GROUPED_CONTIGUOUS, True, 2),
        ("umma", 128, 96, 512, GemmType.DENSE, True, 2),
    ),
)
def test_output_chunk_rows(
    mma_type, block_m, chunk_rows, shape_n, gemm_type, use_tma, cta_group_size, monkeypatch
):
    """Cover N slab stores, descriptor bounds, buffer reuse, scatter, and K reduction."""
    skip_if_unsupported(a_dtype=dtypes.bfloat16, mma_type=mma_type, use_tma=use_tma)
    layer = LayerConfig(
        shape_n=512,
        pad_shape_n=512 - shape_n,
        shape_k=1024,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
        has_bias=True,
        num_experts=0 if gemm_type == GemmType.DENSE else 4,
    )
    if mma_type == "umma" and not layer.is_umma_supported:
        pytest.skip("UMMA requires SM10x or SM11x")
    is_umma = mma_type == "umma"
    is_mma = mma_type == "mma"
    # Keep N=256 slab coverage without exhausting registers or SM120 shared memory.
    block_k = 128 if is_umma else 64
    config = dict(
        mma_type=mma_type,
        block_shape=(block_m, 256, block_k),
        warp_shape=(block_m if is_umma else 64, 32 if is_umma else 64, 128 if is_umma else 64),
        num_stages=2 if is_mma else 3,
        num_sms=6,
        num_ctas_per_sm=1,
        use_tma=use_tma,
        use_stream_k=True,
        smem_reuse_mode="last_stage" if is_mma else "none",
        umma_cta_group_size=cta_group_size,
        output_chunk_rows=chunk_rows,
    )
    if mma_type == "wgmma":
        config["use_warp_spec"] = True
    monkeypatch.setenv("HUMMING_TEST_TUNING_SOURCE", "heuristic")
    monkeypatch.setattr("humming.testing.tuning.get_heuristics_config", lambda *args, **kwargs: config)
    case = KernelTestCase(
        name="output-chunk-rows",
        layer_config=layer,
        compute_config=ComputeConfig(gemm_type=gemm_type),
        seed=2026,
    )
    shape_ms = (17, 13 * block_m + 1)
    results = KernelTestRunner(case).run(shape_ms)
    assert_kernel_test_shape_coverage(results, shape_ms)


@pytest.mark.parametrize("num_stages", (2, 8))
@pytest.mark.parametrize("num_sms", (12, 16))
@pytest.mark.parametrize("multicast", (1, 2))
def test_streamk_scheduler_spill(num_stages, num_sms, multicast, monkeypatch):
    if current_device.sm_version != 90:
        pytest.skip("SM90 scheduler initialization regression")
    layer = LayerConfig(
        shape_n=2048,
        shape_k=2048,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.uint1,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        input_scale_group_size=0,
        weight_scale_group_size=0,
    )
    config = dict(
        mma_type="mma",
        block_shape=(192, 64, 64),
        warp_shape=(96, 32, 64),
        num_stages=num_stages,
        num_sms=num_sms,
        num_ctas_per_sm=2,
        use_tma=True,
        use_tma_as=False,
        use_tma_as2=False,
        use_tma_bs=False,
        use_tma_bs2=False,
        use_warp_spec=True,
        use_stream_k=True,
        multi_cast_size_a=multicast,
        raster_group_m=5,
        smem_reuse_mode="all_stages",
        output_chunk_rows=32,
        producer_stage_unroll=1,
        producer_registers=96,
        evict_weights_first=False,
    )
    monkeypatch.setenv("HUMMING_TEST_TUNING_SOURCE", "heuristic")
    monkeypatch.setattr("humming.testing.tuning.get_heuristics_config", lambda *args, **kwargs: config)
    case = KernelTestCase(
        name="streamk-scheduler-spill",
        layer_config=layer,
        compute_config=ComputeConfig(gemm_type=GemmType.DENSE),
        seed=2026,
    )
    shapes = (1, 193)
    results = KernelTestRunner(case).run(shapes)
    assert_kernel_test_shape_coverage(results, shapes)


def test_tree_k_partial_reduction(monkeypatch):
    if current_device.sm_version < 80:
        pytest.skip("SM80+ MMA tree K-partial reduction test")
    layer = LayerConfig(
        shape_n=256,
        shape_k=1024,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
    )
    # K_WARPS = 256 / 32 = 8 (> 4) exercises the tree reduction in smem_reducer.cuh.
    config = dict(
        mma_type="mma",
        block_shape=(16, 64, 256),
        warp_shape=(16, 64, 32),
        use_stream_k=False,
        num_stages=2,
        num_ctas_per_sm=1,
        num_sms=4,
    )
    monkeypatch.setenv("HUMMING_TEST_TUNING_SOURCE", "heuristic")
    monkeypatch.setattr("humming.testing.tuning.get_heuristics_config", lambda *args, **kwargs: config)
    case = KernelTestCase(
        name="tree-k-partial-reduction",
        layer_config=layer,
        compute_config=ComputeConfig(gemm_type=GemmType.DENSE),
        seed=2026,
    )
    results = KernelTestRunner(case).run((16,))
    assert_kernel_test_shape_coverage(results, (16,))


@pytest.mark.parametrize("tail_blocks", [1, 5])
def test_stream_k_locks_bound(tail_blocks):
    """Launch exactly at the lock bound and check the kernel stays in it and resets it."""
    num_sms = 10

    def make_layer(shape_n):
        return LayerConfig(
            shape_n=shape_n,
            shape_k=1024,
            a_dtype=dtypes.bfloat16,
            b_dtype=dtypes.float4e2m1,
            c_dtype=dtypes.bfloat16,
            bs_dtype=dtypes.float8e8m0,
            weight_scale_group_size=32,
        )

    tuning = get_heuristics_config(make_layer(1024), shape_m=16)
    tuning.update(
        num_sms=num_sms, num_ctas_per_sm=1, use_stream_k=True, multi_cast_size_a=1, multi_cast_size_b=1
    )
    if tuning.get("umma_cta_group_size", 1) != 1:
        pytest.skip("needs single-CTA clusters")
    # One wave of Stream-K blocks plus a tail of `tail_blocks`, which decides wave merging.
    layer = make_layer(tuning["block_shape"][1] * (num_sms + tail_blocks))
    compute = ComputeConfig(gemm_type=GemmType.DENSE)
    runner = KernelTestRunner(
        KernelTestCase(
            name="stream-k-locks",
            layer_config=layer,
            compute_config=compute,
            seed=2026,
            weight_std_scale=256**-0.5,
        )
    )
    device = torch.device("cuda", torch.cuda.current_device())
    kernel = HummingKernel.prepare_kernels(layer.to_str(), compute.to_str(), tuning, device=device)
    inputs = torch.randn(16, layer.shape_k, device=device, dtype=torch.bfloat16)

    def launch(locks):
        outputs = torch.empty(16, layer.shape_n, device=device, dtype=torch.bfloat16)
        return ops.launch_kernel(
            configs=kernel, inputs=inputs, outputs=outputs, locks=locks, **runner.kernel_tensors
        )

    with pytest.raises(RuntimeError, match="locks requires at least") as error:
        launch(torch.zeros(1, device=device, dtype=torch.int32))
    required = int(re.search(r"at least (\d+)", str(error.value)).group(1))
    assert required <= ops.get_stream_k_locks_numel(device)
    if current_device.sm_version == 90:
        # SM90 merges only tails of at most a tenth of a wave.
        assert required % (num_sms + num_sms // 10) == 0

    sentinel = 7
    locks = torch.full((required + 64,), sentinel, device=device, dtype=torch.int32)
    locks[:required] = 0
    outputs = launch(locks[:required])
    torch.cuda.synchronize()
    assert not locks[:required].any()
    assert (locks[required:] == sentinel).all()
    reference = runner._matmul_reference(inputs.float(), runner.weight_ref, runner.bias_ref).to(outputs.dtype)
    torch.testing.assert_close(outputs, reference, rtol=2e-2, atol=2e-2)


def test_ordered_stream_k_repeatability():
    from humming import ops
    from humming.kernel import HummingKernel

    if current_device.sm_version < 80:
        pytest.skip("SM80+ ordered Stream-K test")
    layer = LayerConfig(
        shape_n=1024,
        shape_k=8192,
        a_dtype=dtypes.float16,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
        weight_scale_group_size=128,
    )
    compute_cfg = ComputeConfig(gemm_type=GemmType.DENSE)
    case = KernelTestCase(
        name="ordered-stream-k-fp16", layer_config=layer, compute_config=compute_cfg, seed=2026
    )
    runner = KernelTestRunner(case)
    # 16 output tiles across 108 SMs forces slice_count > 3 on SM80+.
    tuning = dict(
        mma_type="mma",
        block_shape=(16, 64, 128),
        warp_shape=(16, 64, 32),
        use_stream_k=True,
        use_ordered_stream_k=True,
        num_stages=4,
        num_ctas_per_sm=2,
        num_sms=current_device.sm_count,
    )
    kcfg = HummingKernel.prepare_kernels(
        runner.layer_config.to_str(), compute_cfg.to_str(), [(0, 1 << 30, tuning)], device=runner.device
    ).reshape(-1, 4)[0]
    # FP16/UINT4 must still opt in on every architecture.
    ordinary = tuning.copy()
    ordinary.pop("use_ordered_stream_k")
    default = HummingKernel.prepare_kernels(
        runner.layer_config.to_str(), compute_cfg.to_str(), ordinary, device=runner.device
    )
    assert HummingKernel._id2kernel[int(default[2])].use_ordered_stream_k is False
    inputs_ref, inputs, _, _ = runner.prepare_inputs(
        torch.randn((16, 8192), dtype=torch.float32, device=runner.device) * 0.5
    )
    ref = runner.make_reference(inputs_ref, None, torch.arange(16, device=runner.device))
    locks = torch.zeros((4096,), dtype=torch.int32, device=runner.device)
    out0 = torch.empty((16, 1024), dtype=torch.float16, device=runner.device)
    launch_kwargs = dict(configs=kcfg, locks=locks, top_k=1, inputs=inputs, **runner.kernel_tensors)
    ops.launch_kernel(outputs=out0, **launch_kwargs)
    torch.cuda.synchronize()
    torch.testing.assert_close(out0, ref, rtol=1e-2, atol=5e-2)
    for _ in range(50):
        out = torch.empty_like(out0)
        ops.launch_kernel(outputs=out, **launch_kwargs)
        torch.cuda.synchronize()
        assert torch.equal(out, out0), "ordered Stream-K produced non-repeatable FP16 output"


def test_ordered_stream_k_requires_stream_k():
    from humming.kernel import HummingKernel

    with pytest.raises(AssertionError, match="use_ordered_stream_k requires use_stream_k=True"):
        HummingKernel(
            a_dtype=dtypes.float16,
            b_dtype=dtypes.uint4,
            c_dtype=dtypes.float16,
            bs_dtype=dtypes.float16,
            shape_n=1024,
            shape_k=8192,
            weight_scale_group_size=128,
            gemm_type=GemmType.DENSE,
            mma_type="mma",
            block_shape=(8, 64, 128),
            warp_shape=(8, 64, 32),
            use_stream_k=False,
            use_ordered_stream_k=True,
            num_stages=4,
        )


@pytest.mark.parametrize("use_tma", [False, True])
def test_ordered_stream_k_nvfp4_bf16_graph(use_tma):
    """Cover native BF16 atomics and replay on the dense W4A16 path."""
    from humming import ops
    from humming.kernel import HummingKernel

    if current_device.sm_version < 90:
        pytest.skip("Native BF16 Stream-K atomics require SM90+")
    if use_tma and current_device.sm_version != 120:
        pytest.skip("Ordered TMA requires SM120")
    layer = LayerConfig(
        shape_n=1024,
        shape_k=8192,
        a_dtype=dtypes.bfloat16,
        b_dtype=dtypes.float4e2m1,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.float8e4m3,
        weight_scale_group_size=16,
        weight_scale_2_type=WeightScale2Type.TENSOR,
    )
    compute = ComputeConfig(gemm_type=GemmType.DENSE)
    case = KernelTestCase(
        name="ordered-stream-k-nvfp4-bf16", layer_config=layer, compute_config=compute, seed=2026
    )
    runner = KernelTestRunner(case)
    tuning = dict(
        mma_type="mma",
        block_shape=(64, 64, 128) if use_tma else (16, 64, 128),
        warp_shape=(32, 32, 128) if use_tma else (16, 32, 64),
        use_tma=use_tma,
        use_warp_spec=use_tma,
        use_stream_k=True,
        num_stages=3,
        num_sms=current_device.sm_count,
    )
    variants = [
        tuning,
        dict(tuning, use_ordered_stream_k=True),
        dict(tuning, use_ordered_stream_k=False),
        dict(tuning, use_stream_k=False),
    ]
    default, enabled, disabled, unsplit = HummingKernel.prepare_kernels(
        runner.layer_config.to_str(),
        compute.to_str(),
        [(0, 1 << 30, variant) for variant in variants],
        device=runner.device,
    ).reshape(-1, 4)
    automatic = current_device.sm_version == 120
    assert HummingKernel._id2kernel[int(default[2])].use_ordered_stream_k is automatic
    assert HummingKernel._id2kernel[int(enabled[2])].use_ordered_stream_k is True
    assert HummingKernel._id2kernel[int(disabled[2])].use_ordered_stream_k is False
    assert HummingKernel._id2kernel[int(unsplit[2])].use_ordered_stream_k is False
    configs = default if automatic else enabled
    generator = torch.Generator(device=runner.device).manual_seed(2026)
    rows = 64 if use_tma else 16
    data = torch.randn((rows, 8192), device=runner.device, generator=generator) * 0.125
    inputs_ref, inputs, _, _ = runner.prepare_inputs(data)
    reference = runner.make_reference(inputs_ref, None, torch.arange(rows, device=runner.device))
    locks = torch.zeros(ops.get_stream_k_locks_numel(runner.device), dtype=torch.int32, device=runner.device)
    output = torch.empty((rows, 1024), dtype=torch.bfloat16, device=runner.device)

    def launch():
        ops.launch_kernel(
            outputs=output, configs=configs, locks=locks, top_k=1, inputs=inputs, **runner.kernel_tensors
        )

    stream = torch.cuda.Stream(device=runner.device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            launch()
        expected = output.clone()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(expected, reference, rtol=case.rtol, atol=case.atol)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    for _ in range(16):
        for invoke in (launch, graph.replay):
            output.fill_(float("nan"))
            invoke()
            assert torch.equal(output.view(torch.int16), expected.view(torch.int16))
            assert not locks.any()
