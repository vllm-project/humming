import dataclasses
import re

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

from humming import dtypes, ops
from humming.config import ComputeConfig, GemmType, LayerConfig, MmaType, WeightScale2Type
from humming.config.mma import get_default_mma_type
from humming.device import current_device
from humming.forward import humming_forward, may_process_input
from humming.kernel.humming import HummingKernel
from humming.layer import HummingLayer
from humming.schema import HummingWeightSchema
from humming.testing import (
    KernelTestCase,
    KernelTestRunner,
    assert_kernel_test_shape_coverage,
    skip_if_unsupported,
)
from humming.testing.data import (
    generate_moe_tensors,
    generate_random_tensor,
    generate_random_topk_ids,
)
from humming.tune import get_heuristics_config
from humming.utils.cubin import is_cubin_patch_enabled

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


W2A8_FLAT_SHAPE_MS = (1, 16, 64, 128, 1024)

W2A8_FLAT_CASE_SPECS = (
    ("dense-gs0-as0", GemmType.DENSE, 0, 0),
    ("dense-gs32-as0", GemmType.DENSE, 32, 0),
    ("dense-gs128-as0", GemmType.DENSE, 128, 0),
    ("dense-gs128-as128", GemmType.DENSE, 128, 128),
    ("indexed-gs128-as0", GemmType.INDEXED, 128, 0),
    ("grouped-contiguous-gs64-as0", GemmType.GROUPED_CONTIGUOUS, 64, 0),
    ("grouped-masked-gs128-as128", GemmType.GROUPED_MASKED, 128, 128),
)


@pytest.mark.parametrize(
    "name,gemm_type,weight_scale_group_size,input_scale_group_size",
    W2A8_FLAT_CASE_SPECS,
    ids=[spec[0] for spec in W2A8_FLAT_CASE_SPECS],
)
def test_w2a8_flat_weight(
    name,
    gemm_type,
    weight_scale_group_size,
    input_scale_group_size,
):
    skip_if_unsupported(a_dtype=dtypes.int8)
    if not (80 <= current_device.sm_version < 90) or current_device.is_ppu:
        pytest.skip("opt-in flat W2A8 requires SM80-SM89 non-PPU")
    c_dtype = dtypes.bfloat16
    config = LayerConfig(
        shape_n=SHAPE_N,
        shape_k=SHAPE_K,
        num_experts=0 if gemm_type == GemmType.DENSE else 8,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.uint2,
        c_dtype=c_dtype,
        bs_dtype=c_dtype,
        weight_scale_group_size=weight_scale_group_size,
        input_scale_group_size=input_scale_group_size,
        use_flat_weight=True,
    )
    assert config.use_ldmatrix_dequant is False
    assert config.use_flat_weight is True

    case = KernelTestCase(
        name=f"w2a8-flat-{name}",
        layer_config=config,
        compute_config=ComputeConfig(gemm_type=gemm_type),
        top_k=1 if gemm_type == GemmType.DENSE else 2,
        seed=2026,
    )
    results = KernelTestRunner(case).run(W2A8_FLAT_SHAPE_MS)
    assert_kernel_test_shape_coverage(results, W2A8_FLAT_SHAPE_MS)


@pytest.mark.parametrize(
    "shape_k,weight_scale_group_size",
    [(1088, 0), (1088, 64), (1024, 128)],
    ids=["k1088-gs0", "k1088-gs64", "k1024-gs128"],
)
@pytest.mark.parametrize("gemm_type", (GemmType.DENSE, GemmType.GROUPED_CONTIGUOUS))
def test_w2a8_w2a4_zero_copy_weight_sharing(shape_k, weight_scale_group_size, gemm_type):
    skip_if_unsupported(a_dtype=dtypes.int8)
    skip_if_unsupported(a_dtype=dtypes.int4)
    if not (80 <= current_device.sm_version < 90) or current_device.is_ppu or not is_cubin_patch_enabled():
        pytest.skip("W2A8/W2A4 zero-copy flat weight sharing requires SM80-SM89 with cubin patching enabled")

    torch.manual_seed(2026)
    num_experts = 0 if gemm_type == GemmType.DENSE else 8
    weight_shape = (SHAPE_N, shape_k) if num_experts == 0 else (num_experts, SHAPE_N, shape_k)
    weight_orig = generate_random_tensor(
        weight_shape,
        dtype=torch.bfloat16,
        group_size=weight_scale_group_size,
        device="cuda",
    )
    weight_schema = HummingWeightSchema(
        b_dtype=dtypes.uint2,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=weight_scale_group_size,
        has_zero_point=False,
    )
    raw_tensors = HummingWeightSchema.quant_tensor(weight_orig, weight_schema, torch.bfloat16)
    weight_ref = weight_schema.dequant_tensors(raw_tensors)

    layer_w2a4 = HummingLayer(
        shape_n=SHAPE_N,
        shape_k=shape_k,
        pad_k_to_multiple=128,
        num_experts=num_experts,
        weight_config=dataclasses.replace(weight_schema),
        input_config={"dtype": "int4", "group_size": 0},
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    layer_w2a8 = HummingLayer(
        shape_n=SHAPE_N,
        shape_k=shape_k,
        pad_k_to_multiple=128,
        num_experts=num_experts,
        weight_config=dataclasses.replace(weight_schema),
        input_config={"dtype": "int8", "group_size": 0},
        torch_dtype=torch.bfloat16,
        use_flat_weight=True,
    ).to("cuda")
    layer_w2a4.load_from_tensors(raw_tensors)
    layer_w2a8.load_from_tensors(raw_tensors)
    layer_w2a4.transform()
    layer_w2a8.transform()

    assert layer_w2a4.humming_config is not None and layer_w2a8.humming_config is not None
    assert layer_w2a4.humming_config.use_ldmatrix_dequant is True
    assert layer_w2a4.humming_config.use_flat_weight is True
    assert layer_w2a8.humming_config.use_ldmatrix_dequant is False
    assert layer_w2a8.humming_config.use_flat_weight is True
    assert layer_w2a4.humming_config.weight_shape_k == shape_k
    assert layer_w2a8.humming_config.weight_shape_k == shape_k
    assert torch.equal(layer_w2a4.weight, layer_w2a8.weight)
    assert torch.equal(layer_w2a4.weight_scale, layer_w2a8.weight_scale)

    compute_config = {"gemm_type": gemm_type.value}
    shape_m = 128
    torch.manual_seed(2026 + shape_m)
    if gemm_type == GemmType.DENSE:
        inputs = generate_random_tensor((shape_m, shape_k), dtype=torch.bfloat16, device="cuda")
        expert_layout = None
        moe_kwargs = {}
    else:
        top_k = 2
        topk_ids = generate_random_topk_ids(shape_m, num_experts, top_k, device="cuda")
        _, expert_layout, _, _, _ = generate_moe_tensors(topk_ids, num_experts, gemm_type=gemm_type)
        inputs = generate_random_tensor((shape_m * top_k, shape_k), dtype=torch.bfloat16, device="cuda")
        moe_kwargs = {"expert_layout": expert_layout, "top_k": top_k}

    def expected_output(inputs_ref: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        if gemm_type == GemmType.DENSE:
            return (inputs_ref @ weight_ref.T).to(torch.bfloat16)
        assert expert_layout is not None
        expected = torch.empty_like(like)
        for expert_id in range(num_experts):
            start = int(expert_layout[expert_id].item())
            end = int(expert_layout[expert_id + 1].item())
            if start < end:
                expected[start:end] = (inputs_ref[start:end] @ weight_ref[expert_id].T).to(torch.bfloat16)
        return expected

    out_w2a8_shared = humming_forward(
        layer_w2a8.humming_config,
        inputs=inputs,
        weight=layer_w2a4.weight,
        weight_scale=layer_w2a4.weight_scale,
        weight_scale_2=getattr(layer_w2a4, "weight_scale_2", None),
        locks=layer_w2a8.locks,
        compute_config=compute_config,
        **moe_kwargs,
    )
    q_inputs_w2a8, _, token_scale_w2a8 = may_process_input(layer_w2a8.humming_config, inputs)
    assert token_scale_w2a8 is not None
    inputs_ref_w2a8 = q_inputs_w2a8.float()[:, :shape_k] * token_scale_w2a8.float().reshape(-1, 1)
    torch.testing.assert_close(
        out_w2a8_shared, expected_output(inputs_ref_w2a8, out_w2a8_shared), rtol=0.01, atol=0.05
    )

    out_w2a4_shared = humming_forward(
        layer_w2a4.humming_config,
        inputs=inputs,
        weight=layer_w2a8.weight,
        weight_scale=layer_w2a8.weight_scale,
        weight_scale_2=getattr(layer_w2a8, "weight_scale_2", None),
        locks=layer_w2a4.locks,
        compute_config=compute_config,
        **moe_kwargs,
    )
    q_inputs_w2a4, _, token_scale_w2a4 = may_process_input(layer_w2a4.humming_config, inputs)
    assert token_scale_w2a4 is not None
    codes_w2a4 = ops.unpack_weight(q_inputs_w2a4.view(torch.int32), 4)
    dequant_inputs_w2a4 = ((codes_w2a4 + 8) & 0xF) - 8
    inputs_ref_w2a4 = dequant_inputs_w2a4.float()[:, :shape_k] * token_scale_w2a4.float().reshape(-1, 1)
    torch.testing.assert_close(
        out_w2a4_shared, expected_output(inputs_ref_w2a4, out_w2a4_shared), rtol=0.01, atol=0.05
    )
