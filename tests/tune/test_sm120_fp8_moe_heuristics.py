# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Humming authors
"""Unit tests for SM120 FP8 block-scaled indexed MoE heuristics."""

from humming import dtypes
from humming.config import GemmType, LayerConfig, TuningConfig
from humming.config.mma import get_register_budget_error
from humming.tune.sm120 import Sm120Heuristics
from humming.utils.smem import estimate_smem_size_layer


def _make_fp8_moe_layer(shape_n: int, shape_k: int, num_experts: int = 256) -> LayerConfig:
    return LayerConfig(
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float8e4m3,
        c_dtype=dtypes.bfloat16,
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=num_experts,
        input_scale_group_size=128,
        weight_scale_group_size=128,
        weight_scale_group_size_n=128,
    )


def test_sm120_fp8_indexed_moe_smem_and_reg_budgets_and_matching_block_m():
    """Paired W13/W2 FP8 indexed MoE layers fit SMEM and register budgets
    and share block_m across decode and prefill token counts."""
    w13 = _make_fp8_moe_layer(1024, 2048, num_experts=256)
    w2 = _make_fp8_moe_layer(2048, 512, num_experts=256)

    for shape_m in (128, 512, 1024, 2048, 4096, 8192, 16384, 30720, 40000):
        cfg_w13 = Sm120Heuristics.get_config(
            w13, shape_m=shape_m, use_f16_accum=False, gemm_type=GemmType.INDEXED
        )
        cfg_w2 = Sm120Heuristics.get_config(
            w2, shape_m=shape_m, use_f16_accum=False, gemm_type=GemmType.INDEXED
        )
        assert cfg_w13["block_shape"][0] == cfg_w2["block_shape"][0]

        for lc, cfg in ((w13, cfg_w13), (w2, cfg_w2)):
            smem = estimate_smem_size_layer(
                lc,
                cfg["block_shape"],
                GemmType.INDEXED,
                cfg["num_stages"],
                warp_shape=cfg["warp_shape"],
                smem_reuse_mode=cfg.get("smem_reuse_mode", "all_stages"),
                use_tma=cfg.get("use_tma", False),
                use_tma_c=cfg.get("use_tma_c", False),
                use_warp_spec=cfg.get("use_warp_spec", False),
            )
            cta = cfg.get("num_ctas_per_sm", 1)
            assert smem * cta <= Sm120Heuristics.max_smem_size
            tc = TuningConfig(
                block_shape=cfg["block_shape"],
                warp_shape=cfg["warp_shape"],
                num_ctas_per_sm=cta,
                use_warp_spec=cfg.get("use_warp_spec", False),
            )
            assert not get_register_budget_error(lc, tc)


def test_sm120_fp8_indexed_moe_regime_transitions():
    """Verify low-M keeps stock decode tiles while higher tokens_per_expert
    transitions to wider multi-CTA / prefill tiles without stream-K."""
    w13 = _make_fp8_moe_layer(1024, 2048, num_experts=256)

    c_lo = Sm120Heuristics.get_config(w13, shape_m=512, gemm_type=GemmType.INDEXED)
    assert c_lo["block_shape"][0] == 16
    assert c_lo.get("num_ctas_per_sm", 1) == 1

    c_mid = Sm120Heuristics.get_config(w13, shape_m=1024, gemm_type=GemmType.INDEXED)
    assert c_mid["block_shape"] == (16, 256, 64)
    assert c_mid["num_ctas_per_sm"] == 2
    assert c_mid["use_stream_k"] is False

    c_hi = Sm120Heuristics.get_config(w13, shape_m=4096, gemm_type=GemmType.INDEXED)
    assert c_hi["block_shape"] == (32, 256, 64)
    assert c_hi["num_ctas_per_sm"] == 2

    c_lg = Sm120Heuristics.get_config(w13, shape_m=16384, gemm_type=GemmType.INDEXED)
    assert c_lg["block_shape"] == (64, 128, 64)
    assert c_lg["num_ctas_per_sm"] == 2

    for m_xl in (30720, 40000):
        c_xl = Sm120Heuristics.get_config(w13, shape_m=m_xl, gemm_type=GemmType.INDEXED)
        assert c_xl["block_shape"] == (64, 256, 64)
        assert c_xl["num_ctas_per_sm"] == 1
