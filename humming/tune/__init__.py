import functools
import math
import os

import torch

from humming.config import GemmType, LayerConfig, MmaType
from humming.config.mma import get_default_mma_type
from humming.device import DeviceInfo, get_device_index
from humming.tune.base import DeviceHeuristics
from humming.tune.ppu_sm80 import PPUSm80Heuristics
from humming.tune.raster import raster_group_m_for_config
from humming.tune.sm8x import (
    Sm80Heuristics,
    Sm86Heuristics,
    Sm87Heuristics,
    Sm89Heuristics,
)
from humming.tune.sm75 import Sm75Heuristics
from humming.tune.sm90 import Sm90Heuristics
from humming.tune.sm90_h20 import Sm90H20Heuristics
from humming.tune.sm100 import Sm100Heuristics
from humming.tune.sm120 import Sm120Heuristics
from humming.tune.sm121 import Sm121Heuristics
from humming.utils.smem import estimate_smem_size_layer

heuristics_map: dict[int, type[DeviceHeuristics]] = {
    75: Sm75Heuristics,
    80: Sm80Heuristics,
    86: Sm86Heuristics,
    87: Sm87Heuristics,
    89: Sm89Heuristics,
    90: Sm90Heuristics,
    100: Sm100Heuristics,
    103: Sm100Heuristics,
    110: Sm100Heuristics,
    120: Sm120Heuristics,
    121: Sm121Heuristics,
}


ppu_heuristics_map: dict[int, type[DeviceHeuristics]] = {80: PPUSm80Heuristics}


def get_heuristics_class(device: int | torch.device | None = None) -> type[DeviceHeuristics]:
    info = DeviceInfo(device)
    sm_version = info.sm_version
    if info.is_ppu:
        return ppu_heuristics_map[80]
    if sm_version == 90:
        if "H20" in info.name and "H200" not in info.name:
            return Sm90H20Heuristics

    if sm_version in heuristics_map:
        return heuristics_map[sm_version]

    sm_version_base = sm_version // 10 * 10

    return heuristics_map[sm_version_base]


def _can_load_row_major_input_scale_with_tma(config: dict, layer_config: LayerConfig) -> bool:
    if config.get("mma_type") != MmaType.UMMA.value or not layer_config.is_group_input_scale:
        return False
    scale_words = 4 * layer_config.input_scale_group_size
    block_k = config["block_shape"][2]
    row_words = math.ceil((layer_config.shape_k - layer_config.pad_shape_k) / scale_words)
    return block_k % scale_words == 0 and row_words % 4 == 0


def _apply_input_scale_tma(
    config: dict,
    use_m_major_input_scale: bool,
    layer_config: LayerConfig,
    gemm_type: GemmType,
) -> None:
    use_tma = config.get("use_tma", False)
    if not use_tma or layer_config.input_scale_group_size == 0 or gemm_type == GemmType.INDEXED:
        return
    can_use_tma = use_m_major_input_scale or _can_load_row_major_input_scale_with_tma(config, layer_config)
    if can_use_tma:
        config["use_tma_as"] = True


def _disable_indexed_input_scale_tma(config: dict, gemm_type: GemmType) -> None:
    if gemm_type == GemmType.INDEXED:
        config["use_tma_a"] = False
        config["use_tma_c"] = False
        config["use_tma_as"] = False
        config["use_tma_as2"] = False


def _apply_raster_group_m(config: dict, layer_config, gemm_type) -> None:
    if gemm_type != GemmType.DENSE:
        return
    if config.get("raster_group_m") is not None or "block_shape" not in config:
        return
    try:
        config["raster_group_m"] = raster_group_m_for_config(
            layer_config,
            config["block_shape"],
            config.get("multi_cast_size_a", 1),
        )
    except Exception:
        pass


def _apply_weight_scale_code_expansion(
    config: dict, layer_config: LayerConfig, gemm_type: GemmType, use_f16_accum: bool, device_index: int
) -> None:
    # Small-M tiles leave the load threads idle enough to expand scale codes; larger tiles stall on them.
    # With fewer than four stages, the deferred stores would have to finish before every wait.
    is_small_m = config["block_shape"][0] <= 48
    has_deep_pipeline = config.get("num_stages", 2) >= 4
    has_codes = layer_config.weight_scale_code_bits > 0
    if not (has_codes and config.get("use_warp_spec") and is_small_m and has_deep_pipeline):
        return
    smem_size = estimate_smem_size_layer(
        layer_config,
        config["block_shape"],
        gemm_type,
        config["num_stages"],
        mma_type=config["mma_type"],
        warp_shape=config["warp_shape"],
        smem_reuse_mode=config.get("smem_reuse_mode"),
        use_tma=config.get("use_tma", False),
        use_warp_spec=True,
        use_tma_c=config.get("use_tma_c", config.get("use_tma", False)),
        raster_group_m=config.get("raster_group_m") or 1,
        mma_accum_bits=16 if use_f16_accum else 32,
        output_chunk_rows=config.get("output_chunk_rows", 0),
        expand_weight_scale_codes=True,
    )
    if smem_size * config.get("num_ctas_per_sm", 1) <= DeviceInfo(device_index).max_smem_size:
        config["expand_weight_scale_codes"] = True


@functools.lru_cache(maxsize=1024)
def _get_heuristics_config(
    layer_config: LayerConfig,
    shape_m: int | None = None,
    use_f16_accum: bool = False,
    use_batch_invariant: bool = False,
    use_m_major_input_scale: bool = False,
    gemm_type: str | GemmType | None = "dense",
    device_index: int = 0,
    is_heuristic_test: bool = False,
):
    if gemm_type is None:
        if layer_config.num_experts:
            raise ValueError("gemm_type must be specified for MoE GEMM")
        gemm_type = GemmType.DENSE
    if isinstance(gemm_type, str):
        gemm_type = GemmType(gemm_type)

    if use_f16_accum and layer_config.use_block_scaled_mma:
        raise ValueError("block-scaled layers require FP32 accumulation")

    heuristics_cls = get_heuristics_class(device=device_index)
    if isinstance(shape_m, int):
        config = heuristics_cls.get_config(
            layer_config=layer_config,
            shape_m=shape_m,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            gemm_type=gemm_type,
            use_m_major_input_scale=use_m_major_input_scale,
        )
        config.setdefault("mma_type", get_default_mma_type(layer_config).value)
        _apply_input_scale_tma(config, use_m_major_input_scale, layer_config, gemm_type)
        _disable_indexed_input_scale_tma(config, gemm_type)
        _apply_raster_group_m(config, layer_config, gemm_type)
        _apply_weight_scale_code_expansion(config, layer_config, gemm_type, use_f16_accum, device_index)
        return config
    else:
        configs = heuristics_cls.get_configs(
            layer_config=layer_config,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            gemm_type=gemm_type,
            use_m_major_input_scale=use_m_major_input_scale,
        )
        for entry in configs:
            entry[2].setdefault("mma_type", get_default_mma_type(layer_config).value)
            _apply_input_scale_tma(entry[2], use_m_major_input_scale, layer_config, gemm_type)
            _disable_indexed_input_scale_tma(entry[2], gemm_type)
            _apply_raster_group_m(entry[2], layer_config, gemm_type)
            _apply_weight_scale_code_expansion(entry[2], layer_config, gemm_type, use_f16_accum, device_index)
        return configs


def get_heuristics_config(
    layer_config: LayerConfig | dict,
    shape_m: int | None = None,
    use_f16_accum: bool = False,
    use_batch_invariant: bool = False,
    use_m_major_input_scale: bool = False,
    gemm_type: str | GemmType | None = "dense",
    device: int | torch.device | None = None,
):
    device_index = get_device_index(device)
    # Backend heuristics inspect the test environment; keep their cache entries separate.
    default_test_source = "heuristic" if "PYTEST_CURRENT_TEST" in os.environ else ""
    test_sources = os.environ.get("HUMMING_TEST_TUNING_SOURCE", default_test_source).split("+")
    is_heuristic_test = "heuristic" in (source.strip() for source in test_sources)
    with torch.cuda.device(device_index):
        if isinstance(layer_config, dict):
            layer_config = LayerConfig(**layer_config)
        layer_config.check_device(device_index)
        return _get_heuristics_config(
            layer_config,
            shape_m,
            use_f16_accum,
            use_batch_invariant,
            use_m_major_input_scale,
            gemm_type,
            device_index,
            is_heuristic_test,
        )
