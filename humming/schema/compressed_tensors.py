import dataclasses
from typing import Any

import torch

from humming import dtypes, ops
from humming.config.enum import InputQuantizationMode, WeightScale2Type, WeightScaleType
from humming.schema.base import BaseInputSchema, BaseWeightSchema, expand_block_scale_rows
from humming.schema.humming import HummingInputSchema, HummingWeightSchema
from humming.utils.math import ceil_div


@dataclasses.dataclass(kw_only=True)
class CompressedTensorsWeightSchema(BaseWeightSchema):
    quant_method: str = "compressed-tensors"

    format: str
    type: str
    num_bits: int
    strategy: str
    symmetric: bool = True
    block_structure: tuple[int, int] | None = None
    group_size: int | None = None
    actorder: str | None = None

    def __post_init__(self):
        assert self.format in [
            "int-quantized",
            "float-quantized",
            "naive-quantized",
            "pack-quantized",
            "nvfp4-pack-quantized",
            "mxfp4-pack-quantized",
        ]
        msg = "actorder is not supported by humming"
        assert self.actorder is None or self.actorder in ["weight", "static"], msg
        self.weight_key = "weight_packed" if "pack" in self.format else "weight"
        if isinstance(self.block_structure, list):
            self.block_structure = tuple(self.block_structure)

    def get_tensors_attrs(
        self,
        shape_n: int,
        shape_k: int,
        param_dtype: torch.dtype,
        num_experts: int | None = None,
        has_bias: bool = False,
        stack_size: int = 1,
    ) -> dict[str, dict[str, Any]]:
        weight_dtype = None
        if self.format == "pack-quantized":
            weight_dtype = torch.int32
        elif "pack-" not in self.format and "-quantized" in self.format:
            assert self.num_bits == 8
            if self.type == "float":
                weight_dtype = torch.float8_e4m3fn
            else:
                weight_dtype = torch.int8
        elif self.format in ["nvfp4-pack-quantized", "mxfp4-pack-quantized"]:
            weight_dtype = torch.uint8
        else:
            raise ValueError(f"unsupported compressed-tensors format: {self.format}")

        weight_shape = (shape_n, shape_k * self.num_bits // (weight_dtype.itemsize * 8))
        scale_dtype = param_dtype
        if "nvfp4" in self.format:
            scale_dtype = torch.float8_e4m3fn
        elif "mxfp4" in self.format:
            scale_dtype = torch.uint8

        scale_shape: tuple[int, ...]
        if "group" in self.strategy:
            scale_type = "group"
            assert self.group_size is not None
            scale_shape = (shape_n, shape_k // self.group_size)
        elif self.strategy == "block":
            scale_type = "group"
            assert self.block_structure is not None
            block_shape = self.block_structure
            scale_shape = (ceil_div(shape_n, block_shape[0]), ceil_div(shape_k, block_shape[1]))
            pass
        elif self.strategy == "channel":
            scale_shape = (shape_n, 1)
        elif self.strategy == "tensor":
            scale_shape = (stack_size,)
        else:
            raise ValueError(f"unsupported compressed-tensors strategy: {self.strategy}")

        scale_type = self.strategy
        if self.strategy == "tensor_group":
            scale_type = "group"

        tensor_meta: dict[str, Any] = {
            self.weight_key: {
                "shape": weight_shape,
                "dtype": weight_dtype,
                "extra_attrs": {"input_dim": 1, "output_dim": 0},
            },
            "weight_scale": {
                "shape": scale_shape,
                "dtype": scale_dtype,
                "extra_attrs": {"scale_type": scale_type},
            },
        }

        if "pack" in self.format:
            tensor_meta[self.weight_key]["extra_attrs"]["packed_dim"] = 1
            packed_factor = weight_dtype.itemsize * 8 / self.num_bits
            tensor_meta[self.weight_key]["extra_attrs"]["packed_factor"] = packed_factor

        if scale_type == "channel":
            tensor_meta["weight_scale"]["extra_attrs"]["output_dim"] = 0
        elif scale_type != "tensor":
            tensor_meta["weight_scale"]["extra_attrs"]["input_dim"] = 1
            tensor_meta["weight_scale"]["extra_attrs"]["output_dim"] = 0

        if not self.symmetric:
            assert self.strategy in ["group", "channel"]
            assert len(scale_shape) > 1
            num_groups = scale_shape[1]
            tensor_meta["weight_zero_point"] = {
                "shape": (ceil_div(shape_n * self.num_bits, 32), num_groups),
                "dtype": torch.int32,
                "extra_attrs": {
                    "input_dim": 1,
                    "output_dim": 0,
                    "packed_dim": 0,
                    "packed_factor": 32 / self.num_bits,
                },
            }

        if "nvfp4" in self.format:
            tensor_meta["weight_global_scale"] = {
                "shape": (stack_size,),
                "dtype": torch.float32,
                "extra_attrs": {"scale_type": "tensor"},
            }

        if self.format == "pack-quantized":
            tensor_meta["weight_shape"] = {
                "shape": (2,),
                "dtype": torch.int64,
            }

        if has_bias:
            tensor_meta["bias"] = {
                "shape": (shape_n,),
                "dtype": param_dtype,
                "extra_attrs": {"output_dim": 0},
            }

        self.may_add_expert_dim(tensor_meta, num_experts)
        return tensor_meta

    def infer_shape(self, tensors: dict[str, torch.Tensor]) -> tuple[int, int, int | None, bool]:
        weight = tensors[self.weight_key]
        shape_n = weight.size(-2)
        shape_k = weight.size(-1) * weight.dtype.itemsize * 8 // self.num_bits
        has_bias = "bias" in tensors
        return shape_n, shape_k, None, has_bias

    def to_humming_schema(self, param_dtype: torch.dtype) -> HummingWeightSchema:
        if self.format in ["int-quantized", "float-quantized", "naive-quantized"]:
            assert self.num_bits == 8
            b_dtype = dtypes.uint8 if self.type == "int" else dtypes.float8e4m3
            bs_dtype = dtypes.DataType.from_torch_dtype(param_dtype)
        elif self.format == "nvfp4-pack-quantized":
            b_dtype = dtypes.float4e2m1
            bs_dtype = dtypes.float8e4m3
        elif self.format == "mxfp4-pack-quantized":
            b_dtype = dtypes.float4e2m1
            bs_dtype = dtypes.float8e8m0
        else:
            assert self.format == "pack-quantized" and self.type == "int"
            b_dtype = dtypes.DataType.from_str(f"uint{self.num_bits}")
            bs_dtype = dtypes.DataType.from_torch_dtype(param_dtype)

        group_size = 0
        group_size_n = 0
        if self.strategy in ["group", "tensor_group"]:
            assert self.group_size is not None
            group_size = self.group_size
            scale_type = WeightScaleType.GROUP
        elif self.strategy == "block":
            assert self.block_structure is not None
            group_size_n, group_size = self.block_structure
            scale_type = WeightScaleType.BLOCK
        elif self.strategy == "channel":
            scale_type = WeightScaleType.CHANNEL
        else:
            assert self.strategy == "tensor"
            scale_type = WeightScaleType.TENSOR

        scale_2_type = (
            WeightScale2Type.TENSOR if self.format == "nvfp4-pack-quantized" else WeightScale2Type.NONE
        )
        return HummingWeightSchema(
            b_dtype=b_dtype,
            bs_dtype=bs_dtype,
            weight_scale_group_size=group_size,
            weight_scale_group_size_n=group_size_n,
            weight_scale_type=scale_type,
            weight_scale_2_type=scale_2_type,
            has_zero_point=not self.symmetric,
        )

    def _convert_humming(
        self,
        tensors: dict[str, torch.Tensor],
        shape_n_stacks: list[int],
        shape_k_stacks: list[int],
        param_dtype: torch.dtype,
        num_experts: int | None = None,
        allow_inplace: bool = False,
    ) -> tuple[HummingWeightSchema, dict[str, torch.Tensor]]:
        weight = tensors[self.weight_key]
        # Both formats store signed int8 weights; humming reads 8-bit int weights as uint8.
        if self.format in ["int-quantized", "naive-quantized"] and self.type == "int":
            assert weight.dtype == torch.int8
            weight = ops.convert_weight(weight.view(torch.int32), "int8", "uint8", inplace=allow_inplace)
        weight = weight.view(torch.int32)
        weight_scale = tensors["weight_scale"]
        if self.format.startswith("mxfp"):
            weight_scale = weight_scale.view(torch.float8_e8m0fnu)
        elif self.format.startswith("nvfp4"):
            weight_scale = weight_scale.view(torch.float8_e4m3fn)
        elif self.strategy != "tensor":
            weight_scale = weight_scale.to(param_dtype)

        if self.strategy in ["group", "tensor_group"]:
            assert self.group_size is not None
            group_size = self.group_size
        elif self.strategy == "block":
            assert self.block_structure is not None
            weight_scale = expand_block_scale_rows(weight_scale, self.block_structure[0], shape_n_stacks)
            group_size = self.block_structure[1]
        elif self.strategy == "tensor":
            group_size = 0
        else:
            assert self.strategy == "channel"
            group_size = 0

        output_tensors = {"weight": weight, "weight_scale": weight_scale}

        weight_scale_type = WeightScaleType.TENSOR if self.strategy == "tensor" else None
        weight_scale_2_type = None
        if self.format == "nvfp4-pack-quantized":
            weight_scale_2 = tensors["weight_global_scale"]
            target_group_size = 16 if len(shape_k_stacks) > 1 else None
            weight_scale_2 = self._may_process_global_scale(
                1 / weight_scale_2,
                shape_n_stacks=shape_n_stacks,
                shape_k_stacks=shape_k_stacks,
                num_experts=num_experts,
                target_group_size=target_group_size,
            )
            has_tensor_scale = weight_scale_2.nelement() == (num_experts or 1)
            weight_scale_type = WeightScaleType.GROUP
            if has_tensor_scale:
                weight_scale_2_type = WeightScale2Type.TENSOR
                output_tensors["weight_scale_2"] = weight_scale_2.float()
            elif len(shape_n_stacks) > 1:
                weight_scale_2_type = WeightScale2Type.CHANNEL
                output_tensors["weight_scale_2"] = weight_scale_2.squeeze(-1).to(param_dtype)
            else:
                weight_scale = weight_scale.float() * weight_scale_2.float()
                output_tensors["weight_scale"] = weight_scale.to(param_dtype)

        bs_dtype = dtypes.float32 if self.strategy == "tensor" else None
        if self.format in ["int-quantized", "float-quantized", "naive-quantized"]:
            assert self.num_bits == 8
            b_dtype = dtypes.uint8 if self.type == "int" else dtypes.float8e4m3
        elif "nvfp4" in self.format:
            b_dtype = dtypes.float4e2m1
            bs_dtype = dtypes.float8e4m3 if weight_scale_2_type is not None else None
        elif "mxfp4" in self.format:
            b_dtype = dtypes.float4e2m1
            bs_dtype = dtypes.float8e8m0
        else:
            assert self.format == "pack-quantized"
            assert self.type == "int"
            b_dtype = dtypes.DataType.from_str(f"uint{self.num_bits}")

        if not self.symmetric:
            zero_point = tensors["weight_zero_point"]
            output_tensors["zero_point"] = zero_point

        if "bias" in tensors:
            output_tensors["bias"] = tensors["bias"]

        schema = HummingWeightSchema(
            b_dtype=b_dtype,
            bs_dtype=bs_dtype,
            weight_scale_group_size=group_size,
            weight_scale_type=weight_scale_type,
            weight_scale_2_type=weight_scale_2_type,
            has_zero_point=not self.symmetric,
        )

        if self.strategy == "tensor":
            return schema._convert_humming(
                output_tensors,
                shape_n_stacks,
                shape_k_stacks,
                param_dtype,
                num_experts,
                allow_inplace=allow_inplace,
            )
        return schema, output_tensors


# Keyed by (strategy, has static tensor scale).
_INPUT_QUANT_MODES = {
    ("tensor", True): InputQuantizationMode.StaticTensor,
    # A batch-wide scale would couple unrelated requests; per-token scales are never coarser.
    ("tensor", False): InputQuantizationMode.DynamicToken,
    ("token", False): InputQuantizationMode.DynamicToken,
    ("group", False): InputQuantizationMode.DynamicGroup,
    ("tensor_group", True): InputQuantizationMode.StaticTensorDynamicGroup,
    ("tensor_group", False): InputQuantizationMode.DynamicGroupToken,
}


@dataclasses.dataclass(kw_only=True)
class CompressedTensorsInputSchema(BaseInputSchema):
    quant_method: str = "compressed-tensors"

    format: str
    type: str
    num_bits: int
    dynamic: bool | str
    strategy: str | None = None
    group_size: int = 0
    symmetric: bool = True

    def __post_init__(self):
        assert self.format in [
            "int-quantized",
            "float-quantized",
            "naive-quantized",
            "pack-quantized",
            "nvfp4-pack-quantized",
            "mxfp4-pack-quantized",
        ]
        if not self.symmetric:
            raise ValueError("asymmetric input quantization is not supported by humming")
        # compressed-tensors configs write `"group_size": null` for per-token/tensor activations.
        self.group_size = self.group_size or 0
        self.input_scale_key = "input_global_scale" if "nvfp4" in self.format else "input_scale"

        has_static_scale = self.dynamic is False or self.dynamic == "local"
        if self.strategy is None:
            if self.group_size > 0:
                has_secondary_scale = has_static_scale or self.format == "nvfp4-pack-quantized"
                self.strategy = "tensor_group" if has_secondary_scale else "group"
            else:
                self.strategy = "tensor" if has_static_scale else "token"
        quant_mode = _INPUT_QUANT_MODES.get((self.strategy, has_static_scale))
        if quant_mode is None:
            raise ValueError(
                f"input quantization with strategy={self.strategy!r} and dynamic={self.dynamic!r} "
                "is not supported by humming"
            )
        self.input_quant_mode = quant_mode

    def get_activation_bits(self):
        return self.num_bits

    def get_tensors_attrs(
        self,
        shape_k: int,
        param_dtype: torch.dtype,
        num_experts: int | None = None,
        stack_size: int = 1,
    ) -> dict[str, dict[str, Any]]:
        tensors_attrs: dict[str, Any] = {}
        if self.input_quant_mode.has_tensor_scale:
            tensors_attrs |= self._get_input_scale_attrs(
                num_experts=num_experts,
                stack_size=stack_size,
                dtype=torch.float32,
                input_scale_name=self.input_scale_key,
            )

        return tensors_attrs

    def to_humming_schema(self, param_dtype: torch.dtype) -> HummingInputSchema:
        if self.type == "float" and self.num_bits == 8:
            a_dtype = dtypes.float8e4m3
        elif self.type == "float" and self.num_bits == 4:
            a_dtype = dtypes.float4e2m1
        elif self.type == "int" and self.num_bits == 8:
            a_dtype = dtypes.int8
        elif self.type == "int" and self.num_bits == 4:
            a_dtype = dtypes.int4
        else:
            raise ValueError(f"unsupported {self.type}{self.num_bits}")

        return HummingInputSchema(
            a_dtype=a_dtype,
            input_scale_group_size=self.group_size,
            input_quant_mode=self.input_quant_mode,
        )

    def _convert_humming(
        self,
        tensors: dict[str, torch.Tensor],
        shape_n_stacks: list[int],
        shape_k_stacks: list[int],
        param_dtype: torch.dtype,
        num_experts: int | None = None,
        allow_inplace: bool = False,
    ) -> tuple[HummingInputSchema, dict[str, torch.Tensor]]:
        schema = self.to_humming_schema(param_dtype)
        if schema.static_tensor_scale_name is None:
            return schema, {}
        output_tensors = self._convert_static_tensor_scale(
            tensors,
            source_name=self.input_scale_key,
            target_name=schema.static_tensor_scale_name,
            reciprocal="nvfp4" in self.format,
        )
        return schema, output_tensors
