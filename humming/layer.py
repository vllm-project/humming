import dataclasses
import json
import os
import re
from typing import Any

import torch

from humming import dtypes
from humming.config import GemmType, LayerConfig
from humming.device import current_device
from humming.forward import humming_forward, may_process_input, may_quant_input
from humming.schema import BaseInputSchema, BaseWeightSchema, HummingInputSchema, HummingWeightSchema
from humming.schema.quark import QuarkWeightSchema, parse_quark_tensor_config
from humming.transform import (
    check_and_pad_tensors,
    prepare_fp16_e8m0_scale,
    prepare_layer_config,
    process_fused_e8m0_scale,
    process_int_weight_scale,
    transform_humming_tensors,
)
from humming.tune import get_heuristics_config


def _get_optional_module_attr(module: torch.nn.Module, name: str) -> Any:
    """Read an optional parameter, buffer, or attribute without AttributeError."""
    if (
        torch.compiler.is_compiling()
        or getattr(type(module), "__getattr__", None) is not torch.nn.Module.__getattr__
        or type(module).__getattribute__ is not object.__getattribute__
    ):
        return getattr(module, name, None)
    if name in module._parameters:
        return module._parameters[name]
    if name in module._buffers:
        return module._buffers[name]
    if name in module.__dict__:
        return module.__dict__[name]
    if name in module._modules:
        return module._modules[name]
    if hasattr(type(module), name):
        return getattr(module, name, None)
    return None


@dataclasses.dataclass(kw_only=True, unsafe_hash=True)
class HummingLayerMeta(LayerConfig):
    sublayer_name: str = ""

    def __post_init__(self):
        super().__post_init__()
        self._config_str = self.to_str()

    @classmethod
    def from_layer_config(cls, config: LayerConfig, sublayer_name: str = "") -> "HummingLayerMeta":
        values = {f.name: getattr(config, f.name) for f in dataclasses.fields(LayerConfig) if f.init}
        return cls(**values, sublayer_name=sublayer_name)

    @property
    def name_prefix(self):
        return self.sublayer_name + "_" if self.sublayer_name else ""

    @property
    def weight_name(self):
        return self.name_prefix + "weight"

    @property
    def zero_point_name(self):
        return self.name_prefix + "zero_point"

    @property
    def weight_scale_name(self):
        return self.name_prefix + "weight_scale"

    @property
    def weight_scale_2_name(self):
        return self.name_prefix + "weight_scale_2"

    @property
    def input_scale_name(self):
        return self.name_prefix + "input_scale"

    @property
    def input_scale_2_name(self):
        return self.name_prefix + "input_scale_2"

    @property
    def bias_name(self):
        return self.name_prefix + "bias"


class HummingLayerMethod:
    completed_layer_configs: set[tuple[HummingLayerMeta, tuple[str, ...]]] = set()

    @classmethod
    def _get_meta(cls, layer: torch.nn.Module, sublayer_name: str = "") -> HummingLayerMeta:
        metas = getattr(layer, "humming_metas", None)
        assert isinstance(metas, dict), "call prepare_layer_meta() before this"
        return metas[sublayer_name]

    @classmethod
    def may_set_param(cls, layer: torch.nn.Module, name: str, tensor: torch.Tensor | None):
        if tensor is None:
            return
        setattr(layer, name, torch.nn.Parameter(tensor, requires_grad=False))

    @classmethod
    def prepare_layer_meta(
        cls,
        layer: torch.nn.Module,
        shape_n: int,
        shape_k: int,
        weight_schema: HummingWeightSchema,
        input_schema: HummingInputSchema | None = None,
        num_experts: int | None = None,
        pad_n_to_multiple: int = 1,
        pad_k_to_multiple: int = 1,
        has_bias: bool = False,
        torch_dtype: torch.dtype | None = None,
        sublayer_name: str = "",
        tensors: dict[str, torch.Tensor] | None = None,
        allow_inplace: bool = False,
    ) -> HummingLayerMeta:
        device = next((param.device for param in layer.parameters() if param.is_cuda), None)
        config = prepare_layer_config(
            shape_n=shape_n,
            shape_k=shape_k,
            weight_schema=weight_schema,
            input_schema=input_schema,
            num_experts=num_experts,
            pad_n_to_multiple=pad_n_to_multiple,
            pad_k_to_multiple=pad_k_to_multiple,
            has_bias=has_bias,
            torch_dtype=torch_dtype,
            device=device,
            tensors=tensors,
            allow_inplace=allow_inplace,
        )
        meta = HummingLayerMeta.from_layer_config(config, sublayer_name)

        if not isinstance(getattr(layer, "humming_metas", None), dict):
            layer.humming_metas = {}  # type: ignore[assignment]
        layer.humming_metas[sublayer_name] = meta
        return meta

    @classmethod
    def check_and_pad_tensors(cls, meta: HummingLayerMeta, tensors: dict[str, torch.Tensor]):
        return check_and_pad_tensors(meta, tensors)

    @classmethod
    def may_process_int_weight_scale(
        cls,
        meta: HummingLayerMeta,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return process_int_weight_scale(meta, weight_scale=weight_scale, weight_scale_2=weight_scale_2)

    @classmethod
    def may_process_fused_e8m0_scale(
        cls,
        meta: HummingLayerMeta,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor | None,
        allow_inplace: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return process_fused_e8m0_scale(
            meta,
            weight=weight,
            weight_scale=weight_scale,
            weight_scale_2=weight_scale_2,
            allow_inplace=allow_inplace,
        )

    @classmethod
    def get_default_tuning_configs(
        cls,
        layer: torch.nn.Module,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        use_m_major_input_scale: bool = False,
        gemm_type: GemmType | str = GemmType.DENSE,
        sublayer_name: str = "",
    ) -> list[Any]:
        device = next((param.device for param in layer.parameters() if param.is_cuda), None)
        return get_heuristics_config(
            layer_config=cls._get_meta(layer, sublayer_name),
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            use_m_major_input_scale=use_m_major_input_scale,
            gemm_type=gemm_type,
            device=device,
        )

    @classmethod
    def transform_humming_layer(
        cls,
        layer: torch.nn.Module,
        sublayer_name: str = "",
        already_padded: bool = False,
        allow_inplace: bool = False,
    ):
        meta = cls._get_meta(layer, sublayer_name)
        prefix = meta.name_prefix
        tensors = {
            key.removeprefix(prefix): value
            for key, value in layer.state_dict().items()
            if key.startswith(prefix)
        }

        meta, tensors = prepare_fp16_e8m0_scale(meta, tensors)
        layer.humming_metas[sublayer_name] = meta
        outputs = transform_humming_tensors(
            meta,
            tensors,
            already_padded=already_padded,
            allow_inplace=allow_inplace,
        )

        for key, name in [
            ("weight", meta.weight_name),
            ("weight_scale", meta.weight_scale_name),
            ("zero_point", meta.zero_point_name),
            ("weight_scale_2", meta.weight_scale_2_name),
            ("bias", meta.bias_name),
        ]:
            cls.may_set_param(layer, name, outputs.get(key))

    @classmethod
    def may_quant_input(
        cls,
        layer: torch.nn.Module,
        inputs: torch.Tensor,
        input_scale: torch.Tensor | None = None,
        quanted_input: torch.Tensor | None = None,
        sublayer_name: str = "",
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return may_quant_input(
            cls._get_meta(layer, sublayer_name),
            inputs=inputs,
            input_scale=input_scale,
            quanted_input=quanted_input,
            use_pdl=use_pdl,
        )

    @classmethod
    def may_process_input(
        cls,
        layer: torch.nn.Module,
        inputs: torch.Tensor,
        *,
        outputs: torch.Tensor | None = None,
        group_scales: torch.Tensor | None = None,
        token_scales: torch.Tensor | None = None,
        activation_type: str = "none",
        activation_impl: str | None = None,
        hadamard_block_size: int | None = None,
        layout: str = "normal",
        expert_tokens: torch.Tensor | None = None,
        scatter_idx: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        zero_invalid: bool = False,
        m_major_scale: bool = False,
        sublayer_name: str = "",
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        return may_process_input(
            cls._get_meta(layer, sublayer_name),
            inputs=inputs,
            outputs=outputs,
            group_scales=group_scales,
            token_scales=token_scales,
            activation_type=activation_type,
            activation_impl=activation_impl,
            hadamard_block_size=hadamard_block_size,
            layout=layout,
            expert_tokens=expert_tokens,
            scatter_idx=scatter_idx,
            num_valid_tokens=num_valid_tokens,
            zero_invalid=zero_invalid,
            m_major_scale=m_major_scale,
            use_pdl=use_pdl,
        )

    @classmethod
    def forward_layer(
        cls,
        layer: torch.nn.Module,
        inputs: torch.Tensor,
        outputs: torch.Tensor | None = None,
        input_scale: torch.Tensor | None = None,
        input_scale_2: torch.Tensor | None = None,
        sorted_ids: torch.Tensor | None = None,
        expert_ids: torch.Tensor | None = None,
        num_tokens_padded: torch.Tensor | None = None,
        expert_layout: torch.Tensor | None = None,
        top_k: int = 1,
        valid_shape_m: int = 0,
        compute_config: dict | str | None = None,
        tuning_config: dict | list | str | None = None,
        sublayer_name: str = "",
        hadamard_block_size: int | None = None,
        use_pdl: bool | None = None,
    ):
        meta = cls._get_meta(layer, sublayer_name)
        if input_scale is None:
            input_scale = _get_optional_module_attr(layer, meta.input_scale_name)
        if input_scale_2 is None:
            input_scale_2 = _get_optional_module_attr(layer, meta.input_scale_2_name)
        return humming_forward(
            meta,
            inputs=inputs,
            weight=getattr(layer, meta.weight_name),
            weight_scale=_get_optional_module_attr(layer, meta.weight_scale_name),
            zero_point=_get_optional_module_attr(layer, meta.zero_point_name),
            bias=_get_optional_module_attr(layer, meta.bias_name),
            weight_scale_2=_get_optional_module_attr(layer, meta.weight_scale_2_name),
            outputs=outputs,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_tokens_padded,
            expert_layout=expert_layout,
            locks=_get_optional_module_attr(layer, "locks"),
            top_k=top_k,
            valid_shape_m=valid_shape_m,
            compute_config=compute_config,
            tuning_config=tuning_config,
            hadamard_block_size=hadamard_block_size,
            use_pdl=use_pdl,
        )


class HummingMethod(HummingLayerMethod):
    pass


@dataclasses.dataclass(repr=False, eq=False)
class HummingLayer(torch.nn.Module):
    shape_n: int
    shape_k: int
    weight_config: BaseWeightSchema | dict[str, Any]
    input_config: BaseInputSchema | dict[str, Any] | None = None
    pad_n_to_multiple: int = 1
    pad_k_to_multiple: int = 1
    num_experts: int | None = None
    has_bias: bool = False
    torch_dtype: torch.dtype | None = None

    def __post_init__(self) -> None:
        super().__init__()

        self.humming_config: LayerConfig | None = None
        self._humming_metas: dict[str, HummingLayerMeta] = {}

        if self.torch_dtype is None:
            self.torch_dtype = torch.get_default_dtype()
            if self.torch_dtype not in [torch.float16, torch.bfloat16]:
                self.torch_dtype = torch.bfloat16 if current_device.sm_major >= 8 else torch.float16
        assert self.torch_dtype in [torch.float16, torch.bfloat16], self.torch_dtype

        self.input_config = self.input_config or {}

        if isinstance(self.input_config, dict):
            if "quant_method" not in self.input_config:
                self.input_config["quant_method"] = "humming"
            if "dtype" not in self.input_config:
                self.input_config["dtype"] = dtypes.DataType.from_torch_dtype(self.torch_dtype)
        if isinstance(self.weight_config, dict) and "quant_method" not in self.weight_config:
            self.weight_config["quant_method"] = "humming"

        self.input_schema: BaseInputSchema = (
            self.input_config
            if isinstance(self.input_config, BaseInputSchema)
            else BaseInputSchema.from_config(self.input_config)
        )

        self.weight_schema: BaseWeightSchema = (
            self.weight_config
            if isinstance(self.weight_config, BaseWeightSchema)
            else BaseWeightSchema.from_config(self.weight_config)
        )

        tensors_attrs = self.weight_schema.get_tensors_attrs(
            shape_n=self.shape_n,
            shape_k=self.shape_k,
            param_dtype=self.torch_dtype,
            num_experts=self.num_experts,
            has_bias=self.has_bias,
        )
        input_tensors_attrs = self.input_schema.get_tensors_attrs(
            shape_k=self.shape_k,
            param_dtype=self.torch_dtype,
            num_experts=self.num_experts,
        )
        assert not (tensors_attrs.keys() & input_tensors_attrs.keys())
        tensors_attrs.update(input_tensors_attrs)

        for name, attrs in tensors_attrs.items():
            tensor = torch.empty(attrs["shape"], dtype=attrs["dtype"])
            param = torch.nn.Parameter(tensor, requires_grad=False)
            for key, value in attrs.items():
                if key not in ["shape", "dtype"]:
                    setattr(param, key, value)
            setattr(self, name, param)

        # Stream-K synchronization state must not be shared between layers:
        # separate layers may execute concurrently on different CUDA streams.
        locks = torch.zeros((2048,), dtype=torch.int32, device=torch.cuda.current_device())
        self.register_buffer("locks", locks)

    @property
    def humming_metas(self) -> dict[str, HummingLayerMeta]:
        if not self._humming_metas and self.humming_config is not None:
            self._humming_metas = {"": HummingLayerMeta.from_layer_config(self.humming_config)}
        return self._humming_metas

    @humming_metas.setter
    def humming_metas(self, value: dict[str, HummingLayerMeta]) -> None:
        self._humming_metas = value

    @staticmethod
    def filter_tensors(tensors: dict[str, torch.Tensor], prefix: str = "") -> dict[str, torch.Tensor]:
        tensors_new = {}
        for key in tensors:
            if key.startswith(prefix):
                key_new = key.removeprefix(prefix).lstrip(".")
                tensors_new[key_new] = tensors[key]
        return tensors_new

    def load_from_unquantized(self, tensor: torch.Tensor):
        assert isinstance(self.weight_schema, HummingWeightSchema)
        assert tensor.dtype in [torch.float16, torch.bfloat16, torch.float32]
        expected_shape: tuple[int, ...] = (self.shape_n, self.shape_k)
        if self.num_experts is not None and self.num_experts != 0:
            expected_shape = (self.num_experts,) + expected_shape
        assert tensor.shape == expected_shape

        assert self.torch_dtype is not None
        tensors = HummingWeightSchema.quant_tensor(tensor, self.weight_schema, self.torch_dtype)
        self.load_from_tensors(tensors)

    def load_from_tensors(self, tensors: dict[str, torch.Tensor], prefix: str = ""):
        tensors = self.filter_tensors(tensors, prefix)
        if isinstance(self.weight_schema, QuarkWeightSchema):
            tensors = {
                name: self.weight_schema.process_loaded_weight(tensor, name)
                for name, tensor in tensors.items()
            }
        self.load_state_dict(tensors, strict=False)

    def load_from_safetensors(self, name: str, prefix: str = ""):
        assert os.path.exists(name)
        import safetensors.torch

        if os.path.isfile(name):
            tensors = safetensors.torch.load_file(name)
            return self.load_from_tensors(tensors, prefix)

        filename = os.path.join(name, "model.safetensors")
        index_filename = os.path.join(name, "model.safetensors.index.json")
        if os.path.exists(filename):
            return self.load_from_safetensors(filename, prefix)

        assert os.path.exists(index_filename)
        with open(index_filename, "r") as f:
            index_data = json.load(f)
        loaded_filenames = set()
        for key, filename in index_data["weight_map"].items():
            filename = os.path.join(name, filename)
            if filename in loaded_filenames:
                continue
            if key.startswith(prefix):
                self.load_from_safetensors(filename, prefix)
                loaded_filenames.add(filename)

    @classmethod
    def from_safetensors(
        cls,
        name: str,
        prefix: str = "",
        pad_n_to_multiple: int = 1,
        pad_k_to_multiple: int = 1,
        torch_dtype: torch.dtype | None = None,
    ):
        assert os.path.isdir(name)
        import safetensors.torch

        config_filename = os.path.join(name, "config.json")
        with open(config_filename, "r") as f:
            config = json.load(f)
            if torch_dtype is None and config.get("torch_dtype", "") == "float16":
                torch_dtype = torch.float16

            assert "quantization_config" in config, "not a quantization model"
            config = config["quantization_config"]

        keys = ["ignored_layers", "ignore", "modules_to_not_convert"]
        for key in keys:
            ignore_layers = config.get(key, []) or []
            assert not any(x in prefix for x in ignore_layers), f"layer {prefix} is unquantized"

        layer_config = config.copy()
        dynamic_overrides = layer_config.get("dynamic")
        if isinstance(dynamic_overrides, dict):
            layer_config.pop("dynamic")
            for regex, override in dynamic_overrides.items():
                if regex.startswith("-:"):
                    assert not re.match(regex.removeprefix("-:"), prefix), f"layer {prefix} is unquantized"
                elif re.match(regex.removeprefix("+:"), prefix):
                    layer_config.update(override)
                    break

        input_layer_config = None
        uses_config_groups = config["quant_method"] == "compressed-tensors" or (
            config["quant_method"] == "modelopt" and "config_groups" in config
        )
        if uses_config_groups:
            target_group_config = None
            target_input_config = None
            for group_config in config["config_groups"].values():
                if "Linear" in group_config["targets"]:
                    target_group_config = group_config["weights"].copy()
                    if group_config.get("input_activations") is not None:
                        target_input_config = group_config["input_activations"].copy()
                    break
            assert target_group_config is not None, f"layer {prefix} is unquantized"
            target_group_config["quant_method"] = config["quant_method"]
            quant_format = group_config.get("format", config.get("format"))
            if quant_format is not None:
                target_group_config["format"] = quant_format
            if "quant_algo" in config:
                target_group_config["quant_algo"] = config["quant_algo"]
            layer_config = target_group_config
            if target_input_config is None and config["quant_method"] == "modelopt":
                target_input_config = target_group_config.copy()
            if target_input_config is not None:
                target_input_config["quant_method"] = config["quant_method"]
                if quant_format is not None:
                    target_input_config["format"] = quant_format
                if "quant_algo" in config:
                    target_input_config["quant_algo"] = config["quant_algo"]
                input_layer_config = target_input_config
        elif config["quant_method"] == "quark":
            global_config = config["global_quant_config"]
            if global_config.get("output_tensors") is not None or global_config.get("bias") is not None:
                raise ValueError("Quark output/bias quantization is not supported")
            quark_weight_config = parse_quark_tensor_config(global_config.get("weight"))
            if quark_weight_config is None:
                raise ValueError("Quark weight is unquantized")
            layer_config = quark_weight_config
            layer_config["pack_method"] = (config.get("export") or {}).get("pack_method", "reorder")
            input_layer_config = parse_quark_tensor_config(global_config.get("input_tensors"))
        elif config["quant_method"] in BaseInputSchema.INPUT_SCHEMA_MAP:
            input_layer_config = layer_config

        schema = BaseWeightSchema.from_config(layer_config)
        input_schema = None
        if input_layer_config is not None:
            input_schema = BaseInputSchema.from_config(input_layer_config)

        filename = os.path.join(name, "model.safetensors")
        index_filename = os.path.join(name, "model.safetensors.index.json")
        if os.path.exists(filename):
            tensors = safetensors.torch.load_file(filename)
            tensors = cls.filter_tensors(tensors, prefix)
        else:
            assert os.path.exists(index_filename)
            with open(index_filename, "r") as f:
                index_data = json.load(f)
            loaded_filenames = set()
            tensors = {}
            for key, filename in index_data["weight_map"].items():
                filename = os.path.join(name, filename)
                if filename in loaded_filenames:
                    continue
                if key.startswith(prefix):
                    tensors2 = safetensors.torch.load_file(filename)
                    tensors.update(cls.filter_tensors(tensors2, prefix))
                    loaded_filenames.add(filename)

        shape_n, shape_k, num_experts, has_bias = schema.infer_shape(tensors)

        layer = cls(
            shape_n=shape_n,
            shape_k=shape_k,
            weight_config=schema,
            input_config=input_schema,
            num_experts=num_experts or 0,
            pad_n_to_multiple=pad_n_to_multiple,
            pad_k_to_multiple=pad_k_to_multiple,
            has_bias=has_bias,
            torch_dtype=torch_dtype,
        )

        if config["quant_method"] == "quark":
            missing = set(dict(layer.named_parameters())) - tensors.keys()
            if missing:
                raise ValueError(f"Quark checkpoint is missing required tensors: {sorted(missing)}")
        layer.load_from_tensors(tensors)
        return layer

    def transform(self, allow_inplace: bool = False):
        assert self.torch_dtype is not None
        device = next((param.device for param in self.parameters() if param.is_cuda), None)
        input_schema = self.input_schema.to_humming_schema(self.torch_dtype)
        input_dtype = input_schema.a_dtype
        convert_symmetric_integer = input_dtype is None or input_dtype.is_floating_point_type
        convert_weight = not isinstance(self.weight_schema, HummingWeightSchema)
        convert_input = not isinstance(self.input_schema, HummingInputSchema)
        if convert_weight or convert_input:
            state_dict = self.state_dict()
            if convert_weight:
                self.weight_schema, weight_tensors = self.weight_schema.convert_humming(
                    tensors=state_dict,
                    shape_n_stacks=[self.shape_n],
                    shape_k_stacks=[self.shape_k],
                    param_dtype=self.torch_dtype,
                    num_experts=self.num_experts,
                    device=device,
                    convert_symmetric_integer=convert_symmetric_integer,
                    allow_inplace=allow_inplace,
                )
            else:
                weight_attrs = self.weight_schema.get_tensors_attrs(
                    shape_n=self.shape_n,
                    shape_k=self.shape_k,
                    param_dtype=self.torch_dtype,
                    num_experts=self.num_experts,
                    has_bias=self.has_bias,
                )
                weight_tensors = {name: state_dict[name] for name in weight_attrs}

            if convert_input:
                self.input_schema, input_tensors = self.input_schema.convert_humming(
                    tensors=state_dict,
                    shape_n_stacks=[self.shape_n],
                    shape_k_stacks=[self.shape_k],
                    param_dtype=self.torch_dtype,
                    num_experts=self.num_experts,
                    device=device,
                    allow_inplace=allow_inplace,
                )
            else:
                input_attrs = self.input_schema.get_tensors_attrs(
                    shape_k=self.shape_k,
                    param_dtype=self.torch_dtype,
                    num_experts=self.num_experts,
                )
                input_tensors = {name: state_dict[name] for name in input_attrs}

            assert not (weight_tensors.keys() & input_tensors.keys())
            tensors = weight_tensors | input_tensors

            for name, _ in list(self.named_parameters()):
                delattr(self, name)

            for name, tensor in tensors.items():
                param = torch.nn.Parameter(tensor, requires_grad=False)
                setattr(self, name, param)

        assert isinstance(self.input_schema, HummingInputSchema)
        assert isinstance(self.weight_schema, HummingWeightSchema)
        if convert_symmetric_integer:
            self.weight_schema, weight_tensors = self.weight_schema.convert_symmetric_integer_weight(
                self.state_dict(), allow_inplace=allow_inplace
            )
            for name in ("weight", "zero_point"):
                if name in weight_tensors:
                    setattr(self, name, torch.nn.Parameter(weight_tensors[name], requires_grad=False))
        tensors = {
            name: tensor
            for name in ["weight", "weight_scale", "zero_point", "bias", "weight_scale_2"]
            if (tensor := getattr(self, name, None)) is not None
        }
        self.humming_config = prepare_layer_config(
            shape_n=self.shape_n,
            shape_k=self.shape_k,
            weight_schema=self.weight_schema,
            input_schema=self.input_schema,
            num_experts=self.num_experts,
            pad_n_to_multiple=self.pad_n_to_multiple,
            pad_k_to_multiple=self.pad_k_to_multiple,
            torch_dtype=self.torch_dtype,
            has_bias=self.has_bias,
            device=device,
            tensors=tensors,
            allow_inplace=allow_inplace,
        )
        self._humming_metas = {}

        self.humming_config, tensors = prepare_fp16_e8m0_scale(self.humming_config, tensors)
        tensors = transform_humming_tensors(self.humming_config, tensors, allow_inplace=allow_inplace)
        for name, tensor in tensors.items():
            setattr(self, name, torch.nn.Parameter(tensor, requires_grad=False))

    def forward(
        self,
        inputs: torch.Tensor,
        outputs: torch.Tensor | None = None,
        input_scale: torch.Tensor | None = None,
        input_scale_2: torch.Tensor | None = None,
        sorted_ids: torch.Tensor | None = None,
        expert_ids: torch.Tensor | None = None,
        num_tokens_padded: torch.Tensor | None = None,
        expert_layout: torch.Tensor | None = None,
        top_k: int = 1,
        valid_shape_m: int = 0,
        compute_config: dict | str | None = None,
        tuning_config: dict | list | str | None = None,
        hadamard_block_size: int | None = None,
        use_pdl: bool | None = None,
    ) -> torch.Tensor:
        assert self.humming_config is not None, "call transform() before forward()"
        if input_scale is None:
            input_scale = _get_optional_module_attr(self, "input_scale")
        if input_scale_2 is None:
            input_scale_2 = _get_optional_module_attr(self, "input_scale_2")
        return humming_forward(
            self.humming_config,
            inputs=inputs,
            weight=self.weight,
            weight_scale=_get_optional_module_attr(self, "weight_scale"),
            zero_point=_get_optional_module_attr(self, "zero_point"),
            bias=_get_optional_module_attr(self, "bias"),
            weight_scale_2=_get_optional_module_attr(self, "weight_scale_2"),
            outputs=outputs,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_tokens_padded,
            expert_layout=expert_layout,
            locks=self.locks,
            top_k=top_k,
            valid_shape_m=valid_shape_m,
            compute_config=compute_config,
            tuning_config=tuning_config,
            hadamard_block_size=hadamard_block_size,
            use_pdl=use_pdl,
        )
