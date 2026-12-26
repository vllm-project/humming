import ctypes
import dataclasses
import math
from typing import ClassVar

import cuda.bindings.driver as cbd
import jinja2
import torch

from humming.jit.runtime import KernelRuntime

CODE_TEMPLATE = jinja2.Template("""
#include <humming/kernel/process.cuh>

""")


@dataclasses.dataclass(kw_only=True)
class RepackWeightKernel(KernelRuntime):
    name: ClassVar[str] = "weight_repack_nk"
    weight_bits: int
    activation_bits: int
    is_weight_packed: bool
    should_preprocess_for_int2fp: bool = False
    should_preprocess_with_zp: bool = False
    use_fused_e8m0_scale: bool = False
    group_size_zp: int = 0
    use_packed_k_layout: bool = False
    use_native_dequant: bool = False

    def init_kernel(self):
        if self.should_preprocess_with_zp:
            assert self.should_preprocess_for_int2fp
        if self.use_packed_k_layout:
            assert self.weight_bits % 2 == 0, "use_packed_k_layout requires even-bit weight"

        should_transpose_mini_block = self.use_packed_k_layout and not self.use_fused_e8m0_scale

        self.code = CODE_TEMPLATE.render(
            weight_bits=self.weight_bits,
            activation_bits=self.activation_bits,
            is_weight_packed=int(self.is_weight_packed),
            should_preprocess_for_int2fp=int(self.should_preprocess_for_int2fp),
            should_preprocess_with_zp=int(self.should_preprocess_with_zp),
            group_size_zp=self.group_size_zp,
        )
        self.kernel_expr = (
            f"weight_repack_nk<\n"
            f"    {self.weight_bits},\n"
            f"    {self.activation_bits},\n"
            f"    {int(self.is_weight_packed)},\n"
            f"    {int(self.should_preprocess_for_int2fp)},\n"
            f"    {int(self.should_preprocess_with_zp)},\n"
            f"    {int(should_transpose_mini_block)},\n"
            f"    {self.group_size_zp},\n"
            f"    {int(self.use_packed_k_layout)},\n"
            f"    {int(self.use_native_dequant)}>"
        )
        self.arg_types = (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        )
        self.prepare()

    def __call__(
        self,
        inputs: torch.Tensor,
        outputs: torch.Tensor,
        zero_point: torch.Tensor | None,
        padded_shape_n: int | None = None,
        padded_shape_k: int | None = None,
        interleave_mode: int = 3,
    ):
        func = self.load_cubin()
        num_experts = 1 if inputs.ndim == 2 else inputs.size(0)
        shape_n = inputs.size(-2)
        shape_k = inputs.size(-1)
        if self.is_weight_packed:
            assert shape_k * 32 % self.weight_bits == 0
            shape_k = shape_k * 32 // self.weight_bits

        out_shape_n = shape_n if padded_shape_n is None else padded_shape_n
        out_shape_k = shape_k if padded_shape_k is None else padded_shape_k
        assert out_shape_n >= shape_n and out_shape_n % 64 == 0
        assert out_shape_k >= shape_k and out_shape_k % (512 // self.activation_bits) == 0

        device = inputs.device

        config = cbd.CUlaunchConfig()
        config.gridDimX = math.ceil(out_shape_n / 64)
        config.gridDimY = math.ceil(out_shape_k / 64)
        config.gridDimZ = num_experts
        config.blockDimX = 32
        config.blockDimY = 1
        config.blockDimZ = 1
        config.hStream = torch.cuda.current_stream(device).cuda_stream

        arg_values = (
            inputs.data_ptr(),
            outputs.data_ptr(),
            0 if zero_point is None else zero_point.data_ptr(),
            shape_n,
            shape_k,
            out_shape_n,
            out_shape_k,
            interleave_mode,
        )

        cbd.cuLaunchKernelEx(config, func, (arg_values, self.arg_types), 0)
