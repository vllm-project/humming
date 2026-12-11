import ctypes
import dataclasses
from typing import ClassVar

import cuda.bindings.driver as cbd
import jinja2
import torch

from humming.jit.runtime import KernelRuntime

CODE_TEMPLATE = jinja2.Template("""
#include <humming/kernel/gathered_prep.cuh>

""")

# Rows per expert batch at which each CTA reads only its own share of the rows.
COOP_MIN_ROWS = 128
ROW_SPLIT = 8


@dataclasses.dataclass(kw_only=True)
class GatheredPrepKernel(KernelRuntime):
    name: ClassVar[str] = "gathered_prep_kernel"
    shape_k: int
    coop: bool

    def init_kernel(self):
        self.code = CODE_TEMPLATE.render()
        coop = "true" if self.coop else "false"
        self.kernel_expr = f"gathered_prep_kernel<{self.shape_k}, {coop}>"
        self.arg_types = (ctypes.c_void_p,) * 2 + (ctypes.c_int32,) + (ctypes.c_void_p,) * 4
        self.arg_types += (ctypes.c_int32,)
        self.prepare()

    def __call__(self, inputs, offsets, block_k, rows, counts, compact, workspace, use_pdl):
        func = self.load_cubin()
        num_experts = offsets.numel() - 1
        config = cbd.CUlaunchConfig()
        config.gridDimX, config.gridDimY, config.gridDimZ = num_experts, ROW_SPLIT, 1
        config.blockDimX, config.blockDimY, config.blockDimZ = self.shape_k // 16, 1, 1
        config.hStream = torch.cuda.current_stream(inputs.device).cuda_stream
        self.set_pdl_launch_attribute(config, use_pdl)
        arg_values = (
            inputs.data_ptr(),
            offsets.data_ptr(),
            block_k,
            rows.data_ptr(),
            counts.data_ptr(),
            compact.data_ptr(),
            workspace.data_ptr(),
            num_experts,
        )
        cbd.cuLaunchKernelEx(config, func, (arg_values, self.arg_types), 0)
