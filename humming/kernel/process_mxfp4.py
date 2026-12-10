import ctypes
import dataclasses
import math
from typing import ClassVar

import cuda.bindings.driver as cbd
import torch

from humming.jit.runtime import KernelRuntime

CODE_TEMPLATE = """
#include <humming/kernel/process_mxfp4.cuh>
"""


@dataclasses.dataclass(kw_only=True)
class ProcessMxfp4W4A8Kernel(KernelRuntime):
    disable_fast_math: ClassVar[bool] = True
    name: ClassVar[str] = "process_mxfp4_w4a8"

    def init_kernel(self):
        self.code = CODE_TEMPLATE
        self.kernel_expr = "process_mxfp4_w4a8"
        self.arg_types = (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
        )
        self.prepare()

    def __call__(
        self,
        inputs: torch.Tensor,
        outputs: torch.Tensor,
        delta_scale_offsets: torch.Tensor,
    ):
        assert inputs.dtype == torch.int32
        assert outputs.dtype == torch.int32
        assert delta_scale_offsets.dtype == torch.uint8
        assert inputs.nelement() == outputs.nelement()
        assert inputs.nelement() % 4 == 0
        num_groups = inputs.nelement() // 4
        assert delta_scale_offsets.nelement() > 0
        assert num_groups % delta_scale_offsets.nelement() == 0
        repeat_count = num_groups // delta_scale_offsets.nelement()
        assert repeat_count > 0 and (repeat_count & (repeat_count - 1)) == 0
        repeat_shift = repeat_count.bit_length() - 1

        func = self.load_cubin()
        device = inputs.device
        config = cbd.CUlaunchConfig()
        config.gridDimX = math.ceil(num_groups / 128)
        config.gridDimY = 1
        config.gridDimZ = 1
        config.blockDimX = 128
        config.blockDimY = 1
        config.blockDimZ = 1
        config.hStream = torch.cuda.current_stream(device).cuda_stream

        arg_values = (
            inputs.data_ptr(),
            outputs.data_ptr(),
            delta_scale_offsets.data_ptr(),
            num_groups,
            repeat_shift,
        )

        cbd.cuLaunchKernelEx(config, func, (arg_values, self.arg_types), 0)
        return outputs
