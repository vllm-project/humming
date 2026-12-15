import dataclasses
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, ClassVar

import cuda.bindings.driver as cbd
import torch

from humming import dtypes
from humming.device import current_device
from humming.jit.compiler import NVCCCompiler, NVRTCCompiler
from humming.utils.cpu import get_parallel_build_workers
from humming.utils.cubin import get_cubin_kernel_names


@dataclasses.dataclass(kw_only=True)
class KernelRuntime:
    disable_fast_math: ClassVar[bool] = False
    _instances: ClassVar[dict[tuple[Any, ...], "KernelRuntime"]] = {}
    _instances_lock: ClassVar[threading.Lock] = threading.Lock()

    def __new__(cls, *args, **kwargs):
        def get_value(value):
            if isinstance(value, dtypes.DataType):
                return str(value)
            if isinstance(value, list):
                value = tuple(value)
            return value

        args_items = tuple(get_value(x) for x in args)
        kwargs_items = tuple((key, get_value(kwargs[key])) for key in sorted(kwargs.keys()))
        signature = (cls.__name__, current_device.index, args_items + kwargs_items)

        with cls._instances_lock:
            existing = cls._instances.get(signature)
            if existing is not None and existing.inited:
                return existing
            instance = super().__new__(cls)
            instance.inited = False
            instance._instance_signature = signature
            instance._context_kernels = {}
            instance._kernel_load_lock = threading.Lock()
            return instance

    def __post_init__(self):
        if self.inited:
            return
        self.init_sm_version()
        self.init_kernel()
        self.inited = True
        if not hasattr(self, "_vars"):
            self._vars = vars(self)
        else:
            for key, value in self._vars.items():
                setattr(self, key, value)
        signature = getattr(self, "_instance_signature", None)
        if signature is not None:
            with type(self)._instances_lock:
                type(self)._instances.setdefault(signature, self)

    def init_kernel(self):
        raise NotImplementedError

    def init_sm_version(self):
        self.sm_version = current_device.sm_version
        self.sm_version_str = str(self.sm_version)
        if self.sm_version >= 90:
            self.sm_version_str += "a"

    @staticmethod
    def _get_compiler():
        compiler = os.environ.get("HUMMING_COMPILER", "").lower()
        if compiler == "nvcc":
            return NVCCCompiler
        elif compiler == "nvrtc":
            return NVRTCCompiler
        elif current_device.is_ppu:
            return NVCCCompiler
        else:
            try:
                from cuda.bindings import nvrtc  # noqa

                return NVRTCCompiler
            except Exception:
                return NVCCCompiler

    @staticmethod
    def current_context():
        result, context = cbd.cuCtxGetCurrent()
        assert result == 0, repr(result)
        return context

    def _ensure_cuda_context(self):
        context = self.current_context()
        if context == cbd.CUcontext():
            torch.cuda.set_device(torch.cuda.current_device())
            context = self.current_context()
        return context

    def prepare(self):
        compiler_cls = self._get_compiler()
        kernel_expr = getattr(self, "kernel_expr", None)
        kernel_filename = compiler_cls.compile(
            self.code,
            sm_version=self.sm_version_str,
            kernel_expr=kernel_expr,
            disable_fast_math=self.disable_fast_math,
            postprocess_cubin=self.postprocess_cubin,
        )
        self.kernel_filename = kernel_filename

    @classmethod
    def estimate_compile_cost(cls, kernel_args: dict) -> float:
        return 0.0

    @staticmethod
    def compile_many(kernel_specs, device=None):
        device = torch.cuda.current_device() if device is None else device

        def compile_kernel(spec):
            kernel_type, kernel_args = spec
            with torch.cuda.device(device):
                return kernel_type(**kernel_args)

        def get_compile_cost(spec) -> float:
            kernel_type, kernel_args = spec
            estimator = getattr(kernel_type, "estimate_compile_cost", None)
            return float(estimator(kernel_args)) if estimator is not None else 0.0

        kernel_specs = list(kernel_specs)
        workers = min(len(kernel_specs), get_parallel_build_workers()) if kernel_specs else 0
        parallel = workers > 1
        if parallel:
            # Schedule slower-compiling kernels first (LPT) so heavy compiles
            # start immediately while fast kernels backfill the tail.
            order = sorted(
                range(len(kernel_specs)),
                key=lambda index: get_compile_cost(kernel_specs[index]),
                reverse=True,
            )
            ordered_specs = [kernel_specs[index] for index in order]
            with ThreadPoolExecutor(
                max_workers=workers,
            ) as executor:
                compiled = list(executor.map(compile_kernel, ordered_specs))
            kernels = [None] * len(kernel_specs)
            for index, kernel in zip(order, compiled, strict=True):
                kernels[index] = kernel
        else:
            kernels = [compile_kernel(spec) for spec in kernel_specs]
        return kernels

    def postprocess_cubin(self, cubin_path: str):
        pass

    def load_cubin(self):
        context = self._ensure_cuda_context()
        if context in self._context_kernels:
            return self._context_kernels[context][1]

        with self._kernel_load_lock:
            if context in self._context_kernels:
                return self._context_kernels[context][1]
            kernel_filename = self.kernel_filename
            result, module = cbd.cuModuleLoad(kernel_filename.encode())
            assert result == 0, repr(result)
            matched = [name for name in get_cubin_kernel_names(kernel_filename) if self.name in name]
            assert len(matched) == 1, (kernel_filename, self.name, matched)
            self.kernel_name = matched[0]
            result, func = cbd.cuModuleGetFunction(module, self.kernel_name.encode())
            assert result == 0, repr(result)
            self._context_kernels[context] = (module, func)
            return func

    def set_pdl_launch_attribute(self, config: cbd.CUlaunchConfig, enabled: bool) -> None:
        if not enabled or self.sm_version < 90:
            return
        attr = cbd.CUlaunchAttribute()
        attr.id = cbd.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        config.attrs = [attr]
        config.numAttrs = 1

    def __call__(self, *args, **kwargs):
        raise NotImplementedError
