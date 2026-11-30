import ctypes
import functools
import glob
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

from filelock import FileLock

import humming.utils.jit as jit_utils
from humming.device import current_device
from humming.utils.cuda import filter_cuda_paths
from humming.utils.nvrtc import get_nvrtc_library_path, may_build_nvrtc_compile_binary

_CUH_MTIME_TTL_SECONDS = 1.0
_CUH_MTIME_LOCK = threading.Lock()
_CUH_MTIME_CACHE: tuple[str, float, str] | None = None
_FILE_HASH_LOCK = threading.Lock()
_FILE_HASH_CACHE: dict[str, tuple[int, int, str]] = {}


def _get_cached_file_hash(path: Path) -> str:
    path_str = str(path)
    stat_result = os.stat(path_str)
    with _FILE_HASH_LOCK:
        cached = _FILE_HASH_CACHE.get(path_str)
        if cached is not None and cached[0] == stat_result.st_mtime_ns and cached[1] == stat_result.st_size:
            return cached[2]
    digest = jit_utils.hash_path_content(path_str, releative=True, text_only=True)
    with _FILE_HASH_LOCK:
        _FILE_HASH_CACHE[path_str] = (stat_result.st_mtime_ns, stat_result.st_size, digest)
    return digest


class Compiler:
    @staticmethod
    def debug_kernel_flags():
        enabled = os.environ.get("HUMMING_DEBUG_KERNEL", "0").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        flags = [f"-DHUMMING_DEBUG_KERNEL={int(enabled)}"]
        if enabled:
            timeout_clocks = current_device.sm_clock_khz * 1000 * 10
            flags.append(f"-DHUMMING_DEBUG_KERNEL_TIMEOUT_CLOCKS={timeout_clocks}")
            flags.append("-lineinfo")
        return flags

    @classmethod
    def signature(self):
        raise NotImplementedError

    @staticmethod
    def humming_include_dir():
        dirname = os.path.dirname(__file__)
        dirname = os.path.abspath(dirname + "/../include/")
        return dirname

    @staticmethod
    def include_dirs():
        return [Compiler.humming_include_dir()]

    @staticmethod
    def cuh_last_update_time():
        global _CUH_MTIME_CACHE
        dirname = Compiler.humming_include_dir()
        now = time.monotonic()
        with _CUH_MTIME_LOCK:
            if (
                _CUH_MTIME_CACHE is not None
                and _CUH_MTIME_CACHE[0] == dirname
                and now - _CUH_MTIME_CACHE[1] < _CUH_MTIME_TTL_SECONDS
            ):
                return _CUH_MTIME_CACHE[2]
        data = {}
        for filename in sorted(glob.glob(f"{dirname}/**/*.cuh", recursive=True)):
            data[filename] = os.stat(filename).st_mtime
        snapshot = json.dumps(data, ensure_ascii=False)
        with _CUH_MTIME_LOCK:
            _CUH_MTIME_CACHE = (dirname, now, snapshot)
        return snapshot

    @classmethod
    def compile(
        cls,
        code,
        sm_version,
        kernel_expr,
        disable_fast_math=False,
        postprocess_cubin: Callable | None = None,
    ):
        flags = cls.get_flags(sm_version, disable_fast_math)
        signature = f"{cls.__name__}$${cls.signature()}$${flags}$${kernel_expr}$${code}"
        signature += "$$" + Compiler.cuh_last_update_time()
        if postprocess_cubin is not None:
            patcher = Path(__file__).parents[1] / "csrc/patch_cubin.cpp"
            signature += "$$" + _get_cached_file_hash(patcher)
        hash_hex = jit_utils.hash_to_hex(signature)

        cache_dirname = Path(os.path.join(jit_utils.get_humming_cache_dir(), hash_hex))
        cache_filename = cache_dirname / "kernel.cubin"
        # Atomic os.replace publishes kernel.cubin only after compilation and
        # postprocessing succeed, so warm hits can skip directory creation and locking.
        if cache_filename.exists():
            return cache_filename.as_posix()

        cache_dirname.mkdir(exist_ok=True, parents=True)
        lock_filename = jit_utils.get_humming_lock_filename(hash_hex)
        with FileLock(lock_filename):
            if cache_filename.exists():
                return cache_filename.as_posix()

            cache_dirname.mkdir(exist_ok=True, parents=True)
            source_path = os.path.join(cache_dirname, "kernel.cu")
            with open(cache_dirname / "kernel.cu", "w") as f:
                f.write(code)
            with open(cache_dirname / "signature.txt", "w") as f:
                f.write(signature)

            compile_res = cls._compile(source_path, cache_dirname, sm_version, kernel_expr, flags)
            returncode, stdout, stderr = compile_res

            if returncode == 0 and postprocess_cubin is not None:
                filename = cache_dirname / "kernel_tmp.cubin"
                postprocess_cubin(filename.as_posix())

            with open(cache_dirname / "stdout.log", "w") as f:
                f.write(stdout)
            with open(cache_dirname / "stderr.log", "w") as f:
                f.write(stderr)

            if returncode != 0:
                print(stderr, flush=True)
                (cache_dirname / "kernel_tmp.cubin").unlink(missing_ok=True)
                raise RuntimeError(
                    f"{cls.__name__} failed with exit code {returncode}; "
                    f"source and compiler logs: {cache_dirname}"
                )

            os.replace(cache_dirname / "kernel_tmp.cubin", cache_filename)
            return cache_filename.as_posix()

    @classmethod
    def get_flags(cls, sm_version, disable_fast_math=False):
        raise NotImplementedError

    @classmethod
    def _compile(cls, source_path, cache_dirname, sm_version, kernel_expr):
        raise NotImplementedError


class NVRTCCompiler(Compiler):
    _STD_HEADER_SHIMS: dict[str, str] = {
        "climits": "#include <cuda/std/climits>",
        "cfloat": "#include <cuda/std/cfloat>",
        "cstddef": """
            #include <cuda/std/cstddef>
            using namespace cuda::std;
        """,
        "cstdint": """
            #include <cuda/std/cstdint>
            #include <cuda/std/type_traits>
            using namespace cuda::std;
            namespace std {
            using cuda::std::is_same;
            using cuda::std::conditional_t;
            using cuda::std::conditional;
            using cuda::std::enable_if;
            using cuda::std::enable_if_t;
            }
        """,
        "type_traits": """
            #include <cuda/std/type_traits>
            namespace std {
            using cuda::std::is_same;
            using cuda::std::conditional_t;
            using cuda::std::conditional;
            using cuda::std::enable_if;
            using cuda::std::enable_if_t;
            }
        """,
        "cuda.h": """
            #pragma once
            #include <cuda/std/cstdint>
            using namespace cuda::std;
            typedef uint64_t cuuint64_t;
            #define CU_TENSOR_MAP_NUM_QWORDS 16
            typedef struct CUtensorMap_st {
                alignas(64) cuuint64_t opaque[CU_TENSOR_MAP_NUM_QWORDS];
            } CUtensorMap;
        """,
    }

    @classmethod
    def _get_std_header_shims(cls):
        names = []
        sources = []

        for header, content in cls._STD_HEADER_SHIMS.items():
            names.append(header.encode())
            sources.append(content.encode())
        return names, sources

    @classmethod
    @functools.lru_cache(maxsize=1)
    def _get_version(cls):
        # The subprocess uses the toolkit library, which can differ from the
        # library selected by cuda-python's bindings.
        library = ctypes.CDLL(get_nvrtc_library_path())
        major, minor = ctypes.c_int(), ctypes.c_int()
        version = library.nvrtcVersion
        version.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        version.restype = ctypes.c_int
        if version(ctypes.byref(major), ctypes.byref(minor)) != 0:
            raise RuntimeError("Could not query the NVRTC compiler version")
        return major.value, minor.value

    @classmethod
    def signature(cls):
        major, minor = cls._get_version()
        return f"nvrtc+{major}.{minor}"

    @classmethod
    def get_flags(cls, sm_version, disable_fast_math=False):
        flags = [
            f"--gpu-architecture=sm_{sm_version}",
            "-std=c++17",
            *cls.debug_kernel_flags(),
            "--use_fast_math",
            "--dopt=on",
            "-extra-device-vectorization",
            "--ptxas-options=-O3",
            "--ptxas-options=--register-usage-level=10",
            "--diag-suppress=39,161,174,177,940,1444",
            "-default-device",
            # libcu++ uses 16 under NVRTC but 10 under nvcc; the larger limit adds
            # ~0.4 s of type_list.h preprocessing to every kernel.
            "-D_CCCL_META_UNROLL_LIMIT=10",
        ]
        if cls._get_version() >= (12, 9):
            # Humming caches CUBINs; avoid driver initialization for NVRTC's cache in each subprocess.
            flags.append("-no-cache")
        for d in cls._get_include_dirs():
            flags.append(f"-I{d}")
        if disable_fast_math:
            flags.remove("--use_fast_math")

        if current_device.is_ppu:
            flags.append("-DUSE_PPU=1")

        return flags

    @classmethod
    def _get_include_dirs(cls):
        env = filter_cuda_paths(required_headers=["cuda_runtime.h"])
        return list(cls.include_dirs()) + list(env["include_paths"])

    @classmethod
    def _compile(cls, source_path, cache_dirname, sm_version, kernel_expr, flags):
        binary_path = may_build_nvrtc_compile_binary()

        shims_dir = Path(cache_dirname) / "shims"
        shims_dir.mkdir(exist_ok=True)
        header_args = []
        for header, content in cls._STD_HEADER_SHIMS.items():
            shim_file = shims_dir / header
            with open(shim_file, "w") as f:
                f.write(content)
            header_args += ["--header", f"{header}={shim_file.as_posix()}"]

        target_path = (Path(cache_dirname) / "kernel_tmp.cubin").as_posix()
        cmd = [
            binary_path,
            "--nvrtc-path",
            get_nvrtc_library_path(),
            "--input",
            source_path,
            "--output",
            target_path,
            *header_args,
        ]
        if kernel_expr:
            name_expr = " ".join(kernel_expr.split())
            cmd += ["--name-expression", name_expr]
        cmd += ["--", *flags]

        with open(Path(cache_dirname) / "cmdline.json", "w") as f:
            json.dump(cmd, f, ensure_ascii=False)

        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return result.returncode, result.stdout, result.stderr


class NVCCCompiler(Compiler):
    @classmethod
    def _get_env(cls):
        return filter_cuda_paths(required_binaries=["nvcc"])

    @classmethod
    def signature(cls):
        nvcc_path = cls._get_env()["binaries"]["nvcc"]
        nvcc_version = jit_utils.get_cuda_nvcc_version(nvcc_path)
        return "nvcc+" + nvcc_version

    @classmethod
    def get_flags(cls, sm_version, disable_fast_math=False):
        cxx_flags = [
            "-fPIC",
            "-O3",
            "-Wno-deprecated-declarations",
            "-Wno-abi",
            "-fopenmp",
            "-lgomp",
        ]
        if jit_utils.IS_WINDOWS:
            cxx_flags = ["/O2"]

        flags = [
            "-std=c++17",
            *cls.debug_kernel_flags(),
            "--ptxas-options=--register-usage-level=10",
            "--use_fast_math",
            "--diag-suppress=39,161,174,177,940,1444",
            *[f"-I{d}" for d in cls.include_dirs()],
            f"-gencode=arch=compute_{sm_version},code=sm_{sm_version}",
            "-cubin",
            "-O3",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            f"--compiler-options={','.join(cxx_flags)}",
        ]
        if disable_fast_math:
            flags.remove("--use_fast_math")

        if current_device.is_ppu:
            flags.append("-DUSE_PPU=1")
            # The PPU mbarrier yield analysis can loop indefinitely on dynamic
            # barrier addresses in synchronous-load pipelines.
            flags.extend(["-mllvm", "-ppu-mbar-yield-analysis=false"])

        return flags

    @classmethod
    def _compile(cls, source_path, cache_dirname, sm_version, kernel_expr, flags):
        if kernel_expr:
            with open(source_path, "a") as f:
                f.write(f"\nauto ptr = reinterpret_cast<void*>(&{kernel_expr});\n")

        nvcc_path = cls._get_env()["binaries"]["nvcc"]
        target_path = (cache_dirname / "kernel_tmp.cubin").as_posix()

        cmd = [nvcc_path, source_path, "-o", target_path] + flags
        with open(cache_dirname / "cmdline.json", "w") as f:
            json.dump(cmd, f, ensure_ascii=False)

        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return result.returncode, result.stdout, result.stderr
