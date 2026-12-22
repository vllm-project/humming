"""Build native artifacts shipped in Humming wheels."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths

import humming.utils.jit as jit_utils
from humming.utils.benchmark import build_cupti_profiler_extension
from humming.utils.cubin import build_cubin_patcher
from humming.utils.cuda import get_cuda_library_path
from humming.utils.device import build_device_info_extension
from humming.utils.nvrtc import build_nvrtc_compile_binary

ROOT = Path(__file__).resolve().parents[1]
TARGET_TORCH_VERSION = "0x020B000000000000"


def _architecture() -> str:
    arch = jit_utils.get_native_arch()
    if arch is None:
        raise RuntimeError("Unsupported architecture")
    return arch


def _find_cuda_include() -> Path:
    candidates: list[Path] = []
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        if value := os.environ.get(variable):
            candidates.append(Path(value) / "include")
    candidates.extend(Path(entry) / "nvidia" / "cuda_runtime" / "include" for entry in sys.path if entry)
    candidates.extend(Path(entry) / "nvidia" / "cu13" / "include" for entry in sys.path if entry)
    for candidate in candidates:
        if (candidate / "cuda.h").is_file():
            return candidate.resolve()
    raise RuntimeError("CUDA headers were not found; install nvidia-cuda-runtime-cu12 or set CUDA_HOME")


def _torch_library(name: str) -> Path:
    library = Path(torch.__file__).resolve().parent / "lib" / name
    if not library.is_file():
        raise RuntimeError(f"{name} is required; build with a CUDA-enabled torch wheel")
    return library


def _run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def _build_cuda_stub(output_dir: Path) -> None:
    empty_source = output_dir / "empty.c"
    cuda_stub = output_dir / "libcuda.so"
    empty_source.write_text("void humming_cuda_stub(void) {}\n")
    _run(["cc", "-shared", str(empty_source), "-Wl,-soname,libcuda.so.1", "-o", str(cuda_stub)])


def build_launcher(output: Path, compiler: str, cuda_library_dir: Path) -> None:
    cuda_include = _find_cuda_include()
    if jit_utils.IS_WINDOWS:
        jit_utils.build_msvc_native(
            ROOT / "humming/csrc/launcher/launcher.cpp",
            output,
            compiler,
            include_paths=[*include_paths(), str(cuda_include)],
            defines=["USE_TORCH_STABLE_API=1", f"TORCH_TARGET_VERSION={TARGET_TORCH_VERSION}"],
            link_args=[
                str(cuda_library_dir / "cuda.lib"),
                str(_torch_library("torch_cpu.lib")),
                str(_torch_library("torch_cuda.lib")),
                "delayimp.lib",
                "/DELAYLOAD:nvcuda.dll",
            ],
        )
        return
    torch_cpu = _torch_library("libtorch_cpu.so")
    torch_cuda = _torch_library("libtorch_cuda.so")

    command = [
        compiler,
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-shared",
        "-DUSE_TORCH_STABLE_API=1",
        f"-DTORCH_TARGET_VERSION={TARGET_TORCH_VERSION}",
        str(ROOT / "humming/csrc/launcher/launcher.cpp"),
        "-o",
        str(output),
    ]
    command.extend(f"-I{path}" for path in include_paths())
    command.extend((f"-I{cuda_include}", f"-L{cuda_library_dir}"))
    command.extend(
        (
            "-Wl,--no-as-needed",
            "-lcuda",
            str(torch_cpu),
            str(torch_cuda),
            "-Wl,-rpath,$ORIGIN/../../../torch/lib",
            "-Wl,--as-needed",
        )
    )
    _run(command)

    print(f"Built {output} for {_architecture()} with torch {torch.__version__}")


def build_native(output_dir: str | Path | None = None) -> Path:
    compiler = jit_utils.get_cpp_compiler()
    native_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else ROOT / "humming" / "_native" / _architecture()
    )
    native_dir.mkdir(parents=True, exist_ok=True)
    launcher_name = jit_utils.get_native_artifact_name("launcher")
    device_info_name = jit_utils.get_native_artifact_name("device_info")
    cupti_profiler_name = jit_utils.get_native_artifact_name("cupti_profiler")
    cubin_patcher_name = jit_utils.get_native_artifact_name("cubin_patcher")
    nvrtc_compile_name = jit_utils.get_native_artifact_name("nvrtc_compile")
    with tempfile.TemporaryDirectory(prefix="humming-link-") as temporary_dir:
        if jit_utils.IS_WINDOWS:
            cuda_library_dir = get_cuda_library_path("cuda.lib").parent
        else:
            cuda_library_dir = Path(temporary_dir)
            _build_cuda_stub(cuda_library_dir)
        build_launcher(native_dir / launcher_name, compiler, cuda_library_dir)
        build_device_info_extension(native_dir / device_info_name, compiler, cuda_library_dir)
    build_cupti_profiler_extension(native_dir / cupti_profiler_name, compiler=compiler)
    build_cubin_patcher(native_dir / cubin_patcher_name, compiler=compiler)
    build_nvrtc_compile_binary(native_dir / nvrtc_compile_name, compiler=compiler)
    jit_utils.write_precompiled_artifact_manifest(
        native_dir,
        {
            launcher_name: ROOT / "humming/csrc/launcher",
            cubin_patcher_name: ROOT / "humming/csrc/patch_cubin.cpp",
            nvrtc_compile_name: ROOT / "humming/csrc/nvrtc_compile.cpp",
            device_info_name: ROOT / "humming/csrc/device_info.cpp",
            cupti_profiler_name: ROOT / "humming/csrc/cupti_profiler.cpp",
        },
    )
    return native_dir
