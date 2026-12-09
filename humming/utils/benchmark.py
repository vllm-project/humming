"""Lightweight synchronous C++ CUPTI kernel timing profiler."""

from __future__ import annotations

import glob
import importlib.util
import os
import subprocess
import sys
import sysconfig
from pathlib import Path
from types import ModuleType

import torch
from filelock import FileLock

import humming.utils.jit as jit_utils
from humming.utils.cuda import find_all_cuda_paths, get_cuda_arch_directory_names

_extension: ModuleType | None = None
_cached_cupti_lib_path: str | None = None


def _select_cupti_library(lib_dir: str, target_major: int | None) -> str | None:
    if not os.path.isdir(lib_dir):
        return None
    if jit_utils.IS_WINDOWS:
        dlls = sorted(glob.glob(os.path.join(lib_dir, "cupti64_*.dll")))
        return dlls[-1] if dlls else None
    if target_major is not None:
        major_path = os.path.join(lib_dir, f"libcupti.so.{target_major}")
        if os.path.isfile(major_path):
            return major_path
    unversioned = os.path.join(lib_dir, "libcupti.so")
    if os.path.isfile(unversioned):
        return unversioned
    versioned = sorted(glob.glob(os.path.join(lib_dir, "libcupti.so.*")))
    return versioned[-1] if versioned else None


def find_cupti_library_path() -> str:
    """Locate libcupti.so / cupti64_*.dll matching the active CUDA major version."""
    global _cached_cupti_lib_path
    if _cached_cupti_lib_path is not None:
        return _cached_cupti_lib_path

    target_major: int | None = None
    if torch.version.cuda is not None:
        major_str = torch.version.cuda.split(".", 1)[0]
        if major_str.isdigit():
            target_major = int(major_str)

    envs = list(find_all_cuda_paths())
    matching_major = [env for env in envs if target_major is None or env["major"] == target_major]
    matching_major.sort(key=lambda env: (env["minor"] is None, -(env["minor"] or 0)))

    for env in matching_major:
        root = env["path"]
        if jit_utils.IS_WINDOWS:
            arch_names = get_cuda_arch_directory_names()
            lib_candidates = [
                os.path.join(root, "extras", "CUPTI", "lib64"),
                *[os.path.join(root, "bin", arch) for arch in arch_names],
                os.path.join(root, "bin"),
                *[
                    directory
                    for arch in arch_names
                    for directory in sorted(glob.glob(os.path.join(root, "*", "bin", arch)))
                ],
                *sorted(glob.glob(os.path.join(root, "*", "bin"))),
            ]
        else:
            lib_candidates = [
                os.path.join(root, "extras", "CUPTI", "lib64"),
                os.path.join(root, "lib64"),
                os.path.join(root, "lib"),
                *sorted(glob.glob(os.path.join(root, "*", "lib64"))),
                *sorted(glob.glob(os.path.join(root, "*", "lib"))),
            ]
        for directory in lib_candidates:
            lib_path = _select_cupti_library(directory, target_major)
            if lib_path is not None:
                _cached_cupti_lib_path = lib_path
                return lib_path

    raise RuntimeError(
        "Could not locate CUPTI runtime library for CUDA "
        f"{torch.version.cuda or 'unknown'}; install CUDA CUPTI libraries"
    )


def build_cupti_profiler_extension(
    output_path: str | Path,
    compiler: str | None = None,
) -> str:
    source_path = Path(__file__).parents[1] / "csrc" / "cupti_profiler.cpp"
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    compiler = compiler or jit_utils.get_cpp_compiler()

    if jit_utils.IS_WINDOWS:
        return jit_utils.build_msvc_native(
            source_path,
            output_path,
            compiler,
            include_paths=[sysconfig.get_paths()["include"]],
            link_args=[str(Path(sys.base_prefix) / "libs" / "python3.lib")],
        )

    temporary_path = output_path.with_suffix(".tmp")
    command = [
        compiler,
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-shared",
        str(source_path),
        f"-I{sysconfig.get_paths()['include']}",
        "-ldl",
        "-o",
        str(temporary_path),
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to build the CUPTI profiler extension:\nCMD: {' '.join(command)}\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    os.replace(temporary_path, output_path)
    return output_path.as_posix()


def _load_cupti_profiler_extension(path: str | Path) -> ModuleType:
    module_name = "humming._cupti_profiler"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load CUPTI profiler extension from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def get_cupti_profiler_extension() -> ModuleType:
    global _extension
    if _extension is not None:
        return _extension

    source_path = Path(__file__).parents[1] / "csrc" / "cupti_profiler.cpp"
    extension_name = jit_utils.get_native_artifact_name("cupti_profiler")
    precompiled_path = jit_utils.get_precompiled_artifact_path(source_path, extension_name)
    if precompiled_path is not None:
        _extension = _load_cupti_profiler_extension(precompiled_path)
        return _extension

    signature = jit_utils.get_native_platform_signature()
    source_hash = jit_utils.hash_path_content(str(source_path), releative=True)
    build_hash = jit_utils.hash_to_hex(source_hash + signature)
    build_dir = Path(jit_utils.get_humming_cache_dir()) / "cupti_profiler" / build_hash
    extension_path = build_dir / extension_name
    build_dir.mkdir(parents=True, exist_ok=True)

    lock_path = jit_utils.get_humming_lock_filename("cupti_profiler_" + build_hash)
    with FileLock(lock_path):
        if not extension_path.is_file():
            build_cupti_profiler_extension(extension_path)
    _extension = _load_cupti_profiler_extension(extension_path)
    return _extension


class CuptiSession:
    """Synchronous C++ CUPTI kernel timing session.

    Disallows running inside CUDA graph capture or an active outer profiler.
    """

    def __init__(self) -> None:
        self._ext: ModuleType | None = None
        self._active = False

    def __enter__(self) -> CuptiSession:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("autotuning must run outside CUDA graph capture")
        if torch.autograd._profiler_enabled():
            raise RuntimeError("autotuning must run outside an active CUDA/torch profiler")

        lib_path = find_cupti_library_path()
        ext = get_cupti_profiler_extension()
        ext.start(lib_path)
        try:
            self._ext = ext
            self._active = True
            return self
        except BaseException:
            ext.stop()
            raise

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        if self._ext is not None and self._active:
            try:
                self._ext.stop()
            finally:
                self._active = False

    def push_tag(self, tag_id: int) -> None:
        assert self._ext is not None and self._active
        self._ext.push_tag(tag_id)

    def pop_tag(self) -> None:
        assert self._ext is not None and self._active
        self._ext.pop_tag()

    def flush(self) -> dict[int, float]:
        assert self._ext is not None and self._active
        return self._ext.flush()
