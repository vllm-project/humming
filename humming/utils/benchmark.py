"""Lightweight synchronous C++ CUPTI kernel timing profiler."""

from __future__ import annotations

import glob
import importlib.util
import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path
from types import ModuleType

import torch
from filelock import FileLock

import humming.utils.jit as jit_utils
from humming.utils.cuda import find_all_cuda_paths

_extension: ModuleType | None = None
_cached_cupti_env: tuple[list[str], str] | None = None


def _select_cupti_library(lib_dir: str, target_major: int | None) -> str | None:
    if not os.path.isdir(lib_dir):
        return None
    if target_major is not None:
        major_path = os.path.join(lib_dir, f"libcupti.so.{target_major}")
        if os.path.isfile(major_path):
            return major_path
    unversioned = os.path.join(lib_dir, "libcupti.so")
    if os.path.isfile(unversioned):
        return unversioned
    versioned = sorted(glob.glob(os.path.join(lib_dir, "libcupti.so.*")))
    return versioned[-1] if versioned else None


def _find_cupti_in_root(
    root: str, extra_includes: list[str], target_major: int | None
) -> tuple[list[str], str] | None:
    include_candidates = [
        os.path.join(root, "extras", "CUPTI", "include"),
        *extra_includes,
        os.path.join(root, "include"),
    ]
    cupti_include_dir = next(
        (path for path in include_candidates if os.path.isfile(os.path.join(path, "cupti.h"))),
        None,
    )
    if cupti_include_dir is None:
        return None

    lib_candidates = [
        os.path.join(root, "extras", "CUPTI", "lib64"),
        os.path.join(root, "lib64"),
        os.path.join(root, "lib"),
        *sorted(glob.glob(os.path.join(root, "*", "lib64"))),
        *sorted(glob.glob(os.path.join(root, "*", "lib"))),
    ]
    lib_path = next(
        (found for directory in lib_candidates if (found := _select_cupti_library(directory, target_major))),
        None,
    )
    if lib_path is None:
        return None

    include_paths = [cupti_include_dir]
    for path in extra_includes:
        if path not in include_paths:
            include_paths.append(path)
    return include_paths, lib_path


def find_cupti_paths() -> tuple[list[str], str]:
    """Locate matching (include_paths, libcupti_path) for the active CUDA major version."""
    global _cached_cupti_env
    if _cached_cupti_env is not None:
        return _cached_cupti_env

    target_major: int | None = None
    if torch.version.cuda is not None:
        major_str = torch.version.cuda.split(".", 1)[0]
        if major_str.isdigit():
            target_major = int(major_str)

    envs = list(find_all_cuda_paths())
    matching_major = [env for env in envs if target_major is None or env["major"] == target_major]
    matching_major.sort(key=lambda env: (env["minor"] is None, -(env["minor"] or 0)))

    for env in matching_major:
        found = _find_cupti_in_root(env["path"], list(env["include_paths"]), target_major)
        if found is not None:
            include_paths, lib_path = found
            for other_env in matching_major:
                for extra_inc in other_env["include_paths"]:
                    if extra_inc not in include_paths:
                        include_paths.append(extra_inc)
            _cached_cupti_env = (include_paths, lib_path)
            return _cached_cupti_env

    raise RuntimeError(
        "Could not locate matching cupti.h and libcupti.so for CUDA "
        f"{torch.version.cuda or 'unknown'}; install CUDA CUPTI headers and libraries"
    )


def build_cupti_profiler_extension(
    output_path: str | Path,
    compiler: str | None = None,
) -> str:
    if jit_utils.IS_WINDOWS:
        raise RuntimeError("C++ CUPTI profiler is currently supported on Linux only")

    include_paths, _ = find_cupti_paths()
    source_path = Path(__file__).parents[1] / "csrc" / "cupti_profiler.cpp"
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    compiler = compiler or jit_utils.get_cpp_compiler()

    temporary_path = output_path.with_suffix(".tmp")
    command = [
        compiler,
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-shared",
        str(source_path),
        f"-I{sysconfig.get_paths()['include']}",
        *[f"-I{path}" for path in include_paths],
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

    include_paths, lib_path = find_cupti_paths()
    env_signature = json.dumps(
        {"include_paths": include_paths, "lib_path": lib_path},
        sort_keys=True,
        ensure_ascii=False,
    )
    signature = jit_utils.get_native_platform_signature() + "$$" + env_signature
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

        _, lib_path = find_cupti_paths()
        ext = get_cupti_profiler_extension()
        ext.start(lib_path)
        self._ext = ext
        self._active = True
        return self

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
