import functools
import glob
import hashlib
import importlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from filelock import FileLock

import humming.utils.jit as jit_utils

IS_WINDOWS = sys.platform == "win32"


def get_native_artifact_name(component: str) -> str:
    return {
        "launcher": "humming_launcher.dll" if IS_WINDOWS else "libhumming_launcher.so",
        "cubin_patcher": "cubinpatch.dll" if IS_WINDOWS else "libcubinpatch.so",
        "device_info": "_device_info.pyd" if IS_WINDOWS else "_device_info.abi3.so",
        "cupti_profiler": "_cupti_profiler.pyd" if IS_WINDOWS else "_cupti_profiler.abi3.so",
        "nvrtc_compile": "nvrtc_compile.exe" if IS_WINDOWS else "nvrtc_compile",
    }[component]


def get_cpp_compiler() -> str:
    compiler = os.environ.get("CXX") or shutil.which("cl" if IS_WINDOWS else "g++")
    if compiler is None and not IS_WINDOWS:
        compiler = shutil.which("c++")
    if compiler is None:
        raise RuntimeError(
            "A C++ compiler is required; on Windows, use a Visual Studio developer shell "
            "targeting the Python architecture"
        )
    return compiler


def build_msvc_native(
    source_path: Path,
    output_path: Path,
    compiler: str,
    include_paths: list[str],
    defines: list[str] | None = None,
    link_args: list[str] | None = None,
    shared: bool = True,
) -> str:
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="humming-msvc-") as temporary_dir:
        temporary_path = Path(temporary_dir) / output_path.name
        command = [
            compiler,
            "/nologo",
            "/O2",
            "/std:c++17",
            "/EHsc",
            "/MD",
            "/DNOMINMAX",
            *(["/LD"] if shared else []),
            *[f"/I{path}" for path in include_paths],
            *[f"/D{define}" for define in defines or []],
            str(source_path.resolve()),
            "/link",
            f"/OUT:{temporary_path}",
            *(link_args or []),
        ]
        result = subprocess.run(
            command, cwd=temporary_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to build {output_path.name}:\nCMD: {' '.join(command)}\n"
                f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
            )
        shutil.copyfile(temporary_path, output_path.with_suffix(".tmp"))
    os.replace(output_path.with_suffix(".tmp"), output_path)
    print(f"Built {output_path}", flush=True)
    return str(output_path)


def get_native_arch() -> str | None:
    return {
        "amd64": "x86_64",
        "x86_64": "x86_64",
        "arm64": "aarch64",
        "aarch64": "aarch64",
    }.get(platform.machine().lower())


def get_precompiled_artifact_path(source_path, artifact_name) -> Path | None:
    arch = get_native_arch()
    if arch is None:
        return None

    source_path = Path(source_path)
    native_dir = Path(__file__).parents[1] / "_native" / arch
    artifact_path = native_dir / artifact_name
    manifest_path = native_dir / "manifest.json"
    if not artifact_path.is_file() or not manifest_path.is_file():
        return None

    manifest = json.loads(manifest_path.read_text())
    source_hash = hash_path_content(str(source_path), releative=True, text_only=False)
    return artifact_path if manifest.get(artifact_name) == source_hash else None


def write_precompiled_artifact_manifest(native_dir, artifact_sources) -> None:
    manifest = {
        artifact_name: hash_path_content(str(source), releative=True, text_only=False)
        for artifact_name, source in artifact_sources.items()
    }
    (Path(native_dir) / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")


def get_native_platform_signature() -> str:
    return repr((platform.system(), get_native_arch()))


def popen_and_reap(cmd, **kwargs):
    proc = subprocess.Popen(cmd, **kwargs)
    threading.Thread(target=proc.wait, name="humming-bg-build-reaper", daemon=True).start()
    return proc


def hash_to_hex(s: str) -> str:
    md5 = hashlib.md5(usedforsecurity=False)
    md5.update(s.encode("utf-8"))
    return md5.hexdigest()


@functools.lru_cache(maxsize=1)
def get_cuda_include_path():
    cuda_include_path = os.getenv("CUDA_INCLUDE_PATH")
    if cuda_include_path is not None:
        return cuda_include_path
    cuda_home_path = os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH")
    if cuda_home_path is not None:
        return os.path.join(cuda_home_path, "include")
    return "/usr/local/cuda/include/"


@functools.lru_cache(maxsize=8)
def get_cuda_command_path(name):
    if "/" in name or "\\" in name:
        return name
    cuda_command_path = os.getenv(f"CUDA_{name.upper()}_PATH")
    if cuda_command_path is not None:
        return cuda_command_path
    cuda_home_path = os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH")
    if cuda_home_path is not None:
        needs_executable_suffix = IS_WINDOWS and not name.lower().endswith(".exe")
        executable_name = name + ".exe" if needs_executable_suffix else name
        return os.path.join(cuda_home_path, "bin", executable_name)

    cuda_command_path = f"/usr/local/cuda/bin/{name}"
    if os.path.exists(cuda_command_path):
        return cuda_command_path

    return name


@functools.lru_cache(maxsize=1)
def get_cuda_nvcc_version(nvcc_path):
    result = subprocess.run([nvcc_path, "--version"], stdout=subprocess.PIPE, text=True).stdout
    re_result = re.findall("release (\\d+\\.\\d+)", result)
    if not re_result:
        raise RuntimeError(f"Invalid NVCC: {nvcc_path}")
    return re_result[0]


@functools.lru_cache(maxsize=1)
def get_humming_tmp_dir() -> str:
    tmp_dir = os.getenv("HUMMING_TMP_DIR")
    if tmp_dir is not None:
        return tmp_dir
    dirname = os.path.join(os.path.expanduser("~"), ".humming/tmp/")
    Path(dirname).mkdir(exist_ok=True, parents=True)
    return dirname


@functools.lru_cache(maxsize=1)
def get_humming_cache_dir() -> str:
    cache_dir = os.getenv("HUMMING_CACHE_DIR")
    if cache_dir is not None:
        return cache_dir
    return os.path.join(os.path.expanduser("~"), ".humming/cache/")


@functools.lru_cache(maxsize=1)
def get_humming_module_dir() -> str:
    tmp_dirname = get_humming_tmp_dir()
    dirname = os.path.join(tmp_dirname, "module/")
    Path(dirname).mkdir(exist_ok=True, parents=True)
    return dirname


@functools.lru_cache(maxsize=1)
def get_humming_lock_dir() -> str:
    tmp_dirname = get_humming_tmp_dir()
    dirname = os.path.join(tmp_dirname, "lock/")
    Path(dirname).mkdir(exist_ok=True, parents=True)
    return dirname


def hash_path_content(path: str, releative: bool = False, text_only: bool = True) -> str:
    data = {}

    assert os.path.exists(path)
    if os.path.isfile(path):
        filename = Path(path).name if releative else path
        with open(path, "rb") as f:
            data[filename] = str(f.read())
    else:
        pattern = os.path.join(glob.escape(os.fspath(path)), "**/*")
        for fullname in sorted(glob.glob(pattern, recursive=True)):
            filename = Path(fullname).relative_to(path).as_posix() if releative else fullname
            if not os.path.isfile(fullname):
                continue
            try:
                with open(fullname, "r") as f:
                    data[filename] = f.read()
            except UnicodeDecodeError:
                if text_only:
                    continue
                with open(fullname, "rb") as f:
                    data[filename] = str(f.read())

    return hash_to_hex(str(data))


@functools.lru_cache(maxsize=1)
def get_humming_lock_filename(name: str) -> str:
    if not name.endswith(".lock"):
        name = name + ".lock"
    lock_dirname = get_humming_lock_dir()
    return os.path.join(lock_dirname, name)


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def make_humming_module(func_name, result):
    dirname = get_humming_module_dir()
    if dirname not in sys.path:
        sys.path.append(dirname)

    content = f"def {func_name}():\n    return {result}\n"
    hash_hex = hash_to_hex(content)
    module_name = "humming_module_" + hash_hex

    lock_filename = jit_utils.get_humming_lock_filename(hash_hex)
    with FileLock(lock_filename):
        filename = module_name + ".py"
        if not (Path(dirname) / filename).exists():
            with open(Path(dirname) / filename, "w") as f:
                f.write(content)
                f.flush()

        importlib.invalidate_caches()
        return importlib.import_module(module_name)
