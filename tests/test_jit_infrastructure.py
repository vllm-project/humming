import importlib.util
import multiprocessing
import os
import shutil
import struct
import subprocess
import sys
import sysconfig
import threading
import warnings
from pathlib import Path

import pytest
import torch

import humming.jit.compiler as compiler_module
import humming.utils.jit as jit_utils
from humming.jit.compiler import Compiler


class _FakeCompiler(Compiler):
    compile_calls = 0

    @classmethod
    def signature(cls):
        return "fake-compiler"

    @classmethod
    def get_flags(cls, sm_version, disable_fast_math=False):
        return [f"sm={sm_version}"]

    @classmethod
    def _compile(cls, source_path, cache_dirname, sm_version, kernel_expr, flags):
        cls.compile_calls += 1
        (Path(cache_dirname) / "kernel_tmp.cubin").write_bytes(b"fake-cubin")
        return 0, "stdout", "stderr"


def test_compiler_publishes_cache_while_holding_lock(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    lock_active = False

    class TrackingLock:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            nonlocal lock_active
            assert not lock_active
            lock_active = True

        def __exit__(self, exc_type, exc, traceback):
            nonlocal lock_active
            lock_active = False

    real_replace = os.replace

    def checked_replace(source, destination):
        assert lock_active, "the final cubin must be published before releasing the cache lock"
        return real_replace(source, destination)

    monkeypatch.setattr(jit_utils, "get_humming_cache_dir", lambda: cache_dir.as_posix())
    monkeypatch.setattr(
        jit_utils,
        "get_humming_lock_filename",
        lambda name: (lock_dir / f"{name}.lock").as_posix(),
    )
    monkeypatch.setattr(Compiler, "cuh_last_update_time", staticmethod(lambda: "headers"))
    monkeypatch.setattr(compiler_module, "FileLock", TrackingLock)
    monkeypatch.setattr(compiler_module.os, "replace", checked_replace)
    _FakeCompiler.compile_calls = 0

    first = _FakeCompiler.compile("source", "90a", "kernel")
    second = _FakeCompiler.compile("source", "90a", "kernel")

    assert first == second
    assert Path(first).read_bytes() == b"fake-cubin"
    assert _FakeCompiler.compile_calls == 1
    assert not list(cache_dir.rglob("kernel_tmp.cubin"))


@pytest.mark.parametrize(
    "install_name,sibling_name",
    (
        pytest.param("installed", "installed other", id="plain"),
        pytest.param("installed [v1]", "installed v", id="brackets"),
        pytest.param("outer[1]/installed", "outer1/installed", id="ancestor-brackets"),
        pytest.param(
            "installed ?v1",
            "installed Av1",
            id="question-mark",
            marks=pytest.mark.skipif(sys.platform == "win32", reason="Windows filenames cannot contain ?"),
        ),
        pytest.param(
            "installed *v1",
            "installed Bv1",
            id="asterisk",
            marks=pytest.mark.skipif(sys.platform == "win32", reason="Windows filenames cannot contain *"),
        ),
    ),
)
@pytest.mark.parametrize("has_sibling", (False, True), ids=("alone", "with-sibling"))
def test_compiler_cache_tracks_headers_in_literal_directory(
    tmp_path, monkeypatch, install_name, sibling_name, has_sibling
):
    include_dir = tmp_path / install_name / "include"
    header = include_dir / "humming" / "kernel.cuh"
    header.parent.mkdir(parents=True)
    header.write_text("version one\n")
    cache_dir = tmp_path / "cache"
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()

    monkeypatch.setattr(Compiler, "humming_include_dir", staticmethod(lambda: str(include_dir)))
    monkeypatch.setattr(compiler_module, "_CUH_MTIME_CACHE", None)
    monkeypatch.setattr(compiler_module, "_CUH_MTIME_TTL_SECONDS", 0.0)
    monkeypatch.setattr(jit_utils, "get_humming_cache_dir", lambda: str(cache_dir))
    monkeypatch.setattr(jit_utils, "get_humming_lock_filename", lambda name: str(lock_dir / f"{name}.lock"))
    _FakeCompiler.compile_calls = 0

    first = _FakeCompiler.compile("source", "90a", "kernel")
    assert _FakeCompiler.compile("source", "90a", "kernel") == first
    assert _FakeCompiler.compile_calls == 1

    if has_sibling:
        sibling_header = tmp_path / sibling_name / "include" / "humming" / "kernel.cuh"
        sibling_header.parent.mkdir(parents=True)
        sibling_header.write_text("unrelated installation\n")
        assert _FakeCompiler.compile("source", "90a", "kernel") == first

        sibling_stat = sibling_header.stat()
        sibling_header.write_text("changed unrelated installation\n")
        os.utime(sibling_header, ns=(sibling_stat.st_atime_ns, sibling_stat.st_mtime_ns + 1_000_000_000))
        assert _FakeCompiler.compile("source", "90a", "kernel") == first
        assert _FakeCompiler.compile_calls == 1

    header_stat = header.stat()
    header.write_text("version two\n")
    os.utime(header, ns=(header_stat.st_atime_ns, header_stat.st_mtime_ns + 1_000_000_000))
    updated = _FakeCompiler.compile("source", "90a", "kernel")
    assert updated != first
    assert _FakeCompiler.compile_calls == 2


def test_precompiled_manifest_uses_content_hashes(tmp_path, monkeypatch):
    arch = jit_utils.get_native_arch()
    assert arch is not None

    package_dir = tmp_path / "humming"
    native_dir = package_dir / "_native" / arch
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    native_dir.mkdir(parents=True)
    source = source_dir / "helper.cpp"
    artifact = native_dir / "helper"
    source.write_text("version one")
    artifact.write_bytes(b"native version one")

    jit_utils.write_precompiled_artifact_manifest(native_dir, {artifact.name: source})
    monkeypatch.setattr(jit_utils, "__file__", (package_dir / "utils/jit.py").as_posix())

    assert jit_utils.get_precompiled_artifact_path(source, artifact.name) == artifact

    source_stat = source.stat()
    os.utime(
        source,
        ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns + 1_000_000_000),
    )
    assert jit_utils.get_precompiled_artifact_path(source, artifact.name) == artifact

    source_stat = source.stat()
    source.write_text("version two")
    os.utime(source, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
    assert jit_utils.get_precompiled_artifact_path(source, artifact.name) is None


@pytest.mark.parametrize("is_directory", (False, True))
@pytest.mark.parametrize("install_name", ("installed", "installed [v1]"))
def test_precompiled_manifest_survives_package_relocation(tmp_path, monkeypatch, is_directory, install_name):
    package_dir = tmp_path / "build" / "humming"
    source_dir = package_dir / "csrc" / "launcher"
    source_dir.mkdir(parents=True)
    source_file = source_dir / "launcher.cpp"
    source_file.write_bytes(b"native source\n")
    source = source_dir if is_directory else source_file
    native_dir = package_dir / "_native" / jit_utils.get_native_arch()
    native_dir.mkdir(parents=True)
    artifact = native_dir / "helper"
    artifact.write_bytes(b"native artifact")
    jit_utils.write_precompiled_artifact_manifest(native_dir, {artifact.name: source})

    installed_dir = tmp_path / install_name / "humming"
    shutil.copytree(package_dir, installed_dir)
    monkeypatch.setattr(jit_utils, "__file__", str(installed_dir / "utils" / "jit.py"))
    installed_source = installed_dir / source.relative_to(package_dir)
    installed_artifact = installed_dir / artifact.relative_to(package_dir)
    assert jit_utils.get_precompiled_artifact_path(installed_source, artifact.name) == installed_artifact

    installed_file = installed_dir / source_file.relative_to(package_dir)
    installed_file.write_bytes(b"updated native source\n")
    assert jit_utils.get_precompiled_artifact_path(installed_source, artifact.name) is None


@pytest.mark.parametrize(
    "is_windows, expected",
    [
        (False, ("libhumming_launcher.so", "libcubinpatch.so", "_device_info.abi3.so", "nvrtc_compile")),
        (True, ("humming_launcher.dll", "cubinpatch.dll", "_device_info.pyd", "nvrtc_compile.exe")),
    ],
)
def test_native_artifact_names(monkeypatch, is_windows, expected):
    monkeypatch.setattr(jit_utils, "IS_WINDOWS", is_windows)
    components = ("launcher", "cubin_patcher", "device_info", "nvrtc_compile")
    assert tuple(jit_utils.get_native_artifact_name(name) for name in components) == expected


@pytest.mark.parametrize("is_windows", (False, True))
@pytest.mark.parametrize("cuda_variable", ("CUDA_HOME", "CUDA_PATH"))
@pytest.mark.parametrize("name", ("nvcc", "nvcc.exe", "nvcc.EXE"))
def test_cuda_command_executable_suffix(tmp_path, monkeypatch, is_windows, cuda_variable, name):
    monkeypatch.setattr(jit_utils, "IS_WINDOWS", is_windows)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.delenv(f"CUDA_{name.upper()}_PATH", raising=False)
    monkeypatch.setenv(cuda_variable, str(tmp_path / "CUDA Toolkit"))
    expected_name = "nvcc.exe" if is_windows and name == "nvcc" else name
    expected = tmp_path / "CUDA Toolkit" / "bin" / expected_name
    assert jit_utils.get_cuda_command_path.__wrapped__(name) == str(expected)


@pytest.mark.parametrize("name", (r"C:\CUDA Toolkit\bin\nvcc.exe", "C:/CUDA Toolkit/bin/nvcc.exe"))
def test_cuda_command_preserves_explicit_path(monkeypatch, name):
    monkeypatch.setattr(jit_utils, "IS_WINDOWS", True)
    assert jit_utils.get_cuda_command_path.__wrapped__(name) == name


def test_windows_cuda_discovery(tmp_path, monkeypatch):
    from humming.utils import cuda

    toolkit = tmp_path / "CUDA Toolkit"
    (toolkit / "include").mkdir(parents=True)
    (toolkit / "include" / "cuda.h").touch()
    (toolkit / "bin").mkdir()
    nvcc = toolkit / "bin" / "nvcc.exe"
    nvcc.touch()
    nvcc.chmod(nvcc.stat().st_mode | 0o111)
    (toolkit / "version.json").write_text('{"cuda": {"version": "13.4.0"}}')
    monkeypatch.setattr(jit_utils, "IS_WINDOWS", True)
    monkeypatch.setenv("CUDA_PATH", str(toolkit))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.setattr(cuda, "_find_nvidia_pypi_cuda_paths", lambda: [])

    environments = cuda.find_all_cuda_paths.__wrapped__()
    (environment,) = [value for value in environments if value["path"] == str(toolkit)]
    assert environment["major"] == 13
    assert environment["minor"] == 4
    assert environment["binaries"]["nvcc"] == str(toolkit / "bin" / "nvcc.exe")


def test_cuda_discovery_rejects_cpu_only_torch(monkeypatch):
    from humming.utils.cuda import filter_cuda_paths

    monkeypatch.setattr(torch.version, "cuda", None)
    with pytest.raises(RuntimeError, match="CUDA-enabled PyTorch is required"):
        filter_cuda_paths()


@pytest.mark.parametrize("component_dir", ("", "cuda_nvrtc"))
@pytest.mark.parametrize(
    "native_arch, directory_arch",
    [
        ("aarch64", "arm64"),
        ("x86_64", "x64"),
        ("x86_64", "x86_64"),
        ("x86_64", ""),
    ],
)
def test_windows_cuda_libraries(tmp_path, monkeypatch, component_dir, native_arch, directory_arch):
    from humming.utils import cuda, nvrtc

    root = tmp_path / component_dir
    library_dir = root / "lib" / directory_arch
    binary_dir = root / "bin" / directory_arch
    library_dir.mkdir(parents=True)
    binary_dir.mkdir(parents=True)
    (library_dir / "cuda.lib").touch()
    (binary_dir / "nvrtc64_130_0.dll").touch()
    (binary_dir / "nvrtc-builtins64_134.dll").touch()
    environment = {"path": str(tmp_path), "include_paths": []}
    monkeypatch.setattr(jit_utils, "IS_WINDOWS", True)
    monkeypatch.setattr(jit_utils, "get_native_arch", lambda: native_arch)
    monkeypatch.setattr(cuda, "filter_cuda_paths", lambda **kwargs: environment)
    monkeypatch.setattr(nvrtc, "filter_cuda_paths", lambda **kwargs: environment)
    assert cuda.get_cuda_library_path("cuda.lib") == library_dir / "cuda.lib"
    assert nvrtc.get_nvrtc_library_path() == str(binary_dir / "nvrtc64_130_0.dll")
    (library_dir / "cuda.lib").unlink()
    other_arch = "x86_64" if native_arch == "aarch64" else "arm64"
    other_library_dir = root / "lib" / other_arch
    other_library_dir.mkdir(parents=True, exist_ok=True)
    (other_library_dir / "cuda.lib").touch()
    with pytest.raises(RuntimeError, match="Could not locate cuda.lib"):
        cuda.get_cuda_library_path("cuda.lib")
    (binary_dir / "nvrtc64_130_0.dll").unlink()
    other_binary_dir = root / "bin" / other_arch
    other_binary_dir.mkdir(parents=True, exist_ok=True)
    (other_binary_dir / "nvrtc64_130_0.dll").touch()
    with pytest.raises(RuntimeError, match="Could not locate the NVRTC library"):
        nvrtc.get_nvrtc_library_path()


def test_msvc_build_keeps_intermediates_out_of_package(tmp_path, monkeypatch):
    commands = []
    source = tmp_path / "source.cpp"
    source.touch()
    output = tmp_path / "native" / "helper.dll"

    def run(command, **kwargs):
        commands.append(command)
        binary = Path(next(value.removeprefix("/OUT:") for value in command if value.startswith("/OUT:")))
        assert binary.parent == Path(kwargs["cwd"])
        binary.write_bytes(b"native binary")
        (binary.parent / "source.obj").touch()
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(jit_utils.subprocess, "run", run)
    jit_utils.build_msvc_native(source, output, "cl", include_paths=["include path"])
    assert output.read_bytes() == b"native binary"
    assert list(output.parent.iterdir()) == [output]
    assert "/LD" in commands[0]
    assert "/Iinclude path" in commands[0]
    assert not any(value.startswith("-") for value in commands[0])


def test_msvc_build_failure_preserves_existing_artifact(tmp_path, monkeypatch):
    source = tmp_path / "source.cpp"
    source.touch()
    output = tmp_path / "helper.dll"
    output.write_bytes(b"previous build")
    monkeypatch.setattr(
        jit_utils.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 1, "", "compiler error"),
    )
    with pytest.raises(RuntimeError, match="compiler error"):
        jit_utils.build_msvc_native(source, output, "cl", include_paths=[])
    assert output.read_bytes() == b"previous build"


def test_native_mapped_file(tmp_path):
    compiler = jit_utils.get_cpp_compiler()
    include_dir = Path(jit_utils.__file__).parents[1] / "csrc" / "launcher"
    source = tmp_path / "mapped_file_test.cpp"
    source.write_text(
        '#include "mapped_file.h"\n'
        "int main(int argc, char **argv) {\n"
        "  MappedFile file(argv[1]);\n"
        '  if (file.size() != 6 || std::memcmp(file.data(), "cubin!", 6) != 0) return 1;\n'
        "  for (int i = 2; i < argc; ++i) {\n"
        "    try { MappedFile invalid(argv[i]); return 2; }\n"
        "    catch (const std::runtime_error &) {}\n"
        "  }\n"
        "  return 0;\n"
        "}\n"
    )
    binary = tmp_path / ("mapped_file_test.exe" if jit_utils.IS_WINDOWS else "mapped_file_test")
    if jit_utils.IS_WINDOWS:
        jit_utils.build_msvc_native(source, binary, compiler, include_paths=[str(include_dir)], shared=False)
    else:
        subprocess.run(
            [compiler, "-std=c++17", f"-I{include_dir}", str(source), "-o", str(binary)],
            check=True,
        )
    data = tmp_path / "file with spaces"
    data.write_bytes(b"cubin!")
    empty = tmp_path / "empty"
    empty.touch()
    subprocess.run([str(binary), str(data), str(empty), str(tmp_path / "missing")], check=True)


@pytest.fixture(scope="module")
def mock_device_info(tmp_path_factory):
    from humming.utils.device import _get_cuda_include_paths

    source = Path(__file__).parent / "native" / "device_info_mock.cpp"
    csrc_dir = Path(jit_utils.__file__).parents[1] / "csrc"
    output = tmp_path_factory.mktemp("device-info") / jit_utils.get_native_artifact_name("device_info")
    compiler = jit_utils.get_cpp_compiler()
    include_paths = [str(csrc_dir), sysconfig.get_paths()["include"], *_get_cuda_include_paths()]
    if jit_utils.IS_WINDOWS:
        jit_utils.build_msvc_native(
            source,
            output,
            compiler,
            include_paths=include_paths,
            link_args=[str(Path(sys.base_prefix) / "libs" / "python3.lib")],
        )
    else:
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-shared",
                "-fPIC",
                *[f"-I{path}" for path in include_paths],
                str(source),
                "-o",
                str(output),
            ],
            check=True,
        )
    spec = importlib.util.spec_from_file_location("humming_test._device_info", output)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        _ = module._DeviceInfo(0).memory_bus_width
    is_windows_arm64 = jit_utils.IS_WINDOWS and jit_utils.get_native_arch() == "aarch64"
    expected_warnings = 2 if is_windows_arm64 else 0
    assert len(recorded) == expected_warnings
    for warning in recorded:
        assert warning.category is RuntimeWarning
        assert "using GB10-reference clocks and bus width" in str(warning.message)
    return module


@pytest.mark.parametrize(
    "device_index, sm_version, bus_width, sm_count",
    [(0, 121, 0, 48), (1, 121, 128, 40), (2, 120, 0, 32), (3, 89, 0, 24), (4, 121, 0, 16), (5, 121, -1, 24)],
)
def test_windows_device_metadata_fallback(mock_device_info, device_index, sm_version, bus_width, sm_count):
    info = mock_device_info._DeviceInfo(device_index)
    is_windows_arm64 = jit_utils.IS_WINDOWS and jit_utils.get_native_arch() == "aarch64"
    use_fallback = is_windows_arm64 and sm_version == 121 and bus_width == 0
    expected_bus_width = 256 if use_fallback else bus_width
    expected_memory_clock = 8533000 if use_fallback else 1048576
    expected_sm_clock = 3003000 if use_fallback else 1048576
    assert info.sm_version == sm_version
    assert info.sm_count == sm_count
    assert info.memory_bus_width == expected_bus_width
    assert info.memory_clock_khz == expected_memory_clock
    assert info.sm_clock_khz == expected_sm_clock
    multiplier = 1 if sm_version == 121 else 2
    expected_bandwidth = expected_memory_clock * multiplier * expected_bus_width / 8 / 1e6
    assert info.memory_bandwidth_gbps == pytest.approx(expected_bandwidth)
    ops_per_clock = 512 if sm_version == 89 else 1024
    assert info.tensorcore_tops["float16"] == pytest.approx(
        sm_count * ops_per_clock * expected_sm_clock / 1e9
    )


def test_precompiled_native_helpers(tmp_path):
    from humming.ops.utils import _get_precompiled_launcher_path, init_humming_launcher
    from humming.utils import cubin, device, nvrtc

    package_dir = Path(jit_utils.__file__).parents[1]
    if not (package_dir / "_native").is_dir():
        pytest.skip("requires precompiled native artifacts")
    sources = {
        "launcher": "launcher",
        "device_info": "device_info.cpp",
        "cubin_patcher": "patch_cubin.cpp",
        "nvrtc_compile": "nvrtc_compile.cpp",
    }
    for component, source in sources.items():
        artifact = jit_utils.get_precompiled_artifact_path(
            package_dir / "csrc" / source, jit_utils.get_native_artifact_name(component)
        )
        assert artifact is not None, f"Missing or stale precompiled {component}"
    assert _get_precompiled_launcher_path() is not None
    init_humming_launcher()
    assert device._get_device_info_extension()._DeviceInfo(-1) is not None
    with pytest.raises(RuntimeError, match="rc=3"):
        cubin.patch_cubin_bytes(b"not a cubin", "cvt_e3m4")

    source = tmp_path / "smoke.cu"
    source.write_text('extern "C" __global__ void smoke(float *x) { x[0] = 1.0f; }\n')
    output = tmp_path / "smoke.cubin"
    environment = os.environ.copy()
    if jit_utils.IS_WINDOWS:
        environment = {
            name: value for name, value in environment.items() if not name.upper().startswith("CUDA")
        }
        environment["PATH"] = str(Path(os.environ["SystemRoot"]) / "System32")
    result = subprocess.run(
        [
            nvrtc.may_build_nvrtc_compile_binary(),
            "--nvrtc-path",
            nvrtc.get_nvrtc_library_path(),
            "--input",
            str(source),
            "--output",
            str(output),
            "--",
            "--gpu-architecture=sm_80",
        ],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"NVRTC exited with {result.returncode}:\n{result.stdout}\n{result.stderr}"
    assert cubin.get_cubin_kernel_names(output) == ["smoke"]


def test_background_launcher_build_skips_usable_precompiled_artifact(monkeypatch):
    from humming.ops import utils

    monkeypatch.setenv("HUMMING_DISABLE_PARALLEL_BUILD", "0")
    monkeypatch.setattr(utils, "_resolve_use_torch_stable_api", lambda: True)
    monkeypatch.setattr(utils, "_get_precompiled_launcher_path", lambda: Path("launcher.so"))

    def fail_if_spawned(*args, **kwargs):
        raise AssertionError("a usable precompiled launcher should skip the helper")

    monkeypatch.setattr(jit_utils, "popen_and_reap", fail_if_spawned)

    assert utils.build_humming_launcher_in_bg() is None


def test_background_launcher_build_spawns_without_usable_precompiled_artifact(monkeypatch):
    from humming.ops import utils

    monkeypatch.setenv("HUMMING_DISABLE_PARALLEL_BUILD", "0")
    monkeypatch.setattr(utils, "_resolve_use_torch_stable_api", lambda: True)
    monkeypatch.setattr(utils, "_get_precompiled_launcher_path", lambda: None)
    spawned = []
    monkeypatch.setattr(jit_utils, "popen_and_reap", lambda *args, **kwargs: spawned.append(args))

    utils.build_humming_launcher_in_bg()

    assert len(spawned) == 1


def test_background_launcher_build_spawns_when_stable_api_is_disabled(monkeypatch):
    from humming.ops import utils

    monkeypatch.setenv("HUMMING_DISABLE_PARALLEL_BUILD", "0")
    monkeypatch.setattr(utils, "_resolve_use_torch_stable_api", lambda: False)
    monkeypatch.setattr(utils, "_get_precompiled_launcher_path", lambda: Path("launcher.so"))
    spawned = []
    monkeypatch.setattr(jit_utils, "popen_and_reap", lambda *args, **kwargs: spawned.append(args))

    utils.build_humming_launcher_in_bg()

    assert len(spawned) == 1


def test_background_nvrtc_build_skips_usable_precompiled_artifact(monkeypatch):
    from humming.utils import nvrtc

    monkeypatch.setenv("HUMMING_DISABLE_PARALLEL_BUILD", "0")
    monkeypatch.setattr(nvrtc, "_get_precompiled_nvrtc_compile_binary_path", lambda: Path("nvrtc_compile"))

    def fail_if_spawned(*args, **kwargs):
        raise AssertionError("a usable precompiled NVRTC helper should skip the child process")

    monkeypatch.setattr(jit_utils, "popen_and_reap", fail_if_spawned)

    assert nvrtc.build_nvrtc_compile_binary_in_bg() is None


def test_background_nvrtc_build_spawns_without_usable_precompiled_artifact(monkeypatch):
    from humming.utils import nvrtc

    monkeypatch.setenv("HUMMING_DISABLE_PARALLEL_BUILD", "0")
    monkeypatch.setattr(nvrtc, "_get_precompiled_nvrtc_compile_binary_path", lambda: None)
    spawned = []
    monkeypatch.setattr(jit_utils, "popen_and_reap", lambda *args, **kwargs: spawned.append(args))

    nvrtc.build_nvrtc_compile_binary_in_bg()

    assert len(spawned) == 1


@pytest.mark.skipif(not jit_utils.IS_WINDOWS, reason="requires Windows DLL loading")
@pytest.mark.parametrize("unicode_library_path", (False, True))
@pytest.mark.parametrize("emit_ptx", (False, True))
def test_nvrtc_compile_unicode_paths(tmp_path, unicode_library_path, emit_ptx):
    from humming.utils import cubin, nvrtc

    work_dir = tmp_path / "NVRTC \u00e9\u4e2d\u6587"
    work_dir.mkdir()
    library = Path(nvrtc.get_nvrtc_library_path())
    if unicode_library_path:
        library_dir = work_dir / "bin"
        library_dir.mkdir()
        for dependency in library.parent.glob("nvrtc*.dll"):
            shutil.copyfile(dependency, library_dir / dependency.name)
        library = library_dir / library.name

    source = work_dir / "\u6e90.cu"
    header = work_dir / "\u5934.h"
    output = work_dir / ("\u8f93\u51fa.ptx" if emit_ptx else "\u8f93\u51fa.cubin")
    log = work_dir / "\u65e5\u5fd7.log"
    source.write_text(
        '#include "value.h"\nextern "C" __global__ void smoke(float *x) { x[0] = VALUE; }\n',
        encoding="utf-8",
    )
    header.write_text("#define VALUE 1.0f\n", encoding="utf-8")
    environment = {name: value for name, value in os.environ.items() if not name.upper().startswith("CUDA")}
    environment["PATH"] = str(Path(os.environ["SystemRoot"]) / "System32")
    result = subprocess.run(
        [
            nvrtc.may_build_nvrtc_compile_binary(),
            "--nvrtc-path",
            str(library),
            "--input",
            str(source),
            "--output",
            str(output),
            "--log",
            str(log),
            "--header",
            f"value.h={header}",
            *(["--ptx"] if emit_ptx else []),
            "--",
            "--gpu-architecture=sm_80",
        ],
        env=environment,
        capture_output=True,
    )
    assert result.returncode == 0, f"NVRTC exited with {result.returncode}:\n{result.stdout}\n{result.stderr}"
    assert log.is_file()
    if emit_ptx:
        assert ".entry smoke(" in output.read_text(encoding="utf-8")
    else:
        assert cubin.get_cubin_kernel_names(output) == ["smoke"]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("tuning_source", ("heuristic", "batch_invariant", "heuristic+batch_invariant"))
def test_launcher_runs_device_local_kernels(monkeypatch, tuning_source):
    from humming import dtypes
    from humming.config import ComputeConfig, GemmType, LayerConfig
    from humming.kernel.humming import HummingKernel
    from humming.testing import KernelTestCase, KernelTestRunner, assert_kernel_test_shape_coverage

    monkeypatch.setenv("HUMMING_TEST_TUNING_SOURCE", tuning_source)
    compile_batches = []
    compile_many = HummingKernel.compile_many

    def record_compile_batch(kernel_specs, device):
        compile_batches.append([config["use_batch_invariant"] for _, config in kernel_specs])
        return compile_many(kernel_specs, device)

    monkeypatch.setattr(HummingKernel, "compile_many", record_compile_batch)

    def make_case():
        return KernelTestCase(
            name="multi-device-smoke",
            layer_config=LayerConfig(
                shape_n=64,
                shape_k=32,
                a_dtype=dtypes.bfloat16,
                b_dtype=dtypes.uint4,
                c_dtype=dtypes.bfloat16,
                bs_dtype=dtypes.bfloat16,
            ),
            compute_config=ComputeConfig(gemm_type=GemmType.DENSE),
            seed=2026,
        )

    for device_index in range(2):
        with torch.cuda.device(device_index):
            runner = KernelTestRunner(make_case())
            results = runner.run((1,))
            torch.cuda.synchronize(device_index)
            assert_kernel_test_shape_coverage(results, (1,))
            assert len(compile_batches) == device_index + 1
            expected_modes = [source == "batch_invariant" for source in tuning_source.split("+")]
            assert compile_batches[-1] == expected_modes
            assert not runner.compute_config.use_batch_invariant
            for result in results:
                torch.testing.assert_close(
                    result.outputs,
                    result.outputs_ref,
                    rtol=runner.test_case.rtol,
                    atol=runner.test_case.atol,
                )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_kernel_runtime_instances_are_context_local():
    from humming import dtypes
    from humming.kernel.process_input import ProcessInputKernel
    from humming.ops import process_input

    def make_kernel():
        return ProcessInputKernel(
            input_dtype=dtypes.float32,
            hidden_size=32,
            quant_group_size=32,
            hadamard_block_size=32,
            threads_per_task=32,
            values_per_thread=1,
            quant_mode="none",
            use_tile_partition=True,
        )

    values = torch.randn((2, 32), dtype=torch.float32)
    input0 = values.to("cuda:0")
    input1 = values.to("cuda:1")

    with torch.cuda.device(0):
        output0 = process_input(input0, hadamard_block_size=32)[0]
        kernel0 = make_kernel()
    with torch.cuda.device(1):
        output1 = process_input(input1, hadamard_block_size=32)[0]
        kernel1 = make_kernel()

    assert kernel0 is not kernel1
    torch.testing.assert_close(output0.cpu(), output1.cpu(), rtol=0, atol=0)


def test_nvrtc_signature_uses_subprocess_library(monkeypatch):
    import ctypes

    loaded_paths = []

    class VersionFunction:
        def __call__(self, major, minor):
            ctypes.cast(major, ctypes.POINTER(ctypes.c_int))[0] = 13
            ctypes.cast(minor, ctypes.POINTER(ctypes.c_int))[0] = 2
            return 0

    class Library:
        nvrtcVersion = VersionFunction()

    def load_library(path):
        loaded_paths.append(path)
        return Library()

    monkeypatch.setattr(compiler_module, "get_nvrtc_library_path", lambda: "/toolkit/libnvrtc.so")
    monkeypatch.setattr(compiler_module.ctypes, "CDLL", load_library)
    compiler_module.NVRTCCompiler._get_version.cache_clear()
    try:
        assert compiler_module.NVRTCCompiler.signature() == "nvrtc+13.2"
        assert compiler_module.NVRTCCompiler.signature() == "nvrtc+13.2"
        assert loaded_paths == ["/toolkit/libnvrtc.so"]
    finally:
        compiler_module.NVRTCCompiler._get_version.cache_clear()


@pytest.mark.parametrize("limit", (1, 3, 32))
def test_compile_many_obeys_worker_limit(monkeypatch, limit):
    from contextlib import nullcontext

    from humming.jit import runtime

    worker_counts = []

    class RecordingExecutor:
        def __init__(self, max_workers):
            worker_counts.append(max_workers)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, function, specs):
            return map(function, specs)

    monkeypatch.setattr(runtime, "get_parallel_build_workers", lambda: limit)
    monkeypatch.setattr(runtime, "ThreadPoolExecutor", RecordingExecutor)
    monkeypatch.setattr(runtime.torch.cuda, "device", lambda device: nullcontext())
    specs = [(lambda value: value, {"value": value}) for value in range(5)]
    assert runtime.KernelRuntime.compile_many(specs, device=0) == list(range(5))
    assert worker_counts == ([] if limit == 1 else [min(limit, len(specs))])
    assert runtime.KernelRuntime.compile_many([], device=0) == []


@pytest.mark.parametrize(
    "available, env_value, expected",
    [
        (8, None, 8),
        (16, None, 16),
        (32, None, 16),
        (64, None, 16),
        (65, None, 32),
        (128, None, 32),
        (128, "64", 64),
        (8, "64", 8),
    ],
)
def test_get_parallel_build_workers_default_limit(monkeypatch, available, env_value, expected):
    from humming.utils import cpu

    monkeypatch.delenv("HUMMING_DISABLE_PARALLEL_BUILD", raising=False)
    if env_value is None:
        monkeypatch.delenv("HUMMING_MAX_PARALLEL_BUILD_WORKERS", raising=False)
    else:
        monkeypatch.setenv("HUMMING_MAX_PARALLEL_BUILD_WORKERS", env_value)
    monkeypatch.setattr(cpu, "get_available_cpu_count", lambda: available)
    assert cpu.get_parallel_build_workers() == expected


def test_nvrtc_pch_key_tracks_marker_version_and_flags(tmp_path, monkeypatch):
    src_with_marker = tmp_path / "with_marker.cu"
    src_with_marker.write_text("#include <common.cuh>\nstruct _HummingPchStop {};\nint x;\n")
    src_plain = tmp_path / "plain.cu"
    src_plain.write_text("#include <common.cuh>\nint x;\n")

    monkeypatch.delenv("HUMMING_DISABLE_NVRTC_PCH", raising=False)
    monkeypatch.setattr(compiler_module.NVRTCCompiler, "_get_version", classmethod(lambda cls: (12, 8)))
    monkeypatch.setattr(compiler_module.NVRTCCompiler, "signature", classmethod(lambda cls: "nvrtc+12.8"))
    monkeypatch.setattr(compiler_module.Compiler, "cuh_last_update_time", staticmethod(lambda: "{}"))

    key_a = compiler_module.NVRTCCompiler._compute_pch_key(str(src_with_marker), "120a", ["-O3"])
    key_b = compiler_module.NVRTCCompiler._compute_pch_key(str(src_with_marker), "120a", ["-O3"])
    key_diff_flag = compiler_module.NVRTCCompiler._compute_pch_key(
        str(src_with_marker), "120a", ["-O3", "--use_fast_math"]
    )
    assert key_a is not None and key_a == key_b
    assert key_diff_flag != key_a
    assert compiler_module.NVRTCCompiler._compute_pch_key(str(src_plain), "120a", ["-O3"]) is None

    monkeypatch.setenv("HUMMING_DISABLE_NVRTC_PCH", "1")
    assert compiler_module.NVRTCCompiler._compute_pch_key(str(src_with_marker), "120a", ["-O3"]) is None

    monkeypatch.delenv("HUMMING_DISABLE_NVRTC_PCH")
    monkeypatch.setattr(compiler_module.NVRTCCompiler, "_get_version", classmethod(lambda cls: (12, 7)))
    assert compiler_module.NVRTCCompiler._compute_pch_key(str(src_with_marker), "120a", ["-O3"]) is None


def test_nvrtc_worker_pool_reuses_pch_and_cleans_up(tmp_path, monkeypatch):
    from humming.utils import nvrtc

    try:
        nvrtc_version = compiler_module.NVRTCCompiler._get_version()
        binary_path = nvrtc.may_build_nvrtc_compile_binary()
        nvrtc_lib_path = nvrtc.get_nvrtc_library_path()
    except Exception as error:
        pytest.skip(f"NVRTC toolchain unavailable: {error}")

    if nvrtc_version < (12, 8):
        pytest.skip(f"NVRTC PCH requires CUDA 12.8+, found {nvrtc_version}")

    monkeypatch.setattr(jit_utils, "get_humming_tmp_dir", lambda: str(tmp_path / "jit_tmp"))

    (tmp_path / "shared.cuh").write_text(
        "#pragma once\ntemplate <int N> struct Helper { static constexpr int value = N; };\n"
    )
    src1 = tmp_path / "k1.cu"
    src2 = tmp_path / "k2.cu"
    src1.write_text(
        '#include "shared.cuh"\n'
        "struct _HummingPchStop {};\n"
        "__global__ void k1(int *o) { *o = Helper<1>::value; }\n"
    )
    src2.write_text(
        '#include "shared.cuh"\n'
        "struct _HummingPchStop {};\n"
        "__global__ void k2(int *o) { *o = Helper<2>::value; }\n"
    )
    out1 = tmp_path / "k1.ptx"
    out2 = tmp_path / "k2.ptx"

    pool = compiler_module._NvrtcWorkerPool()
    pch_dirs = []
    try:
        base_flags = ["--gpu-architecture=compute_80", "-std=c++17", f"-I{tmp_path}", "--pch-messages=true"]
        rc1, _, log1 = pool.compile(
            binary_path,
            nvrtc_lib_path,
            ["--input", str(src1), "--output", str(out1), "--ptx", "--", *base_flags],
            pch_key="test_shared",
        )
        rc2, _, log2 = pool.compile(
            binary_path,
            nvrtc_lib_path,
            ["--input", str(src2), "--output", str(out2), "--ptx", "--", *base_flags],
            pch_key="test_shared",
        )
        assert rc1 == 0 and out1.exists()
        assert rc2 == 0 and out2.exists()
        assert "creating precompiled header file" in log1
        assert "using precompiled header file" in log2
        for workers in pool._idle.values():
            pch_dirs.extend(worker.pch_dir for worker in workers)
    finally:
        pool.shutdown()

    assert pch_dirs and all(not pch_dir.exists() for pch_dir in pch_dirs)


def test_nvrtc_worker_pool_reaps_idle_workers():
    class FakeWorker:
        def __init__(self, binary_path: str, nvrtc_lib_path: str) -> None:
            self.binary_path = binary_path
            self.nvrtc_lib_path = nvrtc_lib_path
            self.last_pch_key = None
            self.last_used = 0.0
            self.closed = threading.Event()

        def is_alive(self) -> bool:
            return not self.closed.is_set()

        def close(self) -> None:
            self.closed.set()

    # 1. Idle timeout automatically reaps returned workers without calling shutdown().
    pool = compiler_module._NvrtcWorkerPool(idle_timeout=0.05)
    try:
        worker = FakeWorker("bin", "lib")
        pool._release(worker)  # type: ignore[arg-type]
        assert worker.closed.wait(timeout=2.0)
        assert not pool._idle
    finally:
        pool.shutdown()

    # 2. Zero idle timeout closes workers immediately instead of retaining them.
    zero_pool = compiler_module._NvrtcWorkerPool(idle_timeout=0.0)
    try:
        worker_zero = FakeWorker("bin", "lib")
        zero_pool._release(worker_zero)  # type: ignore[arg-type]
        assert worker_zero.closed.is_set()
        assert not zero_pool._idle
    finally:
        zero_pool.shutdown()


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork")
@pytest.mark.parametrize("lock_name", ("_CUH_MTIME_LOCK", "_FILE_HASH_LOCK", "_NEXT_WORKER_ID_LOCK"))
def test_compiler_locks_reset_after_fork(tmp_path, lock_name):
    source = tmp_path / "helper.cpp"
    source.write_text("native source\n")

    def use_compiler_state():
        if lock_name == "_CUH_MTIME_LOCK":
            Compiler.cuh_last_update_time()
        elif lock_name == "_FILE_HASH_LOCK":
            compiler_module._get_cached_file_hash(source)
        else:
            compiler_module._allocate_worker_id()

    process = multiprocessing.get_context("fork").Process(target=use_compiler_state)
    # A lock held at fork stays locked in the child unless the fork handler resets it.
    with getattr(compiler_module, lock_name):
        process.start()
        try:
            process.join(timeout=5.0)
            assert not process.is_alive(), f"child blocked on inherited {lock_name}"
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
            process.close()


def test_nvrtc_split_flags_for_ptxas():
    nvrtc_flags, ptxas_flags = compiler_module.NVRTCCompiler._split_flags_for_ptxas(
        "120a",
        [
            "--gpu-architecture=sm_120a",
            "-std=c++17",
            "-lineinfo",
            "--ptxas-options=-O3,-v",
            "--ptxas-options",
            "--register-usage-level=10",
            "-default-device",
        ],
    )
    assert nvrtc_flags == [
        "--gpu-architecture=compute_120a",
        "-std=c++17",
        "-lineinfo",
        "-default-device",
    ]
    assert ptxas_flags == [
        "-arch=sm_120a",
        "-O3",
        "-v",
        "--register-usage-level=10",
        "-lineinfo",
    ]


@pytest.mark.parametrize(
    "nvrtc_ver, ptxas_resolved, disabled, expected_extra",
    [
        ((13, 3), ("/cuda/bin/ptxas", (13, 3)), False, "ptxas+13.3"),
        ((13, 2), ("/cuda/bin/ptxas", (13, 3)), False, "ptxas+13.3"),
        ((13, 3), ("/cuda/bin/ptxas", (13, 2)), False, ""),
        ((12, 8), ("/cuda/bin/ptxas", (13, 0)), False, ""),
        ((13, 3), None, False, ""),
        ((13, 3), ("/cuda/bin/ptxas", (13, 3)), True, ""),
    ],
)
def test_nvrtc_ptxas_compatibility_and_cache_key(
    monkeypatch, nvrtc_ver, ptxas_resolved, disabled, expected_extra
):
    if disabled:
        monkeypatch.setenv("HUMMING_DISABLE_NVRTC_PTXAS", "1")
    else:
        monkeypatch.delenv("HUMMING_DISABLE_NVRTC_PTXAS", raising=False)
    monkeypatch.setattr(compiler_module.NVRTCCompiler, "_get_version", classmethod(lambda cls: nvrtc_ver))
    monkeypatch.setattr(
        compiler_module.NVRTCCompiler,
        "_resolve_ptxas_info",
        classmethod(lambda cls: ptxas_resolved),
    )

    info = compiler_module.NVRTCCompiler._get_ptxas_info()
    assert (info is not None) == bool(expected_extra)
    assert compiler_module.NVRTCCompiler._cache_key_extra() == expected_extra


def test_strip_unused_ptx_globals_unit():
    sample_ptx = (
        ".version 8.5\n"
        ".target sm_80\n"
        ".global .align 4 .u32 dead_scalar = 1;\n"
        ".global .align 4 .b8 dead_multiline[4] = {\n"
        "  1, /* ; not end */\n"
        "  2, 3, 4\n"
        "};\n"
        ".global .align 4 .u32 leaf_table[2] = {10, 20};\n"
        ".global .align 8 .u64 ptr_to_leaf = leaf_table;\n"
        ".global .align 4 .u32 keep_by_arg = 7;\n"
        ".global .align 4 .u32 multi_a, multi_b;\n"
        ".visible .global .align 4 .u32 vis_global = 2;\n"
        ".extern .global .align 4 .u32 ext_global;\n"
        ".const .align 4 .u32 meta_const = 42;\n"
        "/* .global .u32 inside_comment = 0; */\n"
        ".visible .entry kern() {\n"
        '  // "{ fake brace"\n'
        "  mov.u64 %rd1, ptr_to_leaf;\n"
        "  ret;\n"
        "}\n"
    )
    stripped = compiler_module._strip_unused_ptx_globals(sample_ptx, keep_symbols=("keep_by_arg",))
    assert "dead_scalar" not in stripped
    assert "dead_multiline" not in stripped
    assert "leaf_table" in stripped
    assert "ptr_to_leaf" in stripped
    assert "keep_by_arg" in stripped
    assert "multi_a, multi_b" in stripped
    assert "vis_global" in stripped
    assert "ext_global" in stripped
    assert "meta_const" in stripped
    assert "inside_comment" in stripped
    assert ".visible .entry kern()" in stripped


def test_nvrtc_strip_unused_ptx_globals(tmp_path):
    from humming.utils import nvrtc

    try:
        binary_path = nvrtc.may_build_nvrtc_compile_binary()
        nvrtc_lib_path = nvrtc.get_nvrtc_library_path()
    except Exception as error:
        pytest.skip(f"NVRTC toolchain unavailable: {error}")

    source = tmp_path / "globals.cu"
    source.write_text(
        "struct Constants {\n"
        "  static constexpr int kDeadMember = 123;\n"
        "  static constexpr int kUsedInline = 456;\n"
        "};\n"
        "static constexpr int kDeadGlobal = 789;\n"
        "static __device__ int kTransitiveLeaf[4] = {10, 20, 30, 40};\n"
        "static __device__ int *kTransitivePtr = kTransitiveLeaf;\n"
        'extern "C" __constant__ int kUnusedMetadataConst = 55;\n'
        'extern "C" __constant__ int kUsedConst = 77;\n'
        'extern "C" __global__ void kern(int *out, int idx) {\n'
        "  *out = kTransitivePtr[idx & 3] + Constants::kUsedInline + kUsedConst;\n"
        "}\n"
    )
    raw_ptx = tmp_path / "raw.ptx"
    res_raw = subprocess.run(
        [
            binary_path,
            "--nvrtc-path",
            nvrtc_lib_path,
            "--input",
            str(source),
            "--ptx",
            "--output",
            str(raw_ptx),
            "--",
            "--gpu-architecture=compute_80",
            "-std=c++17",
            "-default-device",
        ],
        capture_output=True,
        text=True,
    )
    assert res_raw.returncode == 0, res_raw.stderr

    raw_bytes = raw_ptx.read_bytes()
    assert not raw_bytes.endswith(b"\x00")

    raw_text = raw_bytes.decode("utf-8")
    stripped_text = compiler_module._strip_unused_ptx_globals(raw_text)
    assert "kDeadMember" in raw_text and "kDeadGlobal" in raw_text
    assert "kDeadMember" not in stripped_text
    assert "kDeadGlobal" not in stripped_text
    assert "kUsedInline" not in stripped_text
    assert "kTransitiveLeaf" in stripped_text
    assert "kTransitivePtr" in stripped_text
    assert "kUnusedMetadataConst" in stripped_text
    assert "kUsedConst" in stripped_text

    ptxas_info = compiler_module.NVRTCCompiler._get_ptxas_info()
    if ptxas_info is not None:
        stripped_ptx = tmp_path / "stripped.ptx"
        stripped_ptx.write_text(stripped_text, encoding="utf-8")
        cubin_path = tmp_path / "stripped.cubin"
        res_ptxas = subprocess.run(
            [ptxas_info[0], "-arch=sm_80", "-O3", str(stripped_ptx), "-o", str(cubin_path)],
            capture_output=True,
            text=True,
        )
        assert res_ptxas.returncode == 0, res_ptxas.stderr
        assert cubin_path.is_file() and cubin_path.stat().st_size > 0


def test_launcher_tma_cache_handles_shape_and_non_contiguous_inputs():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from humming.device import current_device
    from humming.layer import HummingLayer

    if current_device.sm_version != 90:
        pytest.skip("the tuning config below uses WGMMA, which is SM90-only")

    torch.manual_seed(0)
    layer = HummingLayer(
        shape_n=256,
        shape_k=256,
        weight_config={"quant_method": "humming", "dtype": "int4", "group_size": 128},
        torch_dtype=torch.bfloat16,
    ).cuda()
    layer.load_from_unquantized(torch.randn(256, 256, device="cuda", dtype=torch.bfloat16))
    layer.transform()

    tuning = {
        "mma_type": "wgmma",
        "block_shape": (64, 128, 64),
        "warp_shape": (64, 32, 64),
        "num_stages": 3,
        "use_tma": True,
        "use_tma_c": True,
        "use_warp_spec": True,
    }

    x_full = torch.randn(64, 256, dtype=torch.bfloat16, device="cuda")
    out_first = layer(x_full, tuning_config=tuning)
    out_cached = layer(x_full, tuning_config=tuning)
    torch.testing.assert_close(out_cached, out_first, atol=0.0, rtol=0.0)

    # Slices share x_full.data_ptr() with different row counts; TMA cache keys must distinguish dims.
    for rows in (16, 32, 48):
        x_slice = x_full[:rows]
        assert x_slice.data_ptr() == x_full.data_ptr()
        out_slice = layer(x_slice, tuning_config=tuning)
        torch.testing.assert_close(out_slice, out_first[:rows], atol=0.0, rtol=0.0)

    # Non-contiguous inputs must still materialize contiguous storage cleanly.
    x_noncontig = x_full.t().contiguous().t()
    assert not x_noncontig.is_contiguous()
    out_noncontig = layer(x_noncontig, tuning_config=tuning)
    torch.testing.assert_close(out_noncontig, out_first, atol=0.0, rtol=0.0)


def _mma_cubin(sass, mercury):
    """Minimal ELF64 with a high .text index and a two-word Mercury bitmap."""
    names = b"\0.shstrtab\0.text.test\0.nv.capmerc.text.test\0"
    text_index = 19
    count = text_index + 1 + int(mercury is not None)
    data = bytearray(64 + 64 * count)
    struct.pack_into("<4sBB", data, 0, b"\x7fELF", 2, 1)
    struct.pack_into("<H", data, 18, 0xBE)
    struct.pack_into("<QIHHHHHH", data, 40, 64, 121 << 8, 64, 0, 0, 64, count, 1)

    def section(index, name, kind, flags, payload):
        struct.pack_into(
            "<IIQQQQ", data, 64 + index * 64, names.index(name), kind, flags, 0, len(data), len(payload)
        )
        data.extend(payload)

    section(1, b".shstrtab", 3, 0, names)
    instructions = [sass] if isinstance(sass, int) else sass
    section(text_index, b".text.test", 1, 4, b"".join(op.to_bytes(16, "little") for op in instructions))
    if mercury is not None:
        header = struct.pack("<IIIII", text_index, 0xC0000001, 33, 0xFFFFFFF8, 1)
        # Unknown records and non-word-aligned MMA starts are allowed.
        payload = header + bytes.fromhex("ff ff") + mercury
        section(text_index + 1, b".nv.capmerc.text.test", 0x70000016, 0, payload)
    return bytes(data)


@pytest.mark.parametrize(
    ("opcode", "prefix", "a_bit", "b_bit"),
    [
        (0x27A, "02 5a 1a 26 f8 00 81 22 02", 57, 61),
        (0x47A, "02 5a 16 26 f8 00 01 80 08", 63, 67),
        (0x47F, "02 5a 14 26 f8 00 00 01 00", 62, 65),
    ],
)
@pytest.mark.parametrize("side", ["a", "b", "ab"])
def test_mma_patch_updates_mercury_and_sass(tmp_path, opcode, prefix, a_bit, b_bit, side):
    from humming.utils.cubin import patch_cubin, patch_cubin_bytes

    fp4 = opcode == 0x47F
    mode = ("mma_e0m3_" if fp4 else "mma_e3m4_") + side
    sass = opcode | (1 << 120 if fp4 else 3 << 78)
    record = bytes.fromhex(prefix).ljust(32, b"\0")
    original = _mma_cubin(sass, record)
    expected = int.from_bytes(record, "little")
    for operand, bit, low, high in [("a", a_bit, 78, 82), ("b", b_bit, 79, 84)]:
        if operand in side:
            sass ^= 1 << low
            if not fp4:
                sass ^= 1 << high
            expected ^= (1 if fp4 else 3) << bit
    updated = _mma_cubin(sass, expected.to_bytes(32, "little"))
    assert patch_cubin_bytes(original, mode, dry_run=True) == (original, 1)
    assert patch_cubin_bytes(original, mode) == (updated, 1)
    assert patch_cubin_bytes(updated, mode) == (updated, 0)
    path = tmp_path / "kernel.cubin"
    path.write_bytes(original)
    assert patch_cubin(path, mode) == 1
    assert path.read_bytes() == updated


def test_mma_patch_mixed_stream():
    from humming.utils.cubin import patch_cubin_bytes

    qmma = 0x27A | (3 << 78)
    omma = 0x47F | (1 << 120)
    plain = bytes.fromhex("02 5a 1a 26 f8 00 81 22 02").ljust(32, b"\0")
    scaled = bytes.fromhex("02 5a 14 26 f8 00 00 01 00").ljust(32, b"\0")
    gap = bytes.fromhex("02 5a 00 26 ff ff")
    original = _mma_cubin([qmma, omma], plain + gap + scaled)
    updated = _mma_cubin(
        [0x27A | (1 << 82) | (1 << 84), omma], plain[:7] + b"\x44" + plain[8:] + gap + scaled
    )
    assert patch_cubin_bytes(original, "mma_e3m4_ab") == (updated, 1)


@pytest.mark.parametrize(
    "failure",
    [
        "index",
        "truncated",
        "format",
        "extra",
        "missing_record",
        "overlap",
        "order",
        "other_mode",
        "fixed_bits",
    ],
)
def test_mma_patch_rejects_inconsistent_mercury(tmp_path, failure):
    from humming.utils.cubin import patch_cubin, patch_cubin_bytes

    record = bytes.fromhex("02 5a 1a 26 f8 00 81 22 02").ljust(32, b"\0")
    sass = [0x27A | (3 << 78)]
    if failure == "truncated":
        record = record[:-1]
    elif failure == "format":
        record = record[:7] + b"\x20" + record[8:]
    elif failure == "extra":
        record += record
    elif failure == "missing_record":
        record = b""
    elif failure == "overlap":
        sass *= 2
        record = record[:16] + record
    elif failure == "order":
        sass.append(0x27A | (1 << 79))
        record = record[:7] + b"\x20" + record[8:] + record
    elif failure == "other_mode":
        sass.append(0x47F | (1 << 120))
    elif failure == "fixed_bits":
        record = record[:5] + b"\x01" + record[6:]
    original = _mma_cubin(sass, record)
    if failure == "index":
        original = original.replace(struct.pack("<II", 19, 0xC0000001), struct.pack("<II", 18, 0xC0000001))
    path = tmp_path / "kernel.cubin"
    path.write_bytes(original)
    with pytest.raises(RuntimeError, match="Mercury"):
        patch_cubin(path, "mma_e3m4_ab")
    assert path.read_bytes() == original
    with pytest.raises(RuntimeError, match="Mercury"):
        patch_cubin_bytes(original, "mma_e3m4_ab")


def test_mma_patch_native_only_cubin():
    from humming.utils.cubin import patch_cubin_bytes

    original = _mma_cubin(0x27A | (3 << 78), None)
    expected = _mma_cubin(0x27A | (1 << 82) | (1 << 84), None)
    assert patch_cubin_bytes(original, "mma_e3m4_ab") == (expected, 1)
