"""Persistent disk cache for experimental autotuning results."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Iterable, Mapping
from enum import Enum
from pathlib import Path
from typing import Any

import humming.utils.jit as jit_utils
from humming.config import ComputeConfig, LayerConfig
from humming.jit.compiler import Compiler
from humming.tune.candidate import DeviceProfile, TuningProblem
from humming.utils.cubin import is_cubin_patch_enabled

__all__ = [
    "TUNE_CACHE_DIR_ENV",
    "TUNE_CACHE_IGNORE_CUDA_HASH_ENV",
    "TuningCache",
    "get_cuda_code_id",
    "get_tune_cache_dir",
    "should_ignore_cuda_hash",
]

TUNE_CACHE_DIR_ENV = "HUMMING_TUNE_CACHE_DIR"
TUNE_CACHE_IGNORE_CUDA_HASH_ENV = "HUMMING_TUNE_CACHE_IGNORE_CUDA_HASH"
_CACHE_SCHEMA_VERSION = 2

_CUDA_CODE_ID_LOCK = threading.Lock()
_CUDA_CODE_ID_CACHE: dict[str, tuple[tuple[tuple[str, int, int], ...], str]] = {}


def _is_env_truthy(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def should_ignore_cuda_hash() -> bool:
    """Return True when the environment requests ignoring CUDA code hash checks."""
    return _is_env_truthy(TUNE_CACHE_IGNORE_CUDA_HASH_ENV)


def get_tune_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve the tuning cache directory (explicit arg > env var > default cache/tune)."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get(TUNE_CACHE_DIR_ENV)
    if env_dir:
        return Path(env_dir).expanduser()
    return Path(jit_utils.get_humming_cache_dir()) / "tune"


def get_cuda_code_id(include_dir: str | Path | None = None) -> str:
    """Compute a combined SHA-256 digest of all CUDA (.cu/.cuh) source files."""
    root = Path(Compiler.humming_include_dir() if include_dir is None else include_dir).resolve()
    root_key = str(root)

    cuda_files: list[tuple[str, Path]] = []
    if root.exists():
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix in (".cu", ".cuh"):
                cuda_files.append((path.relative_to(root).as_posix(), path))

    stat_snapshot: list[tuple[str, int, int]] = []
    for rel_path, path in cuda_files:
        st = path.stat()
        stat_snapshot.append((rel_path, st.st_mtime_ns, st.st_size))
    snapshot_key = tuple(stat_snapshot)

    with _CUDA_CODE_ID_LOCK:
        cached = _CUDA_CODE_ID_CACHE.get(root_key)
        if cached is not None and cached[0] == snapshot_key:
            return cached[1]

    hasher = hashlib.sha256()
    for rel_path, path in cuda_files:
        hasher.update(rel_path.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    digest = hasher.hexdigest()

    with _CUDA_CODE_ID_LOCK:
        _CUDA_CODE_ID_CACHE[root_key] = (snapshot_key, digest)
    return digest


def _to_json_compatible(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (tuple, list)):
        return [_to_json_compatible(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _to_json_compatible(v) for k, v in value.items()}
    return str(value)


def _restore_tuning_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(raw)
    for field in ("block_shape", "warp_shape"):
        if field in config and isinstance(config[field], list):
            config[field] = tuple(config[field])
    return config


def serialize_layer_config(layer_config: LayerConfig) -> dict[str, Any]:
    data = _to_json_compatible(layer_config.to_dict())
    data["use_ldmatrix_dequant"] = bool(layer_config.use_ldmatrix_dequant)
    data["use_native_dequant"] = bool(layer_config.use_native_dequant)
    data["use_cubin_patch"] = bool(is_cubin_patch_enabled())
    return data


def serialize_compute_config(problem: TuningProblem) -> dict[str, Any]:
    compute = ComputeConfig(
        gemm_type=problem.gemm_type,
        use_f16_accum=problem.use_f16_accum,
        use_batch_invariant=problem.use_batch_invariant,
        use_m_major_input_scale=problem.use_m_major_input_scale,
    )
    return _to_json_compatible(compute.to_dict())


def serialize_device_info(device: DeviceProfile) -> dict[str, Any]:
    return {
        "name": device.name,
        "sm_version": device.sm_version,
        "num_sms": device.num_sms,
        "max_smem_size": device.max_smem_size,
        "max_smem_per_sm": device.max_smem_per_sm,
        "max_threads_per_sm": device.max_threads_per_sm,
        "max_registers_per_sm": device.max_registers_per_sm,
        "l2_cache_size": device.l2_cache_size,
        "is_ppu": device.is_ppu,
    }


class TuningCache:
    """Disk-backed cache for single-M and range tuning results.

    Each cache entry stores:
      - ``layer_config``: serialized ``LayerConfig``
      - ``compute_config``: serialized ``ComputeConfig``
      - ``device``: basic device hardware properties
      - ``cuda_code_id``: combined SHA-256 hash of all CUDA source files
      - tuned result payload (intervals or point result)

    The cache filename is keyed by problem metadata + M bounds *without*
    ``cuda_code_id``, so setting ``HUMMING_TUNE_CACHE_IGNORE_CUDA_HASH=1`` (or
    ``ignore_cuda_hash=True``) can force-load cached entries even after CUDA
    source edits.
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        ignore_cuda_hash: bool | None = None,
        cuda_include_dir: str | Path | None = None,
    ):
        self._explicit_cache_dir = cache_dir
        self._explicit_ignore_cuda_hash = ignore_cuda_hash
        self._cuda_include_dir = cuda_include_dir

    @property
    def cache_dir(self) -> Path:
        return get_tune_cache_dir(self._explicit_cache_dir)

    @property
    def ignore_cuda_hash(self) -> bool:
        if self._explicit_ignore_cuda_hash is not None:
            return self._explicit_ignore_cuda_hash
        return should_ignore_cuda_hash()

    def get_cuda_code_id(self) -> str:
        return get_cuda_code_id(self._cuda_include_dir)

    def _build_metadata(
        self,
        problem: TuningProblem,
        *,
        search_key: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "layer_config": serialize_layer_config(problem.layer_config),
            "compute_config": serialize_compute_config(problem),
            "device": serialize_device_info(problem.device),
        }
        if search_key is not None:
            metadata["search"] = _to_json_compatible(dict(search_key))
        return metadata

    def _entry_path(
        self,
        problem: TuningProblem,
        *,
        kind: str,
        bounds: dict[str, Any],
        search_key: Mapping[str, Any] | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        metadata = self._build_metadata(problem, search_key=search_key)
        key_payload = {
            "version": _CACHE_SCHEMA_VERSION,
            "kind": kind,
            **metadata,
            **bounds,
        }
        canonical = json.dumps(key_payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
        prefix = f"sm{problem.device.sm_version}_{kind}"
        return self.cache_dir / f"{prefix}_{digest}.json", metadata

    def _read_entry(
        self,
        path: Path,
        *,
        expected_kind: str,
        expected_metadata: dict[str, Any],
        expected_bounds: dict[str, Any],
    ) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None

        if not isinstance(payload, dict):
            return None
        if payload.get("version") != _CACHE_SCHEMA_VERSION or payload.get("kind") != expected_kind:
            return None
        for field, expected_value in expected_metadata.items():
            if payload.get(field) != expected_value:
                return None
        for field, expected_value in expected_bounds.items():
            if payload.get(field) != expected_value:
                return None

        if not self.ignore_cuda_hash:
            if payload.get("cuda_code_id") != self.get_cuda_code_id():
                return None
        return payload

    def _write_entry(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                json.dump(payload, tmp_file, indent=2, sort_keys=True)
                tmp_file.flush()
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

    def load_range(
        self,
        problem: TuningProblem,
        min_m: int,
        max_m: int,
        *,
        anchors: Iterable[int] = (),
        search_key: Mapping[str, Any] | None = None,
    ) -> list[tuple[int, int, dict[str, Any]]] | None:
        bounds = {"min_m": int(min_m), "max_m": int(max_m), "anchors": sorted({int(a) for a in anchors})}
        path, metadata = self._entry_path(problem, kind="range", bounds=bounds, search_key=search_key)
        payload = self._read_entry(
            path, expected_kind="range", expected_metadata=metadata, expected_bounds=bounds
        )
        if payload is None:
            return None

        raw_intervals = payload.get("intervals")
        if not isinstance(raw_intervals, list) or not raw_intervals:
            return None
        intervals: list[tuple[int, int, dict[str, Any]]] = []
        try:
            for entry in raw_intervals:
                if not isinstance(entry, dict) or not isinstance(entry.get("config"), dict):
                    return None
                intervals.append(
                    (int(entry["min_m"]), int(entry["max_m"]), _restore_tuning_config(entry["config"]))
                )
        except (KeyError, TypeError, ValueError):
            return None
        return intervals

    def save_range(
        self,
        problem: TuningProblem,
        min_m: int,
        max_m: int,
        intervals: list[tuple[int, int, dict[str, Any]]],
        *,
        anchors: Iterable[int] = (),
        search_key: Mapping[str, Any] | None = None,
    ) -> Path:
        bounds = {"min_m": int(min_m), "max_m": int(max_m), "anchors": sorted({int(a) for a in anchors})}
        path, metadata = self._entry_path(problem, kind="range", bounds=bounds, search_key=search_key)
        payload = {
            "version": _CACHE_SCHEMA_VERSION,
            "kind": "range",
            "cuda_code_id": self.get_cuda_code_id(),
            **metadata,
            **bounds,
            "intervals": [
                {
                    "min_m": int(lower),
                    "max_m": int(upper),
                    "config": _to_json_compatible(config),
                }
                for lower, upper, config in intervals
            ],
        }
        self._write_entry(path, payload)
        return path

    def load_point(
        self,
        problem: TuningProblem,
        shape_m: int,
        *,
        search_key: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        bounds = {"shape_m": int(shape_m)}
        path, metadata = self._entry_path(problem, kind="point", bounds=bounds, search_key=search_key)
        payload = self._read_entry(
            path, expected_kind="point", expected_metadata=metadata, expected_bounds=bounds
        )
        if payload is None:
            return None

        raw_config = payload.get("config")
        if not isinstance(raw_config, dict):
            return None
        raw_finalists = payload.get("finalists")
        finalists = (
            [_restore_tuning_config(cfg) for cfg in raw_finalists if isinstance(cfg, dict)]
            if isinstance(raw_finalists, list)
            else []
        )
        return {
            "shape_m": int(shape_m),
            "config": _restore_tuning_config(raw_config),
            "finalists": finalists,
        }

    def save_point(
        self,
        problem: TuningProblem,
        shape_m: int,
        config: dict[str, Any],
        *,
        finalists: Iterable[dict[str, Any]] = (),
        search_key: Mapping[str, Any] | None = None,
    ) -> Path:
        bounds = {"shape_m": int(shape_m)}
        path, metadata = self._entry_path(problem, kind="point", bounds=bounds, search_key=search_key)
        payload = {
            "version": _CACHE_SCHEMA_VERSION,
            "kind": "point",
            "cuda_code_id": self.get_cuda_code_id(),
            **metadata,
            **bounds,
            "config": _to_json_compatible(config),
            "finalists": [_to_json_compatible(cfg) for cfg in finalists],
        }
        self._write_entry(path, payload)
        return path
