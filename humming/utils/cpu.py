"""CPU and memory limits shared by JIT compilation and the CI startup report."""

import os
import re
from collections.abc import Iterator
from pathlib import Path

_MIB = 1024 * 1024
_GIB = 1024 * _MIB
_DEFAULT_MAX_BUILD_WORKERS = 48
_DEFAULT_CPU_UTILIZATION = 0.8
_MEMORY_PER_WORKER_BYTES = 512 * _MIB
_MIN_MEMORY_RESERVE_BYTES = 4 * _GIB
_MEMORY_RESERVE_RATIO = 0.10
_CGROUP_V1_UNLIMITED_BYTES = 1 << 60


def _read_text(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _decode_mount_path(value: str) -> Path:
    return Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value))


def _iter_cgroup_directories(controller: str) -> Iterator[tuple[str, Path]]:
    memberships: dict[str, Path] = {}
    for line in _read_text(Path("/proc/self/cgroup")).splitlines():
        _, controllers, path = line.split(":", 2)
        if not controllers or controller in controllers.split(","):
            memberships["cgroup2" if not controllers else "cgroup"] = Path(path)

    for line in _read_text(Path("/proc/self/mountinfo")).splitlines():
        mount, separator, filesystem = line.partition(" - ")
        if not separator:
            continue
        fields = filesystem.split()
        filesystem_type = fields[0]
        if filesystem_type not in memberships:
            continue
        if filesystem_type == "cgroup" and controller not in fields[2].split(","):
            continue
        mount_fields = mount.split()
        root = _decode_mount_path(mount_fields[3])
        mount_point = _decode_mount_path(mount_fields[4])
        membership = memberships[filesystem_type]
        try:
            relative_path = membership.relative_to(root)
        except ValueError:
            # A cgroup namespace can expose membership relative to its own root.
            relative_path = membership.relative_to("/")
        if ".." in relative_path.parts:
            relative_path = Path(".")
        directory = mount_point / relative_path
        while True:
            yield filesystem_type, directory
            if directory == mount_point:
                break
            directory = directory.parent


def _read_stat_field(path: Path, key: str) -> int:
    for line in _read_text(path).splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == key:
            try:
                return int(parts[1])
            except ValueError:
                return 0
    return 0


def get_cgroup_cpu_count() -> int | None:
    limits: list[int] = []
    for filesystem_type, directory in _iter_cgroup_directories("cpu"):
        try:
            if filesystem_type == "cgroup2":
                quota, period = _read_text(directory / "cpu.max").split()
            else:
                quota = _read_text(directory / "cpu.cfs_quota_us")
                period = _read_text(directory / "cpu.cfs_period_us")
            if int(quota) > 0 and int(period) > 0:
                limits.append(max(1, int(quota) // int(period)))
        except ValueError:
            pass  # Missing or unlimited quota.
    return min(limits) if limits else None


def get_cgroup_available_memory_bytes() -> int | None:
    available_limits: list[int] = []
    for filesystem_type, directory in _iter_cgroup_directories("memory"):
        try:
            if filesystem_type == "cgroup2":
                limit_bytes = int(_read_text(directory / "memory.max"))
                usage_bytes = int(_read_text(directory / "memory.current"))
                reclaimable_bytes = _read_stat_field(directory / "memory.stat", "inactive_file")
            else:
                limit_bytes = int(_read_text(directory / "memory.limit_in_bytes"))
                if limit_bytes >= _CGROUP_V1_UNLIMITED_BYTES:
                    continue
                usage_bytes = int(_read_text(directory / "memory.usage_in_bytes"))
                reclaimable_bytes = _read_stat_field(directory / "memory.stat", "total_inactive_file")
            if limit_bytes > 0:
                active_usage = max(0, usage_bytes - reclaimable_bytes)
                available_limits.append(max(0, limit_bytes - active_usage))
        except ValueError:
            pass  # Missing or unlimited memory limit.
    return min(available_limits) if available_limits else None


def get_host_available_memory_bytes() -> int | None:
    for line in _read_text(Path("/proc/meminfo")).splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1]) * 1024
                except ValueError:
                    return None
    return None


def get_available_memory_bytes() -> int | None:
    host_mem = get_host_available_memory_bytes()
    cgroup_mem = get_cgroup_available_memory_bytes()
    if host_mem is None:
        return cgroup_mem
    if cgroup_mem is None:
        return host_mem
    return min(host_mem, cgroup_mem)


def get_cpu_affinity_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def get_available_cpu_count() -> int:
    available = min(os.cpu_count() or 1, get_cpu_affinity_count())
    quota = get_cgroup_cpu_count()
    return max(1, min(available, quota)) if quota is not None else max(1, available)


def _get_memory_build_worker_limit(available_memory_bytes: int | None) -> int | None:
    if available_memory_bytes is None:
        return None
    reserve_bytes = max(_MIN_MEMORY_RESERVE_BYTES, int(available_memory_bytes * _MEMORY_RESERVE_RATIO))
    usable_bytes = max(0, available_memory_bytes - reserve_bytes)
    return max(1, usable_bytes // _MEMORY_PER_WORKER_BYTES)


def get_parallel_build_workers() -> int:
    available_cpus = get_available_cpu_count()
    if os.environ.get("HUMMING_DISABLE_PARALLEL_BUILD", "0") == "1":
        return 1
    value = os.environ.get("HUMMING_MAX_PARALLEL_BUILD_WORKERS")
    if value is None:
        cpu_limit = max(1, int(available_cpus * _DEFAULT_CPU_UTILIZATION))
        mem_limit = _get_memory_build_worker_limit(get_available_memory_bytes())
        worker_limit = min(cpu_limit, _DEFAULT_MAX_BUILD_WORKERS)
        if mem_limit is not None:
            worker_limit = min(worker_limit, mem_limit)
        return max(1, worker_limit)
    try:
        requested = int(value)
        if requested > 0:
            return min(available_cpus, requested)
    except ValueError:
        pass
    raise ValueError("HUMMING_MAX_PARALLEL_BUILD_WORKERS must be a positive integer")


if __name__ == "__main__":
    available_mem = get_available_memory_bytes()
    mem_gib = f"{available_mem / _GIB:.1f} GiB" if available_mem is not None else "unknown"
    print(f"System CPU threads: {os.cpu_count() or 1}")
    print(f"CPU affinity threads: {get_cpu_affinity_count()}")
    print(f"Cgroup CPU quota threads (rounded down, minimum 1): {get_cgroup_cpu_count() or 'unlimited'}")
    print(f"Available CPU threads: {get_available_cpu_count()}")
    print(f"Available memory: {mem_gib}")
    print(f"Parallel compilation worker limit: {get_parallel_build_workers()}")
