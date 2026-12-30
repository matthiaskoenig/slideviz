"""Cores, memory and GPUs the running job may use, and worker counts sized from them."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

CORES_EACH = 4  # cores one worker process is given
GB_EACH = 16.0  # memory one worker process is given
MEMINFO = Path("/proc/meminfo")
CGROUP_MAX, CGROUP_NOW = Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")


def cores() -> int:
    """Cores of the job: the SLURM task's, else the process's allowed set, else the machine's."""
    slurm = os.environ.get("SLURM_CPUS_PER_TASK", "")
    if slurm.isdigit() and int(slurm) > 0:
        return int(slurm)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def free_memory_gb() -> float:
    """Memory the job can still take in GB: available memory, capped by a cgroup or SLURM limit; inf if unknown."""
    free = float("inf")
    if MEMINFO.exists():
        for line in MEMINFO.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                free = int(line.split()[1]) / 1024**2
    if CGROUP_MAX.exists() and CGROUP_NOW.exists():
        limit = CGROUP_MAX.read_text().strip()
        if limit.isdigit():
            free = min(free, (int(limit) - int(CGROUP_NOW.read_text())) / 1024**3)
    slurm = os.environ.get("SLURM_MEM_PER_NODE", "")  # MB given to the SLURM job
    if slurm.isdigit():
        free = min(free, int(slurm) / 1024)
    return max(free, 0.0)


def gpus(limit: int | None = None) -> list[int]:
    """Torch device numbers of the GPUs to use: CUDA_VISIBLE_DEVICES when set, else every GPU nvidia-smi lists."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        count = len([v for v in visible.split(",") if v.strip()])
    else:
        try:
            listed = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                                    capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return []
        count = len(listed.split())
    return list(range(count if limit is None else min(limit, count)))


def workers(cores_each: int = CORES_EACH, gb_each: float = GB_EACH, most: int | None = None) -> int:
    """Worker processes the job's cores and free memory carry, at least 1 and at most `most`."""
    free = free_memory_gb()
    count = cores() // cores_each if free == float("inf") else min(cores() // cores_each, int(free // gb_each))
    return max(1, count if most is None else min(count, most))


def cores_per_job(jobs: int) -> int:
    """Cores each of several jobs running at once may use."""
    return max(1, cores() // max(1, jobs))
