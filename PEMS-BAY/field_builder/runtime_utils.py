"""Lightweight wall-clock, memory and disk-I/O measurements for experiments."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import time
from pathlib import Path
from typing import Callable, Optional

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_size(path: Path) -> int:
    path = Path(path)
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def current_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux reports KiB, macOS reports bytes.
    return value * 1024 if os.uname().sysname == "Linux" else value


def begin_gpu_measurement(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def peak_gpu_bytes(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated(device))
    return 0


def measure_phase(name: str, fn: Callable[[], object], *, device: torch.device,
                  output_dir: Optional[Path] = None,
                  samples: Optional[int] = None):
    """Run ``fn`` and return ``(result, timing_record)``."""
    before_disk = tree_size(output_dir) if output_dir is not None else 0
    begin_gpu_measurement(device)
    started = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - started
    after_disk = tree_size(output_dir) if output_dir is not None else before_disk
    record = {
        "name": name,
        "wall_clock_seconds": elapsed,
        "gpu_peak_memory_bytes": peak_gpu_bytes(device),
        "cpu_peak_rss_bytes": current_rss_bytes(),
        "disk_bytes_before": before_disk,
        "disk_bytes_after": after_disk,
        "disk_bytes_delta": after_disk - before_disk,
    }
    if samples is not None:
        record["samples"] = int(samples)
        record["samples_per_second"] = float(samples / elapsed) if elapsed > 0 else 0.0
    return result, record


def write_runtime(path: Path, *, phases, cache_hits=0, cache_reuses=0,
                  metadata=None) -> None:
    phases = list(phases)
    total = sum(float(row.get("wall_clock_seconds", 0.0)) for row in phases)
    payload = {
        "format": "daily_runtime_v1",
        "total_measured_seconds": total,
        "cache_hits": int(cache_hits),
        "cache_reuses": int(cache_reuses),
        "phases": phases,
        "metadata": metadata or {},
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
