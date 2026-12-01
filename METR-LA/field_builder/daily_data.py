"""Causal timeline and one-day support utilities for the daily pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np

from build_dynamic_steff_memory import load_window_archive


SPLITS = ("train", "val", "test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_checked(target: np.ndarray, seen: np.ndarray, start: int,
                   values: np.ndarray, tolerance: float, source: str) -> int:
    stop = start + len(values)
    if start < 0 or stop > len(target):
        raise ValueError(f"{source}: interval [{start},{stop}) is outside timeline")
    existing = seen[start:stop]
    if existing.any():
        delta = np.abs(target[start:stop][existing] - values[existing])
        if delta.size and float(delta.max()) > tolerance:
            raise ValueError(
                f"{source}: overlapping windows disagree; max_abs_diff={float(delta.max())}"
            )
    target[start:stop] = values
    seen[start:stop] = True
    return int(existing.sum())


def _split_lengths(data_dir: Path) -> Dict[str, int]:
    lengths: Dict[str, int] = {}
    archives = []
    try:
        for split in SPLITS:
            archive, x, y = load_window_archive(data_dir / f"{split}.npz")
            archives.append(archive)
            if len(x) != len(y):
                raise ValueError(f"{split}: x/y sample counts differ")
            lengths[split] = len(x)
    finally:
        for archive in archives:
            archive.close()
    return lengths


def reconstruct_timeline(data_dir: Path, input_len: int = 48,
                         output_len: int = 48, tolerance: float = 1e-5
                         ) -> Tuple[np.ndarray, Dict[str, np.ndarray], dict]:
    """Reconstruct the global observed sequence from overlapping x/y windows.

    A split sample ``i`` is assigned global history start
    ``split_offset + i``.  Its forecast origin is therefore
    ``split_offset + i + input_len``.  Every x and y value is written into the
    same timeline and checked on overlap; this prevents silently assuming a
    wrong stride or split offset.
    """
    lengths = _split_lengths(data_dir)
    total_samples = sum(lengths.values())
    timeline_len = total_samples + input_len + output_len - 1
    timeline = np.zeros((timeline_len, 1, 3), dtype=np.float32)
    seen = np.zeros(timeline_len, dtype=bool)
    nodes = None
    overlap_count = 0
    split_origins: Dict[str, np.ndarray] = {}
    split_reports = {}
    offset = 0
    for split in SPLITS:
        path = data_dir / f"{split}.npz"
        archive, x_obj, y_obj = load_window_archive(path)
        try:
            if nodes is None:
                nodes = int(x_obj.shape[2])
                timeline = np.zeros((timeline_len, nodes, 3), dtype=np.float32)
            elif int(x_obj.shape[2]) != nodes:
                raise ValueError(f"{split}: node count differs from previous split")
            origins = offset + input_len + np.arange(len(x_obj), dtype=np.int64)
            split_origins[split] = origins
            checked = 0
            for i in range(len(x_obj)):
                x = np.asarray(x_obj[i], dtype=np.float32)
                y = np.asarray(y_obj[i], dtype=np.float32)
                if x.shape != (input_len, nodes, 3):
                    raise ValueError(f"{split}[{i}] x shape {x.shape} is not {(input_len, nodes, 3)}")
                if y.shape != (output_len, nodes, 3):
                    raise ValueError(f"{split}[{i}] y shape {y.shape} is not {(output_len, nodes, 3)}")
                checked += _write_checked(
                    timeline, seen, offset + i, x, tolerance, f"{split}[{i}].x"
                )
                checked += _write_checked(
                    timeline, seen, offset + i + input_len, y, tolerance,
                    f"{split}[{i}].y"
                )
            split_reports[split] = {"samples": len(x_obj), "overlap_values_checked": checked}
        finally:
            archive.close()
        offset += len(x_obj)
    if not seen.all():
        missing = np.flatnonzero(~seen)
        raise ValueError(f"timeline has {len(missing)} missing positions; first={missing[:10].tolist()}")
    # Check the calendar channels are globally consistent across nodes.
    if not np.allclose(timeline[..., 1], timeline[:, :1, 1]):
        raise ValueError("minute_of_day is not consistent across nodes")
    if not np.allclose(timeline[..., 2], timeline[:, :1, 2]):
        raise ValueError("day_of_week is not consistent across nodes")
    report = {
        "input_len": input_len,
        "output_len": output_len,
        "timeline_shape": list(timeline.shape),
        "split_lengths": lengths,
        "split_reports": split_reports,
        "overlap_tolerance": tolerance,
        "origin_definition": "split_offset + input_len + sample_index",
        "support_definition": "timeline[origin-288:origin]",
        "future_definition": "timeline[origin:origin+48]",
    }
    return timeline, split_origins, report


def reconstruct_timeline_prefix(
    data_dir: Path, input_len: int = 48, output_len: int = 48,
    limits: Dict[str, int] | None = None, tolerance: float = 1e-5,
    splits: Iterable[str] = SPLITS,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], dict]:
    """Reconstruct only split prefixes for a bounded smoke run.

    The supplied object-dtype NPZs are forward-only streams, so this mode
    avoids scanning the unused tail.  Each split receives an independent
    compact timeline; this prevents a truncated train prefix from being
    treated as temporally adjacent to a truncated validation prefix.  A full
    run should continue to use :func:`reconstruct_timeline`.
    """
    limits = limits or {}
    selected_splits = tuple(splits)
    unknown = set(selected_splits) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown split(s): {sorted(unknown)}")
    lengths = _split_lengths(data_dir)
    timelines: Dict[str, np.ndarray] = {}
    split_origins: Dict[str, np.ndarray] = {}
    split_reports = {}
    nodes = None
    for split in SPLITS:
        if split not in selected_splits:
            continue
        requested = int(limits.get(split, 0))
        count = lengths[split] if requested <= 0 else min(requested, lengths[split])
        path = data_dir / f"{split}.npz"
        archive, x_obj, y_obj = load_window_archive(path)
        try:
            current_nodes = int(x_obj.shape[2])
            if nodes is None:
                nodes = current_nodes
            elif current_nodes != nodes:
                raise ValueError(f"{split}: node count differs from previous split")
            timeline_len = count + input_len + output_len - 1
            timeline = np.zeros((timeline_len, current_nodes, 3), dtype=np.float32)
            seen = np.zeros(timeline_len, dtype=bool)
            checked = 0
            for i in range(count):
                x = np.asarray(x_obj[i], dtype=np.float32)
                y = np.asarray(y_obj[i], dtype=np.float32)
                if x.shape != (input_len, current_nodes, 3):
                    raise ValueError(f"{split}[{i}] x shape {x.shape} is invalid")
                if y.shape != (output_len, current_nodes, 3):
                    raise ValueError(f"{split}[{i}] y shape {y.shape} is invalid")
                checked += _write_checked(
                    timeline, seen, i, x, tolerance, f"{split}[{i}].x"
                )
                checked += _write_checked(
                    timeline, seen, i + input_len, y, tolerance,
                    f"{split}[{i}].y"
                )
            if not seen.all():
                missing = np.flatnonzero(~seen)
                raise ValueError(f"{split}: prefix has {len(missing)} missing positions")
            if not np.allclose(timeline[..., 1], timeline[:, :1, 1]):
                raise ValueError(f"{split}: minute_of_day differs across nodes")
            if not np.allclose(timeline[..., 2], timeline[:, :1, 2]):
                raise ValueError(f"{split}: day_of_week differs across nodes")
            timelines[split] = timeline
            split_origins[split] = input_len + np.arange(count, dtype=np.int64)
            split_reports[split] = {
                "samples_available": lengths[split], "samples_loaded": count,
                "truncated": count < lengths[split],
                "overlap_values_checked": checked,
            }
        finally:
            archive.close()
    return timelines, split_origins, {
        "mode": "prefix_limited",
        "split_lengths": lengths,
        "split_reports": split_reports,
        "origin_definition": "input_len + sample_index within each independent split timeline",
        "support_definition": "split_timeline[origin-support_len:origin]",
        "future_definition": "split_timeline[origin:origin+output_len]",
        "full_reconstruction_required_for_final_claim": True,
    }


def save_origin_index(out_dir: Path, origins: Dict[str, np.ndarray]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "split_origin_index.npz",
        **{f"{name}_origin": values for name, values in origins.items()},
    )


def load_daily_fields(field_dir: Path, split: str, origins: np.ndarray,
                      nodes: int, dim: int) -> np.ndarray:
    values = np.load(field_dir / f"dynamic_day_field_{split}.npy", mmap_mode="r")
    stored_origins = np.load(field_dir / f"origin_index_{split}.npy")
    if values.ndim != 3 or values.shape[1:] != (nodes, dim):
        raise ValueError(f"{split} daily field has shape {values.shape}")
    mapping = {int(origin): i for i, origin in enumerate(stored_origins.tolist())}
    missing = [int(origin) for origin in origins if int(origin) not in mapping]
    if missing:
        raise KeyError(f"{split} daily field is missing origins: {missing[:5]}")
    return np.asarray(values[[mapping[int(origin)] for origin in origins]], dtype=np.float32)


def fit_train_scaler(timeline: np.ndarray, train_origins: np.ndarray,
                     support_len: int = 288) -> Tuple[float, float]:
    end = int(train_origins[-1]) if len(train_origins) else 0
    start = max(0, int(train_origins[0]) - support_len) if len(train_origins) else 0
    values = timeline[start:end, ..., 0].astype(np.float64)
    if values.size == 0:
        raise ValueError("cannot fit scaler without training observations")
    return float(values.mean()), float(max(values.std(), 1e-6))


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
