#!/usr/bin/env python3
"""Fail before training if a field, baseline or exact Top-1 cache is mismatched."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--allow-cache-missing", action="store_true")
    parser.add_argument("--skip-cache", action="store_true",
                        help="verify field and baseline only; do not inspect the retrieval cache")
    args = parser.parse_args()
    field = args.field.resolve()
    manifest_path = field / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    field_stats = {}
    for split in ("train", "val", "test"):
        path = field / f"dynamic_day_field_{split}.npy"
        array = np.load(path, mmap_mode="r")
        stat = path.stat()
        field_stats[split] = {
            "shape": list(array.shape), "dtype": str(array.dtype),
            "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        }
        np.load(field / f"origin_index_{split}.npy", mmap_mode="r")
    np.load(field / "timeline.npy", mmap_mode="r")
    checkpoint = torch.load(args.baseline, map_location="cpu", weights_only=False)
    training = checkpoint.get("training_args", {})
    recorded_raw = training.get("field_dir", "")
    recorded = Path(str(recorded_raw)).expanduser()
    if not recorded.is_absolute() or recorded.resolve() != field:
        if recorded.parts[-2:] != field.parts[-2:]:
            raise ValueError(
                f"baseline checkpoint field_dir={str(recorded)!s} does not match FIELD={str(field)!s}")
        print(f"WARNING: baseline recorded field_dir={str(recorded)!s} but FIELD={str(field)!s}; "
              f"accepted because the trailing components {recorded.parts[-2:]} match. "
              f"Confirm this is the same field directory relocated to a new project root.", flush=True)
    if training.get("context_mode") != "history_sequence":
        raise ValueError("baseline checkpoint context_mode is not history_sequence")
    if args.skip_cache:
        print("FIELD_AND_BASELINE_OK; retrieval cache check skipped", flush=True)
        return
    if not args.cache.is_file():
        if args.allow_cache_missing:
            print("FIELD_AND_BASELINE_OK; retrieval cache will be built", flush=True)
            return
        raise FileNotFoundError(args.cache)
    with np.load(args.cache, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
    expected = {
        "version": 10,
        "node_time_policy": "float32_exact_all_nodes_all_causal_train_starts_v1",
        "test_retrieval_bank": "train",
        "fit_samples": 200000,
        "shrinkage": 0.05,
        "retrieval_exclusion_zone": 95,
        "fields": field_stats,
    }
    if metadata != expected:
        differences = [key for key in expected if key != "fields" and metadata.get(key) != expected[key]]
        for split in ("train", "val", "test"):
            cached = metadata.get("fields", {}).get(split, {})
            for key, value in field_stats[split].items():
                if cached.get(key) != value:
                    differences.append(f"fields.{split}.{key}: cache={cached.get(key)!r}, current={value!r}")
        raise ValueError(f"retrieval cache metadata mismatch: {differences}; {args.cache}")
    print("FIELD_BASELINE_CACHE_PAIR_OK", flush=True)


if __name__ == "__main__":
    main()
