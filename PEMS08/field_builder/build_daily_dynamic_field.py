#!/usr/bin/env python3
"""Train a train-only day encoder and export causal daily fields."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from daily_data import (
    fit_train_scaler, reconstruct_timeline, reconstruct_timeline_prefix,
    save_origin_index,
)
from model.daily import DailyDayEncoder
from runtime_utils import measure_phase, sha256_file, write_runtime


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


class DailyDataset(Dataset):
    def __init__(self, timeline, origins, mean, std, support_len):
        self.timeline = timeline
        self.origins = np.asarray(origins, dtype=np.int64)
        self.mean = mean
        self.std = std
        self.support_len = support_len

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        origin = int(self.origins[index])
        support = self.timeline[origin - self.support_len:origin].copy()
        support[..., 0] = (support[..., 0] - self.mean) / self.std
        target = (self.timeline[origin - 1, :, 0] - self.mean) / self.std
        return torch.from_numpy(support), torch.from_numpy(target.astype(np.float32))


def parse_args():
    p = argparse.ArgumentParser(description="Build causal 288-step daily fields")
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--adj_path", type=Path, default=None)
    p.add_argument("--support_len", type=int, default=288)
    p.add_argument("--input_len", type=int, default=48)
    p.add_argument("--output_len", type=int, default=48)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--consistency-loss-weight", type=float, default=0.02)
    p.add_argument("--no-global-temporal", action="store_true")
    p.add_argument("--no-global-spatial", action="store_true")
    p.add_argument("--no-local-spatial", action="store_true")
    p.add_argument("--no-local-temporal", action="store_true")
    p.add_argument("--no-local-branch", action="store_true")
    p.add_argument("--no-global-branch", action="store_true")
    p.add_argument("--max_train_samples", type=int, default=0)
    p.add_argument("--max_export_samples", type=int, default=0)
    p.add_argument("--cache_dtype", choices=("float16", "float32"), default="float16")
    p.add_argument("--reuse_cache", action="store_true")
    p.add_argument("--force_rebuild", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    return p.parse_args()


@torch.no_grad()
def encode_split(model, dataset, batch_size, device, output_path, dtype):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        pin_memory=device.type == "cuda")
    output_dtype = np.float16 if dtype == "float16" else np.float32
    field = np.lib.format.open_memmap(
        output_path, mode="w+", dtype=output_dtype,
        shape=(len(dataset), dataset.timeline.shape[1], model.d_model),
    )
    cursor = 0
    for support, _ in loader:
        support = support.to(device, non_blocking=device.type == "cuda")
        values = model(support).cpu().numpy().astype(output_dtype, copy=False)
        field[cursor:cursor + len(values)] = values
        cursor += len(values)
    field.flush()
    return {"path": str(output_path), "shape": list(field.shape), "dtype": str(field.dtype)}


def build_source_hashes(data_dir: Path, adj_path: Path, *, strong_hash: bool = True) -> dict:
    sources = {}
    for name in ("train.npz", "val.npz", "test.npz"):
        path = data_dir / name
        if not path.is_file():
            sources[name] = None
        elif strong_hash:
            sources[name] = sha256_file(path)
        else:
            stat = path.stat()
            sources[name] = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if not adj_path.is_file():
        sources["adjacent.npz"] = None
    elif strong_hash:
        sources["adjacent.npz"] = sha256_file(adj_path)
    else:
        stat = adj_path.stat()
        sources["adjacent.npz"] = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return sources


def build_cache_key(args, data_dir: Path, adj_path: Path, *, strong_hash: bool = True) -> str:
    sources = build_source_hashes(data_dir, adj_path, strong_hash=strong_hash)
    payload = {
        "format": "daily_field_cache_key_v2", "sources": sources,
        "support_len": args.support_len, "input_len": args.input_len,
        "output_len": args.output_len, "d_model": args.d_model,
        "num_heads": args.num_heads, "dropout": args.dropout,
        "encoder_architecture": "localglobal_steff_fulltime_spatial_v2",
        "epochs": args.epochs, "lr": args.lr, "weight_decay": args.weight_decay,
        "max_train_samples": args.max_train_samples,
        "max_export_samples": args.max_export_samples,
        "seed": args.seed, "cache_dtype": args.cache_dtype,
        "day_of_week_used": False,
    }
    if args.no_global_temporal:
        payload["no_global_temporal"] = True
    if args.no_global_spatial:
        payload["no_global_spatial"] = True
    if args.no_local_spatial:
        payload["no_local_spatial"] = True
    if args.no_local_temporal:
        payload["no_local_temporal"] = True
    if args.no_local_branch:
        payload["no_local_branch"] = True
    if args.no_global_branch:
        payload["no_global_branch"] = True
    if args.consistency_loss_weight != 0.02:
        payload["consistency_loss_weight"] = args.consistency_loss_weight
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cache_complete(out_dir: Path) -> bool:
    required = ["best_day_encoder.pt", "manifest.json", "runtime.json", "scaler.json"]
    return all((out_dir / name).is_file() for name in required) and all(
        (out_dir / f"dynamic_day_field_{split}.npy").is_file()
        and (out_dir / f"origin_index_{split}.npy").is_file()
        for split in ("train", "val", "test")
    )


def _full_split_timelines(data_dir: Path, input_len: int, output_len: int):
    timeline, origins, reconstruction = reconstruct_timeline(
        data_dir, input_len, output_len
    )
    return {split: timeline for split in ("train", "val", "test")}, origins, reconstruction


def main():
    args = parse_args()
    if args.consistency_loss_weight < 0:
        raise ValueError("--consistency-loss-weight must be nonnegative")
    seed_everything(args.seed)
    data_dir = args.data_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    print(
        f"[daily] device={device} cuda_available={torch.cuda.is_available()} "
        f"max_train_samples={args.max_train_samples} "
        f"max_export_samples={args.max_export_samples}",
        flush=True,
    )
    adj_path = (args.adj_path.expanduser().resolve()
                if args.adj_path else data_dir / "adjacent.npz")
    limits = {}
    if args.max_train_samples > 0:
        limits["train"] = args.max_train_samples
    if args.max_export_samples > 0:
        limits.update({"val": args.max_export_samples, "test": args.max_export_samples})
    limited_mode = bool(limits)
    requested_key = build_cache_key(
        args, data_dir, adj_path, strong_hash=not limited_mode
    )
    manifest_path = out_dir / "manifest.json"
    if args.reuse_cache and not args.force_rebuild and cache_complete(out_dir):
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("cache_key") == requested_key:
            runtime_path = out_dir / "runtime.json"
            runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
            runtime["cache_hits"] = int(runtime.get("cache_hits", 0)) + 1
            runtime["cache_reuses"] = int(runtime.get("cache_reuses", 0)) + 1
            runtime["last_request"] = {"cache_hit": True, "cache_key": requested_key}
            runtime_path.write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"cache_hit": True, "cache_key": requested_key,
                              "out_dir": str(out_dir)}, ensure_ascii=False, indent=2))
            return
    phases = []
    initial_splits = (
        ("train",)
        if limited_mode and args.max_train_samples > 0
        else ("train", "val", "test")
    )
    print(
        f"[daily] reconstructing {','.join(initial_splits)} prefix on CPU; "
        "GPU training starts after the train prefix is ready",
        flush=True,
    )
    (split_timelines, origins, reconstruction), timing = measure_phase(
        "reconstruct_timeline",
        lambda: (
            reconstruct_timeline_prefix(
                data_dir, args.input_len, args.output_len,
                limits=limits, splits=initial_splits,
            )
            if limited_mode else
            _full_split_timelines(
                data_dir, args.input_len, args.output_len
            )
        ),
        device=device, output_dir=out_dir,
    )
    phases.append(timing)
    print(
        f"[daily] reconstruct_timeline done in {timing['wall_clock_seconds']:.1f}s "
        f"mode={reconstruction.get('mode', 'full')}",
        flush=True,
    )
    timeline_cache_path = None
    if not limited_mode:
        timeline_cache_path = out_dir / "timeline.npy"
        temporary_timeline = out_dir / "timeline.tmp.npy"
        np.save(temporary_timeline, np.asarray(split_timelines["train"], dtype=np.float32))
        temporary_timeline.replace(timeline_cache_path)
        print(f"[daily] saved timeline cache: {timeline_cache_path}", flush=True)
    valid_origins = {
        split: values[values >= args.support_len]
        for split, values in origins.items()
    }
    train_timeline = split_timelines["train"]
    (mean, std), timing = measure_phase(
        "fit_train_scaler",
        lambda: fit_train_scaler(train_timeline, valid_origins["train"], args.support_len),
        device=device, output_dir=out_dir,
    )
    phases.append(timing)
    print(
        f"[daily] fit_train_scaler done in {timing['wall_clock_seconds']:.1f}s "
        f"mean={mean:.6f} std={std:.6f}",
        flush=True,
    )
    train_origins = valid_origins["train"]
    if args.max_train_samples > 0:
        train_origins = train_origins[:args.max_train_samples]
    adjacency = None
    if adj_path.is_file():
        with np.load(adj_path, allow_pickle=False) as archive:
            key = "data" if "data" in archive.files else archive.files[0]
            adjacency = np.asarray(archive[key], dtype=np.float32)
    model = DailyDayEncoder(
        nodes=train_timeline.shape[1], d_model=args.d_model, heads=args.num_heads,
        dropout=args.dropout, slots_per_day=288, adjacency=adjacency,
        global_temporal=not args.no_global_temporal,
        global_spatial=not args.no_global_spatial,
        local_spatial=not args.no_local_spatial,
        local_temporal=not args.no_local_temporal,
        local_branch=not args.no_local_branch,
        global_branch=not args.no_global_branch,
    ).to(device)
    train_ds = DailyDataset(train_timeline, train_origins, mean, std, args.support_len)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                        pin_memory=device.type == "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history = []
    def train_encoder():
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_total = 0.0
            count = 0
            for support, target in loader:
                support = support.to(device=device, dtype=torch.float32,
                                     non_blocking=device.type == "cuda")
                target = target.to(device=device, dtype=torch.float32,
                                   non_blocking=device.type == "cuda")
                embedding, prediction = model.predict_last(support)
                loss = F.smooth_l1_loss(prediction, target)
                if args.consistency_loss_weight > 0:
                    mask = (torch.rand_like(support[..., :1]) > 0.15).to(support.dtype)
                    student_support = support.clone()
                    student_support[..., 0:1] *= mask
                    student = model(student_support)
                    loss = loss + args.consistency_loss_weight * F.mse_loss(embedding, student)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                loss_total += float(loss.item()) * len(support)
                count += len(support)
            row = {"epoch": epoch, "train_loss": loss_total / max(count, 1)}
            history.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    print(f"[daily] training DayEncoder on {len(train_ds)} samples", flush=True)
    _, timing = measure_phase(
        "train_day_encoder", train_encoder, device=device, output_dir=out_dir,
        samples=len(train_ds) * args.epochs,
    )
    phases.append(timing)
    print(
        f"[daily] train_day_encoder done in {timing['wall_clock_seconds']:.1f}s "
        f"gpu_peak={timing['gpu_peak_memory_bytes']} bytes",
        flush=True,
    )
    checkpoint = out_dir / "best_day_encoder.pt"
    torch.save({
        "model": model.state_dict(), "config": vars(args), "nodes": int(train_timeline.shape[1]),
        "mean": mean, "std": std, "history": history,
    }, checkpoint)
    missing_splits = tuple(split for split in ("val", "test") if split not in split_timelines)
    if missing_splits:
        print(
            f"[daily] reconstructing export prefixes {','.join(missing_splits)} on CPU",
            flush=True,
        )
        (export_timelines, export_origins, export_reconstruction), timing = measure_phase(
            "reconstruct_export_prefixes",
            lambda: reconstruct_timeline_prefix(
                data_dir, args.input_len, args.output_len,
                limits=limits, splits=missing_splits,
            ),
            device=device, output_dir=out_dir,
        )
        phases.append(timing)
        split_timelines.update(export_timelines)
        origins.update(export_origins)
        valid_origins.update({
            split: values[values >= args.support_len]
            for split, values in export_origins.items()
        })
        reconstruction["staged_export_reconstruction"] = export_reconstruction
    saved = {}
    for split, split_origins in valid_origins.items():
        export_origins = split_origins
        if args.max_export_samples > 0:
            export_origins = export_origins[:args.max_export_samples]
        dataset = DailyDataset(
            split_timelines[split], export_origins, mean, std, args.support_len
        )
        print(f"[daily] exporting {split}: {len(dataset)} samples", flush=True)
        field, timing = measure_phase(
            f"export_daily_field_{split}",
            lambda split=split, dataset=dataset: encode_split(
                model, dataset, args.batch_size, device,
                out_dir / f"dynamic_day_field_{split}.npy", args.cache_dtype,
            ),
            device=device, output_dir=out_dir, samples=len(dataset),
        )
        phases.append(timing)
        print(
            f"[daily] export_daily_field_{split} done in "
            f"{timing['wall_clock_seconds']:.1f}s "
            f"gpu_peak={timing['gpu_peak_memory_bytes']} bytes",
            flush=True,
        )
        np.save(out_dir / f"origin_index_{split}.npy", export_origins)
        saved[split] = {"origins": len(export_origins), **field}
    save_origin_index(out_dir, {split: valid_origins[split] for split in valid_origins})
    manifest = {
        "format": "causal_daily_dynamic_field_v2", "cache_key": requested_key,
        "cache_binding": {
            "source_hashes": build_source_hashes(
                data_dir, adj_path, strong_hash=not limited_mode
            ),
            "support_len": args.support_len, "day_of_week_used": False,
        },
        "support_len": args.support_len, "cache_dtype": args.cache_dtype,
        "encoder_architecture": "localglobal_steff_fulltime_spatial_v2",
        "local_time_kernels": [5, 3], "local_space": "one_hop_normalized_adjacency",
        "global_time": "steff_full_history_per_node_attention",
        "global_time_steps": args.support_len,
        "global_space": "all_node_semantic_self_attention",
        "encoder_ablation": {
            "global_temporal": not args.no_global_temporal,
            "global_spatial": not args.no_global_spatial,
            "local_spatial": not args.no_local_spatial,
            "local_temporal": not args.no_local_temporal,
            "local_branch": not args.no_local_branch,
            "global_branch": not args.no_global_branch,
            "consistency_loss_weight": args.consistency_loss_weight,
        },
        "d_model": args.d_model, "nodes": int(train_timeline.shape[1]),
        "input_features": ["speed", "minute_of_day", "observation_mask"],
        "adjacency": str(adj_path) if adjacency is not None else "identity_fallback",
        "day_of_week_used": False, "mean": mean, "std": std,
        "reconstruction": reconstruction, "saved": saved,
        "timeline_cache": str(timeline_cache_path) if timeline_cache_path else None,
        "checkpoint": str(checkpoint), "seed": args.seed,
    }
    (out_dir / "scaler.json").write_text(
        json.dumps({"mean": mean, "std": std}, indent=2), encoding="utf-8"
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_runtime(
        out_dir / "runtime.json", phases=phases,
        metadata={"cache_key": requested_key, "device": str(device),
                  "cache_dtype": args.cache_dtype, "samples": saved},
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
