#!/usr/bin/env python3
"""Paper-table benchmark for the standalone daily-dynamic STEFF baseline."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from model import DynamicSTEFFEncoder
from train import build_data, make_context, masked_mae, seed_all


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory_report(device):
    if device.type != "cuda":
        return {"peak_allocated_mib": 0.0, "peak_reserved_mib": 0.0}
    return {
        "peak_allocated_mib": float(torch.cuda.max_memory_allocated(device)) / 1024 ** 2,
        "peak_reserved_mib": float(torch.cuda.max_memory_reserved(device)) / 1024 ** 2,
    }


def choose_rows(rows, step, batch_size):
    offset = (step * batch_size) % len(rows)
    selected = rows[offset:offset + batch_size]
    if len(selected) == batch_size:
        return selected
    return np.concatenate((selected, rows[:batch_size - len(selected)]))


def load_batch(data, rows, device, context_mode):
    x, y = data[:2]
    xb = x[rows].to(device)
    yb = y[rows].to(device)
    fb = make_context(data, rows, context_mode).to(device)
    return xb, yb, fb


def train_step(model, data, rows, optimizer, scaler, device, amp, context_mode):
    xb, yb, fb = load_batch(data, rows, device, context_mode)
    with torch.autocast(device_type="cuda", dtype=torch.float16,
                        enabled=amp and device.type == "cuda"):
        prediction = model(xb, fb)["proposal"]
        loss = masked_mae(prediction, yb)
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss


@torch.no_grad()
def inference_step(model, data, rows, device, amp, context_mode):
    xb, _yb, fb = load_batch(data, rows, device, context_mode)
    with torch.autocast(device_type="cuda", dtype=torch.float16,
                        enabled=amp and device.type == "cuda"):
        return model(xb, fb)["proposal"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--inference-warmup-iters", type=int, default=10)
    parser.add_argument("--context-mode", choices=("daily_static", "history_sequence"), default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.iterations < 1 or args.batch_size < 1 or args.warmup_iters < 0 or args.inference_warmup_iters < 0:
        raise ValueError("iterations/batch-size must be positive and warmup iteration counts non-negative")

    seed_all(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    context_mode = args.context_mode or payload.get("context_mode", "daily_static")
    cfg = SimpleNamespace(**payload["model_config"])
    model = DynamicSTEFFEncoder(cfg, payload["mean"], payload["std"]).to(device)
    model.load_state_dict(payload["model"])

    timeline = np.load(args.field_dir / "timeline.npy", mmap_mode="r")
    data = build_data(args.field_dir, timeline)
    train, test = data["train"], data["test"]
    train_rows = np.arange(47 if context_mode == "history_sequence" else 0, len(train[0]), dtype=np.int64)
    test_rows = np.arange(len(test[0]), dtype=np.int64)
    if len(train_rows) < args.batch_size or len(test_rows) == 0:
        raise ValueError("dataset does not contain enough samples for the requested benchmark")

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    for step in range(args.warmup_iters):
        train_step(model, train, choose_rows(train_rows, step, args.batch_size), optimizer, scaler, device, args.amp, context_mode)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    last_loss = None
    for step in range(args.iterations):
        last_loss = train_step(model, train, choose_rows(train_rows, step, args.batch_size), optimizer, scaler, device, args.amp, context_mode)
    sync(device)
    training_elapsed = time.perf_counter() - started
    training = {
        "iterations": args.iterations,
        "batch_size": args.batch_size,
        "warmup_iters": args.warmup_iters,
        "time_seconds": training_elapsed,
        "milliseconds_per_iteration": training_elapsed * 1000 / args.iterations,
        "last_loss": float(last_loss.detach().cpu()),
        **memory_report(device),
    }

    del optimizer, scaler, last_loss
    for parameter in model.parameters():
        parameter.grad = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.eval()
    for step in range(args.inference_warmup_iters):
        inference_step(model, test, np.asarray([test_rows[step % len(test_rows)]], dtype=np.int64), device, args.amp, context_mode)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for row in test_rows:
        inference_step(model, test, np.asarray([row], dtype=np.int64), device, args.amp, context_mode)
    sync(device)
    inference_elapsed = time.perf_counter() - started
    inference = {
        "samples": len(test_rows),
        "batch_size": 1,
        "warmup_iters": args.inference_warmup_iters,
        "time_seconds": inference_elapsed,
        "milliseconds_per_sample": inference_elapsed * 1000 / len(test_rows),
        **memory_report(device),
    }

    report = {
        "method": "daily_dynamic_steff_baseline_v2_table_benchmark",
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "amp": bool(args.amp and device.type == "cuda"),
        "context_mode": context_mode,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training": training,
        "inference": inference,
        "notes": "Training is 100 optimizer updates at the requested batch size. Inference runs the full test split at batch size 1. This baseline has no retrieval-construction stage.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
