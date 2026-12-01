#!/usr/bin/env python3
"""STEFF-only baseline with causal, time-varying dynamic-field input."""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from model import DynamicSTEFFEncoder


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def load_xy(field_dir, split, timeline):
    fields = np.load(field_dir / f"dynamic_day_field_{split}.npy", mmap_mode="r")
    origins = np.load(field_dir / f"origin_index_{split}.npy")
    xs, ys = [], []
    for origin in origins.tolist():
        origin = int(origin)
        xs.append(timeline[origin - 48:origin]); ys.append(timeline[origin:origin + 48, ..., :1])
    return torch.from_numpy(np.asarray(xs, dtype=np.float32)), torch.from_numpy(np.asarray(ys, dtype=np.float32)), fields


def build_data(field_dir, timeline):
    """Use causal split prefixes without materialising [samples, 48, N, D]."""
    raw = {s: load_xy(field_dir, s, timeline) for s in ("train", "val", "test")}
    train_fields, val_fields, test_fields = (raw[s][2] for s in ("train", "val", "test"))
    val_bank = np.concatenate((np.asarray(train_fields[-47:]), np.asarray(val_fields)), axis=0)
    test_bank = np.concatenate((np.asarray(val_fields[-47:]), np.asarray(test_fields)), axis=0)
    return {
        "train": (*raw["train"], train_fields, -47),
        "val": (*raw["val"], val_bank, 0),
        "test": (*raw["test"], test_bank, 0),
    }


def make_context(data, rows, mode):
    _, _, fields, bank, offset = data
    if mode == "daily_static":
        return torch.from_numpy(np.asarray(fields[rows], dtype=np.float32).copy())
    positions = rows[:, None] + offset + np.arange(48, dtype=np.int64)[None]
    return torch.from_numpy(np.asarray(bank[positions], dtype=np.float32).copy())


def scores(pred, target):
    mask = torch.isfinite(pred) & torch.isfinite(target) & (target != 0); err = pred - target; count = max(int(mask.sum()), 1)
    return {"mae": float(err.abs()[mask].sum()) / count, "rmse": float(err.square()[mask].sum().sqrt()) / count ** .5,
            "mape_percent": float((err.abs() / target.abs().clamp_min(1e-6))[mask].sum()) / count * 100.,
            "h6_mae": float(err[:, 5].abs()[mask[:, 5]].mean()), "h12_mae": float(err[:, 11].abs()[mask[:, 11]].mean()),
            "h24_mae": float(err[:, 23].abs()[mask[:, 23]].mean()), "h48_mae": float(err[:, 47].abs()[mask[:, 47]].mean())}


def masked_mae(pred, target, null_value=0.0):
    """Original STEFF training objective: MAE excluding null traffic values."""
    target_valid = torch.isfinite(target) & (target != null_value)
    if not torch.any(target_valid):
        raise ValueError("masked MAE received a batch without valid targets")
    if not torch.isfinite(pred[target_valid]).all():
        bad = int((~torch.isfinite(pred[target_valid])).sum())
        raise FloatingPointError(
            f"model produced {bad} non-finite predictions at valid target positions; "
            "disable AMP or reduce the learning rate before retrying"
        )
    return (pred - target).abs()[target_valid].mean(), int(target_valid.sum())


@torch.no_grad()
def evaluate(model, data, batch_size, amp, mode):
    x, y = data[:2]; device = next(model.parameters()).device; preds = []
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x)); rows = np.arange(start, stop, dtype=np.int64)
        xb = x[start:stop].to(device); fb = make_context(data, rows, mode).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            preds.append(model(xb, fb)["proposal"])
    pred = torch.cat(preds); return scores(pred, y.to(device)), pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--field-dir", type=Path, required=True); p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--context-mode", choices=("daily_static", "history_sequence"), default="history_sequence")
    p.add_argument("--normalize-input", action="store_true", help="standardize historical traffic with train-only mean/std; keep targets and calendars unchanged")
    p.add_argument("--ema-decay", type=float, default=0.0, help="optional parameter EMA; 0 preserves the original training and selection")
    p.add_argument("--ema-start-epoch", type=int, default=20, help="first epoch whose optimizer updates enter EMA")
    p.add_argument("--device", default="cuda"); p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--patience", type=int, default=20)
    p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--optimizer", choices=("adamw", "adam"), default="adamw", help="adam reproduces the optimizer type in the local weekly runner; default preserves existing daily runs")
    p.add_argument("--check-config", action="store_true", help="print resolved optimizer settings and exit without loading data or training")
    p.add_argument("--scheduler-patience", type=int, default=3); p.add_argument("--scheduler-factor", type=float, default=.5)
    p.add_argument("--scheduler-cooldown", type=int, default=1); p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--monitor", choices=("mae", "h48_mae"), default="mae")
    p.add_argument("--amp", action="store_true"); p.add_argument("--seed", type=int, default=42); args = p.parse_args()
    if not 0 <= args.ema_decay < 1 or args.ema_start_epoch < 1:
        p.error("ema-decay must be in [0,1) and ema-start-epoch must be positive")
    if args.check_config:
        optimizer_class = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
        probe_optimizer = optimizer_class([torch.nn.Parameter(torch.zeros(1))], lr=args.lr, weight_decay=args.weight_decay)
        print(json.dumps({"optimizer_class": optimizer_class.__name__, "optimizer_defaults": probe_optimizer.defaults,
                          "training_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                          "initialization": "random_prediction_model", "training_started": False}, ensure_ascii=False, indent=2))
        return
    seed_all(args.seed); args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Apple GPU requested but unavailable")
        device = torch.device("mps")
    else:
        device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    timeline = np.load(args.field_dir / "timeline.npy", mmap_mode="r"); data = build_data(args.field_dir, timeline)
    train, val, test = data["train"], data["val"], data["test"]
    train_origins = np.load(args.field_dir / "origin_index_train.npy")
    train_values = np.asarray(timeline[max(0, int(train_origins[0]) - 288):int(train_origins[-1]), ..., 0], dtype=np.float64)
    mean, std = float(train_values.mean()), float(train_values.std())
    cfg = SimpleNamespace(input_len=48, output_len=48, slots_per_day=288, nodes=int(train[0].shape[2]), d_model=64, num_heads=8, use_day_of_week=True, normalize_input=args.normalize_input)
    model = DynamicSTEFFEncoder(cfg, mean, max(std, 1e-6)).to(device)
    ema_model = None
    if args.ema_decay > 0:
        ema_model = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema_decay)
        )
    print(json.dumps({"input_normalization": "train_zscore" if args.normalize_input else "none", "train_mean": mean, "train_std": max(std, 1e-6), "targets": "raw_units"}), flush=True)
    optimizer_class = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    opt = optimizer_class(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=args.scheduler_factor, patience=args.scheduler_patience, cooldown=args.scheduler_cooldown, min_lr=args.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    best, stale, history = float("inf"), 0, []; best_path = args.out_dir / "best_daily_dynamic_baseline_v2.pt"
    best_online, best_ema, selected_weights = float("inf"), float("inf"), "online"

    def save_checkpoint(candidate_model, path, weights, epoch):
        torch.save({"model": candidate_model.state_dict(), "model_config": vars(cfg), "mean": mean, "std": max(std, 1e-6), "method": "standalone_daily_dynamic_baseline_v2_steff_mamba_compatible_dynamic_field", "context_mode": args.context_mode, "dynamic_field_mode": "causal_history_plus_current_future_prior", "training_args": vars(args), "validation_weights": weights, "epoch": epoch}, path)
    first_row = 47 if args.context_mode == "history_sequence" else 0
    candidate_rows = np.arange(first_row, len(train[0]), dtype=np.int64)
    target_valid_rows = (
        (torch.isfinite(train[1]) & (train[1] != 0))
        .reshape(len(train[1]), -1)
        .any(dim=1)
        .cpu()
        .numpy()
    )
    train_rows = candidate_rows[target_valid_rows[candidate_rows]]
    dropped_invalid_rows = int(len(candidate_rows) - len(train_rows))
    if len(train_rows) == 0:
        raise ValueError("training split contains no samples with valid future targets")
    if dropped_invalid_rows:
        print(
            f"[data] skipped {dropped_invalid_rows} training samples with no valid future targets",
            flush=True,
        )
    for epoch in range(1, args.epochs + 1):
        model.train(); order = np.random.permutation(train_rows); total = 0.; total_valid = 0; started = time.time()
        for begin in range(0, len(order), args.batch_size):
            rows = order[begin:begin + args.batch_size]; xb = train[0][rows].to(device); yb = train[1][rows].to(device); fb = make_context(train, rows, args.context_mode).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp and device.type == "cuda"):
                pred = model(xb, fb)["proposal"]; loss, valid_count = masked_mae(pred, yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); scaler.step(opt); scaler.update(); total += float(loss.detach()) * valid_count; total_valid += valid_count
            if ema_model is not None and epoch >= args.ema_start_epoch:
                ema_model.update_parameters(model)
        online_metric, _ = evaluate(model, val, args.batch_size, args.amp, args.context_mode)
        # Preserve the original online-model LR trajectory. Validation alone
        # chooses the exported single model; test labels never select weights.
        scheduler.step(online_metric[args.monitor])
        val_metric, candidate_model, candidate_weights = online_metric, model, "online"
        ema_metric = None
        if ema_model is not None:
            if online_metric[args.monitor] < best_online:
                best_online = online_metric[args.monitor]
                save_checkpoint(model, args.out_dir / "best_online_daily_dynamic_baseline_v2.pt", "online", epoch)
            if int(ema_model.n_averaged.item()) > 0:
                ema_metric, _ = evaluate(ema_model.module, val, args.batch_size, args.amp, args.context_mode)
                if ema_metric[args.monitor] < best_ema:
                    best_ema = ema_metric[args.monitor]
                    save_checkpoint(ema_model.module, args.out_dir / "best_ema_daily_dynamic_baseline_v2.pt", "ema", epoch)
                if ema_metric[args.monitor] < online_metric[args.monitor]:
                    val_metric, candidate_model, candidate_weights = ema_metric, ema_model.module, "ema"
        monitor_value = val_metric[args.monitor]
        row = {"epoch": epoch, "train_mae": total / max(total_valid, 1), "valid_train_targets": total_valid, "skipped_invalid_train_samples": dropped_invalid_rows, "val": val_metric, "monitor": {"name": args.monitor, "value": monitor_value}, "lr": opt.param_groups[0]["lr"], "seconds": time.time() - started}
        if ema_model is not None:
            row.update(val_online=online_metric, val_ema=ema_metric, validation_weights=candidate_weights)
        history.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
        if monitor_value < best:
            best, stale = monitor_value, 0
            selected_weights = candidate_weights
            save_checkpoint(candidate_model, best_path, candidate_weights, epoch)
        else: stale += 1
        if stale >= args.patience: break
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model"])
    test_metric, test_pred = evaluate(model, test, args.batch_size, args.amp, args.context_mode)
    np.save(args.out_dir / "test_predictions.npy", test_pred.cpu().numpy().astype(np.float32))
    report = {"best_val_monitor": best, "monitor": args.monitor, "context_mode": args.context_mode, "input_normalization": "train_zscore" if args.normalize_input else "none", "training_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "test": test_metric, "history": history}
    if ema_model is not None:
        report.update(validation_weights=selected_weights, best_online_val_monitor=best_online, best_ema_val_monitor=best_ema if best_ema != float("inf") else None)
    (args.out_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)); print(json.dumps({"test": test_metric}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
