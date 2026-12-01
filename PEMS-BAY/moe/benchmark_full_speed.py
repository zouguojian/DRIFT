#!/usr/bin/env python3
"""Measure the trained full FPA/RAG model with the paper-table protocol.

Training time is a fixed number of optimizer updates (default 100), not epochs.
Inference latency and memory cover the full test split at batch size one.
The supplied checkpoint and retrieval cache are read-only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import DynamicSTEFFEncoder
from train_global_attention_moe import (
    HistoryAdapter, HistoryPrefixBridge, ReferenceAdapter, RetrievalConfidence,
    build_scratch_config_and_scaler, build_fpa_routing_spec,
    forward_rag, load_arrays, load_reference_field, make_batch,
    retrieval_cache_metadata, seed_all,
    set_fpa_warmstart_trainability,
)
from cross_node_retrieval import NodeTimeReference


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_memory(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {"peak_allocated_mib": 0.0, "peak_reserved_mib": 0.0}
    return {
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2,
    }



class DeviceMemorySampler:
    """Sample whole-device NVML memory.used, matching all_model_speedtest."""
    def __init__(self, device, interval_ms=20):
        self.interval_ms = interval_ms
        self.samples = []
        self.error = None
        self.stop_event = threading.Event()
        self.thread = None
        visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
        self.token = visible[device.index or 0] if visible else str(device.index or 0)

    def _poll(self):
        try:
            self.samples.append(self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used / 1048576)
        except Exception as exc:
            if self.error is None:
                self.error = f"{type(exc).__name__}: {exc}"

    def _loop(self):
        while not self.stop_event.wait(self.interval_ms / 1000):
            self._poll()

    def start(self):
        import pynvml
        pynvml.nvmlInit()
        self.nvml = pynvml
        self.handle = (pynvml.nvmlDeviceGetHandleByIndex(int(self.token)) if self.token.isdigit()
                       else pynvml.nvmlDeviceGetHandleByUUID(self.token))
        self._poll()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2)
        self._poll()
        return {"metric": "nvidia-smi memory.used via NVML device sampling",
                "device_selection": self.token, "sample_interval_ms": self.interval_ms,
                "sample_count": len(self.samples),
                "sampled_peak_mib": max(self.samples) if self.samples else None,
                "last_mib": self.samples[-1] if self.samples else None,
                "error": self.error,
                "limitation": "observed whole-GPU peak; can miss short spikes and includes other processes"}


def choose_rows(rows: np.ndarray, step: int, batch_size: int) -> np.ndarray:
    offset = (step * batch_size) % len(rows)
    selected = rows[offset:offset + batch_size]
    if len(selected) == batch_size:
        return selected
    return np.concatenate((selected, rows[:batch_size - len(selected)]))


def load_exact_cache(args, run_args, device, arrays):
    """Load FPA v11 caches, or rigorously accept the older equivalent v10 cache.

    The older baseline cache has no origin fingerprints or clock option. It is
    accepted only for the exact unclocked Top-1 policy after field fingerprints
    and all causal/exclusion constraints are rechecked here.
    """
    with np.load(args.retrieval_cache, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        starts = {split: archive[f"start_{split}"].copy() for split in ("train", "val", "test")}
        nodes = {split: archive[f"node_{split}"].copy() for split in ("train", "val", "test")}
        scores = {split: archive[f"score_{split}"].copy() for split in ("train", "val", "test")}
    version = metadata.get("version")
    expected = retrieval_cache_metadata(args.field_dir, run_args)
    if version == 11:
        for key, value in expected.items():
            actual = metadata.get(key)
            if key in ("fields", "origins") and args.allow_mtime_mismatch:
                if not isinstance(actual, dict):
                    raise ValueError(f"cache metadata missing {key}")
                for split, identity in value.items():
                    saved_identity = actual.get(split, {})
                    for item, expected_item in identity.items():
                        if item == "mtime_ns":
                            continue
                        if saved_identity.get(item) != expected_item:
                            raise ValueError(f"cache metadata mismatch: {key}.{split}.{item}")
            elif actual != value:
                raise ValueError(f"cache metadata mismatch: {key}")
    elif version == 10:
        if (int(run_args.retrieval_max_clock_gap_slots) != 0
                or metadata.get("node_time_policy") != "float32_exact_all_nodes_all_causal_train_starts_v1"
                or metadata.get("test_retrieval_bank") != "train"
                or int(metadata.get("retrieval_exclusion_zone", -1)) != int(run_args.retrieval_exclusion_zone)):
            raise ValueError("legacy cache is not the same unclocked causal Top-1 policy")
    else:
        raise ValueError(f"unsupported retrieval cache version: {version}")
    recorded_fields = metadata.get("fields", {})
    train_length = len(arrays["train"][2])
    val_length = len(arrays["val"][2])
    offsets = {"train": 0, "val": train_length, "test": train_length + val_length}
    first_train = max(95, int(run_args.retrieval_exclusion_zone) + 48)
    for split in ("train", "val", "test"):
        field_path = args.field_dir / f"dynamic_day_field_{split}.npy"
        field = arrays[split][2]
        stat = field_path.stat()
        identity = recorded_fields.get(split, {})
        if (identity.get("shape") != list(field.shape)
                or identity.get("dtype") != str(field.dtype)
                or identity.get("size") != stat.st_size
                or (not args.allow_mtime_mismatch and identity.get("mtime_ns") != stat.st_mtime_ns)):
            raise ValueError(f"legacy cache field fingerprint mismatch for {split}")
        if starts[split].shape != (len(field), field.shape[1]) or nodes[split].shape != starts[split].shape or scores[split].shape != starts[split].shape:
            raise ValueError(f"legacy cache arrays are misaligned for {split}")
        begin = first_train if split == "train" else 0
        selected = starts[split][begin:].astype(np.int64)
        source_nodes = nodes[split][begin:].astype(np.int64)
        similarity = scores[split][begin:]
        query_end = offsets[split] + np.arange(begin, len(field), dtype=np.int64)[:, None]
        if (np.any(selected < 0) or np.any(selected + 95 >= train_length)
                or np.any(source_nodes < 0) or np.any(source_nodes >= field.shape[1])
                or not np.isfinite(similarity).all()
                or np.any(selected + 95 > query_end)
                or np.any(np.abs(selected - (query_end - 47)) <= int(run_args.retrieval_exclusion_zone))):
            raise ValueError(f"legacy cache failed causal/exclusion audit for {split}")
        clock_gap = int(run_args.retrieval_max_clock_gap_slots)
        if clock_gap:
            phase = np.mod(query_end - (selected + 47), int(run_args.scratch_slots_per_day))
            gap = np.minimum(phase, int(run_args.scratch_slots_per_day) - phase)
            fallback = gap > clock_gap
            earliest_phase_row = 47 + int(run_args.scratch_slots_per_day) - clock_gap
            if np.any(fallback & ((split != "train") | (query_end >= earliest_phase_row))):
                raise ValueError(f"cache violates configured daily-clock restriction for {split}")
    report = {"cache_read": True, "cache_version": version,
              "validated_policy": "exact causal node-time Top-1; fields/origins and causal, exclusion, and clock constraints re-audited"}
    return NodeTimeReference(nodes), starts, scores, report


def train_step(args, modules, batch, optimizer, scaler, device):
    model, history_adapter, reference_adapter, confidence, prefix_bridge = modules
    x, y, history, reference, score, _ = batch
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16,
                        enabled=args.amp and device.type == "cuda"):
        prediction, _ = forward_rag(
            model, history_adapter, reference_adapter, confidence, prefix_bridge,
            x, history, reference, score, args.steff_dynamic_prior,
        )
        valid = torch.isfinite(y) & (y != 0)
        if not valid.any():
            raise ValueError("training batch has no valid target values")
        raw_weights = torch.linspace(1.0, args.horizon_end_weight, y.shape[1], device=device)
        weights = (raw_weights / raw_weights.sum()).view(1, -1, 1, 1)
        loss = ((prediction - y).abs() * valid * weights).sum() / (valid * weights).sum().clamp_min(1e-6)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite training loss during benchmark")
    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad]
            + [p for module in modules[1:] for p in module.parameters() if p.requires_grad],
            1.0, error_if_nonfinite=True,
        )
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for module in modules for p in module.parameters() if p.requires_grad],
            1.0, error_if_nonfinite=True,
        )
        optimizer.step()
    return loss.detach()


@torch.no_grad()
def infer_step(args, modules, row, device):
    model, history_adapter, reference_adapter, confidence, prefix_bridge = modules
    x, _y, history, reference, score, _ = row
    with torch.autocast(device_type="cuda", dtype=torch.float16,
                        enabled=args.amp and device.type == "cuda"):
        prediction, _ = forward_rag(
            model, history_adapter, reference_adapter, confidence, prefix_bridge,
            x, history, reference, score, args.steff_dynamic_prior,
        )
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("nonfinite inference output")
    return prediction


def measure_preloaded_forward(args, modules, arrays, history_bank, starts, scores,
                              reference_field, cross_node, test_rows, device,
                              warmup_iters, iterations, cached_samples):
    """Time forecast computation after selected references are already on GPU."""
    model, history_adapter, reference_adapter, confidence, prefix_bridge = modules
    count = min(cached_samples, len(test_rows))
    positions = np.linspace(0, len(test_rows) - 1, count, dtype=np.int64)
    batches = []
    for position in positions:
        row = int(test_rows[position])
        x, _y, history, reference, score, _ = make_batch(
            arrays, history_bank, starts["test"], scores["test"],
            np.asarray([row]), "test", reference_field, device,
            cross_node_reference=cross_node,
        )
        batches.append((x, history, reference, score))

    def forward(batch):
        x, history, reference, score = batch
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=args.amp and device.type == "cuda"):
            prediction, _ = forward_rag(
                model, history_adapter, reference_adapter, confidence,
                prefix_bridge, x, history, reference, score,
                args.steff_dynamic_prior,
            )
        return prediction

    with torch.no_grad():
        for step in range(warmup_iters):
            forward(batches[step % count])
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
        wall_start = time.perf_counter()
        if device.type == "cuda":
            start_event.record()
        last_prediction = None
        for step in range(iterations):
            last_prediction = forward(batches[step % count])
        if device.type == "cuda":
            end_event.record()
        sync(device)
        wall_seconds = time.perf_counter() - wall_start
        if last_prediction is None or not bool(torch.isfinite(last_prediction).all()):
            raise FloatingPointError("nonfinite preloaded forecast output")

    return {
        "scope": "preloaded_gpu_inputs_and_selected_top1_reference; model_forward_only",
        "batch_size": 1,
        "preloaded_test_samples": count,
        "warmup_forwards": warmup_iters,
        "measured_forwards": iterations,
        "wall_milliseconds_per_sample": wall_seconds * 1000 / iterations,
        "cuda_event_milliseconds_per_sample": (
            start_event.elapsed_time(end_event) / iterations
            if device.type == "cuda" else None),
        **peak_memory(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--field-dir", type=Path, required=True)
    parser.add_argument("--window-cache", type=Path, required=True)
    parser.add_argument("--retrieval-cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--inference-warmup-iters", type=int, default=10)
    parser.add_argument("--inference-samples", type=int, default=0,
                        help="0 measures every test sample; positive values select the first N rows")
    parser.add_argument("--model-only-iters", type=int, default=200)
    parser.add_argument("--model-only-warmup-iters", type=int, default=30)
    parser.add_argument("--model-only-cached-samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-mtime-mismatch", action="store_true",
                        help="accept changed mtimes only after shape/dtype/size and retrieval audit checks")
    args = parser.parse_args()
    if (args.iterations < 1 or args.batch_size < 1 or args.warmup_iters < 0
            or args.inference_warmup_iters < 0 or args.model_only_iters < 1
            or args.model_only_warmup_iters < 0 or args.model_only_cached_samples < 1):
        raise ValueError("iterations/batch-size/cache-size must be positive; warmup counts must be nonnegative")
    for path in (args.field_dir / "timeline.npy", args.window_cache / "train_x.npy",
                 args.retrieval_cache, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)

    seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise ValueError("checkpoint is not a full_global_attention checkpoint")
    run = dict(payload.get("run_config") or {})
    # Use the checkpoint's retrieval and architecture settings so the measured
    # graph exactly matches the saved full model.
    for key, default in {
        "fit_samples": 200000, "shrinkage": 0.05,
        "retrieval_exclusion_zone": 95, "retrieval_max_clock_gap_slots": 0,
        "scratch_slots_per_day": 288, "fpa_recent_steps": 12,
        "fpa_bandwidth_ratio": 0.15, "decoder": "global_moe",
        "attention_heads": 8, "expert_rank": 16, "pattern_expert_rank": 8,
        "routing_mode": "fpa", "router_floor": 0.05,
        "uncentered_experts": False, "mamba_dropout": 0.10,
        "steff_dynamic_prior": True, "score_calibration": False,
        "reference_dropout": 0.05, "horizon_end_weight": 1.0,
        "freeze_inherited_encoder": False, "amp": False,
        "cross_node_query_chunk": 4096, "cross_node_candidate_chunk": 16384,
        "transform_chunk": 128,
    }.items():
        if run.get(key) is None:
            run[key] = default
    run.update({
        "retrieval_cache": args.retrieval_cache,
        "field_dir": args.field_dir,
        "scratch_slots_per_day": int(payload["model_config"]["slots_per_day"]),
        "batch_size": args.batch_size,
    })
    run_args = SimpleNamespace(**run)

    cfg, mean, std = build_scratch_config_and_scaler(
        args.window_cache, args.field_dir,
        int(payload["model_config"]["d_model"]),
        int(payload["model_config"]["num_heads"]),
        int(payload["model_config"]["slots_per_day"]),
    )
    if int(cfg.nodes) != int(payload["model_config"]["nodes"]):
        raise ValueError("checkpoint node count differs from input data")
    model = DynamicSTEFFEncoder(
        cfg, mean, std,
        decoder_layers=int(run.get("mamba_layers", 1)),
        mamba_state=int(run.get("mamba_state", 16)),
        mamba_conv=int(run.get("mamba_conv", 4)),
        mamba_expand=int(run.get("mamba_expand", 1)),
        mamba_dropout=float(run["mamba_dropout"]),
        decoder_type=run["decoder"], attention_heads=int(run["attention_heads"]),
        expert_rank=int(run["expert_rank"]), routing_mode=run["routing_mode"],
        router_floor=float(run["router_floor"]),
        center_experts=not bool(run["uncentered_experts"]),
        pattern_expert_rank=int(run["pattern_expert_rank"]), flow_only=True,
    ).to(device)
    if run["decoder"] != "global_moe" or run["routing_mode"] != "fpa":
        raise ValueError("benchmark expects the trained three-expert flow head")
    if any(key.startswith("STBlock_2.pattern_") for key in payload["model"]):
        raise ValueError("checkpoint contains an unsupported second expert axis")
    # Match the trained checkpoint: physically remove the unused second axis
    # before strict load, and fit only low/middle/high flow statistics.
    spec, _ = build_fpa_routing_spec(
        args.field_dir, int(run["fpa_recent_steps"]),
        float(run["fpa_bandwidth_ratio"]), device, active_axes={"flow"},
    )
    model.STBlock_2.configure_routing(spec)
    history_adapter = HistoryAdapter(cfg.d_model).to(device)
    reference_adapter = ReferenceAdapter(cfg.d_model, float(run["reference_dropout"])).to(device)
    confidence = RetrievalConfidence(
        payload.get("confidence_score_mean", 0.0),
        payload.get("confidence_score_std", 1.0),
        bool(payload.get("confidence_score_calibrated", run["score_calibration"])),
    ).to(device)
    prefix_bridge = HistoryPrefixBridge(cfg.d_model).to(device)
    model.load_state_dict(payload["model"], strict=True)
    if any(key.startswith("pattern_") for key in model.STBlock_2.state_dict()):
        raise AssertionError("inactive expert axis was retained")
    for name, module in (("history_adapter", history_adapter),
                         ("reference_adapter", reference_adapter),
                         ("confidence", confidence), ("prefix_bridge", prefix_bridge)):
        state = payload.get(name)
        if not isinstance(state, dict):
            raise ValueError(f"full checkpoint is missing {name}")
        module.load_state_dict(state, strict=True)
    modules = (model, history_adapter, reference_adapter, confidence, prefix_bridge)
    set_fpa_warmstart_trainability(
        model, history_adapter, reference_adapter, confidence, prefix_bridge,
        freeze_inherited=False, freeze_shared_encoder=bool(run["freeze_inherited_encoder"]),
    )

    arrays = load_arrays(args.window_cache, args.field_dir)
    cross_node, starts, scores, _cache_report = load_exact_cache(args, run_args, device, arrays)
    reference_field = load_reference_field(arrays, device, include_val=False)
    history_bank = {
        "train": arrays["train"][2],
        "val": np.concatenate((np.asarray(arrays["train"][2][-47:], dtype=np.float16), arrays["val"][2])),
        "test": np.concatenate((np.asarray(arrays["val"][2][-47:], dtype=np.float16), arrays["test"][2])),
    }
    first_train = max(95, int(run["retrieval_exclusion_zone"]) + 48)
    train_rows = np.arange(first_train, len(starts["train"]), dtype=np.int64)
    test_rows = np.arange(len(starts["test"]), dtype=np.int64)
    if len(train_rows) < args.batch_size or not len(test_rows):
        raise ValueError("not enough valid train/test rows for benchmark")

    params = [p for module in modules for p in module.parameters()]
    trainable = [p for p in params if p.requires_grad]
    measured_state = [
        {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
        for module in modules
    ]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(run["amp"]) and device.type == "cuda")
    for module in modules:
        module.train()
    for step in range(args.warmup_iters):
        rows = choose_rows(train_rows, step, args.batch_size)
        batch = make_batch(arrays, history_bank, starts["train"], scores["train"], rows,
                           "train", reference_field, device, cross_node_reference=cross_node)
        sync(device)
        train_step(run_args, modules, batch, optimizer, scaler, device)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    device_sampler = DeviceMemorySampler(device, interval_ms=20)
    device_sampler.start()
    train_seconds = 0.0
    last_loss = None
    for step in range(args.iterations):
        rows = choose_rows(train_rows, step + args.warmup_iters, args.batch_size)
        batch = make_batch(arrays, history_bank, starts["train"], scores["train"], rows,
                           "train", reference_field, device, cross_node_reference=cross_node)
        sync(device)
        iteration_start = time.perf_counter()
        last_loss = train_step(run_args, modules, batch, optimizer, scaler, device)
        sync(device)
        train_seconds += time.perf_counter() - iteration_start
    train_device_memory = device_sampler.stop()
    training = {
        "scope": "model update only: forward, loss, backward, gradient clipping and optimizer update; batch/reference preparation and transfer excluded",
        "optimizer_updates": args.iterations, "batch_size": args.batch_size,
        "warmup_updates": args.warmup_iters, "seconds": train_seconds,
        "milliseconds_per_update": train_seconds * 1000 / args.iterations,
        "last_loss": float(last_loss), "gpu_usage_mib": train_device_memory["sampled_peak_mib"],
        "gpu_usage_sampling": train_device_memory, **peak_memory(device),
    }

    del optimizer, scaler
    for module, state in zip(modules, measured_state):
        module.load_state_dict(state, strict=True)
        module.eval()
        for parameter in module.parameters():
            parameter.grad = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
    n_infer = len(test_rows) if args.inference_samples <= 0 else min(args.inference_samples, len(test_rows))
    infer_rows = test_rows[:n_infer]
    for i in range(args.inference_warmup_iters):
        row = make_batch(arrays, history_bank, starts["test"], scores["test"],
                         np.asarray([int(infer_rows[i % n_infer])]), "test", reference_field,
                         device, cross_node_reference=cross_node)
        sync(device)
        infer_step(run_args, modules, row, device)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    device_sampler = DeviceMemorySampler(device, interval_ms=20)
    device_sampler.start()
    infer_seconds = 0.0
    for row_index in infer_rows:
        batch = make_batch(arrays, history_bank, starts["test"], scores["test"],
                           np.asarray([int(row_index)]), "test", reference_field,
                           device, cross_node_reference=cross_node)
        sync(device)
        iteration_start = time.perf_counter()
        infer_step(run_args, modules, batch, device)
        sync(device)
        infer_seconds += time.perf_counter() - iteration_start
    infer_device_memory = device_sampler.stop()
    inference = {
        "scope": "model forward only; batch/reference preparation and transfer excluded",
        "samples": n_infer, "full_test_split": n_infer == len(test_rows),
        "batch_size": 1, "warmup_updates": args.inference_warmup_iters,
        "seconds": infer_seconds, "milliseconds_per_sample": infer_seconds * 1000 / n_infer,
        "gpu_usage_mib": infer_device_memory["sampled_peak_mib"],
        "gpu_usage_sampling": infer_device_memory, **peak_memory(device),
    }
    model_only = measure_preloaded_forward(
        run_args, modules, arrays, history_bank, starts, scores,
        reference_field, cross_node, test_rows, device,
        args.model_only_warmup_iters, args.model_only_iters,
        args.model_only_cached_samples,
    )
    report = {
        "method": "FPA_full_global_moe_node_time_RAG",
        "checkpoint": str(args.checkpoint),
        "checkpoint_run_config": {key: value for key, value in run.items() if "pattern" not in key},
        "active_experts": ["low", "middle", "high"],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
        "parameters_total": sum(p.numel() for p in params),
        "parameters_trainable_during_benchmark": sum(p.numel() for p in trainable),
        "benchmark_trainable_scope": ("shared inherited encoder frozen" if run["freeze_inherited_encoder"]
                                      else "shared inherited encoder trainable"),
        "training": training, "inference": inference,
        "inference_preloaded_model_only": model_only,
        "notes": "Checkpoint and retrieval cache are read-only. Training timing uses fresh optimizer updates on an in-memory copy; checkpoint weights are restored before inference timing. No checkpoint is written.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    model_only_cuda = model_only["cuda_event_milliseconds_per_sample"]
    model_only_text = "n/a" if model_only_cuda is None else f"{model_only_cuda:.3f}"
    print(f"train_ms_per_update={training['milliseconds_per_update']:.3f} "
          f"after_cache_ms_per_sample={inference['milliseconds_per_sample']:.3f} "
          f"preloaded_forward_cuda_ms_per_sample={model_only_text} "
          f"active_experts=low,middle,high out={args.out}", flush=True)


if __name__ == "__main__":
    main()
