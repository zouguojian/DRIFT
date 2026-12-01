#!/usr/bin/env python3
"""Train GlobalAttention with flow-pattern factorized anchored soft experts.

Data, whitening, retrieval and STEFF prior are unchanged; the sole training objective is horizon-weighted masked MAE.  The v1.3 change is confined to the MoE decomposition, smooth
horizon routing, warm-start transfer and expert diagnostics.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import json
import math
import random
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from model import DynamicSTEFFEncoder
from fpa_routing_statistics import build_fpa_routing_spec

HISTORY = FUTURE = 48
LEGACY_WEIGHT_DECAY = 3e-3


class ReferenceAdapter(torch.nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim)
        self.proj = torch.nn.Linear(dim, dim)
        self.dropout = torch.nn.Dropout(dropout)
        # The dynamic field already has the model width.  Identity
        # initialization exposes it from epoch 1 while retaining a learnable
        # channel mixer; zero initialization delayed both reference and gate
        # learning in the former checkpoint-compatible route.
        torch.nn.init.eye_(self.proj.weight)
        torch.nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        return self.dropout(self.proj(self.norm(x)))


class HistoryAdapter(torch.nn.Module):
    """Parameter-free scratch path that preserves the complete history field."""
    def __init__(self, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, history):
        if history.shape[-1] != self.dim:
            raise ValueError(f"history width {history.shape[-1]} != model width {self.dim}")
        return history


class HistoryPrefixBridge(torch.nn.Module):
    """Parameter-free full-history prefix for the scratch-native decoder."""
    def __init__(self, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, hidden):
        if hidden.shape[-1] != self.dim:
            raise ValueError(f"hidden width {hidden.shape[-1]} != model width {self.dim}")
        return hidden


class RetrievalConfidence(torch.nn.Module):
    def __init__(self, score_mean=0.0, score_std=1.0, score_calibrated=False,
                 alpha_min=0.0, alpha_max=1.0):
        super().__init__()
        # The trainable score mapping remains unchanged; optional affine
        # bounds restrict its output without clipping away gradients.
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.bias = torch.nn.Parameter(torch.tensor(0.0))
        self.score_mean, self.score_std = float(score_mean), max(float(score_std), 1e-6)
        self.score_calibrated = bool(score_calibrated)
        self.alpha_min, self.alpha_max = float(alpha_min), float(alpha_max)

    def forward(self, score):
        feature = ((score - self.score_mean) / self.score_std) if self.score_calibrated else score
        alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(
            self.scale * feature + self.bias)
        if alpha.ndim == 1:
            return alpha.view(-1, 1, 1, 1)
        if alpha.ndim == 2:
            # Node-Time RAG supplies one confidence score per target node.
            return alpha[:, None, :, None]
        raise ValueError(f"unexpected retrieval score shape {tuple(score.shape)}")


class ParameterEMA:
    """Training-only exponential moving average over existing parameters."""
    def __init__(self, parameters, decay):
        self.parameters = [parameter for parameter in parameters if parameter.requires_grad]
        self.decay = float(decay)
        self.shadow = [parameter.detach().clone() for parameter in self.parameters]
        self.backup = None

    @torch.no_grad()
    def update(self):
        one_minus_decay = 1.0 - self.decay
        for shadow, parameter in zip(self.shadow, self.parameters):
            shadow.mul_(self.decay).add_(parameter.detach(), alpha=one_minus_decay)

    @contextmanager
    def average_parameters(self):
        if self.backup is not None:
            raise RuntimeError("EMA parameters are already active")
        self.backup = [parameter.detach().clone() for parameter in self.parameters]
        try:
            with torch.no_grad():
                for parameter, shadow in zip(self.parameters, self.shadow):
                    parameter.copy_(shadow)
            yield
        finally:
            with torch.no_grad():
                for parameter, backup in zip(self.parameters, self.backup):
                    parameter.copy_(backup)
            self.backup = None


def optimizer_parameter_groups(named_groups, no_decay_1d, weight_decay):
    """Keep the legacy three groups, optionally exempting bias/1-D parameters."""
    groups = []
    for named_parameters, learning_rate in named_groups:
        named_parameters = [(name, parameter) for name, parameter in named_parameters if parameter.requires_grad]
        if not no_decay_1d:
            groups.append({
                "params": [parameter for _, parameter in named_parameters],
                "lr": learning_rate,
                "weight_decay": weight_decay,
            })
            continue
        decay_parameters, exempt_parameters = [], []
        for name, parameter in named_parameters:
            if parameter.ndim <= 1 or name.endswith(".bias"):
                exempt_parameters.append(parameter)
            else:
                decay_parameters.append(parameter)
        if decay_parameters:
            groups.append({"params": decay_parameters, "lr": learning_rate, "weight_decay": weight_decay})
        if exempt_parameters:
            groups.append({"params": exempt_parameters, "lr": learning_rate, "weight_decay": 0.0})
    return groups


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_config_dict(cfg):
    keys = ("input_len", "output_len", "slots_per_day", "nodes", "d_model", "num_heads", "use_day_of_week")
    return {key: getattr(cfg, key) for key in keys if hasattr(cfg, key)}


def build_scratch_config_and_scaler(window_cache, field_dir, d_model, num_heads, slots_per_day):
    """Build the PEMS configuration and train-only scaler without a checkpoint."""
    train_x = np.load(window_cache / "train_x.npy", mmap_mode="r")
    if train_x.ndim != 4:
        raise ValueError(f"train_x.npy must have [samples,time,nodes,features], got {train_x.shape}")
    if d_model % num_heads != 0:
        raise ValueError("scratch d-model must be divisible by scratch num-heads")

    timeline = np.load(field_dir / "timeline.npy", mmap_mode="r")
    train_origins = np.load(field_dir / "origin_index_train.npy", mmap_mode="r")
    if len(train_origins) == 0:
        raise ValueError("origin_index_train.npy is empty")
    scaler_start = max(0, int(train_origins[0]) - slots_per_day)
    scaler_end = int(train_origins[-1])
    if scaler_end <= scaler_start:
        raise ValueError(f"invalid train-only scaler interval [{scaler_start}, {scaler_end})")
    train_values = np.asarray(timeline[scaler_start:scaler_end, ..., 0], dtype=np.float64)
    mean = float(train_values.mean())
    std = max(float(train_values.std()), 1e-6)
    cfg = SimpleNamespace(
        input_len=HISTORY,
        output_len=FUTURE,
        slots_per_day=int(slots_per_day),
        nodes=int(train_x.shape[2]),
        d_model=int(d_model),
        num_heads=int(num_heads),
        use_day_of_week=True,
    )
    return cfg, mean, std


def fit_zca(train_path, fit_samples, shrinkage):
    raw = np.load(train_path, mmap_mode="r")
    flat = raw.reshape(-1, raw.shape[-1])
    count = min(int(fit_samples), len(flat))
    sample = np.asarray(flat[np.linspace(0, len(flat) - 1, count, dtype=np.int64)], dtype=np.float32)
    mean = sample.mean(axis=0, dtype=np.float64).astype(np.float32)
    # Accumulate covariance in float64: a full field contributes millions of
    # rows, so float32 accumulation can overflow even though embeddings do not.
    centered = (sample - mean).astype(np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered / max(count - 1, 1))
    eigenvalues = np.maximum(eigenvalues, 1e-8)
    regularized = (1.0 - shrinkage) * eigenvalues + shrinkage * float(eigenvalues.mean())
    whitening = (eigenvectors * regularized ** -0.5) @ eigenvectors.T
    return mean, whitening.astype(np.float32), {"fit_samples": count, "shrinkage": shrinkage}


@torch.no_grad()
def whiten_to_gpu(path, mean, whitening, device, chunk, output=None):
    raw = np.load(path, mmap_mode="r")
    if output is None:
        output = torch.empty(raw.shape, dtype=torch.float16, device=device)
    elif tuple(output.shape) != tuple(raw.shape):
        raise ValueError(f"whitening destination shape {tuple(output.shape)} != source shape {tuple(raw.shape)}")
    for begin in range(0, len(raw), chunk):
        end = min(begin + chunk, len(raw))
        block = torch.from_numpy(np.asarray(raw[begin:end], dtype=np.float32).copy()).to(device)
        output[begin:end] = F.normalize(torch.matmul(block - mean, whitening), dim=-1).half()
        print(f"whiten {path.stem}: {end}/{len(raw)}", flush=True)
    return output


@torch.no_grad()
def exact_causal_hard_top1(train, sequence, query_end, candidate_chunk, query_chunk, exclusion_zone):
    """Exact causal Hard Top-1 with a SERAF-style temporal exclusion zone.

    Candidate ``c`` stores context ``[c, c+HISTORY-1]`` and its future
    ``[c+HISTORY, c+HISTORY+FUTURE-1]``.  During a self-join, neighboring
    sliding windows are trivial matches: they score highly because they overlap
    with the query context rather than because they indicate a recurring event.
    We therefore exclude starts within ``HISTORY + FUTURE - 1`` positions of
    the query-context start.  The ordinary causal mask is retained as well.
    """
    candidates = len(train) - HISTORY - FUTURE + 1
    queries = len(sequence) - HISTORY + 1
    if candidates < 1:
        raise ValueError("training field has no 48-history plus 48-future candidate")
    offsets = torch.arange(HISTORY, device=train.device)
    scale = (HISTORY * train.shape[1]) ** -0.5
    starts = torch.full((queries,), -1, dtype=torch.long, device=train.device)
    scores = torch.full((queries,), -torch.inf, device=train.device)
    for query_begin in range(0, queries, query_chunk):
        query_end_index = min(query_begin + query_chunk, queries)
        query_starts = torch.arange(query_begin, query_end_index, device=train.device)
        query = sequence[query_starts[:, None] + offsets].reshape(query_end_index - query_begin, -1) * scale
        best_score = torch.full((len(query_starts),), -torch.inf, device=train.device)
        best_start = torch.full((len(query_starts),), -1, dtype=torch.long, device=train.device)
        for candidate_begin in range(0, candidates, candidate_chunk):
            candidate_end = min(candidate_begin + candidate_chunk, candidates)
            candidate_starts = torch.arange(candidate_begin, candidate_end, device=train.device)
            candidate = train[candidate_starts[:, None] + offsets].reshape(candidate_end - candidate_begin, -1) * scale
            similarity = (query @ candidate.T).float()
            candidate_future_end = candidate_starts + HISTORY + FUTURE - 1
            current_query_end = query_end[query_begin:query_end_index]
            query_context_start = current_query_end - HISTORY + 1
            non_causal = candidate_future_end[None] > current_query_end[:, None]
            trivial_neighbor = (
                (candidate_starts[None] - query_context_start[:, None]).abs() <= exclusion_zone
            )
            similarity.masked_fill_(non_causal | trivial_neighbor, -torch.inf)
            block_score, block_index = similarity.max(dim=1)
            update = block_score > best_score
            best_score = torch.where(update, block_score, best_score)
            best_start = torch.where(update, candidate_starts[block_index], best_start)
        starts[query_begin:query_end_index] = best_start
        scores[query_begin:query_end_index] = best_score
        print(f"exact non-CSLS whitened hard Top-1 with temporal exclusion={exclusion_zone}: {query_end_index}/{queries}", flush=True)
    return starts.cpu().numpy().astype(np.int32), scores.cpu().numpy().astype(np.float32)


def build_retrieval_in_process(field_dir, args, device):
    """Build non-CSLS retrieval in RAM only; no Top-1 cache is read or written."""
    started = time.perf_counter()
    mean_np, whitening_np, report = fit_zca(field_dir / "dynamic_day_field_train.npy", args.fit_samples, args.shrinkage)
    mean = torch.from_numpy(mean_np).to(device).view(1, 1, -1)
    whitening = torch.from_numpy(whitening_np).to(device)
    # Test is chronologically after validation, so its causal retrieval memory
    # may contain both train and the now-observed validation period.  Store
    # train+val once and expose train/val as views to avoid duplicating the
    # large training field on GPU.
    train_path = field_dir / "dynamic_day_field_train.npy"
    val_path = field_dir / "dynamic_day_field_val.npy"
    train_shape = np.load(train_path, mmap_mode="r").shape
    val_shape = np.load(val_path, mmap_mode="r").shape
    if train_shape[1:] != val_shape[1:]:
        raise ValueError(f"train/val field shapes are incompatible: {train_shape} vs {val_shape}")
    train_val = torch.empty(
        (train_shape[0] + val_shape[0], *train_shape[1:]),
        dtype=torch.float16,
        device=device,
    )
    train = whiten_to_gpu(
        train_path, mean, whitening, device, args.transform_chunk,
        output=train_val[:train_shape[0]],
    )
    val = whiten_to_gpu(
        val_path, mean, whitening, device, args.transform_chunk,
        output=train_val[train_shape[0]:],
    )
    test = whiten_to_gpu(
        field_dir / "dynamic_day_field_test.npy", mean, whitening, device,
        args.transform_chunk,
    )
    sequences = {
        "train": train,
        "val": torch.cat((train[-47:], val)),
        "test": torch.cat((val[-47:], test)),
    }
    test_bank_name = getattr(args, "test_retrieval_bank", "train")
    test_candidate_bank = train_val if test_bank_name == "train_val" else train
    candidate_banks = {"train": train, "val": train, "test": test_candidate_bank}
    candidate_bank_report = {
        "train": "train",
        "val": "train",
        "test": "train+val" if test_bank_name == "train_val" else "train",
    }
    query_ends = {
        "train": torch.arange(47, len(train), device=device),
        "val": len(train) + torch.arange(len(val), device=device),
        "test": len(train_val) + torch.arange(len(test), device=device),
    }
    starts, scores = {}, {}
    exclusion_audit = {}
    for split in ("train", "val", "test"):
        start, score = exact_causal_hard_top1(
            candidate_banks[split], sequences[split], query_ends[split], args.candidate_chunk,
            args.query_chunk, args.retrieval_exclusion_zone,
        )
        if split == "train":
            starts[split] = np.concatenate((np.full(47, -1, dtype=np.int32), start))
            scores[split] = np.concatenate((np.full(47, -np.inf, dtype=np.float32), score))
        else:
            starts[split], scores[split] = start, score
        valid = start >= 0
        query_context_start = query_ends[split].detach().cpu().numpy().astype(np.int64) - HISTORY + 1
        future_gap = query_context_start[valid] - (start[valid].astype(np.int64) + HISTORY + FUTURE - 1)
        exclusion_audit[split] = {
            "valid_queries": int(valid.sum()),
            "invalid_queries": int((~valid).sum()),
            "minimum_candidate_future_to_query_history_gap": int(future_gap.min()) if len(future_gap) else None,
        }
    report.update({
        "method": "train_fit_zca_whitened_fullfield_cosine_hard_top1_configurable_test_bank_no_csls_seraf_temporal_exclusion",
        "candidate_banks": candidate_bank_report,
        "temporal_exclusion_zone": args.retrieval_exclusion_zone,
        "temporal_exclusion_definition": "abs(candidate_start-query_context_start) <= zone",
        "temporal_exclusion_audit": exclusion_audit,
        "invalid_queries_before_row_filter": {split: int((starts[split] < 0).sum()) for split in starts},
        "wall_clock_seconds": time.perf_counter() - started,
    })
    del sequences, candidate_banks, candidate_bank_report, train, val, test, train_val
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return starts, scores, report


def retrieval_cache_metadata(field_dir, args):
    fields = {}
    origins = {}
    for split in ("train", "val", "test"):
        path = field_dir / f"dynamic_day_field_{split}.npy"
        stat = path.stat()
        array = np.load(path, mmap_mode="r")
        fields[split] = {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        if args.retrieval_max_clock_gap_slots:
            origin_path = field_dir / f"origin_index_{split}.npy"
            origin_stat = origin_path.stat()
            origin = np.load(origin_path, mmap_mode="r")
            origins[split] = {
                "length": len(origin),
                "first": int(origin[0]),
                "last": int(origin[-1]),
                "size": origin_stat.st_size,
                "mtime_ns": origin_stat.st_mtime_ns,
            }
    metadata = {
        "version": 11 if args.retrieval_max_clock_gap_slots else 10,
        "node_time_policy": (
            "float32_exact_all_nodes_causal_optional_daily_clock_v1"
            if args.retrieval_max_clock_gap_slots
            else "float32_exact_all_nodes_all_causal_train_starts_v1"
        ),
        "test_retrieval_bank": "train",
        "fit_samples": int(args.fit_samples),
        "shrinkage": float(args.shrinkage),
        "retrieval_exclusion_zone": int(args.retrieval_exclusion_zone),
        "fields": fields,
    }
    if args.retrieval_max_clock_gap_slots:
        metadata.update({
            "retrieval_max_clock_gap_slots": int(args.retrieval_max_clock_gap_slots),
            "slots_per_day": int(args.scratch_slots_per_day),
            "origins": origins,
        })
    return metadata


def build_or_load_retrieval(field_dir, args, device):
    """Build/load exact node-time Top-1 matches (same and other nodes)."""
    from cross_node_retrieval import NodeTimeReference, build_exact_cross_node_indices
    if args.retrieval_max_clock_gap_slots:
        previous_last = None
        for split in ("train", "val", "test"):
            origin = np.load(field_dir / f"origin_index_{split}.npy", mmap_mode="r")
            if not np.array_equal(origin, int(origin[0]) + np.arange(len(origin))):
                raise ValueError(f"{split} origins are not consecutive daily-clock slots")
            if previous_last is not None and int(origin[0]) != previous_last + 1:
                raise ValueError(f"{split} origin does not follow the previous split")
            previous_last = int(origin[-1])
    cache_path = Path(args.retrieval_cache)
    expected_metadata = retrieval_cache_metadata(field_dir, args)
    started = time.perf_counter()
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if json.loads(str(cached["metadata"].item())) != expected_metadata:
                raise ValueError(f"node-time retrieval cache metadata mismatch: {cache_path}")
            starts = {split: cached[f"start_{split}"].copy() for split in ("train", "val", "test")}
            nodes = {split: cached[f"node_{split}"].copy() for split in ("train", "val", "test")}
            scores = {split: cached[f"score_{split}"].copy() for split in ("train", "val", "test")}
        cache_read = True
        zca_report = None
    else:
        mean_np, whitening_np, zca_report = fit_zca(
            field_dir / "dynamic_day_field_train.npy", args.fit_samples, args.shrinkage)
        mean = torch.from_numpy(mean_np).to(device).view(1, 1, -1)
        whitening = torch.from_numpy(whitening_np).to(device)
        whitened = {split: whiten_to_gpu(
            field_dir / f"dynamic_day_field_{split}.npy", mean, whitening,
            device, args.transform_chunk,
        ) for split in ("train", "val", "test")}
        starts, nodes, scores = build_exact_cross_node_indices(
            whitened["train"], whitened["val"], whitened["test"], args)
        del whitened, mean, whitening
        if device.type == "cuda":
            torch.cuda.empty_cache()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_name(cache_path.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez(stream, metadata=np.asarray(json.dumps(expected_metadata, sort_keys=True)),
                     **{f"start_{split}": starts[split] for split in starts},
                     **{f"node_{split}": nodes[split] for split in nodes},
                     **{f"score_{split}": scores[split] for split in scores})
        temporary.replace(cache_path)
        cache_read = False
    field_lengths = {split: len(np.load(field_dir / f"dynamic_day_field_{split}.npy", mmap_mode="r"))
                     for split in ("train", "val", "test")}
    audit = {}
    for split in ("train", "val", "test"):
        row_begin = max(HISTORY + FUTURE - 1, args.retrieval_exclusion_zone + HISTORY) if split == "train" else 0
        chosen, source, similarity = starts[split][row_begin:], nodes[split][row_begin:], scores[split][row_begin:]
        global_offset = 0 if split == "train" else field_lengths["train"] if split == "val" else field_lengths["train"] + field_lengths["val"]
        query_end = global_offset + np.arange(row_begin, field_lengths[split], dtype=np.int64)[:, None]
        if (np.any(chosen < 0) or np.any(source < 0) or not np.isfinite(similarity).all()
                or np.any(chosen + HISTORY + FUTURE - 1 > query_end)
                or np.any(np.abs(chosen - (query_end - HISTORY + 1)) <= args.retrieval_exclusion_zone)):
            raise ValueError(f"invalid exact node-time {split} retrieval cache or search result")
        clock_fallbacks = 0
        if args.retrieval_max_clock_gap_slots:
            clock_delta = np.mod(query_end - (chosen + HISTORY - 1), args.scratch_slots_per_day)
            clock_gap = np.minimum(clock_delta, args.scratch_slots_per_day - clock_delta)
            fallback = clock_gap > args.retrieval_max_clock_gap_slots
            earliest_clock_match = HISTORY - 1 + args.scratch_slots_per_day - args.retrieval_max_clock_gap_slots
            if np.any(fallback & (query_end >= earliest_clock_match)):
                raise ValueError(f"unexpected clock-mismatched {split} reference after candidate availability")
            clock_fallbacks = int(fallback.sum())
        audit[split] = {
            "node_queries": int(chosen.size),
            "same_node_matches": int(np.sum(source == np.arange(chosen.shape[1])[None])),
            "clock_fallbacks": clock_fallbacks,
        }
    report = {
        "method": "train_fit_zca_whitened_per_node_48step_cosine_exact_all_nodes_top1",
        "candidate_bank": "same_road_train_only_all_nodes_all_legal_starts",
        "causal": True, "temporal_exclusion_zone": args.retrieval_exclusion_zone,
        "max_daily_clock_gap_slots": args.retrieval_max_clock_gap_slots,
        "retrieval_audit": audit, "reference_value": "matched_source_node_full_future_latent",
        "cache_path": str(cache_path), "cache_read": cache_read, "cache_written": not cache_read,
        "wall_clock_seconds": time.perf_counter() - started,
    }
    if zca_report is not None:
        report["zca"] = zca_report
    return NodeTimeReference(nodes), starts, scores, report


def load_arrays(window_cache, field_dir):
    arrays = {}
    for split in ("train", "val", "test"):
        arrays[split] = (
            np.load(window_cache / f"{split}_x.npy", mmap_mode="r"),
            np.load(window_cache / f"{split}_y.npy", mmap_mode="r"),
            np.load(field_dir / f"dynamic_day_field_{split}.npy", mmap_mode="r"),
        )
    return arrays




























def load_reference_field(arrays, device, include_val=False):
    """Load the compact reference bank required by the test protocol."""
    train = arrays["train"][2]
    val = arrays["val"][2]
    if train.shape[1:] != val.shape[1:]:
        raise ValueError(f"train/val reference shapes are incompatible: {train.shape} vs {val.shape}")
    reference_length = len(train) + len(val) if include_val else len(train)
    reference_field = torch.empty(
        (reference_length, *train.shape[1:]),
        dtype=torch.from_numpy(np.empty((), dtype=train.dtype)).dtype,
        device=device,
    )
    # copy_ transfers directly into the preallocated destination.  This keeps
    # peak GPU residency close to Train+Val rather than Train plus Train+Val.
    reference_field[:len(train)].copy_(torch.from_numpy(np.asarray(train).copy()))
    if include_val:
        reference_field[len(train):].copy_(torch.from_numpy(np.asarray(val).copy()))
    return reference_field


def verify_traffic_alignment(window_cache, field_dir):
    timeline = np.load(field_dir / "timeline.npy", mmap_mode="r")
    for split in ("train", "val", "test"):
        x = np.load(window_cache / f"{split}_x.npy", mmap_mode="r")
        y = np.load(window_cache / f"{split}_y.npy", mmap_mode="r")
        origins = np.load(field_dir / f"origin_index_{split}.npy", mmap_mode="r")
        for row in np.unique(np.array([0, len(origins) // 2, len(origins) - 1], dtype=np.int64)):
            position = int(row + 240) if split == "train" else int(row)
            origin = int(origins[row])
            expected_x = np.asarray(timeline[origin - 48:origin], dtype=np.float32)
            expected_y = np.asarray(timeline[origin:origin + 48, ..., :1], dtype=np.float32)
            if position >= len(x) or np.max(np.abs(np.asarray(x[position], dtype=np.float32) - expected_x)) > 1e-5:
                raise ValueError(f"{split} x cache is not aligned at row {row}")
            if np.max(np.abs(np.asarray(y[position, ..., :1], dtype=np.float32) - expected_y)) > 1e-5:
                raise ValueError(f"{split} y cache is not aligned at row {row}")


def make_batch(arrays, history_bank, starts, scores, rows, split, reference_field, device, node_time_reference):
    x, y, _ = arrays[split]
    positions = rows + 240 if split == "train" else rows
    xb = torch.from_numpy(np.asarray(x[positions], dtype=np.float32).copy()).to(device)
    yb = torch.from_numpy(np.asarray(y[positions][..., :1], dtype=np.float32).copy()).to(device)
    history_indices = rows[:, None] - 47 + np.arange(48)[None, :] if split == "train" else rows[:, None] + np.arange(48)[None, :]
    history = torch.from_numpy(np.asarray(history_bank[split][history_indices], dtype=np.float32).copy()).to(device)
    retrieved_start = np.asarray(starts[rows], dtype=np.int64)
    score = torch.from_numpy(np.asarray(scores[rows], dtype=np.float32).copy()).to(device)
    reference = node_time_reference.reference(split, rows, retrieved_start, history, reference_field)
    return xb, yb, history, reference, score, None


@torch.no_grad()
def prior_mismatch(current, retrieved):
    """Dropout-free, same-space diagnostic; finite even for identical zero priors."""
    current, retrieved = current.detach().float(), retrieved.detach().float()
    difference = torch.linalg.vector_norm(retrieved - current, dim=-1, keepdim=True)
    scale = (torch.linalg.vector_norm(current, dim=-1, keepdim=True)
             + torch.linalg.vector_norm(retrieved, dim=-1, keepdim=True)).clamp_min(1e-6)
    return (difference / scale).clamp(0, 1)


def forward_rag(model, history_adapter, reference_adapter, confidence, prefix_bridge, x, history, reference, score,
                steff_dynamic_prior=False, ablation="full", no_current_future_prior=False):
    horizon = model.cfg.output_len
    rag_mode = getattr(model, "rag_ablation", "normal")
    if rag_mode not in ("normal", "current"):
        raise ValueError("unsupported RAG intervention")
    if rag_mode != "normal" and (model.training or not steff_dynamic_prior):
        raise ValueError("RAG intervention requires evaluation with STEFF prior")
    # Calendar values are identical across sensors.  Keep a singleton node
    # dimension and let TemEmbedding broadcast its spatial term, instead of
    # building two large [B,T,N] integer tensors.
    hist_cal = torch.stack((x[:, :, 0, 2].long(), x[:, :, 0, 1].long()), dim=-1).unsqueeze(2)
    speed = model.FC_1(x[..., :1])
    projected_history = model.dynamic_projection(history_adapter(history).to(speed.dtype))
    if ablation in ("no_current_field", "no_dynamic_field"):
        # Remove the current dynamic-field pathway from history encoding.
        projected_history = torch.zeros_like(projected_history)
    hidden = model.STBlock_1(speed, model.STEmbedding(hist_cal) + projected_history, mask=False)
    minute, day = x[:, -1, 0, 1].long(), x[:, -1, 0, 2].long()
    total = (
        day[:, None] * model.cfg.slots_per_day
        + minute[:, None]
        + torch.arange(1, horizon + 1, device=x.device)[None]
    )
    future_day = (total // model.cfg.slots_per_day) % 7
    future_minute = total % model.cfg.slots_per_day
    calendar = torch.stack((future_day, future_minute), dim=-1).unsqueeze(2)
    alpha = (torch.zeros_like(confidence(score)) if ablation in ("no_rag", "no_dynamic_field")
             else confidence(score)).to(hidden.dtype)
    horizon_embedding = model.horizon_embedding[:, :horizon].to(hidden.dtype)
    if steff_dynamic_prior:
        # Match the new causal-daily STEFF checkpoint: its latest projected
        # history field is the future prior. Retrieval then interpolates to a
        # projected retrieved future field according to learned confidence.
        current_prior = projected_history[:, -1:].expand(-1, horizon, -1, -1)
        projected_reference = model.dynamic_projection(reference.to(hidden.dtype))
        retrieved_prior = reference_adapter(projected_reference)
        if ablation == "no_dynamic_field":
            # Remove both the current and retrieved dynamic-field priors.
            dynamic_prior = torch.zeros_like(current_prior)
        elif ablation == "no_rag":
            dynamic_prior = (torch.zeros_like(current_prior) if no_current_future_prior
                             else current_prior)
        elif ablation == "no_current_field":
            dynamic_prior = alpha * retrieved_prior
        elif no_current_future_prior:
            # Keep the historical dynamic field in the encoder, but do not
            # copy its final frame into future tokens. Future dynamic context
            # comes only from the retrieved reference, scaled by FPA confidence.
            dynamic_prior = alpha * retrieved_prior
        else:
            dynamic_prior = (1.0 - alpha) * current_prior + alpha * retrieved_prior
        if rag_mode == "current":
            # In this variant, the no-RAG counterfactual has no copied future
            # dynamic field; historical conditioning remains active above.
            dynamic_prior = (torch.zeros_like(current_prior) if no_current_future_prior
                             else current_prior)
    else:
        # Exact legacy 1.10 behaviour, retained for previous checkpoints.
        dynamic_prior = alpha * reference_adapter(reference.to(hidden.dtype))
    future_condition = model.STEmbedding(calendar) + horizon_embedding + dynamic_prior

    # Preserve the baseline's 96-token causal prefix:
    # 48 observed-history hidden states followed by 48 known future-condition
    # tokens. The history states contain no post-origin information, so the
    # causal Mamba decoder can use the complete prefix without leakage.
    decoder_input = torch.cat((prefix_bridge(hidden), future_condition), dim=1)
    if model.decoder_type == "mamba":
        decoded = model.STBlock_2(decoder_input, mask=True)
    else:
        disagreement = torch.zeros_like(future_condition[..., :1])
        if (steff_dynamic_prior and model.decoder_type == "global_moe"
                and model.STBlock_2.routing_mode in ("state", "relative") and rag_mode == "normal"):
            # Compare both fields after the SAME projection and before reference
            # adapter/dropout. The actual prediction prior blend is unchanged.
            disagreement = prior_mismatch(current_prior, projected_reference)
        decoded = model.STBlock_2(
            decoder_input, mask=True, raw_history=x,
            retrieval_alpha=alpha if rag_mode == "normal" else torch.zeros_like(alpha),
            prior_disagreement=disagreement,
        )
    return model.FC_2(decoded[:, hidden.shape[1]:]) * model.std + model.mean, alpha


def evaluate_expert_ablations(decoder, evaluate):
    """Fixed-checkpoint interventions; validation only, no model selection here."""
    previous = decoder.expert_ablation
    results = {}
    try:
        for mode in ("none", "disable", "uniform", "drop0", "drop1", "drop2"):
            decoder.expert_ablation = mode
            measured, _, info = evaluate()
            results[mode] = dict(measured)
            # This is the evidence required for a pattern MoE claim: whether
            # disabling an expert changes ordinary MAE under each independently
            # defined dynamic condition, not merely how often it is selected.
            if "pattern_condition_unweighted_metrics" in info:
                results[mode]["pattern_condition_unweighted_metrics"] = info["pattern_condition_unweighted_metrics"]
        base = results["none"]["mae"]
        for measured in results.values():
            measured["mae_delta_vs_full"] = measured["mae"] - base
    finally:
        decoder.expert_ablation = previous
    return {"split": "val", "retrained": False, "results": results,
            "interpretation": "positive MAE delta supports fixed-model utility; condition-wise deltas are required before assigning a dynamic role to any expert"}


def evaluate_rag_ablations(model, evaluate):
    """Validate correct retrieval against current-prior-only and mismatched retrieval."""
    previous = getattr(model, "rag_ablation", "normal")
    results = {}
    try:
        for mode in ("normal", "current", "shuffled"):
            model.rag_ablation = "current" if mode == "current" else "normal"
            measured, _, _ = evaluate(mode)
            results[mode] = dict(measured)
        base = results["normal"]["mae"]
        for measured in results.values():
            measured["mae_delta_vs_correct_retrieval"] = measured["mae"] - base
    finally:
        model.rag_ablation = previous
    return {"split": "val", "retrained": False, "results": results,
            "interpretation": "positive deltas support retrieval utility in this fixed model; alpha alone does not"}


def mismatched_retrieval_starts(starts):
    """Reassign retrieved references across validation queries; keep scores fixed."""
    if len(starts) < 2:
        raise ValueError("retrieval mismatch check requires at least two queries")
    return np.roll(starts, max(len(starts) // 2, 1), axis=0)


def metrics(prediction, target):
    valid = torch.isfinite(target) & (target != 0)
    if not bool(valid.any()):
        raise ValueError("cannot evaluate a split without valid targets")
    if not bool(torch.isfinite(prediction[valid]).all()):
        raise FloatingPointError("nonfinite predictions at valid evaluation targets")
    error, count = prediction - target, max(int(valid.sum()), 1)
    result = {
        "mae": float(error.abs()[valid].sum()) / count,
        "rmse": float(error.square()[valid].sum().sqrt()) / count ** 0.5,
        "mape_percent": float((error.abs() / target.abs().clamp_min(1e-6))[valid].sum()) / count * 100,
    }
    for horizon in (6, 12, 24, 48):
        step_valid, step_error, step_target = valid[:, horizon - 1], error[:, horizon - 1], target[:, horizon - 1]
        step_count = max(int(step_valid.sum()), 1)
        result[f"h{horizon}_mae"] = float(step_error.abs()[step_valid].sum()) / step_count
        result[f"h{horizon}_rmse"] = float(step_error.square()[step_valid].sum().sqrt()) / step_count ** 0.5
        result[f"h{horizon}_mape_percent"] = float((step_error.abs() / step_target.abs().clamp_min(1e-6))[step_valid].sum()) / step_count * 100
    return result


def compact_epoch_log(epoch, train, val, train_info, val_info, trainability,
                      best_value, stale, is_best):
    """Return the small per-epoch console record; full history remains persisted."""
    routing = val_info.get("expert_routing", {}) or {}

    def rounded(value):
        if value is None:
            return None
        value = float(value)
        return round(value, 4) if math.isfinite(value) else None

    def rounded_list(values):
        return [rounded(value) for value in values] if values is not None else None

    summary = {
        "epoch": int(epoch),
        "train_loss": rounded(train_info.get("value_loss")),
        "train_mae": rounded(train.get("mae")),
        "val_mae": rounded(val.get("mae")),
        "val_rmse": rounded(val.get("rmse")),
        "h48_mae": rounded(val.get("h48_mae")),
        "best_val_mae": rounded(best_value),
        "best": bool(is_best),
        "stale": int(stale),
        "frozen": bool(trainability and trainability.get("inherited_frozen")),
        "retrieval_alpha": rounded(val_info.get("retrieval_alpha_mean")),
    }
    if routing.get("routing_mode") == "fpa":
        flow = routing.get("flow_experts", {}) or {}
        summary.update({
            "flow_p": rounded_list(flow.get("mean_probability")),
            "flow_strength": rounded(flow.get("strength_mean")),
            "expert_correction": rounded(routing.get("total_expert_correction_relative_norm")),
        })
    return summary




def pattern_condition_metrics(prediction, target, conditions, names=None):
    """Unweighted evaluation metrics for train-calibrated dynamic conditions."""
    names = names or ("regular", "transition", "volatile", "insufficient_history")
    result = {}
    valid = torch.isfinite(target) & (target != 0)
    for index, name in enumerate(names):
        selector = (conditions == index)[:, None, :, None] & valid
        support = int(selector.sum())
        if support:
            error = prediction[selector] - target[selector]
            result[name] = {
                "valid_target_count": support,
                "mae": float(error.abs().mean()),
                "rmse": float(error.square().mean().sqrt()),
                "mape_percent": float((error.abs() / target[selector].abs().clamp_min(1e-6)).mean() * 100),
            }
        else:
            result[name] = {"valid_target_count": 0, "mae": None, "rmse": None, "mape_percent": None}
    return result


def flow_condition_metrics(prediction, target, conditions):
    """Unweighted metrics for train-calibrated low/middle/high flow windows."""
    names = ("low", "middle", "high")
    result = {}
    valid = torch.isfinite(target) & (target != 0)
    for index, name in enumerate(names):
        selector = (conditions == index)[:, None, :, None] & valid
        support = int(selector.sum())
        if support:
            error = prediction[selector] - target[selector]
            result[name] = {
                "valid_target_count": support,
                "mae": float(error.abs().mean()),
                "rmse": float(error.square().mean().sqrt()),
                "mape_percent": float((error.abs() / target[selector].abs().clamp_min(1e-6)).mean() * 100),
            }
        else:
            result[name] = {"valid_target_count": 0, "mae": None, "rmse": None, "mape_percent": None}
    return result


def run_epoch(model, history_adapter, reference_adapter, confidence, prefix_bridge,
              arrays, history_bank, starts, scores, split, rows, reference_field,
              args, device, optimizer=None, scaler=None, ema=None, node_time_reference=None):
    """Train/evaluate with the single horizon-weighted masked MAE objective."""
    training = optimizer is not None
    for module in (model, history_adapter, reference_adapter, confidence, prefix_bridge):
        module.train(training)
    if hasattr(model.STBlock_2, "reset_diagnostics"):
        model.STBlock_2.reset_diagnostics()

    predictions, processed_rows = [], []
    alpha_total, count = 0.0, 0
    pattern_conditions, flow_conditions = [], []
    skipped_empty_batches = 0
    value_loss_total, loss_batches = 0.0, 0
    raw_weights = torch.linspace(1.0, args.horizon_end_weight, FUTURE, device=device)
    horizon_weights = (raw_weights / raw_weights.sum()).view(1, -1, 1, 1)

    for begin in range(0, len(rows), args.batch_size):
        local_rows = rows[begin:begin + args.batch_size]
        x, y, history, reference, score, _ = make_batch(
            arrays, history_bank, starts, scores, local_rows, split, reference_field, device,
            node_time_reference,
        )
        valid = torch.isfinite(y) & (y != 0)
        if training and not bool(valid.any()):
            skipped_empty_batches += 1
            continue
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=args.amp and device.type == "cuda"):
                prediction, alpha = forward_rag(
                    model, history_adapter, reference_adapter, confidence,
                    prefix_bridge, x, history, reference, score, args.steff_dynamic_prior,
                    ablation=args.ablation,
                    no_current_future_prior=args.no_current_future_prior,
                )
                if not bool(torch.isfinite(prediction[valid]).all()):
                    raise FloatingPointError(
                        f"nonfinite prediction in {split} batch at row {local_rows[0]}"
                    )
                safe_prediction = torch.where(valid, prediction, 0.0)
                safe_target = torch.where(valid, y, 0.0)
                weighted_error = (safe_prediction - safe_target).abs() * horizon_weights
                point_weights = valid.to(prediction.dtype) * horizon_weights
                loss = weighted_error.sum() / point_weights.sum().clamp_min(1e-6)

            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                trainable_with_grad = [
                    parameter for group in optimizer.param_groups
                    for parameter in group["params"]
                    if parameter.requires_grad and parameter.grad is not None
                ]
                torch.nn.utils.clip_grad_norm_(trainable_with_grad, 1.0)
                if scaler is not None and scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                if ema is not None:
                    ema.update()
                value_loss_total += float(loss.detach())
                loss_batches += 1

        if not training and model.decoder_type == "global_moe":
            with torch.no_grad():
                if model.STBlock_2.routing_mode in ("pattern", "fpa"):
                    pattern_active = (model.STBlock_2.routing_mode != "fpa"
                                      or model.STBlock_2.fpa_component_ablation != "no_pattern_axis")
                    if pattern_active:
                        if model.STBlock_2.routing_mode == "fpa":
                            _, _, condition = model.STBlock_2.fpa_pattern_context(x)
                        else:
                            _, condition = model.STBlock_2.pattern_context(x)
                        pattern_conditions.append(condition.cpu())
                if model.STBlock_2.routing_mode in ("flow_adaptive", "fpa"):
                    flow_active = (model.STBlock_2.routing_mode != "fpa"
                                   or model.STBlock_2.fpa_component_ablation != "no_flow_axis")
                    if flow_active:
                        memberships, _ = model.STBlock_2.flow_adaptive_context(x)
                        flow_conditions.append(memberships.argmax(dim=-1).cpu())

        predictions.append(prediction.detach().cpu())
        processed_rows.append(local_rows)
        alpha_total += float(alpha.detach().sum())
        count += alpha.numel()

    if not predictions:
        raise ValueError(f"no usable batches in {split}; inspect target validity")
    prediction = torch.cat(predictions)
    kept_rows = np.concatenate(processed_rows)
    target_positions = kept_rows + 240 if split == "train" else kept_rows
    target = torch.from_numpy(np.asarray(
        arrays[split][1][target_positions, ..., :1], dtype=np.float32,
    ))
    info = {
        "retrieval_alpha_mean": alpha_total / max(count, 1),
        "skipped_empty_target_batches": skipped_empty_batches,
    }
    if training:
        info.update({
            "value_loss": value_loss_total / max(loss_batches, 1),
            "primary_value_loss_type": "horizon_weighted_masked_mae",
            "horizon_weight_range": [1.0, float(args.horizon_end_weight)],
        })
    if pattern_conditions:
        info["pattern_condition_unweighted_metrics"] = pattern_condition_metrics(
            prediction, target, torch.cat(pattern_conditions),
            (("stable", "rising", "falling", "volatile", "insufficient_history")
             if model.STBlock_2.routing_mode == "fpa" else None),
        )
    if flow_conditions:
        info["flow_condition_unweighted_metrics"] = flow_condition_metrics(
            prediction, target, torch.cat(flow_conditions),
        )
    if hasattr(model.STBlock_2, "diagnostics"):
        info["expert_routing"] = model.STBlock_2.diagnostics()
    return metrics(prediction, target), prediction, info


def load_shared_checkpoint(path, model, history_adapter, reference_adapter, confidence):
    """Load only the shared STEFF/RAG representation from an optional checkpoint.

    The old STEFF ``STBlock_2`` and ``FC_2`` are deliberately excluded: the
    prediction head is reinitialized for the selected architecture.
    Loading is shape-checked so a checkpoint from a different width cannot
    silently corrupt the current experiment.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise ValueError(f"checkpoint does not contain a model state dict: {path}")

    source_model = payload["model"]
    target_model = model.state_dict()
    shared_prefixes = ("STEmbedding.", "STBlock_1.", "FC_1.", "dynamic_projection.")
    compatible_model = {
        key: value for key, value in source_model.items()
        if key in target_model
        and key.startswith(shared_prefixes)
        and tuple(value.shape) == tuple(target_model[key].shape)
    }
    required_keys = [key for key in target_model if key.startswith(shared_prefixes)]
    missing = sorted(set(required_keys) - set(compatible_model))
    if missing:
        raise ValueError(f"shared checkpoint missing or shape-mismatched keys: {missing}")
    if "mean" in payload and not math.isclose(float(payload["mean"]), model.mean, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError("checkpoint mean differs from train-only scaler")
    if "std" in payload and not math.isclose(float(payload["std"]), model.std, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError("checkpoint std differs from train-only scaler")
    model.load_state_dict(compatible_model, strict=False)

    loaded_adapters = []
    adapter_modules = {
        "history_adapter": history_adapter,
        "reference_adapter": reference_adapter,
        "confidence": confidence,
    }
    for name, module in adapter_modules.items():
        source_state = payload.get(name)
        if not isinstance(source_state, dict):
            continue
        target_state = module.state_dict()
        compatible_state = {
            key: value for key, value in source_state.items()
            if key in target_state and tuple(value.shape) == tuple(target_state[key].shape)
        }
        if compatible_state:
            module.load_state_dict(compatible_state, strict=False)
            loaded_adapters.append(name)

    return {
        "loaded": len(compatible_model) + sum(
            len({key for key in payload[name].keys() if key in adapter_modules[name].state_dict()})
            for name in loaded_adapters
        ),
        "initialization": "shared_encoder_and_rag_from_checkpoint_new_" + model.decoder_type + "_decoder",
        "checkpoint": str(path),
        "loaded_model_prefixes": sorted({prefix[:-1] for prefix in shared_prefixes if any(k.startswith(prefix) for k in compatible_model)}),
        "loaded_adapters": loaded_adapters,
        "skipped_model_prefixes": ["STBlock_2", "FC_2"],
    }


def load_fpa_warmstart_checkpoint(path, model, history_adapter, reference_adapter,
                                  confidence, prefix_bridge):
    """Warm-start FPA from a fitted v1.2 flow_adaptive checkpoint.

    Every shape-compatible v1.2 model/RAG tensor is inherited.  New pattern
    experts and strength gates retain their constructor initialization.  The
    old free 48x3 horizon bias is projected onto the new cubic basis.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise ValueError(f"FPA checkpoint does not contain a model state dict: {path}")
    source_run = payload.get("run_config", {})
    source_routing = source_run.get("routing_mode") if isinstance(source_run, dict) else None
    if source_routing not in (None, "flow_adaptive"):
        raise ValueError(
            f"FPA warm start requires a flow_adaptive checkpoint, got {source_routing!r}")
    if "mean" in payload and not math.isclose(
            float(payload["mean"]), model.mean, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError("FPA checkpoint mean differs from train-only scaler")
    if "std" in payload and not math.isclose(
            float(payload["std"]), model.std, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError("FPA checkpoint std differs from train-only scaler")

    source_model = payload["model"]
    # Permit standalone fitted-checkpoint loading before configure_routing().
    # Training configures these buffers first, but inference utilities should
    # not depend on that ordering.
    for name in ("node_mad", "node_center", "flow_thresholds",
                 "flow_bandwidth", "flow_available"):
        key = "STBlock_2." + name
        if key in source_model:
            setattr(model.STBlock_2, name, torch.empty_like(
                source_model[key], device=model.STBlock_2.node_mad.device))
    target_model = model.state_dict()
    deliberately_replaced = {
        "STBlock_2.head_signature",
        "STBlock_2.horizon_router_bias",
    }
    compatible = {
        key: value for key, value in source_model.items()
        if key in target_model and key not in deliberately_replaced
        and tuple(value.shape) == tuple(target_model[key].shape)
    }
    required = (
        "STBlock_2.q_proj.weight", "STBlock_2.kv_proj.weight",
        "STBlock_2.shared_ff.0.weight", "STBlock_2.expert_down",
        "STBlock_2.expert_up", "STBlock_2.router_hidden.weight",
        "STBlock_2.router_context.0.weight", "STBlock_2.flow_mix.weight",
        "FC_2.linear.0.weight", "horizon_embedding",
    )
    missing = [key for key in required if key not in compatible]
    if missing:
        raise ValueError(f"FPA checkpoint lacks required compatible tensors: {missing}")
    model.load_state_dict(compatible, strict=False)

    horizon_conversion = "zero_initialized_no_source_bias"
    old_horizon = source_model.get("STBlock_2.horizon_router_bias")
    if old_horizon is not None and tuple(old_horizon.shape) == (model.cfg.output_len, 3):
        basis = model.STBlock_2.horizon_basis(device=torch.device("cpu"), dtype=torch.float32)
        solution = torch.linalg.lstsq(basis, old_horizon.float()).solution
        with torch.no_grad():
            model.STBlock_2.horizon_router.weight.copy_(
                solution.transpose(0, 1).to(model.STBlock_2.horizon_router.weight))
        horizon_conversion = "least_squares_cubic_projection_of_v1.2_48x3_bias"

    loaded_adapters = []
    for name, module in {
            "history_adapter": history_adapter,
            "reference_adapter": reference_adapter,
            "confidence": confidence,
            "prefix_bridge": prefix_bridge,
    }.items():
        source_state = payload.get(name)
        if not isinstance(source_state, dict):
            continue
        target_state = module.state_dict()
        compatible_state = {
            key: value for key, value in source_state.items()
            if key in target_state and tuple(value.shape) == tuple(target_state[key].shape)
        }
        if compatible_state:
            module.load_state_dict(compatible_state, strict=False)
            loaded_adapters.append(name)
    return {
        "loaded": len(compatible),
        "initialization": "full_v1.2_flow_adaptive_to_v1.3_fpa_warmstart",
        "checkpoint": str(path),
        "source_routing_mode": source_routing,
        "loaded_adapters": loaded_adapters,
        "new_modules": ["flow_strength", "smooth_horizon_router"],
        "horizon_conversion": horizon_conversion,
        "skipped_source_tensors": sorted(
            key for key in source_model if key not in compatible),
    }


def load_fpa_resume_checkpoint(path, model, history_adapter, reference_adapter,
                               confidence, prefix_bridge, args):
    """Load a complete trained FPA checkpoint for a new joint fine-tuning stage.

    Unlike the baseline initializer and the v1.2 warm-start path, this must
    preserve every trained model and RAG-fusion tensor. Optimizer/scheduler
    state is intentionally not restored; this is a fresh, lower-LR stage.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise ValueError(f"FPA resume checkpoint lacks a model state dict: {path}")
    run = payload.get("run_config", {})
    decoder = payload.get("decoder_config", {})
    if not isinstance(run, dict) or run.get("routing_mode") != "fpa":
        raise ValueError("joint resume requires a checkpoint trained with routing_mode='fpa'")
    if not isinstance(decoder, dict) or decoder.get("type") != "global_moe":
        raise ValueError("joint resume requires a global_moe checkpoint")
    saved_axes = decoder.get("active_axes")
    if (saved_axes is None and decoder.get("experts") == 6
            and decoder.get("routing_logit_correction") ==
            "factorized_flow_and_pattern_soft_priors_plus_future_hidden_and_smooth_horizon"):
        # The full-trainer checkpoint predates the explicit active_axes field;
        # its six-expert FPA signature identifies the unchanged dual-axis model.
        saved_axes = ["flow", "pattern"]
    if not isinstance(saved_axes, (list, tuple)) or not saved_axes or not set(saved_axes) <= {"flow", "pattern"}:
        raise ValueError("checkpoint does not record a valid FPA active_axes configuration")
    runtime_keys = ("decoder", "routing_mode", "attention_heads", "expert_rank",
                    "pattern_expert_rank", "router_floor", "reference_dropout",
                    "mamba_dropout", "fpa_recent_steps", "fpa_bandwidth_ratio", "score_calibration",
                    "steff_dynamic_prior")
    mismatches = {
        key: {"checkpoint": run.get(key), "current": getattr(args, key)}
        for key in runtime_keys if key in run and run.get(key) != getattr(args, key)
    }
    if mismatches:
        raise ValueError(f"joint-resume architecture/runtime settings differ from source checkpoint: {mismatches}")
    for key, current in (("mean", model.mean), ("std", model.std)):
        if key in payload and not math.isclose(float(payload[key]), float(current), rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError(f"FPA checkpoint {key} differs from the current train-only scaler")

    # Strict loading is deliberate: no expert or fusion tensor may silently
    # fall back to random initialization during a joint fine-tuning run.
    model.load_state_dict(payload["model"], strict=True)
    loaded = len(payload["model"])
    modules = {
        "history_adapter": history_adapter,
        "reference_adapter": reference_adapter,
        "confidence": confidence,
        "prefix_bridge": prefix_bridge,
    }
    for name, module in modules.items():
        state = payload.get(name)
        if not isinstance(state, dict):
            raise ValueError(f"FPA resume checkpoint is missing {name}")
        module.load_state_dict(state, strict=True)
        loaded += len(state)
    return {
        "loaded": loaded,
        "initialization": "full_fpa_checkpoint_joint_finetune_fresh_optimizer",
        "checkpoint": str(path),
        "active_axes": sorted(saved_axes),
        "loaded_model_strict": True,
        "loaded_rag_modules_strict": sorted(modules),
        "optimizer_state_restored": False,
    }


def set_fpa_warmstart_trainability(model, history_adapter, reference_adapter,
                                   confidence, prefix_bridge, freeze_inherited,
                                   freeze_shared_encoder=False):
    """Freeze inherited tensors while keeping all new FPA tensors trainable."""
    modules = (model, history_adapter, reference_adapter, confidence, prefix_bridge)
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(not freeze_inherited)
    if freeze_inherited:
        new_prefixes = (
            "pattern_expert_", "pattern_router_", "pattern_mix.",
            "pattern_strength.", "flow_strength.", "horizon_router.",
        )
        for name, parameter in model.STBlock_2.named_parameters():
            if name.startswith(new_prefixes):
                parameter.requires_grad_(True)
    if freeze_shared_encoder:
        for module in (model.STEmbedding, model.STBlock_1, model.FC_1,
                       model.dynamic_projection):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
    return {
        "inherited_frozen": bool(freeze_inherited),
        "shared_encoder_frozen": bool(freeze_shared_encoder),
        "encoder_trainable": not bool(freeze_shared_encoder),
        "rag_adapters_trainable": not bool(freeze_inherited),
        "trainable_scope": (
            "fpa_decoder_and_rag_fusion_only" if freeze_shared_encoder
            else "all_non_frozen_modules"
        ),
        "trainable_parameters": sum(
            parameter.numel() for module in modules
            for parameter in module.parameters() if parameter.requires_grad),
        "total_parameters": sum(
            parameter.numel() for module in modules for parameter in module.parameters()),
    }


def enforce_fpa_gate_ablation(model, args, trainability=None):
    """Keep the unused prior-mixing layer out of the learned-only optimizer."""
    if args.decoder != "global_moe" or args.routing_mode != "fpa" or args.fpa_gate_source != "learned_only":
        return
    if model.STBlock_2.fpa_component_ablation == "no_flow_axis":
        raise ValueError("learned-only FPA ablation requires the flow axis")
    disabled = 0
    for parameter in model.STBlock_2.flow_mix.parameters():
        if parameter.requires_grad:
            disabled += parameter.numel()
        parameter.requires_grad_(False)
    if trainability is not None:
        trainability["trainable_parameters"] -= disabled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ablation",
        choices=("full", "no_dynamic_field", "no_moe", "no_rag"),
        default="full",
        help="four-condition study: full, remove dynamic field, remove MoE, or remove RAG",
    )
    parser.add_argument("--decoder", choices=("global_moe", "global"), default="global_moe")
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--expert-rank", type=int, default=16)
    parser.add_argument("--pattern-expert-rank", type=int, default=8)
    parser.add_argument("--routing-mode", choices=("fpa", "flow_adaptive", "pattern", "flow", "fused", "state", "relative", "uniform"), default="fpa",
                        help="flow_adaptive anchors experts to train-only low/middle/high flow distributions and corrects them with Transformer features")
    parser.add_argument("--uncentered-experts", action="store_true",
                        help="use the standard positive residual expert mixture; automatically enabled for flow_adaptive, pattern and flow routing")
    parser.add_argument("--router-floor", type=float, default=0.05)
    parser.add_argument("--fpa-gate-source", choices=("blended", "learned_only"),
                        default="blended",
                        help="flow-only FPA routing; learned_only removes the train-calibrated flow prior")
    parser.add_argument("--routing-diagnostic-interval", type=int, default=20,
                        help="sample router diagnostics every N batches; 0 disables")
    parser.add_argument("--field-dir", type=Path, required=True)
    parser.add_argument("--window-cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path,
                        help="Optional STEFF daily/RAG checkpoint. Shared encoder and RAG adapters are loaded; STBlock_2/FC_2 are reinitialized for the selected decoder.")
    parser.add_argument("--fpa-warmstart-checkpoint", type=Path,
                        help="Fitted v1.2 flow_adaptive best_global_attention.pt used to initialize the full FPA model.")
    parser.add_argument("--resume-fpa-checkpoint", type=Path,
                        help="Load every tensor from a trained FPA best_global_attention.pt, then start a fresh joint fine-tuning stage.")
    parser.add_argument("--fpa-freeze-epochs", type=int, default=5,
                        help="Train only new FPA modules for these initial epochs.")
    parser.add_argument("--freeze-inherited-encoder", action="store_true",
                        help="Keep the baseline-initialized shared encoder fixed while training the selected MoE decoder and RAG fusion modules.")
    parser.add_argument("--inherited-predictor-lr", type=float, default=5e-5,
                        help="Learning rate for inherited decoder, Direct Head and horizon embedding tensors.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup-epochs", type=int, default=5,
                        help="Linear learning-rate warmup; all modules remain trainable from epoch 1.")
    parser.add_argument("--rag-adapter-freeze-epochs", type=int, default=0,
                        help="Must remain 0: all Mamba/RAG modules train from epoch 1.")
    parser.add_argument("--patience", type=int, default=15)
    # Retained as hidden constructor compatibility defaults; this version's
    # CLI deliberately exposes only GlobalAttention decoders.
    parser.add_argument("--mamba-layers", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--mamba-state", type=int, default=16, help=argparse.SUPPRESS)
    parser.add_argument("--mamba-conv", type=int, default=4, help=argparse.SUPPRESS)
    parser.add_argument("--mamba-expand", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--decoder-dropout", "--mamba-dropout", dest="mamba_dropout", type=float, default=0.10)
    parser.add_argument("--monitor", choices=("mae", "h48_mae"), default="mae",
                        help="Validation metric used for LR scheduling and checkpoint selection.")
    parser.add_argument("--horizon-end-weight", type=float, default=1.0,
                        help="Linear loss weight at H48; 1.0 gives the lean uniform-MAE objective.")
    parser.add_argument("--fpa-recent-steps", type=int, default=12)
    parser.add_argument("--fpa-bandwidth-ratio", type=float, default=0.15)
    parser.add_argument("--adapter-lr", type=float, default=1e-4)
    parser.add_argument("--predictor-lr", type=float, default=2e-4)
    parser.add_argument("--encoder-lr", type=float, default=5e-5)
    parser.add_argument("--reference-dropout", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.10,
                        help="Final cosine LR as a fraction of each parameter group's base LR.")
    parser.add_argument("--weight-decay-override", type=float, default=0.0,
                        help="AdamW decay override; 0 preserves the legacy value 3e-3.")
    parser.add_argument("--no-decay-1d", type=int, choices=(0, 1), default=0,
                        help="Set to 1 to exempt scalar, bias, and 1-D normalization parameters from AdamW decay.")
    parser.add_argument("--ema-decay", type=float, default=0.0,
                        help="Training-only parameter EMA; 0 disables it and preserves legacy behavior.")
    parser.add_argument("--retrieval-exclusion-zone", type=int, default=HISTORY + FUTURE - 1,
                        help="SERAF-style exclusion around query-context starts; default 95 prevents any L48/H48 overlap.")
    parser.add_argument("--retrieval-max-clock-gap-slots", type=int, default=0,
                        help="0 keeps unrestricted exact Top-1; 18 restricts retrieval to within 90 minutes of the same daily-clock time.")
    parser.add_argument("--test-retrieval-bank", choices=("train", "train_val"), default="train",
                        help="Candidate memory used only for Test; train is the standard SOTA-comparison protocol.")
    parser.add_argument("--shrinkage", type=float, default=0.05)
    parser.add_argument("--fit-samples", type=int, default=200000)
    parser.add_argument("--candidate-chunk", type=int, default=128)
    parser.add_argument("--query-chunk", type=int, default=16)
    parser.add_argument("--cross-node-query-chunk", type=int, default=4096)
    parser.add_argument("--cross-node-candidate-chunk", type=int, default=16384)
    parser.add_argument("--transform-chunk", type=int, default=128)
    parser.add_argument("--retrieval-cache", type=Path,
                        help="Optional fingerprinted .npz cache; eliminates repeated whitening/Top-1 construction.")
    parser.add_argument("--score-calibration", action="store_true",
                        help="Optional score standardization; default keeps raw cosine scores so alpha starts near 0.7.")
    parser.add_argument("--retrieval-alpha-min", type=float, default=0.0,
                        help="Lower bound for the learnable retrieval gate; default 0 preserves the original gate.")
    parser.add_argument("--retrieval-alpha-max", type=float, default=1.0,
                        help="Upper bound for the learnable retrieval gate; default 1 preserves the original gate.")
    parser.add_argument("--steff-dynamic-prior", action="store_true",
                        help="Enable the STEFF-compatible future dynamic prior path.")
    parser.add_argument("--no-current-future-prior", action="store_true",
                        help="Keep current dynamic-field history conditioning, but do not copy its last frame into future tokens; use only the retrieved future prior scaled by FPA confidence.")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scratch-d-model", type=int, default=64,
                        help="Scratch model width.")
    parser.add_argument("--scratch-num-heads", type=int, default=8,
                        help="Historical encoder attention heads.")
    parser.add_argument("--scratch-slots-per-day", type=int, default=288,
                        help="Calendar slots per day.")
    args = parser.parse_args()
    resume_payload = None
    resume_axes = None
    if args.resume_fpa_checkpoint is not None:
        if not args.resume_fpa_checkpoint.is_file():
            raise FileNotFoundError(f"FPA resume checkpoint not found: {args.resume_fpa_checkpoint}")
        resume_payload = torch.load(args.resume_fpa_checkpoint, map_location="cpu", weights_only=False)
        resume_decoder = resume_payload.get("decoder_config", {}) if isinstance(resume_payload, dict) else {}
        resume_axes = resume_decoder.get("active_axes") if isinstance(resume_decoder, dict) else None
        if (resume_axes is None and isinstance(resume_decoder, dict)
                and resume_decoder.get("experts") == 6
                and resume_decoder.get("routing_logit_correction") ==
                "factorized_flow_and_pattern_soft_priors_plus_future_hidden_and_smooth_horizon"):
            resume_axes = ["flow", "pattern"]
        if not isinstance(resume_axes, (list, tuple)) or not resume_axes or not set(resume_axes) <= {"flow", "pattern"}:
            parser.error("--resume-fpa-checkpoint must record decoder_config.active_axes as flow and/or pattern")
    if args.ablation == "no_moe":
        args.decoder = "global"
        args.routing_mode = "uniform"
        args.fpa_freeze_epochs = 5  # inert for this no-expert control
    if args.freeze_inherited_encoder and args.checkpoint is None:
        parser.error("--freeze-inherited-encoder requires a daily baseline --checkpoint")
    if args.resume_fpa_checkpoint is not None:
        if args.routing_mode != "fpa" or args.decoder != "global_moe":
            parser.error("--resume-fpa-checkpoint requires --routing-mode fpa and --decoder global_moe")
        if args.checkpoint is not None or args.fpa_warmstart_checkpoint is not None:
            parser.error("--resume-fpa-checkpoint cannot be combined with baseline or warm-start checkpoints")
        if args.freeze_inherited_encoder:
            parser.error("joint fine-tuning must omit --freeze-inherited-encoder")
        if args.fpa_freeze_epochs != 0:
            parser.error("joint fine-tuning requires --fpa-freeze-epochs 0")
    if args.routing_mode in ("flow_adaptive", "flow", "pattern", "fpa"):
        # Both positive-mixture modes use a standard residual MoE correction.
        args.uncentered_experts = True
    if args.attention_heads < 1 or args.scratch_d_model % args.attention_heads:
        parser.error("--attention-heads must divide --scratch-d-model")
    if args.expert_rank < 1 or args.pattern_expert_rank < 1 or not 0 <= args.router_floor < 1:
        parser.error("expert ranks must be positive; router-floor must be in [0,1)")
    if args.routing_diagnostic_interval < 0:
        parser.error("routing-diagnostic-interval must be nonnegative")
    if args.fpa_gate_source != "blended" and args.routing_mode != "fpa":
        parser.error("--fpa-gate-source learned_only requires --routing-mode fpa")
    if args.decoder != "mamba" and not args.steff_dynamic_prior:
        parser.error("this STEFF-prior experiment requires --steff-dynamic-prior")
    if args.routing_mode == "fpa":
        if args.decoder != "global_moe":
            parser.error("--routing-mode fpa requires --decoder global_moe")
        init_count = sum(value is not None for value in
                         (args.checkpoint, args.fpa_warmstart_checkpoint, args.resume_fpa_checkpoint))
        if init_count == 0:
            parser.error("--routing-mode fpa requires a baseline, warm-start, or resume checkpoint")
        if init_count > 1:
            parser.error("pass only one FPA initialization checkpoint")
        if args.fpa_warmstart_checkpoint is None and args.resume_fpa_checkpoint is None and args.fpa_freeze_epochs != 0:
            parser.error("FPA with a daily baseline checkpoint requires --fpa-freeze-epochs 0")
        # FPA routing statistics are calibrated from train-only observations.
    elif args.fpa_warmstart_checkpoint is not None or args.resume_fpa_checkpoint is not None or args.fpa_freeze_epochs != 5:
        parser.error("FPA warm-start/freeze arguments require --routing-mode fpa")
    if args.horizon_end_weight <= 0:
        raise ValueError("horizon-end-weight must be positive")
    if not 0.0 <= args.retrieval_alpha_min < args.retrieval_alpha_max <= 1.0:
        raise ValueError("retrieval alpha bounds must satisfy 0 <= min < max <= 1")
    if not 0 <= args.reference_dropout < 1:
        raise ValueError("reference-dropout must be in [0, 1); 1.0 would disable all retrieval gradients")
    if args.retrieval_exclusion_zone < 0:
        raise ValueError("retrieval-exclusion-zone must be >= 0")
    if not 0 <= args.retrieval_max_clock_gap_slots <= args.scratch_slots_per_day // 2:
        raise ValueError("retrieval-max-clock-gap-slots must be in [0, slots_per_day//2]")
    if args.rag_adapter_freeze_epochs != 0:
        raise ValueError("scratch-native fused Mamba keeps every module trainable; use --rag-adapter-freeze-epochs 0")
    if args.mamba_layers != 1:
        raise ValueError("single-block Mamba decoder requires --mamba-layers 1")
    if args.mamba_state < 1 or args.mamba_conv < 2 or args.mamba_expand < 1:
        raise ValueError("mamba-state >= 1, mamba-conv >= 2, and mamba-expand >= 1 are required")
    if not 0 <= args.mamba_dropout < 1:
        raise ValueError("mamba-dropout must be in [0, 1)")
    if not 0 <= args.warmup_epochs < args.epochs:
        raise ValueError("warmup-epochs must be >= 0 and smaller than epochs")
    if not 0 <= args.fpa_freeze_epochs < args.epochs:
        raise ValueError("fpa-freeze-epochs must be >= 0 and smaller than epochs")
    if args.inherited_predictor_lr <= 0:
        raise ValueError("inherited-predictor-lr must be positive")
    if not 0.0 < args.min_lr_ratio <= 1.0:
        raise ValueError("min-lr-ratio must be in (0, 1]")
    if args.weight_decay_override < 0:
        raise ValueError("weight-decay-override must be >= 0; 0 selects the legacy value 3e-3")
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("ema-decay must be in [0, 1)")
    if args.scratch_d_model < 1 or args.scratch_num_heads < 1 or args.scratch_slots_per_day < 1:
        raise ValueError("scratch model dimensions and slots-per-day must be positive")

    seed_all(args.seed)
    if any((args.out_dir / name).exists() for name in ("metrics.json", "best_global_attention.pt", "best_fused_mamba.pt")):
        raise FileExistsError(f"refusing to overwrite an existing experiment: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    total_started = time.perf_counter()
    verify_traffic_alignment(args.window_cache, args.field_dir)
    arrays = load_arrays(args.window_cache, args.field_dir)
    # A resume run reproduces the source checkpoint's exact FPA structure.
    # New ablation runs retain this script's established single-flow default.
    fpa_active_axes = set(resume_axes) if resume_axes is not None else {"flow"}
    if args.routing_mode == "fpa" and fpa_active_axes != {"flow"}:
        raise ValueError("this release supports only low/middle/high flow experts")
    fpa_routing_spec, fpa_routing_report = build_fpa_routing_spec(
        args.field_dir, args.fpa_recent_steps, args.fpa_bandwidth_ratio, device,
        active_axes=fpa_active_axes,
        include_state_stats=args.routing_mode in ("state", "relative"),
    )
    cfg, mean, std = build_scratch_config_and_scaler(
        args.window_cache, args.field_dir, args.scratch_d_model,
        args.scratch_num_heads, args.scratch_slots_per_day,
    )
    initialization = "scratch_native_train_only_scaler"
    model = DynamicSTEFFEncoder(
        cfg, mean, std, decoder_layers=args.mamba_layers,
        mamba_state=args.mamba_state, mamba_conv=args.mamba_conv,
        mamba_expand=args.mamba_expand, mamba_dropout=args.mamba_dropout,
        decoder_type=args.decoder, attention_heads=args.attention_heads,
        expert_rank=args.expert_rank, routing_mode=args.routing_mode, router_floor=args.router_floor,
        center_experts=not args.uncentered_experts,
        pattern_expert_rank=args.pattern_expert_rank,
        flow_only=(args.decoder == "global_moe" and args.routing_mode == "fpa"
                   and fpa_active_axes == {"flow"}),
    ).to(device)
    if args.decoder == "global_moe" and args.routing_mode == "fpa":
        if fpa_active_axes == {"flow"}:
            model.STBlock_2.fpa_component_ablation = "no_pattern_axis"
        elif fpa_active_axes == {"pattern"}:
            model.STBlock_2.fpa_component_ablation = "no_flow_axis"
        model.STBlock_2.fpa_gate_source = args.fpa_gate_source
    if args.routing_mode == "pattern":
        routing_inputs = ["future_hidden", "train_node_normalized_recent_level",
                          "adjacent_window_shift", "within_window_volatility", "valid_coverage"]
    elif args.routing_mode == "flow_adaptive":
        routing_inputs = ["flow_prior_low_middle_high", "future_hidden", "signed_recent_shift",
                          "recent_volatility", "valid_coverage", "node_relative_level", "horizon"]
    elif args.routing_mode == "fpa":
        routing_inputs = ["future_hidden"]
        if "flow" in fpa_active_axes:
            if args.fpa_gate_source == "blended":
                routing_inputs.append("flow_prior_low_middle_high")
            routing_inputs += ["signed_recent_shift", "recent_volatility",
                               "valid_coverage", "node_relative_level"]
        if "pattern" in fpa_active_axes:
            routing_inputs += ["pattern_prior_rising_falling_volatile", "signed_recent_shift",
                               "previous_shift", "acceleration", "recent_volatility",
                               "direction_consistency", "valid_coverage", "node_relative_level"]
        routing_inputs.append("smooth_cubic_horizon")
    elif args.routing_mode == "flow":
        routing_inputs = ["recent_observed_mean", "train_per_node_recent_mean_quantiles"]
    elif args.routing_mode == "fused":
        routing_inputs = ["fused_future_hidden"]
    elif args.routing_mode == "uniform":
        routing_inputs = []
    else:
        routing_inputs = ["recent_flow_membership", "signed_recent_shift", "recent_volatility",
                          "valid_coverage", "node_relative_level", "detached_retrieval_alpha",
                          "detached_same_space_prior_disagreement", "horizon", "future_hidden"]
    if args.decoder == "global_moe":
        if args.routing_mode in ("pattern", "flow_adaptive", "flow", "state", "relative", "fpa"):
            model.STBlock_2.configure_routing(fpa_routing_spec)
        model.STBlock_2.diagnostic_interval = args.routing_diagnostic_interval
        (args.out_dir / "router_metadata.json").write_text(
            json.dumps({"train_statistics": fpa_routing_report if args.routing_mode in ("pattern", "flow_adaptive", "flow", "state", "relative", "fpa") else None,
                        "routing_loss_masses_used": False,
                        "fpa_active_axes": ({"flow": True}
                                             if args.routing_mode == "fpa" else None),
                        "fpa_gate_source": args.fpa_gate_source if args.routing_mode == "fpa" else None,
                        "fpa_flow_only_constructed": (args.routing_mode == "fpa"),
                        "absolute_membership_enters_router": args.routing_mode == "state",
                        "inputs": routing_inputs,
                        "center_experts": not args.uncentered_experts,
                        "note": ("Only active FPA axes are calibrated, instantiated in the trained model, and used; no router, load-balance, orthogonality or pseudo-label loss is added"
                                 if args.routing_mode == "fpa" else
                                 "Routing uses no auxiliary router, load-balance, orthogonality or pseudo-label loss")},
                       ensure_ascii=False, indent=2), encoding="utf-8")
    load_report = {
        "loaded": 0,
        "initialization": initialization,
        "checkpoint": None,
    }
    # Keep the selected reference memory in float16 and upcast only selected batches.
    reference_field = load_reference_field(
        arrays, device, include_val=args.test_retrieval_bank == "train_val",
    )
    history_bank = {
        "train": arrays["train"][2],
        "val": np.concatenate((np.asarray(arrays["train"][2][-47:], dtype=np.float16), arrays["val"][2])),
        "test": np.concatenate((np.asarray(arrays["val"][2][-47:], dtype=np.float16), arrays["test"][2])),
    }
    node_time_reference, starts, scores, retrieval_report = build_or_load_retrieval(
        args.field_dir, args, device)
    # With L=H=48 and a 95-step exclusion zone, candidate 0 ends at t=95,
    # so the first query context that can be disjoint starts at t=96 and ends
    # at t=143.  Derive this instead of retaining the old causal-only index 95.
    first_train_query_end = max(
        HISTORY + FUTURE - 1,
        args.retrieval_exclusion_zone + HISTORY,
    )
    rows = {"train": np.arange(first_train_query_end, len(starts["train"])), "val": np.arange(len(starts["val"])), "test": np.arange(len(starts["test"]))}
    for split, split_rows in rows.items():
        if np.any(starts[split][split_rows] < 0):
            raise RuntimeError(f"SERAF temporal exclusion left {split} rows without a legal retrieval candidate")
    train_score = np.asarray(scores["train"][rows["train"]], dtype=np.float32).reshape(-1)
    score_mean = float(np.nanmean(train_score))
    score_std = max(float(np.nanstd(train_score)), 1e-6)
    score_source = "train_only_recomputed_optional"
    history_adapter = HistoryAdapter(cfg.d_model).to(device)
    reference_adapter = ReferenceAdapter(cfg.d_model, args.reference_dropout).to(device)
    confidence = RetrievalConfidence(
        score_mean, score_std, args.score_calibration,
        args.retrieval_alpha_min, args.retrieval_alpha_max,
    ).to(device)
    prefix_bridge = HistoryPrefixBridge(cfg.d_model).to(device)
    inherited_rag_adapters = False
    if args.fpa_warmstart_checkpoint is not None:
        if not args.fpa_warmstart_checkpoint.is_file():
            raise FileNotFoundError(
                f"FPA warm-start checkpoint not found: {args.fpa_warmstart_checkpoint}")
        load_report = load_fpa_warmstart_checkpoint(
            args.fpa_warmstart_checkpoint, model, history_adapter,
            reference_adapter, confidence, prefix_bridge,
        )
        initialization = load_report["initialization"]
        inherited_rag_adapters = bool(load_report["loaded_adapters"])
    elif args.checkpoint is not None:
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")
        load_report = load_shared_checkpoint(
            args.checkpoint, model, history_adapter, reference_adapter, confidence,
        )
        initialization = load_report["initialization"]
        inherited_rag_adapters = bool(load_report["loaded_adapters"])
    if args.decoder == "global_moe" and args.routing_mode == "fpa" and len(fpa_active_axes) == 1:
        inactive_axis_to_remove = ({"flow", "pattern"} - fpa_active_axes).pop()
        model.STBlock_2.remove_fpa_axis(inactive_axis_to_remove)
    if args.resume_fpa_checkpoint is not None:
        load_report = load_fpa_resume_checkpoint(
            args.resume_fpa_checkpoint, model, history_adapter,
            reference_adapter, confidence, prefix_bridge, args,
        )
        initialization = load_report["initialization"]
        inherited_rag_adapters = True
    enforce_fpa_gate_ablation(model, args)
    fpa_structural_audit = None
    if args.decoder == "global_moe" and args.routing_mode == "fpa" and len(fpa_active_axes) == 1:
        inactive_axis = ({"flow", "pattern"} - fpa_active_axes).pop()
        inactive_names = ({
            "expert_down", "expert_down_bias", "expert_up", "expert_up_bias",
            "router_hidden", "router_context", "flow_mix", "horizon_router",
            "flow_strength", "flow_thresholds", "flow_bandwidth", "flow_available",
        } if inactive_axis == "flow" else {
            "pattern_expert_down", "pattern_expert_down_bias",
            "pattern_expert_up", "pattern_expert_up_bias",
            "pattern_router_hidden", "pattern_router_context", "pattern_mix",
            "pattern_strength", "pattern_shift_threshold",
            "pattern_volatility_threshold",
        })
        residual_inactive = [name for name in sorted(inactive_names)
                             if getattr(model.STBlock_2, name, None) is not None]
        if residual_inactive:
            raise RuntimeError(
                f"structural FPA ablation left inactive {inactive_axis} components: "
                f"{residual_inactive}")
        active_parameter_prefixes = ({
            "expert_down", "expert_down_bias", "expert_up", "expert_up_bias",
            "router_hidden", "router_context", "flow_mix", "horizon_router",
            "flow_strength",
        } if "flow" in fpa_active_axes else {
            "pattern_expert_down", "pattern_expert_down_bias",
            "pattern_expert_up", "pattern_expert_up_bias", "pattern_router_hidden",
            "pattern_router_context", "pattern_mix", "pattern_strength",
        })
        active_axis_parameter_count = sum(
            parameter.numel()
            for name, parameter in model.STBlock_2.named_parameters()
            if any(name == prefix or name.startswith(prefix + ".")
                   for prefix in active_parameter_prefixes)
        )
        if active_axis_parameter_count == 0:
            raise RuntimeError(f"active FPA axis {sorted(fpa_active_axes)} has no parameters")
        fpa_structural_audit = {
            "version": "flow_only_structural_v1",
            "active_axes": ["flow"],
            "inactive_axis_components_absent": True,
            "active_axis_parameter_count": active_axis_parameter_count,
            "active_expert_names": ["low", "middle", "high"],
        }
        router_metadata_path = args.out_dir / "router_metadata.json"
        router_metadata = json.loads(router_metadata_path.read_text(encoding="utf-8"))
        router_metadata["fpa_structural_audit"] = fpa_structural_audit
        router_metadata["fpa_active_axes"] = {"flow": True}
        router_metadata["fpa_flow_only_constructed"] = True
        router_metadata_path.write_text(
            json.dumps(router_metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        print("FPA_STRUCTURAL_AUDIT " + json.dumps({
            "active_axes": ["flow"],
            "active_expert_names": ["low", "middle", "high"],
            "active_axis_parameter_count": active_axis_parameter_count,
            "inactive_axis_components_absent": True,
        }), flush=True)
    load_report["initialization"] = initialization
    initial_trainability = None
    if args.freeze_inherited_encoder:
        initial_trainability = set_fpa_warmstart_trainability(
            model, history_adapter, reference_adapter, confidence,
            prefix_bridge, freeze_inherited=False, freeze_shared_encoder=True,
        )
        enforce_fpa_gate_ablation(model, args, initial_trainability)
        load_report["frozen_encoder_training"] = initial_trainability
    adapter_named_parameters = (
        list(history_adapter.named_parameters(prefix="history_adapter"))
        + list(reference_adapter.named_parameters(prefix="reference_adapter"))
        + list(confidence.named_parameters(prefix="confidence"))
    )
    predictor_named_parameters = (
        list(model.STBlock_2.named_parameters(prefix="STBlock_2"))
        + list(model.FC_2.named_parameters(prefix="FC_2"))
        + [("horizon_embedding", model.horizon_embedding)]
        + list(prefix_bridge.named_parameters(prefix="prefix_bridge"))
    )
    encoder_named_parameters = (
        list(model.STEmbedding.named_parameters(prefix="STEmbedding"))
        + list(model.STBlock_1.named_parameters(prefix="STBlock_1"))
        + list(model.FC_1.named_parameters(prefix="FC_1"))
        + list(model.dynamic_projection.named_parameters(prefix="dynamic_projection"))
    )
    effective_weight_decay = (
        args.weight_decay_override if args.weight_decay_override > 0 else LEGACY_WEIGHT_DECAY
    )
    if args.routing_mode == "fpa":
        new_prefixes = (
            "STBlock_2.pattern_expert_", "STBlock_2.pattern_router_",
            "STBlock_2.pattern_mix.", "STBlock_2.pattern_strength.",
            "STBlock_2.flow_strength.", "STBlock_2.horizon_router.",
        )
        new_predictor_named_parameters = [
            item for item in predictor_named_parameters
            if item[0].startswith(new_prefixes)]
        inherited_predictor_named_parameters = [
            item for item in predictor_named_parameters
            if not item[0].startswith(new_prefixes)]
        named_optimizer_groups = [
            (adapter_named_parameters, args.adapter_lr),
            (new_predictor_named_parameters, args.predictor_lr),
            (inherited_predictor_named_parameters, args.inherited_predictor_lr),
            (encoder_named_parameters, args.encoder_lr),
        ]
    else:
        named_optimizer_groups = [
            (adapter_named_parameters, args.adapter_lr),
            (predictor_named_parameters, args.predictor_lr),
            (encoder_named_parameters, args.encoder_lr),
        ]
    optimizer_groups = optimizer_parameter_groups(
        named_optimizer_groups, bool(args.no_decay_1d), effective_weight_decay)
    optimizer = torch.optim.AdamW(optimizer_groups)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    ema_modules = (model, history_adapter, reference_adapter, confidence, prefix_bridge)
    ema_enabled = args.ema_decay > 0
    ema = None

    def lr_multiplier(epoch_index):
        if args.warmup_epochs > 0 and epoch_index < args.warmup_epochs:
            return float(epoch_index + 1) / float(args.warmup_epochs)
        decay_steps = max(args.epochs - args.warmup_epochs, 1)
        progress = min(max(epoch_index - args.warmup_epochs + 1, 0), decay_steps) / decay_steps
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
    decoder_report = {
        "type": "fused_causal_mamba",
        "layers": args.mamba_layers,
        "state": args.mamba_state,
        "conv": args.mamba_conv,
        "expand": args.mamba_expand,
        "dropout": args.mamba_dropout,
        "source_tokens": HISTORY + FUTURE,
        "implementation": "mamba_ssm_selective_scan_cuda",
        "residual_mixer": True,
        "normalization": "pre_layernorm",
        "causal_attention_refiner": {"enabled": False},
    }
    if args.decoder != "mamba":
        decoder_report = {
            "type": args.decoder,
            "layers": 1, "attention_heads": args.attention_heads,
            "expert_rank": args.expert_rank,
            "pattern_expert_rank": args.pattern_expert_rank,
            "experts": (3 if args.decoder == "global_moe" and args.routing_mode == "fpa" and len(fpa_active_axes) == 1
                        else 6 if args.decoder == "global_moe" and args.routing_mode == "fpa"
                        else 3 if args.decoder == "global_moe" else 0),
            "routing_mode": args.routing_mode, "router_floor": args.router_floor,
            "fpa_gate_source": args.fpa_gate_source,
            "dropout": args.mamba_dropout, "source_tokens": HISTORY + FUTURE,
            "query_tokens": FUTURE, "implementation": "pytorch_sdpa_and_batched_expert_einsum",
            "attention": "all_observed_history_and_causal_future_conditions",
            "residual_mixer": True, "normalization": "pre_layernorm",
            "revision": ("v1.3_single_pattern_axis_soft_moe"
                         if args.routing_mode == "fpa" and fpa_active_axes == {"pattern"}
                         else "v1.3_single_flow_axis_soft_moe"
                         if args.routing_mode == "fpa" and fpa_active_axes == {"flow"}
                         else "v1.3_flow_pattern_factorized_anchored_soft_moe"
                         if args.routing_mode == "fpa"
                         else "review_r6_flow_adaptive_distribution_moe"),
            "center_experts": not args.uncentered_experts,
            "routing_logit_correction": ("pattern_prior_plus_future_hidden_context_and_horizon_strength"
                                         if args.routing_mode == "fpa" and fpa_active_axes == {"pattern"}
                                         else "future_hidden_context_and_smooth_horizon_without_flow_membership"
                                         if args.routing_mode == "fpa" and fpa_active_axes == {"flow"} and args.fpa_gate_source == "learned_only"
                                         else "flow_prior_plus_future_hidden_context_and_smooth_horizon"
                                         if args.routing_mode == "fpa" and fpa_active_axes == {"flow"}
                                         else "factorized_flow_and_pattern_soft_priors_plus_future_hidden_and_smooth_horizon"
                                         if args.routing_mode == "fpa" else "future_hidden_plus_train_calibrated_dynamic_pattern_context"
                                         if args.routing_mode == "pattern" else "flow_prior_plus_future_hidden_dynamic_context_and_horizon_bias"
                                         if args.routing_mode == "flow_adaptive" else "fixed_train_quantiles_dynamic_soft_node_relative_flow_membership"
                                         if args.routing_mode == "flow" else "unbounded_logits_plus_learnable_weak_log_membership_prior"
                                         if args.routing_mode == "state" else "fused_hidden_only"
                                         if args.routing_mode == "fused" else "no_absolute_membership_prior"),
            "absolute_membership_prior_enabled": args.decoder == "global_moe" and args.routing_mode == "state",
            "prior_strength_initial": 0.25,
            "routing_diagnostic_interval": args.routing_diagnostic_interval,
            "auxiliary_router_loss": False,
        }
        if args.routing_mode == "fpa":
            decoder_report.pop("pattern_expert_rank", None)
            decoder_report.update({
                "ablation": args.ablation,
                "active_axes": sorted(fpa_active_axes),
                "flow_only_constructed": fpa_active_axes == {"flow"},
                "expert_names": (["low", "middle", "high"] if "flow" in fpa_active_axes else [])
                                 + (["rising", "falling", "volatile"] if "pattern" in fpa_active_axes else []),
                "warmstart_freeze_epochs": args.fpa_freeze_epochs,
            })
            if fpa_structural_audit is not None:
                decoder_report["structural_single_axis_audit"] = fpa_structural_audit
            if "flow" in fpa_active_axes:
                decoder_report.update({
                    "flow_expert_names": ["low", "middle", "high"],
                    "horizon_router": "shared_cubic_basis_no_free_per_horizon_bias",
                    "flow_strength_range": [0.75, 1.25],
                })
            if "pattern" in fpa_active_axes:
                decoder_report.update({
                    "pattern_expert_names": ["rising", "falling", "volatile"],
                    "stable_pattern_path": "shared_ff",
                    "pattern_strength_range": [0.0, 1.0],
                    "pattern_strength_initial": 0.05,
                    "horizon_conditioning": "smooth_cubic_basis_for_pattern_strength",
                })
    decoder_report["parameter_count"] = sum(p.numel() for p in model.parameters())
    decoder_report["decoder_parameter_count"] = sum(p.numel() for p in model.STBlock_2.parameters())
    decoder_report["compatibility"] = {
        "initialization": initialization,
        "checkpoint": load_report["checkpoint"],
        "inherited_rag_adapters": inherited_rag_adapters,
        "score_statistics_source": score_source,
        "prefix_bridge": "parameter_free_full_history",
        "history_adapter": "parameter_free_identity",
        "reference_adapter": "layernorm_identity_projection",
        "future_dynamic_prior": ("retrieved_prior_only_no_current_copy"
                                 if args.steff_dynamic_prior and args.no_current_future_prior
                                 else "steff_current_prior_retrieval_interpolation"
                                 if args.steff_dynamic_prior else "legacy_retrieval_only"),
        "horizon_embedding": "normal_std_0.02",
        "confidence_initialization": {
            "type": "learnable_scale1_bias0_affine_sigmoid",
            "score_calibrated": args.score_calibration,
            "raw_score_default": not args.score_calibration,
            "alpha_bounds": [args.retrieval_alpha_min, args.retrieval_alpha_max],
        },
            "lr_schedule": {
            "type": "linear_warmup_cosine_decay",
            "warmup_epochs": args.warmup_epochs,
            "min_lr_ratio": args.min_lr_ratio,
            "all_modules_trainable_from_epoch": (
                args.fpa_freeze_epochs + 1 if args.routing_mode == "fpa" else 1),
        },
        "rag_adapter_freeze_epochs": args.rag_adapter_freeze_epochs,
        "horizon_loss_weight_range": [1.0, args.horizon_end_weight],
        "loss": {
            "type": "horizon_weighted_masked_mae",
            "applied_during": "training_only",
            "horizon_weight_range": [1.0, args.horizon_end_weight],
            "horizon_weight_normalization": "48 linear horizon weights normalized to sum one; masked weighted MAE",
            "auxiliary_losses": "none",
        },
        "optimizer": {
            "type": "AdamW",
            "weight_decay": effective_weight_decay,
            "no_decay_1d": bool(args.no_decay_1d),
            "legacy_weight_decay_when_override_zero": LEGACY_WEIGHT_DECAY,
        },
        "parameter_ema": {
            "enabled": ema_enabled,
            "decay": args.ema_decay,
            "start_epoch": args.warmup_epochs + 1 if ema_enabled else None,
            "validation_and_checkpoint_weights": "ema_after_warmup" if ema_enabled else "online",
        },
        "lean_profile": {
            "compact_calendar": True,
            "one_hot_materialization": False,
            "reference_field_storage_dtype": str(reference_field.dtype),
            "reference_field_splits": "train+val" if args.test_retrieval_bank == "train_val" else "train",
        },
    }
    (args.out_dir / "run_config.json").write_text(
        json.dumps(vars(args), default=str, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"retrieval": retrieval_report, "checkpoint_load": load_report, "decoder": decoder_report, "reference_dropout": args.reference_dropout, "monitor": args.monitor}, ensure_ascii=False), flush=True)
    initial_val, _, initial_info = run_epoch(model, history_adapter, reference_adapter, confidence, prefix_bridge, arrays, history_bank, starts["val"], scores["val"], "val", rows["val"], reference_field, args, device, node_time_reference=node_time_reference)
    print(json.dumps({"initial_val": initial_val, **initial_info}, ensure_ascii=False), flush=True)
    best, stale, history = float("inf"), 0, []
    best_path = args.out_dir / ("best_fused_mamba.pt" if args.decoder == "mamba" else "best_global_attention.pt")
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        trainability = None
        if args.routing_mode == "fpa" or args.freeze_inherited_encoder:
            trainability = set_fpa_warmstart_trainability(
                model, history_adapter, reference_adapter, confidence,
                prefix_bridge,
                freeze_inherited=(args.routing_mode == "fpa" and epoch <= args.fpa_freeze_epochs),
                freeze_shared_encoder=args.freeze_inherited_encoder,
            )
            enforce_fpa_gate_ablation(model, args, trainability)
        if ema_enabled and ema is None and epoch > args.warmup_epochs:
            ema = ParameterEMA(
                (parameter for module in ema_modules for parameter in module.parameters()),
                args.ema_decay,
            )
        train, _, train_info = run_epoch(model, history_adapter, reference_adapter, confidence, prefix_bridge, arrays, history_bank, starts["train"], scores["train"], "train", rows["train"], reference_field, args, device, optimizer, scaler, ema, node_time_reference)
        validation_context = ema.average_parameters() if ema is not None else nullcontext()
        should_stop = False
        with validation_context:
            val, _, val_info = run_epoch(model, history_adapter, reference_adapter, confidence, prefix_bridge, arrays, history_bank, starts["val"], scores["val"], "val", rows["val"], reference_field, args, device, node_time_reference=node_time_reference)
            monitor_value = val[args.monitor]
            record = {"epoch": epoch, "train": train, "val": val, "monitor": {"name": args.monitor, "value": monitor_value}, "train_retrieval": train_info, "val_retrieval": val_info, "learning_rates": [group["lr"] for group in optimizer.param_groups], "encoder_unfrozen": bool(trainability and trainability.get("encoder_trainable", not trainability["inherited_frozen"])), "rag_adapters_trainable": bool(trainability and trainability.get("rag_adapters_trainable", not trainability["inherited_frozen"])), "fpa_trainability": trainability, "validation_weights": "ema" if ema is not None else "online"}
            record["epoch_seconds"] = time.perf_counter() - epoch_started
            history.append(record)
            is_best = monitor_value < best
            if is_best:
                best, stale = monitor_value, 0
                torch.save({"model": model.state_dict(), "history_adapter": history_adapter.state_dict(), "reference_adapter": reference_adapter.state_dict(), "confidence": confidence.state_dict(), "prefix_bridge": prefix_bridge.state_dict(), "confidence_score_mean": score_mean, "confidence_score_std": score_std, "confidence_score_calibrated": args.score_calibration, "model_config": model_config_dict(cfg), "mean": model.mean, "std": model.std, "decoder_config": decoder_report, "run_config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, "method": "whitened_hard_top1_" + args.decoder + "_rag"}, best_path)
            else:
                stale += 1
                should_stop = stale >= args.patience
            print(json.dumps(
                compact_epoch_log(epoch, train, val, train_info, val_info,
                                  trainability, best, stale, is_best),
                ensure_ascii=False, separators=(",", ":")), flush=True)
        if should_stop:
            break
        scheduler.step()
    if args.routing_mode == "fpa" or args.freeze_inherited_encoder:
        set_fpa_warmstart_trainability(
            model, history_adapter, reference_adapter, confidence,
            prefix_bridge, freeze_inherited=False,
            freeze_shared_encoder=args.freeze_inherited_encoder,
        )
    best_payload = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_payload["model"])
    history_adapter.load_state_dict(best_payload["history_adapter"])
    reference_adapter.load_state_dict(best_payload["reference_adapter"])
    confidence.load_state_dict(best_payload["confidence"])
    prefix_bridge.load_state_dict(best_payload["prefix_bridge"])
    diagnostic_seconds = 0.0
    # One ordinary best-checkpoint validation pass provides expert statistics;
    # no fixed-checkpoint ablation or retrieval intervention is run here.
    best_val, _, best_val_info = run_epoch(
        model, history_adapter, reference_adapter, confidence, prefix_bridge,
        arrays, history_bank, starts["val"], scores["val"], "val", rows["val"],
        reference_field, args, device, node_time_reference=node_time_reference,
    )
    test, prediction, test_info = run_epoch(model, history_adapter, reference_adapter, confidence, prefix_bridge, arrays, history_bank, starts["test"], scores["test"], "test", rows["test"], reference_field, args, device, node_time_reference=node_time_reference)
    np.save(args.out_dir / "test_predictions.npy", prediction.numpy().astype(np.float32))
    if args.decoder == "global_moe":
        best_epoch = min(history, key=lambda item: item["monitor"]["value"])["epoch"]
        expert_summary = {
            "version": ("fpa_single_axis_expert_summary_v1"
                        if args.routing_mode == "fpa" and len(fpa_active_axes) == 1
                        else "fpa_flow_pattern_expert_summary_v1"
                        if args.routing_mode == "fpa"
                        else "flow_adaptive_expert_summary_v1"),
            "ablation_run": args.ablation != "full",
            "ablation": args.ablation,
            "active_axes": sorted(fpa_active_axes) if args.routing_mode == "fpa" else None,
            "active_expert_names": ((["low", "middle", "high"] if "flow" in fpa_active_axes else [])
                                    + (["rising", "falling", "volatile"] if "pattern" in fpa_active_axes else []))
                                   if args.routing_mode == "fpa" else None,
            "routing_mode": args.routing_mode,
            "best_epoch": best_epoch,
            "validation_metrics": best_val,
            "test_metrics": test,
            "validation_expert_routing": best_val_info.get("expert_routing"),
            "test_expert_routing": test_info.get("expert_routing"),
            "validation_pattern_conditions": best_val_info.get("pattern_condition_unweighted_metrics"),
            "test_pattern_conditions": test_info.get("pattern_condition_unweighted_metrics"),
            "auxiliary_router_loss": False,
            "primary_loss": "horizon_weighted_masked_mae",
        }
        (args.out_dir / "expert_summary.json").write_text(
            json.dumps(expert_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    runtime = {"retrieval_seconds": retrieval_report["wall_clock_seconds"], "train_and_test_seconds": time.perf_counter() - total_started - retrieval_report["wall_clock_seconds"], "total_seconds": time.perf_counter() - total_started, "top1_cache_read": retrieval_report["cache_read"], "top1_cache_written": retrieval_report["cache_written"]}
    runtime["validation_intervention_seconds"] = diagnostic_seconds
    runtime["train_and_test_seconds"] -= diagnostic_seconds
    (args.out_dir / "metrics.json").write_text(json.dumps({"test": test, "test_retrieval": test_info, "initial_val": initial_val, "history": history, "runtime": runtime, "retrieval": retrieval_report, "checkpoint_load": load_report, "decoder": decoder_report}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"test": test, "test_retrieval": test_info}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
