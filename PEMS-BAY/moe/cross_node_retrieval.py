"""Exact causal node-time Top-1 with an optional daily-clock constraint.

Every query (time, target node) exhaustively compares its 48-step whitened
history against every legal (training start, source node) pair, including the
same node. The matched source's next 48-step embedding field is returned.
There is no ANN, graph-neighbor shortlist, or sampled candidate bank.  The
full 48 x 64 dot product is evaluated in float32 after
the caller's train-fit ZCA channel whitening and per-step normalization.
When enabled, the clock constraint uses only known origin times. Early train
queries without an eligible clock-matched candidate retain the causal Top-1.
"""
from __future__ import annotations

import time

import numpy as np
import torch

HISTORY = FUTURE = 48


@torch.no_grad()
def exact_cross_node_top1(train, sequence, query_global_end, *, query_row_offset,
                          exclusion_zone, query_chunk, candidate_chunk, progress_label,
                          max_clock_gap_slots=0, slots_per_day=288):
    if train.ndim != 3 or sequence.ndim != 3 or train.shape[1:] != sequence.shape[1:]:
        raise ValueError("train and query fields must have [time, nodes, channels] with matching node/width")
    if train.shape[1] < 2:
        raise ValueError("node-time retrieval needs at least two nodes")
    candidate_times = len(train) - HISTORY - FUTURE + 1
    query_times = len(sequence) - HISTORY + 1
    if candidate_times < 1 or query_times < 1:
        raise ValueError("field does not contain complete 48-step query/candidate windows")
    if len(query_global_end) != query_times:
        raise ValueError("query_global_end does not align with query windows")
    if slots_per_day < 2 or not 0 <= max_clock_gap_slots <= slots_per_day // 2:
        raise ValueError("clock gap must be in [0, slots_per_day//2]")
    nodes = train.shape[1]
    device = train.device
    offsets = torch.arange(HISTORY, device=device)
    scale = HISTORY ** -.5
    total_query = query_times * nodes
    total_candidate = candidate_times * nodes
    starts = np.full((query_times + query_row_offset, nodes), -1, dtype=np.int32)
    matched_nodes = np.full_like(starts, -1)
    scores = np.full(starts.shape, -np.inf, dtype=np.float32)
    started = time.perf_counter()
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for qb in range(0, total_query, query_chunk):
            qe = min(qb + query_chunk, total_query)
            qid = torch.arange(qb, qe, device=device)
            qrow = qid // nodes
            qnode = qid % nodes
            qend = query_global_end[qrow]
            # Query row r reads sequence[r:r+48], including the correct
            # train/val boundary prefix supplied by the caller.
            q = sequence[qrow[:, None] + offsets, qnode[:, None]]
            q = q.reshape(len(qid), -1).float() * scale
            best = torch.full((len(qid),), -torch.inf, device=device)
            best_id = torch.full((len(qid),), -1, dtype=torch.long, device=device)
            if max_clock_gap_slots:
                fallback_best = best.clone()
                fallback_id = best_id.clone()
            # Both masks imply an upper bound on legal candidate starts.
            max_causal = int(qend.max().item()) - HISTORY - FUTURE + 1
            max_excluded = int(qend.max().item()) - HISTORY + 1 - exclusion_zone - 1
            max_start = min(candidate_times - 1, max_causal, max_excluded)
            candidate_limit = max(0, max_start + 1) * nodes
            for cb in range(0, candidate_limit, candidate_chunk):
                ce = min(cb + candidate_chunk, candidate_limit)
                cid = torch.arange(cb, ce, device=device)
                cstart = cid // nodes
                cnode = cid % nodes
                c = train[cstart[:, None] + offsets, cnode[:, None]]
                c = c.reshape(len(cid), -1).float() * scale
                similarity = q @ c.T
                context_start = qend - HISTORY + 1
                invalid = ((cstart[None] + HISTORY + FUTURE - 1 > qend[:, None])
                           | ((cstart[None] - context_start[:, None]).abs() <= exclusion_zone))
                similarity.masked_fill_(invalid, -torch.inf)
                if max_clock_gap_slots:
                    # Keep the ordinary causal match only for early training
                    # queries that have no daily-clock candidate yet.
                    fallback_score, fallback_index = similarity.max(dim=1)
                    fallback_update = fallback_score > fallback_best
                    fallback_best = torch.where(fallback_update, fallback_score, fallback_best)
                    fallback_id = torch.where(fallback_update, cid[fallback_index], fallback_id)
                    phase_delta = (qend[:, None] - (cstart[None] + HISTORY - 1)).remainder(slots_per_day)
                    clock_gap = torch.minimum(phase_delta, slots_per_day - phase_delta)
                    similarity.masked_fill_(clock_gap > max_clock_gap_slots, -torch.inf)
                block_score, block_index = similarity.max(dim=1)
                update = block_score > best
                best = torch.where(update, block_score, best)
                best_id = torch.where(update, cid[block_index], best_id)
            if max_clock_gap_slots:
                no_phase_match = best_id < 0
                best = torch.where(no_phase_match, fallback_best, best)
                best_id = torch.where(no_phase_match, fallback_id, best_id)
            out_row = (qrow + query_row_offset).cpu().numpy()
            out_node = qnode.cpu().numpy()
            valid = best_id >= 0
            safe_id = best_id.clamp_min(0)
            starts[out_row, out_node] = torch.where(valid, safe_id // nodes, -1).cpu().numpy().astype(np.int32)
            matched_nodes[out_row, out_node] = torch.where(valid, safe_id % nodes, -1).cpu().numpy().astype(np.int32)
            scores[out_row, out_node] = best.cpu().numpy().astype(np.float32)
            if qb == 0 or qe == total_query or (qb // query_chunk) % 10 == 0:
                print(f"exact node-time {progress_label}: {qe}/{total_query} node queries, "
                      f"elapsed={time.perf_counter() - started:.1f}s", flush=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    return starts, matched_nodes, scores


@torch.no_grad()
def build_exact_cross_node_indices(train, val, test, args):
    if train.shape[1:] != val.shape[1:] or train.shape[1:] != test.shape[1:]:
        raise ValueError("train/val/test fields need the same nodes and latent width")
    device = train.device
    sequences = {
        "train": train,
        "val": torch.cat((train[-HISTORY + 1:], val)),
        "test": torch.cat((val[-HISTORY + 1:], test)),
    }
    query_ends = {
        "train": torch.arange(HISTORY - 1, len(train), device=device),
        "val": len(train) + torch.arange(len(val), device=device),
        "test": len(train) + len(val) + torch.arange(len(test), device=device),
    }
    starts, nodes, scores = {}, {}, {}
    for split in ("train", "val", "test"):
        starts[split], nodes[split], scores[split] = exact_cross_node_top1(
            train, sequences[split], query_ends[split],
            query_row_offset=HISTORY - 1 if split == "train" else 0,
            exclusion_zone=args.retrieval_exclusion_zone,
            query_chunk=args.cross_node_query_chunk,
            candidate_chunk=args.cross_node_candidate_chunk,
            progress_label=split,
            max_clock_gap_slots=args.retrieval_max_clock_gap_slots,
            slots_per_day=args.scratch_slots_per_day,
        )
    return starts, nodes, scores


class NodeTimeReference:
    """Return the matched source node's complete future latent sequence."""

    def __init__(self, matched_nodes):
        self.matched_nodes = matched_nodes

    @torch.no_grad()
    def reference(self, split, rows, starts, current_history, reference_field):
        source_nodes = np.asarray(self.matched_nodes[split][rows], dtype=np.int64)
        if starts.ndim != 2 or source_nodes.shape != starts.shape or np.any(starts < 0) or np.any(source_nodes < 0):
            raise ValueError("missing or misaligned node-time retrieval for batch")
        device = reference_field.device
        start = torch.as_tensor(starts, dtype=torch.long, device=device)
        source = torch.as_tensor(source_nodes, dtype=torch.long, device=device)
        horizon = torch.arange(FUTURE, dtype=torch.long, device=device)
        future = reference_field[start[:, :, None] + HISTORY + horizon, source[:, :, None]]
        return future.permute(0, 2, 1, 3).float()
