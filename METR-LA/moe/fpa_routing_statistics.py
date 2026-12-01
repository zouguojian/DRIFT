"""Train-only traffic statistics used by FPA expert routing."""
from pathlib import Path

import numpy as np
import torch


def _safe_mean(values):
    valid = np.isfinite(values) & (values != 0)
    count = valid.sum(axis=1)
    result = np.full((values.shape[0], values.shape[2]), np.nan, dtype=np.float32)
    np.divide(np.where(valid, values, 0.0).sum(axis=1), count,
              out=result, where=count > 0)
    return result, count


def fit_node_flow_routing(levels, quantile_low, quantile_high, bandwidth_ratio):
    """Calibrate node-relative flow states using observed train histories."""
    thresholds = np.zeros((levels.shape[1], 2), dtype=np.float32)
    bandwidth = np.ones(levels.shape[1], dtype=np.float32)
    available = np.zeros(levels.shape[1], dtype=bool)
    for node in range(levels.shape[1]):
        column = levels[:, node]
        column = column[np.isfinite(column) & (column != 0)]
        if len(column) < 2:
            continue
        low, high = np.quantile(column, [quantile_low, quantile_high])
        thresholds[node] = [low, high]
        if high - low > 1e-6:
            bandwidth[node] = max(float(high-low) * bandwidth_ratio, 1e-3)
            available[node] = True
    return thresholds, bandwidth, available


def build_fpa_routing_spec(field_dir, recent_steps, bandwidth_ratio, device,
                           active_axes=None, include_state_stats=True):
    """Build only the active FPA priors from train split observations."""
    if recent_steps < 2 or recent_steps * 3 > 48:
        raise ValueError("FPA recent_steps must be in [2, 16]")
    if bandwidth_ratio <= 0:
        raise ValueError("FPA bandwidth_ratio must be positive")
    active_axes = {"flow", "pattern"} if active_axes is None else set(active_axes)
    if not active_axes or not active_axes <= {"flow", "pattern"}:
        raise ValueError("active_axes must contain flow and/or pattern")
    use_flow, use_pattern = "flow" in active_axes, "pattern" in active_axes

    field_dir = Path(field_dir)
    timeline = np.load(field_dir / "timeline.npy", mmap_mode="r")
    origins = np.load(field_dir / "origin_index_train.npy", mmap_mode="r")
    train_start = max(0, int(origins[0]) - 48)
    train_stop = min(len(timeline), int(origins[-1]) + 48)
    train_values = np.asarray(timeline[train_start:train_stop, :, 0], dtype=np.float32)
    valid = np.isfinite(train_values) & (train_values != 0)
    pooled = train_values[valid]
    if pooled.size == 0:
        raise ValueError("FPA routing found no finite nonzero train traffic values")

    clean = np.where(valid, train_values, np.nan)
    center = np.nanmedian(clean, axis=0)
    node_mad = np.nanmedian(np.abs(clean - center[None, :]), axis=0)
    node_mad = np.where(np.isfinite(node_mad) & (node_mad > 1e-6), node_mad, 1.0).astype(np.float32)
    flow_quantiles = (1.0 / 3.0, 2.0 / 3.0)
    if include_state_stats:
        state_low, state_high = np.quantile(pooled, flow_quantiles)
        state_bandwidth = max(float(state_high - state_low) * bandwidth_ratio, 1e-3)

    score_shape = (len(origins), timeline.shape[1])
    levels = np.full(score_shape, np.nan, dtype=np.float32) if use_flow else None
    shift_scores = np.full(score_shape, np.nan, dtype=np.float32) if use_pattern else None
    volatility_scores = np.full(score_shape, np.nan, dtype=np.float32) if use_pattern else None
    offsets = np.arange(recent_steps, dtype=np.int64)
    for begin in range(0, len(origins), 256):
        end = min(begin + 256, len(origins))
        origin = np.asarray(origins[begin:end], dtype=np.int64)
        recent = np.asarray(
            timeline[origin[:, None] - recent_steps + offsets[None, :], :, 0],
            dtype=np.float32,
        )
        current_mean, current_count = _safe_mean(recent)
        if use_flow:
            levels[begin:end] = current_mean
        if use_pattern:
            earlier = np.asarray(
                timeline[origin[:, None] - 2 * recent_steps + offsets[None, :], :, 0],
                dtype=np.float32,
            )
            earlier_mean, earlier_count = _safe_mean(earlier)
            paired = (current_count > 0) & (earlier_count > 0)
            shift_scores[begin:end] = np.where(
                paired, np.abs(current_mean - earlier_mean) / node_mad[None, :], np.nan,
            )
            recent_valid = np.isfinite(recent) & (recent != 0)
            adjacent_valid = recent_valid[:, 1:] & recent_valid[:, :-1]
            adjacent_delta = np.abs(
                np.where(recent_valid, recent, 0.0)[:, 1:]
                - np.where(recent_valid, recent, 0.0)[:, :-1]
            )
            pair_count = adjacent_valid.sum(axis=1)
            volatility = np.full_like(current_mean, np.nan)
            np.divide(np.where(adjacent_valid, adjacent_delta, 0.0).sum(axis=1),
                      pair_count, out=volatility, where=pair_count > 0)
            volatility_scores[begin:end] = volatility / node_mad[None, :]

    spec = {
        "node_mad": torch.as_tensor(node_mad, device=device),
        "node_center": torch.as_tensor(
            np.where(np.isfinite(center), center, np.median(pooled)),
            dtype=torch.float32, device=device,
        ),
        "recent_steps": int(recent_steps),
    }
    if include_state_stats:
        spec.update({
            "state_threshold_low": float(state_low),
            "state_threshold_high": float(state_high),
            "state_bandwidth": float(state_bandwidth),
        })
    report = {
        "type": "train_only_fpa_active_axis_routing_statistics",
        "active_axes": sorted(active_axes),
        "traffic_channel": 0,
        "recent_steps": int(recent_steps),
    }
    if use_flow:
        flow_thresholds, flow_bandwidth, flow_available = fit_node_flow_routing(
            levels, flow_quantiles[0], flow_quantiles[1], bandwidth_ratio,
        )
        spec.update({
            "flow_thresholds": torch.as_tensor(flow_thresholds, device=device),
            "flow_bandwidth": torch.as_tensor(flow_bandwidth, device=device),
            "flow_available": torch.as_tensor(flow_available, device=device),
        })
        report.update({
            "flow_quantiles": list(flow_quantiles),
            "flow_bandwidth_ratio": float(bandwidth_ratio),
            "informative_nodes": int(flow_available.sum()),
            "total_nodes": int(len(flow_available)),
        })
    if use_pattern:
        finite_shift = shift_scores[np.isfinite(shift_scores)]
        finite_volatility = volatility_scores[np.isfinite(volatility_scores)]
        shift_threshold = float(np.quantile(finite_shift, 0.75)) if finite_shift.size else 1.0
        volatility_threshold = float(np.quantile(finite_volatility, 0.75)) if finite_volatility.size else 1.0
        spec.update({
            "pattern_shift_threshold": torch.tensor(shift_threshold, device=device),
            "pattern_volatility_threshold": torch.tensor(volatility_threshold, device=device),
        })
        report.update({
            "pattern_shift_threshold": shift_threshold,
            "pattern_volatility_threshold": volatility_threshold,
        })
    return spec, report
