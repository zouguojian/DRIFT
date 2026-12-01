"""Validation-only scaling of existing FPA axis output weights.

No added layer, trainable parameter, optimizer step or routing change. The
selected gain is folded into each axis's existing expert output weights/biases.
"""
from __future__ import annotations

import math
import torch

AXIS_OUTPUTS = {
    "flow": ("expert_up", "expert_up_bias"),
    "pattern": ("pattern_expert_up", "pattern_expert_up_bias"),
}


def validate_grid(flow_scales, pattern_scales, min_improvement):
    if not math.isfinite(min_improvement) or min_improvement < 0:
        raise ValueError("axis calibration min improvement must be finite and nonnegative")
    for values in (flow_scales, pattern_scales):
        if not values or any(not math.isfinite(v) or not 0 <= v <= 2 for v in values):
            raise ValueError("axis calibration scales must be nonempty, finite and in [0,2]")
    pairs = [(1.0, 1.0)]
    for flow in flow_scales:
        for pattern in pattern_scales:
            pair = float(flow), float(pattern)
            if pair not in pairs:
                pairs.append(pair)
    if len(pairs) > 9:
        raise ValueError("use at most 9 calibration candidates including identity")
    return pairs


@torch.no_grad()
def calibrate_fpa_axes(decoder, evaluate_validation, *, flow_scales=(1.0,),
                       pattern_scales=(1.0, 0.75), monitor="mae",
                       min_improvement=0.001):
    """Evaluate identity plus a small grid; keep only a validation-safe gain."""
    if decoder.routing_mode != "fpa" or not decoder.use_experts:
        raise ValueError("axis calibration requires the six-expert FPA")
    if decoder.training:
        raise ValueError("axis calibration requires eval mode")
    if monitor not in ("mae", "h48_mae"):
        raise ValueError("monitor must be mae or h48_mae")
    pairs = validate_grid(flow_scales, pattern_scales, min_improvement)
    original = {name: getattr(decoder, name).detach().clone()
                for names in AXIS_OUTPUTS.values() for name in names}

    def apply(flow, pattern):
        for axis, scale in (("flow", flow), ("pattern", pattern)):
            for name in AXIS_OUTPUTS[axis]:
                getattr(decoder, name).copy_(original[name] * scale)

    candidates, selected = [], 0
    try:
        for index, (flow, pattern) in enumerate(pairs):
            apply(flow, pattern)
            values = dict(evaluate_validation())
            for key in ("mae", "h48_mae"):
                if key not in values or not math.isfinite(float(values[key])):
                    raise ValueError(f"invalid validation metric: {key}")
            candidate = {"flow_scale": flow, "pattern_scale": pattern,
                         "validation": values, "eligible": index == 0}
            candidates.append(candidate)
            if index:
                base = candidates[0]["validation"]
                candidate["eligible"] = (
                    all(values[k] <= base[k] + 1e-8 for k in ("mae", "h48_mae"))
                    and base[monitor] - values[monitor] >= min_improvement)
                if candidate["eligible"] and values[monitor] < candidates[selected]["validation"][monitor] - 1e-8:
                    selected = index
        chosen = candidates[selected]
        apply(chosen["flow_scale"], chosen["pattern_scale"])
    except BaseException:
        apply(1.0, 1.0)
        raise
    return {"version": "fpa_axis_calibration_v1", "selection_split": "val",
            "monitor": monitor, "min_improvement": min_improvement,
            "guard_metrics": ["mae", "h48_mae"], "candidates": candidates,
            "selected": chosen, "weights_folded": True,
            "new_trainable_parameters": 0, "optimizer_steps": 0,
            "test_used_for_selection": False,
            "guarantee": "validation guard only; no guarantee of test improvement"}
