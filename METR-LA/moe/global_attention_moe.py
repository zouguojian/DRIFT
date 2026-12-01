"""Global causal attention with flow-pattern factorized residual MoE.

The ``fpa`` router preserves train-only, per-node low/middle/high-flow experts
and adds a separate rising/falling/volatile expert axis.  Both routers remain
soft.  A cubic horizon basis replaces the free per-horizon bias.  The only
residual is in hidden representation space; the final head directly predicts
absolute future traffic values.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class GlobalAttentionMoEDecoder(nn.Module):
    def __init__(self, d_model, history_len=48, future_len=48, heads=8,
                 expert_rank=16, dropout=0.1, use_experts=True,
                 routing_mode="pattern", router_floor=0.05, center_experts=None,
                 pattern_expert_rank=8, flow_only=False):
        super().__init__()
        if heads < 1 or d_model % heads or expert_rank < 1 or pattern_expert_rank < 1:
            raise ValueError("heads must divide d_model; expert ranks must be positive")
        if history_len < 2 or future_len < 1 or not 0 <= dropout < 1:
            raise ValueError("invalid sequence lengths or dropout")
        if routing_mode not in ("pattern", "flow_adaptive", "fused", "state", "relative", "uniform", "flow", "fpa") or not 0 <= router_floor < 1:
            raise ValueError("invalid routing_mode or router_floor")
        self.d_model, self.heads = d_model, heads
        self.history_len, self.future_len = history_len, future_len
        self.expert_rank, self.use_experts = expert_rank, use_experts
        self.pattern_expert_rank = int(pattern_expert_rank)
        self.routing_mode, self.router_floor = routing_mode, float(router_floor)
        # Set by the training launcher. A disabled FPA axis is pruned after
        # loading shared checkpoint tensors and is never executed during training.
        self.flow_only = bool(flow_only)
        if self.flow_only and routing_mode != "fpa":
            raise ValueError("flow_only is defined for FPA routing")
        self.fpa_component_ablation = "no_pattern_axis" if self.flow_only else "none"
        # Standard residual MoE: a uniform initial router still produces a
        # small trainable correction.  Centered experts remain an explicit
        # historical control, not the default mechanism.
        self.center_experts = (False if center_experts is None else bool(center_experts))
        self.dropout_probability = float(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ff_norm = nn.LayerNorm(d_model)
        self.shared_ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(),
                                       nn.Linear(2 * d_model, d_model))
        self.dropout = nn.Dropout(dropout)
        # Only future queries are needed. Every one sees ALL history and known
        # future-condition positions no later than itself. No teacher forcing.
        query_position = history_len + torch.arange(future_len)
        key_position = torch.arange(history_len + future_len)
        self.register_buffer("causal_mask", key_position[None] <= query_position[:, None],
                             persistent=False)
        if use_experts:
            # Keep subsequent FC_2 initialization identical to the no-expert
            # attention control, irrespective of extra expert/router parameters.
            rng_before_experts = torch.get_rng_state()
            self.expert_down = nn.Parameter(torch.empty(3, d_model, expert_rank))
            self.expert_down_bias = nn.Parameter(torch.zeros(3, expert_rank))
            self.expert_up = nn.Parameter(torch.empty(3, expert_rank, d_model))
            self.expert_up_bias = nn.Parameter(torch.zeros(3, d_model))
            for k in range(3):
                nn.init.xavier_uniform_(self.expert_down[k])
                # Small NONZERO initialization gives all experts and router
                # gradients at the first update, with modest initial perturbation.
                nn.init.normal_(self.expert_up[k], std=0.01 / math.sqrt(expert_rank))
            self.router_norm = nn.LayerNorm(d_model)
            if routing_mode != "flow":
                self.router_hidden = nn.Linear(d_model, 3, bias=False)
            if routing_mode == "pattern":
                # [node-relative level, signed shift, local volatility, coverage]
                self.router_context = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 3))
            if routing_mode in ("state", "relative"):
                self.router_context = nn.Sequential(nn.Linear(10, 16), nn.SiLU(), nn.Linear(16, 3))
                # Legacy control only; absent from the default RAG-fused head.
                self.prior_strength = nn.Linear(d_model + 10, 1)
                nn.init.zeros_(self.prior_strength.weight)
                nn.init.constant_(self.prior_strength.bias, math.log(0.25 / 0.75))
                nn.init.normal_(self.router_context[-1].weight, std=0.01)
                nn.init.zeros_(self.router_context[-1].bias)
            if routing_mode != "flow":
                nn.init.normal_(self.router_hidden.weight, std=0.01)
            if routing_mode == "pattern":
                nn.init.normal_(self.router_context[-1].weight, std=0.01)
                nn.init.zeros_(self.router_context[-1].bias)
            if routing_mode in ("flow_adaptive", "fpa"):
                # [low, middle, high memberships, signed shift, volatility,
                # coverage, relative level].  Memberships are the semantic
                # expert prior; the hidden/context path supplies correction.
                self.router_context = nn.Sequential(nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, 3))
                self.flow_mix = nn.Linear(d_model + 7, 1)
                # Start mostly with the flow-distribution prior, while leaving
                # room for learned Transformer/horizon corrections.
                nn.init.zeros_(self.flow_mix.weight)
                nn.init.constant_(self.flow_mix.bias, math.log(0.25 / 0.75))
                if routing_mode == "flow_adaptive":
                    self.horizon_router_bias = nn.Parameter(torch.zeros(future_len, 3))
                else:
                    # A shared cubic basis cannot memorize 48 unrelated routing
                    # biases and remains smooth at long horizons.
                    self.horizon_router = nn.Linear(3, 3, bias=False)
                    nn.init.zeros_(self.horizon_router.weight)
                    self.flow_strength = nn.Linear(d_model + 7 + 3, 1)
                    nn.init.zeros_(self.flow_strength.weight)
                    nn.init.zeros_(self.flow_strength.bias)

                    if not self.flow_only:
                        self.pattern_expert_down = nn.Parameter(
                            torch.empty(3, d_model, self.pattern_expert_rank))
                        self.pattern_expert_down_bias = nn.Parameter(
                            torch.zeros(3, self.pattern_expert_rank))
                        self.pattern_expert_up = nn.Parameter(
                            torch.empty(3, self.pattern_expert_rank, d_model))
                        self.pattern_expert_up_bias = nn.Parameter(torch.zeros(3, d_model))
                        for k in range(3):
                            nn.init.xavier_uniform_(self.pattern_expert_down[k])
                            # Nonzero but deliberately smaller than the inherited
                            # flow experts: the warm start stays close to v1.2 while
                            # every pattern module receives gradients immediately.
                            nn.init.normal_(self.pattern_expert_up[k],
                                            std=0.003 / math.sqrt(self.pattern_expert_rank))
    
                        self.pattern_router_hidden = nn.Linear(d_model, 3, bias=False)
                        self.pattern_router_context = nn.Sequential(
                            nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, 3))
                        self.pattern_mix = nn.Linear(d_model + 7, 1)
                        self.pattern_strength = nn.Linear(d_model + 7 + 3, 1)
                        nn.init.normal_(self.pattern_router_hidden.weight, std=0.01)
                        nn.init.normal_(self.pattern_router_context[-1].weight, std=0.01)
                        nn.init.zeros_(self.pattern_router_context[-1].bias)
                        nn.init.zeros_(self.pattern_mix.weight)
                        nn.init.constant_(self.pattern_mix.bias, 0.0)
                        nn.init.zeros_(self.pattern_strength.weight)
                        nn.init.constant_(self.pattern_strength.bias, math.log(0.05 / 0.95))
                nn.init.normal_(self.router_context[-1].weight, std=0.01)
                nn.init.zeros_(self.router_context[-1].bias)
            torch.set_rng_state(rng_before_experts)
        # These buffers, including recent_steps, suffice for inference. Loading
        # a trained state dict never requires fitting statistics on test data.
        self.register_buffer("state_thresholds", torch.zeros(2))
        self.register_buffer("state_bandwidth", torch.ones(()))
        self.register_buffer("node_mad", torch.ones(1))
        self.register_buffer("node_center", torch.zeros(1))
        self.register_buffer("recent_steps", torch.tensor(12, dtype=torch.long))
        self.register_buffer("routing_fitted", torch.tensor(False))
        self.register_buffer("flow_thresholds", torch.zeros(1, 2))
        self.register_buffer("flow_bandwidth", torch.ones(1))
        self.register_buffer("flow_available", torch.zeros(1, dtype=torch.bool))
        if not self.flow_only:
            self.register_buffer("pattern_shift_threshold", torch.ones(()))
            self.register_buffer("pattern_volatility_threshold", torch.ones(()))
        # Persist behavior as well as weights; reject incompatible constructors.
        self.register_buffer("head_signature", torch.tensor([
            ("pattern", "flow_adaptive", "fused", "state", "relative", "uniform", "flow", "fpa").index(routing_mode),
            int(self.center_experts), int(use_experts), self.pattern_expert_rank], dtype=torch.long))
        self._routing_ready, self._recent_steps = False, 12
        self.diagnostic_interval = 20  # 0 disables; sampling never affects outputs.
        self.expert_ablation = "none"  # Evaluation only; never a training switch.
        self.fpa_gate_source = "blended"  # Training ablation: blended or learned_only.
        self.reset_diagnostics()

    def remove_fpa_axis(self, axis):
        """Physically remove an inactive FPA axis after checkpoint loading."""
        if self.flow_only and axis == "pattern":
            return
        if self.routing_mode != "fpa" or axis not in ("flow", "pattern"):
            raise ValueError("remove_fpa_axis requires FPA routing and axis='flow' or 'pattern'")
        names = ({
            "expert_down", "expert_down_bias", "expert_up", "expert_up_bias",
            "router_hidden", "router_context", "flow_mix", "horizon_router",
            "flow_strength",
        } if axis == "flow" else {
            "pattern_expert_down", "pattern_expert_down_bias",
            "pattern_expert_up", "pattern_expert_up_bias",
            "pattern_router_hidden", "pattern_router_context", "pattern_mix",
            "pattern_strength",
        })
        buffer_names = ({"flow_thresholds", "flow_bandwidth", "flow_available"}
                        if axis == "flow" else
                        {"pattern_shift_threshold", "pattern_volatility_threshold"})
        for name in names:
            if name in self._parameters:
                self.register_parameter(name, None)
            elif name in self._modules:
                self.add_module(name, None)
            else:
                raise RuntimeError(f"expected FPA {axis}-axis component {name!r}")
        for name in buffer_names:
            self._buffers.pop(name, None)
        self.fpa_component_ablation = f"no_{axis}_axis"

    @torch.no_grad()
    def configure_routing(self, spec):
        if spec is None:
            raise ValueError("router requires train-only FPA flow-pattern statistics")
        device = self.state_thresholds.device
        active_axes = {"flow", "pattern"}
        if self.routing_mode == "fpa":
            active_axes = {"flow", "pattern"}
            if self.fpa_component_ablation == "no_flow_axis":
                active_axes.remove("flow")
            elif self.fpa_component_ablation == "no_pattern_axis":
                active_axes.remove("pattern")
        if self.routing_mode in ("flow", "flow_adaptive") or (
                self.routing_mode == "fpa" and "flow" in active_axes):
            for name in ("flow_thresholds", "flow_bandwidth", "flow_available"):
                setattr(self, name, spec[name].detach().to(device=device).clone())
            if (self.flow_thresholds.shape != (self.flow_bandwidth.numel(), 2)
                    or self.flow_available.shape != self.flow_bandwidth.shape
                    or not torch.isfinite(self.flow_thresholds).all()
                    or not torch.isfinite(self.flow_bandwidth).all()
                    or not (self.flow_bandwidth > 0).all()):
                raise ValueError("invalid train-only node flow routing statistics")
        if self.routing_mode == "pattern" or (
                self.routing_mode == "fpa" and "pattern" in active_axes):
            for name in ("pattern_shift_threshold", "pattern_volatility_threshold"):
                if name not in spec or not torch.isfinite(spec[name]).all() or not bool((spec[name] > 0).all()):
                    raise ValueError("pattern router requires finite positive train-only thresholds")
                getattr(self, name).copy_(spec[name].detach().to(device=device))
        if self.routing_mode in ("state", "relative"):
            self.state_thresholds.copy_(torch.tensor([spec["state_threshold_low"],
                                                     spec["state_threshold_high"]], device=device))
            self.state_bandwidth.fill_(float(spec["state_bandwidth"]))
        self.node_mad = spec["node_mad"].detach().to(device=device, dtype=torch.float32).clone()
        self.node_center = spec["node_center"].detach().to(device=device, dtype=torch.float32).clone()
        if self.node_center.shape != self.node_mad.shape:
            raise ValueError("node center and MAD shapes must match")
        self.recent_steps.fill_(int(spec["recent_steps"]))
        self.routing_fitted.fill_(True)
        self._routing_ready, self._recent_steps = True, int(spec["recent_steps"])

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        signature = state_dict.get(prefix + "head_signature")
        if signature is not None and not torch.equal(signature.cpu(), self.head_signature.cpu()):
            raise ValueError("head configuration differs from checkpoint; reconstruct from saved run_config")
        # Node count comes from the checkpoint, not a hard-coded PEMS08 constant.
        for name in ("node_mad", "node_center", "flow_thresholds", "flow_bandwidth", "flow_available"):
            key = prefix + name
            if key in state_dict:
                setattr(self, name, torch.empty_like(state_dict[key], device=self.node_mad.device))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._routing_ready = bool(self.routing_fitted)
        self._recent_steps = int(self.recent_steps)

    @staticmethod
    def _mean(value):
        valid = torch.isfinite(value) & (value != 0)
        count = valid.sum(1)
        result = torch.where(valid, value, 0.0).sum(1) / count.clamp_min(1)
        return result, count

    @torch.no_grad()
    def flow_membership(self, raw_history):
        if not self._routing_ready:
            raise RuntimeError("flow routing requires train-only node quantiles or a fitted checkpoint")
        if raw_history is None or raw_history.ndim != 4 or raw_history.shape[1] < self._recent_steps:
            raise ValueError("flow routing requires the configured observed recent window")
        if raw_history.shape[2] != self.flow_bandwidth.numel():
            raise ValueError("flow routing node count mismatch")
        level, count = self._mean(raw_history[:, -self._recent_steps:, :, 0].float())
        low = torch.sigmoid((self.flow_thresholds[:, 0] - level) / self.flow_bandwidth)
        high = torch.sigmoid((level - self.flow_thresholds[:, 1]) / self.flow_bandwidth)
        members = torch.stack([low, (1-low)*(1-high), high], dim=-1)
        members = members / members.sum(-1, keepdim=True).clamp_min(1e-6)
        informative = (count > 0) & self.flow_available[None]
        return torch.where(informative[..., None], members, torch.full_like(members, 1/3))

    def flow_adaptive_context(self, raw_history):
        """Return train-calibrated flow memberships and observed dynamics.

        The returned context is prediction-time observable only.  Thresholds,
        centers and MAD values are fitted from training history and stored in
        the checkpoint; no future target enters the router.
        """
        if raw_history is None or raw_history.ndim != 4:
            raise ValueError("flow_adaptive routing requires [B,L,N,C] history")
        k = self._recent_steps
        if raw_history.shape[1] < 2 * k:
            raise ValueError("flow_adaptive routing requires L >= 2*recent_steps")
        memberships = self.flow_membership(raw_history)
        values = raw_history[..., 0].float()
        recent = values[:, -k:]
        before = values[:, -2*k:-k]
        level, count = self._mean(recent)
        previous, previous_count = self._mean(before)
        mad = self.node_mad.clamp_min(1e-6)[None]
        shift = torch.tanh((level - previous) / mad)
        shift = torch.where((count > 0) & (previous_count > 0), shift, 0.0)
        valid = torch.isfinite(recent) & (recent != 0)
        pairs = valid[:, 1:] & valid[:, :-1]
        clean = torch.where(valid, recent, 0.0)
        delta = (clean[:, 1:] - clean[:, :-1]).abs()
        volatility = torch.where(pairs, delta, 0.0).sum(1) / pairs.sum(1).clamp_min(1)
        volatility = torch.tanh(volatility / mad)
        coverage = count.float() / k
        relative_level = torch.tanh((level - self.node_center[None]) / mad)
        relative_level = torch.where(count > 0, relative_level, 0.0)
        context = torch.cat([
            memberships,
            shift[..., None],
            volatility[..., None],
            coverage[..., None],
            relative_level[..., None],
        ], dim=-1)
        return memberships, context

    def horizon_basis(self, *, device, dtype):
        """Smooth normalized horizon basis [u, u^2, u^3]."""
        u = torch.linspace(1.0 / self.future_len, 1.0, self.future_len,
                           device=device, dtype=dtype)
        return torch.stack((u, u.square(), u.pow(3)), dim=-1)

    def fpa_pattern_context(self, raw_history):
        """Return soft up/down/volatile priors and observable pattern features.

        All values use observed history only.  Train-only node MAD and global
        pattern thresholds make the features comparable across sensors.  Hard
        labels are reporting probes and never supervise or select experts.
        """
        if not self._routing_ready:
            raise RuntimeError("call configure_routing(train_spec) or load a fitted checkpoint")
        k = self._recent_steps
        if raw_history is None or raw_history.ndim != 4 or raw_history.shape[1] < 3 * k:
            raise ValueError("FPA routing requires [B,L,N,C] history with L >= 3*recent_steps")
        if raw_history.shape[2] != self.node_mad.numel():
            raise ValueError("FPA pattern router node statistics do not match history node count")

        values = raw_history[..., 0].float()
        recent = values[:, -k:]
        before = values[:, -2*k:-k]
        older = values[:, -3*k:-2*k]
        level, count = self._mean(recent)
        previous, previous_count = self._mean(before)
        older_level, older_count = self._mean(older)
        mad = self.node_mad.clamp_min(1e-6)[None]
        informative_shift = (count > 0) & (previous_count > 0)
        informative_acceleration = informative_shift & (older_count > 0)
        shift = torch.where(informative_shift, (level - previous) / mad, 0.0)
        previous_shift = torch.where(
            informative_acceleration, (previous - older_level) / mad, 0.0)
        acceleration = torch.where(informative_acceleration, shift - previous_shift, 0.0)

        valid = torch.isfinite(recent) & (recent != 0)
        pairs = valid[:, 1:] & valid[:, :-1]
        clean = torch.where(valid, recent, 0.0)
        signed_delta = clean[:, 1:] - clean[:, :-1]
        pair_count = pairs.sum(1)
        volatility = torch.where(pairs, signed_delta.abs(), 0.0).sum(1) / pair_count.clamp_min(1)
        volatility = volatility / mad
        shift_sign = shift.sign()[:, None]
        consistency = torch.where(
            pairs, signed_delta.sign() * shift_sign, 0.0).sum(1) / pair_count.clamp_min(1)
        consistency = torch.where(shift.abs() > 1e-6, consistency, 0.0)
        coverage = count.float() / k
        relative_level = torch.where(count > 0, (level - self.node_center[None]) / mad, 0.0)

        context = torch.stack((
            torch.tanh(relative_level), torch.tanh(shift),
            torch.tanh(previous_shift), torch.tanh(acceleration),
            torch.tanh(volatility), consistency.clamp(-1, 1),
            coverage.clamp(0, 1),
        ), dim=-1)

        shift_threshold = self.pattern_shift_threshold.clamp_min(1e-3)
        volatility_threshold = self.pattern_volatility_threshold.clamp_min(1e-3)
        shift_temperature = (0.25 * shift_threshold).clamp_min(0.05)
        volatility_temperature = (0.25 * volatility_threshold).clamp_min(0.05)
        volatile_score = torch.sigmoid(
            (volatility - volatility_threshold) / volatility_temperature)
        up_score = torch.sigmoid((shift - shift_threshold) / shift_temperature)
        down_score = torch.sigmoid((-shift - shift_threshold) / shift_temperature)
        # Volatile windows can still trend, but the dedicated volatile expert
        # should dominate when adjacent changes are large.
        up_score = up_score * (1.0 - 0.5 * volatile_score)
        down_score = down_score * (1.0 - 0.5 * volatile_score)
        prior = torch.stack((up_score, down_score, volatile_score), dim=-1) + 0.02
        informative = informative_shift & (pair_count > 0)
        prior = prior / prior.sum(-1, keepdim=True).clamp_min(1e-6)
        prior = torch.where(informative[..., None], prior,
                            torch.full_like(prior, 1.0 / 3.0))

        volatile = (volatility >= volatility_threshold) & informative
        rising = (shift >= shift_threshold) & informative & ~volatile
        falling = (shift <= -shift_threshold) & informative & ~volatile
        # 0 stable, 1 rising, 2 falling, 3 volatile, 4 insufficient history.
        condition = torch.zeros_like(count, dtype=torch.long)
        condition = torch.where(rising, 1, condition)
        condition = torch.where(falling, 2, condition)
        condition = torch.where(volatile, 3, condition)
        condition = torch.where(informative, condition, torch.full_like(condition, 4))
        return prior, context, condition

    def traffic_context(self, raw_history):
        if not self._routing_ready:
            raise RuntimeError("call configure_routing(train_spec) or load a fitted checkpoint")
        k = self._recent_steps
        if raw_history.ndim != 4 or raw_history.shape[1] < 2 * k:
            raise ValueError("router requires [B,L,N,C] observed history with L >= 2*recent_steps")
        if raw_history.shape[2] != self.node_mad.numel():
            raise ValueError("router node statistics do not match history node count")
        values = raw_history[..., 0].float()
        recent = values[:, -k:]
        level, count = self._mean(recent)
        before, before_count = self._mean(values[:, -2*k:-k])
        low = torch.sigmoid((self.state_thresholds[0] - level) / self.state_bandwidth)
        high = torch.sigmoid((level - self.state_thresholds[1]) / self.state_bandwidth)
        memberships = torch.stack([low, (1-low)*(1-high), high], dim=-1)
        memberships = memberships / memberships.sum(-1, keepdim=True).clamp_min(1e-6)
        memberships = torch.where((count > 0)[..., None], memberships,
                                  torch.full_like(memberships, 1/3))
        mad = self.node_mad.clamp_min(1e-6)[None]
        shift = torch.tanh((level - before) / mad)
        shift = torch.where((count > 0) & (before_count > 0), shift, 0.0)
        valid = torch.isfinite(recent) & (recent != 0)
        pairs = valid[:, 1:] & valid[:, :-1]
        # Select before differencing to keep missing inputs out of arithmetic.
        clean = torch.where(valid, recent, 0.0)
        delta = (clean[:, 1:] - clean[:, :-1]).abs()
        volatility = torch.where(pairs, delta, 0.0).sum(1) / pairs.sum(1).clamp_min(1)
        volatility = torch.tanh(volatility / mad)
        coverage = count.float() / k
        relative_level = torch.tanh((level - self.node_center[None]) / mad)
        relative_level = torch.where(count > 0, relative_level, 0.0)
        # Absolute state AND node-relative level: capacity is not a traffic regime.
        return memberships, torch.cat([memberships, shift[..., None],
                                       volatility[..., None], coverage[..., None],
                                       relative_level[..., None]], dim=-1)

    def pattern_context(self, raw_history):
        """Observable dynamic-pattern inputs and reporting-only condition labels.

        The labels do not select an expert.  They partition validation/test
        windows for checking whether each learned expert contributes under
        recurring, transition, and volatile dynamics.  Capacity is normalized
        through the train-only per-node MAD and center.
        """
        if not self._routing_ready:
            raise RuntimeError("call configure_routing(train_spec) or load a fitted checkpoint")
        k = self._recent_steps
        if raw_history is None or raw_history.ndim != 4 or raw_history.shape[1] < 2 * k:
            raise ValueError("pattern routing requires [B,L,N,C] history with L >= 2*recent_steps")
        if raw_history.shape[2] != self.node_mad.numel():
            raise ValueError("pattern router node statistics do not match history node count")
        values = raw_history[..., 0].float()
        recent = values[:, -k:]
        before = values[:, -2*k:-k]
        level, count = self._mean(recent)
        previous, previous_count = self._mean(before)
        mad = self.node_mad.clamp_min(1e-6)[None]
        shift = (level - previous) / mad
        shift = torch.where((count > 0) & (previous_count > 0), shift, 0.0)
        valid = torch.isfinite(recent) & (recent != 0)
        pairs = valid[:, 1:] & valid[:, :-1]
        clean = torch.where(valid, recent, 0.0)
        delta = (clean[:, 1:] - clean[:, :-1]).abs()
        volatility = torch.where(pairs, delta, 0.0).sum(1) / pairs.sum(1).clamp_min(1)
        volatility = volatility / mad
        coverage = count.float() / k
        relative_level = (level - self.node_center[None]) / mad
        relative_level = torch.where(count > 0, relative_level, 0.0)
        context = torch.stack((torch.tanh(relative_level), torch.tanh(shift),
                               torch.tanh(volatility), coverage.clamp(0, 1)), dim=-1)
        informative = (count > 0) & (previous_count > 0) & (pairs.sum(1) > 0)
        volatile = (volatility >= self.pattern_volatility_threshold) & informative
        transition = (shift.abs() >= self.pattern_shift_threshold) & informative & ~volatile
        # 0/1/2 are only evaluation condition names; the router remains soft.
        condition = torch.where(volatile, 2, torch.where(transition, 1, 0))
        condition = torch.where(informative, condition, torch.full_like(condition, 3))
        return context, condition

    def reset_diagnostics(self):
        self._route_sum = self._entropy_sum = self._correction_sum = None
        self._conditioned_sum = self._state_mass = None
        self._horizon_route_sum = None
        self._flow_mix_sum = None
        self._expert_norm_sum = None
        self._weighted_expert_norm_sum = None
        self._expert_norm_records = 0
        self._route_count = 0
        self._diagnostic_calls = 0
        self._prior_strength_sum = None
        self._condition_names = None
        self._fpa = None

    @torch.no_grad()
    def _record(self, gates, condition_weight, condition_names, correction, shared,
                strength, expert_outputs=None, flow_mix=None):
        # Accumulate on-device; synchronize only once per epoch, not each batch.
        detached = gates.detach().float()
        values = detached.sum((0, 1, 2))
        entropy = -(detached * detached.clamp_min(1e-8).log()).sum(-1).sum()
        ratio = (correction.detach().float().norm(dim=-1)
                 / shared.detach().float().norm(dim=-1).clamp_min(1e-6)).sum()
        conditioned = (torch.einsum("btnk,bnj->jk", detached, condition_weight.detach().float())
                       if condition_weight is not None else None)
        mass = (condition_weight.detach().float().sum((0, 1)) * gates.shape[1]
                if condition_weight is not None else None)
        strength_sum = strength.detach().float().sum()
        horizon_values = detached.sum((0, 2))
        shared_norm = shared.detach().float().norm(dim=-1).clamp_min(1e-6)
        expert_norm = None
        weighted_expert_norm = None
        if expert_outputs is not None:
            expert_norm = expert_outputs.detach().float().norm(dim=-1)
            weighted_expert_norm = detached * expert_norm
        if self._route_sum is None:
            self._route_sum, self._entropy_sum, self._correction_sum = values, entropy, ratio
            self._conditioned_sum, self._state_mass = conditioned, mass
            self._prior_strength_sum = strength_sum
            self._horizon_route_sum = horizon_values
            self._flow_mix_sum = (flow_mix.detach().float().sum() if flow_mix is not None else None)
            self._expert_norm_sum = (expert_norm.sum((0, 1, 2)) / shared_norm.sum().clamp_min(1e-6)
                                     if expert_norm is not None else None)
            self._weighted_expert_norm_sum = (weighted_expert_norm.sum((0, 1, 2)) / shared_norm.sum().clamp_min(1e-6)
                                              if weighted_expert_norm is not None else None)
            self._expert_norm_records = 1 if expert_norm is not None else 0
            self._condition_names = condition_names
        else:
            self._route_sum += values
            self._entropy_sum += entropy
            self._correction_sum += ratio
            if conditioned is not None:
                self._conditioned_sum += conditioned
                self._state_mass += mass
            self._prior_strength_sum += strength_sum
            self._horizon_route_sum += horizon_values
            if flow_mix is not None and self._flow_mix_sum is not None:
                self._flow_mix_sum += flow_mix.detach().float().sum()
            if expert_norm is not None and self._expert_norm_sum is not None:
                self._expert_norm_sum += expert_norm.sum((0, 1, 2)) / shared_norm.sum().clamp_min(1e-6)
                self._expert_norm_records += 1
            if weighted_expert_norm is not None and self._weighted_expert_norm_sum is not None:
                self._weighted_expert_norm_sum += weighted_expert_norm.sum((0, 1, 2)) / shared_norm.sum().clamp_min(1e-6)
        self._route_count += gates.shape[0] * gates.shape[1] * gates.shape[2]

    @torch.no_grad()
    def _record_fpa(self, flow_gates, pattern_gates, flow_memberships,
                    pattern_conditions, flow_correction, pattern_correction,
                    shared, flow_strength, pattern_strength, flow_outputs,
                    pattern_outputs, flow_mix, pattern_mix):
        flow = flow_gates.detach().float()
        pattern = pattern_gates.detach().float()
        flow_memberships = flow_memberships.detach().float()
        pattern_one_hot = F.one_hot(
            pattern_conditions.detach().long(), num_classes=5).float()
        count = flow.shape[0] * flow.shape[1] * flow.shape[2]
        shared_norm = shared.detach().float().norm(dim=-1).clamp_min(1e-6)

        def expert_ratios(outputs, gates):
            values = outputs.detach().float().norm(dim=-1)
            denominator = shared_norm.sum().clamp_min(1e-6)
            return (values.sum((0, 1, 2)) / denominator,
                    (values * gates).sum((0, 1, 2)) / denominator)

        flow_norm, weighted_flow_norm = expert_ratios(flow_outputs, flow)
        pattern_norm, weighted_pattern_norm = expert_ratios(pattern_outputs, pattern)
        values = {
            "count": count,
            "flow_sum": flow.sum((0, 1, 2)),
            "pattern_sum": pattern.sum((0, 1, 2)),
            "flow_entropy": -(flow * flow.clamp_min(1e-8).log()).sum(),
            "pattern_entropy": -(pattern * pattern.clamp_min(1e-8).log()).sum(),
            "flow_horizon": flow.sum((0, 2)),
            "pattern_horizon": pattern.sum((0, 2)),
            "joint": torch.einsum("btni,btnj->ij", flow, pattern),
            "flow_conditioned": torch.einsum(
                "btni,bnj->ji", flow, flow_memberships),
            "flow_mass": flow_memberships.sum((0, 1)) * flow.shape[1],
            "pattern_conditioned": torch.einsum(
                "btni,bnj->ji", pattern, pattern_one_hot),
            "pattern_mass": pattern_one_hot.sum((0, 1)) * pattern.shape[1],
            "flow_correction": (flow_correction.detach().float().norm(dim=-1)
                                / shared_norm).sum(),
            "pattern_correction": (pattern_correction.detach().float().norm(dim=-1)
                                   / shared_norm).sum(),
            "total_correction": ((flow_correction + pattern_correction).detach().float().norm(dim=-1)
                                 / shared_norm).sum(),
            "flow_strength": flow_strength.detach().float().sum(),
            "pattern_strength": pattern_strength.detach().float().sum(),
            "flow_mix": flow_mix.detach().float().sum(),
            "pattern_mix": pattern_mix.detach().float().sum(),
            "flow_norm": flow_norm,
            "weighted_flow_norm": weighted_flow_norm,
            "pattern_norm": pattern_norm,
            "weighted_pattern_norm": weighted_pattern_norm,
            "norm_records": 1,
        }
        if self._fpa is None:
            self._fpa = values
        else:
            for name, value in values.items():
                self._fpa[name] += value
        self._route_count += count

    def diagnostics(self):
        if not self._route_count:
            result = {"enabled": self.use_experts}
            if self.routing_mode == "fpa":
                active_axis = ("pattern" if self.fpa_component_ablation == "no_flow_axis"
                               else "flow" if self.fpa_component_ablation == "no_pattern_axis"
                               else None)
                if active_axis is not None:
                    result.update({
                        "active_axes": [active_axis],
                        "expert_names": (["rising", "falling", "volatile"]
                                         if active_axis == "pattern"
                                         else ["low", "middle", "high"]),
                        "router_statistics": "omitted_for_single_axis_ablation",
                    })
            return result
        if self.routing_mode == "fpa":
            values = self._fpa
            count = max(values["count"], 1)
            horizon_denominator = max(count // max(self.future_len, 1), 1)
            norm_records = max(values["norm_records"], 1)
            return {
                "enabled": True,
                "routing_mode": "fpa",
                "architecture": "flow_pattern_factorized_anchored_soft_moe",
                "diagnostic_interval": self.diagnostic_interval,
                "sampled_forecast_node_count": count,
                "flow_experts": {
                    "names": ["low", "middle", "high"],
                    "mean_probability": (values["flow_sum"] / count).cpu().tolist(),
                    "routing_entropy_normalized": float(
                        values["flow_entropy"] / (count * math.log(3))),
                    "horizon_probability": (
                        values["flow_horizon"] / horizon_denominator).cpu().tolist(),
                    "conditioned_probability": (
                        values["flow_conditioned"]
                        / values["flow_mass"][:, None].clamp_min(1e-6)).cpu().tolist(),
                    "condition_rows": ["low", "middle", "high"],
                    "output_relative_norm": (values["flow_norm"] / norm_records).cpu().tolist(),
                    "weighted_output_relative_norm": (
                        values["weighted_flow_norm"] / norm_records).cpu().tolist(),
                    "correction_relative_norm": float(values["flow_correction"] / count),
                    "learned_route_mix_mean": float(values["flow_mix"] / count),
                    "strength_mean": float(values["flow_strength"] / count),
                },
                "pattern_experts": {
                    "names": ["rising", "falling", "volatile"],
                    "mean_probability": (values["pattern_sum"] / count).cpu().tolist(),
                    "routing_entropy_normalized": float(
                        values["pattern_entropy"] / (count * math.log(3))),
                    "horizon_probability": (
                        values["pattern_horizon"] / horizon_denominator).cpu().tolist(),
                    "conditioned_probability": (
                        values["pattern_conditioned"]
                        / values["pattern_mass"][:, None].clamp_min(1e-6)).cpu().tolist(),
                    "condition_rows": ["stable", "rising", "falling", "volatile",
                                       "insufficient_history"],
                    "output_relative_norm": (values["pattern_norm"] / norm_records).cpu().tolist(),
                    "weighted_output_relative_norm": (
                        values["weighted_pattern_norm"] / norm_records).cpu().tolist(),
                    "correction_relative_norm": float(values["pattern_correction"] / count),
                    "learned_route_mix_mean": float(values["pattern_mix"] / count),
                    "strength_mean": float(values["pattern_strength"] / count),
                },
                "flow_pattern_joint_probability": (values["joint"] / count).cpu().tolist(),
                "total_expert_correction_relative_norm": float(
                    values["total_correction"] / count),
                # Compatibility aliases point to the inherited flow experts.
                "expert_mean_probability": (values["flow_sum"] / count).cpu().tolist(),
                "horizon_expert_probability": (
                    values["flow_horizon"] / horizon_denominator).cpu().tolist(),
            }
        return {
            "enabled": True,
            "routing_mode": self.routing_mode,
            "center_experts": self.center_experts,
            "diagnostic_interval": self.diagnostic_interval,
            "sampled_forecast_node_count": self._route_count,
            "mean_prior_strength": float(self._prior_strength_sum / self._route_count),
            "expert_mean_probability": (self._route_sum / self._route_count).cpu().tolist(),
            "routing_entropy_normalized": float(self._entropy_sum / (self._route_count * math.log(3))),
            "expert_correction_relative_norm": float(self._correction_sum / self._route_count),
            "conditioned_expert_probability": ((
                self._conditioned_sum / self._state_mass[:, None].clamp_min(1e-6)).cpu().tolist()
                if self._state_mass is not None else None),
            "condition_rows": self._condition_names,
            "expert_columns": [0, 1, 2],
            "horizon_expert_probability": (self._horizon_route_sum / max(self._route_count // max(self.future_len, 1), 1)).cpu().tolist(),
            "flow_prior_mix_mean": (float(self._flow_mix_sum / self._route_count)
                                     if self._flow_mix_sum is not None else None),
            "expert_output_relative_norm": (self._expert_norm_sum / max(self._expert_norm_records, 1)).cpu().tolist()
                if self._expert_norm_sum is not None else None,
            "weighted_expert_output_relative_norm": (self._weighted_expert_norm_sum / max(self._expert_norm_records, 1)).cpu().tolist()
                if self._weighted_expert_norm_sum is not None else None,
        }

    def forward(self, x, te=None, mask=True, *, raw_history=None,
                retrieval_alpha=None, prior_disagreement=None):
        del te
        batch, steps, nodes, dim = x.shape
        if not mask or steps != self.history_len + self.future_len or dim != self.d_model:
            raise ValueError("decoder requires configured full prefix and causal mask=True")
        sequence = self.norm(x).permute(0, 2, 1, 3).reshape(batch*nodes, steps, dim)
        q = self.q_proj(sequence[:, self.history_len:])
        key, value = self.kv_proj(sequence).chunk(2, dim=-1)
        def heads(t):
            return t.reshape(batch*nodes, -1, self.heads, dim//self.heads).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            heads(q), heads(key), heads(value), attn_mask=self.causal_mask,
            dropout_p=0.0, is_causal=False,
        )
        attended = attended.transpose(1, 2).reshape(batch, nodes, self.future_len, dim).permute(0, 2, 1, 3)
        shared = x[:, self.history_len:] + self.dropout(self.out_proj(attended))
        shared = shared + self.dropout(self.shared_ff(self.ff_norm(shared)))
        result = shared
        if self.use_experts:
            if self.expert_ablation not in ("none", "disable", "uniform", "drop0", "drop1", "drop2"):
                raise ValueError("invalid expert ablation")
            if self.training and self.expert_ablation != "none":
                raise ValueError("expert ablations are evaluation-only")
            normalized = self.router_norm(shared)
            condition_weight = None
            condition_names = None
            strength = torch.zeros_like(shared[..., :1], dtype=torch.float32)
            flow_mix = None
            if self.routing_mode == "uniform":
                gates = torch.full_like(shared[..., :3], 1/3, dtype=torch.float32)
            elif self.routing_mode == "flow":
                memberships = self.flow_membership(raw_history)
                condition_weight, condition_names = memberships, ["low", "middle", "high"]
                gates = (1-self.router_floor)*memberships[:, None] + self.router_floor/3
                gates = gates.expand(-1, self.future_len, -1, -1)
            elif self.routing_mode == "flow_adaptive":
                memberships, context = self.flow_adaptive_context(raw_history)
                condition_weight, condition_names = memberships, ["low", "middle", "high"]
                context = context[:, None].expand(-1, self.future_len, -1, -1)
                learned_logits = (
                    self.router_hidden(normalized)
                    + self.router_context(context.to(normalized.dtype))
                    + self.horizon_router_bias[None, :, None, :]
                ).float()
                learned = torch.softmax(learned_logits, dim=-1)
                flow_mix = torch.sigmoid(self.flow_mix(
                    torch.cat([normalized, context.to(normalized.dtype)], dim=-1)
                ).float())
                prior = memberships[:, None].expand(-1, self.future_len, -1, -1)
                gates = (1.0 - flow_mix) * prior + flow_mix * learned
                gates = (1-self.router_floor) * gates + self.router_floor/3
            elif self.routing_mode == "fpa":
                if self.expert_ablation != "none":
                    raise ValueError("legacy single-axis ablations are not defined for FPA routing")
                if self.fpa_component_ablation not in ("none", "no_flow_axis", "no_pattern_axis"):
                    raise ValueError(
                        f"unknown FPA component ablation: {self.fpa_component_ablation}"
                    )
                use_flow = self.fpa_component_ablation != "no_flow_axis"
                use_pattern = self.fpa_component_ablation != "no_pattern_axis"
                flow_correction = torch.zeros_like(shared)
                pattern_correction = torch.zeros_like(shared)

                if use_flow:
                    if self.fpa_gate_source not in ("blended", "learned_only"):
                        raise ValueError("invalid FPA gate source")
                    memberships, flow_context = self.flow_adaptive_context(raw_history)
                    if self.fpa_gate_source == "learned_only":
                        # The first three context channels repeat the flow
                        # membership prior. Remove them as well as the direct
                        # gate blend, so this truly ablates that prior.
                        flow_context = torch.cat((
                            torch.zeros_like(flow_context[..., :3]),
                            flow_context[..., 3:]), dim=-1)
                    flow_context = flow_context[:, None].expand(-1, self.future_len, -1, -1)
                    horizon = self.horizon_basis(device=x.device, dtype=normalized.dtype)
                    horizon = horizon[None, :, None].expand(batch, -1, nodes, -1)
                    learned_flow_logits = (
                        self.router_hidden(normalized)
                        + self.router_context(flow_context.to(normalized.dtype))
                        + self.horizon_router(horizon)
                    ).float()
                    learned_flow = torch.softmax(learned_flow_logits, dim=-1)
                    flow_prior = memberships[:, None].expand(-1, self.future_len, -1, -1)
                    if self.fpa_gate_source == "learned_only":
                        flow_mix = torch.ones_like(learned_flow[..., :1])
                        flow_gates = learned_flow
                    else:
                        flow_mix = torch.sigmoid(self.flow_mix(torch.cat([
                            normalized, flow_context.to(normalized.dtype)], dim=-1)).float())
                        flow_gates = (1.0 - flow_mix) * flow_prior + flow_mix * learned_flow
                    flow_gates = (1.0 - self.router_floor) * flow_gates + self.router_floor / 3
                    strength_inputs_flow = torch.cat([
                        normalized, flow_context.to(normalized.dtype), horizon], dim=-1)
                    flow_strength = 1.0 + 0.25 * torch.tanh(
                        self.flow_strength(strength_inputs_flow).float())
                    flow_z = F.gelu(torch.einsum(
                        "btnd,kdr->btnkr", normalized, self.expert_down)
                        + self.expert_down_bias)
                    flow_weighted = flow_z * flow_gates.to(flow_z.dtype)[..., None]
                    flow_correction = (
                        torch.einsum("btnkr,krd->btnd", flow_weighted, self.expert_up)
                        + torch.einsum("btnk,kd->btnd", flow_gates.to(flow_z.dtype),
                                       self.expert_up_bias))
                    flow_correction = flow_correction * flow_strength.to(flow_correction.dtype)

                if use_pattern:
                    pattern_prior, pattern_context, pattern_conditions = self.fpa_pattern_context(raw_history)
                    pattern_context = pattern_context[:, None].expand(-1, self.future_len, -1, -1)
                    learned_pattern_logits = (
                        self.pattern_router_hidden(normalized)
                        + self.pattern_router_context(pattern_context.to(normalized.dtype))
                    ).float()
                    learned_pattern = torch.softmax(learned_pattern_logits, dim=-1)
                    pattern_mix = torch.sigmoid(self.pattern_mix(torch.cat([
                        normalized, pattern_context.to(normalized.dtype)], dim=-1)).float())
                    pattern_prior = pattern_prior[:, None].expand(-1, self.future_len, -1, -1)
                    pattern_gates = ((1.0 - pattern_mix) * pattern_prior
                                     + pattern_mix * learned_pattern)
                    pattern_gates = ((1.0 - self.router_floor) * pattern_gates
                                     + self.router_floor / 3)
                    horizon = self.horizon_basis(device=x.device, dtype=normalized.dtype)
                    horizon = horizon[None, :, None].expand(batch, -1, nodes, -1)
                    strength_inputs_pattern = torch.cat([
                        normalized, pattern_context.to(normalized.dtype), horizon], dim=-1)
                    pattern_strength = torch.sigmoid(
                        self.pattern_strength(strength_inputs_pattern).float())
                    pattern_z = F.gelu(torch.einsum(
                        "btnd,kdr->btnkr", normalized, self.pattern_expert_down)
                        + self.pattern_expert_down_bias)
                    pattern_weighted = pattern_z * pattern_gates.to(pattern_z.dtype)[..., None]
                    pattern_correction = (
                        torch.einsum("btnkr,krd->btnd", pattern_weighted,
                                     self.pattern_expert_up)
                        + torch.einsum("btnk,kd->btnd", pattern_gates.to(pattern_z.dtype),
                                       self.pattern_expert_up_bias))
                    pattern_correction = pattern_correction * pattern_strength.to(
                        pattern_correction.dtype)

                result = shared + self.dropout(flow_correction + pattern_correction)
                if (use_flow and use_pattern and self.diagnostic_interval > 0
                        and self._diagnostic_calls % self.diagnostic_interval == 0):
                    flow_outputs = (
                        torch.einsum("btnkr,krd->btnkd", flow_z, self.expert_up)
                        + self.expert_up_bias[None, None, None, :, :])
                    pattern_outputs = (
                        torch.einsum("btnkr,krd->btnkd", pattern_z,
                                     self.pattern_expert_up)
                        + self.pattern_expert_up_bias[None, None, None, :, :])
                    self._record_fpa(
                        flow_gates, pattern_gates, memberships, pattern_conditions,
                        flow_correction, pattern_correction, shared, flow_strength,
                        pattern_strength, flow_outputs, pattern_outputs, flow_mix,
                        pattern_mix)
                self._diagnostic_calls += 1
                return torch.cat([x[:, :self.history_len], result], dim=1)
            elif self.routing_mode == "pattern":
                context, condition = self.pattern_context(raw_history)
                context = context[:, None].expand(-1, self.future_len, -1, -1)
                logits = self.router_hidden(normalized) + self.router_context(context.to(normalized.dtype))
                gates = torch.softmax(logits.float(), dim=-1)
                gates = (1-self.router_floor) * gates + self.router_floor/3
                condition_weight = F.one_hot(condition, num_classes=4).to(gates.dtype)
                condition_names = ["regular", "transition", "volatile", "insufficient_history"]
            elif self.routing_mode == "fused":
                # RAG has ALREADY been fused upstream. No second alpha, mismatch,
                # flow threshold, history encoder or explicit flow-weight input.
                gates = self.router_hidden(normalized).float().softmax(-1)
                gates = (1-self.router_floor) * gates + self.router_floor/3
            else:
                # Historical alternatives are retained only as explicit controls.
                if raw_history is None or retrieval_alpha is None or prior_disagreement is None:
                    raise ValueError("state/relative control requires history and retrieval context")
                memberships, context = self.traffic_context(raw_history)
                condition_weight, condition_names = memberships, ["low", "middle", "high"]
                if self.routing_mode == "relative":
                    context = torch.cat([torch.zeros_like(context[..., :3]), context[..., 3:]], dim=-1)
                context = context[:, None].expand(-1, self.future_len, -1, -1)
                alpha = retrieval_alpha.detach().float().expand(batch, self.future_len, nodes, 1)
                disagreement = prior_disagreement.detach().float()
                if disagreement.shape != (batch, self.future_len, nodes, 1):
                    raise ValueError("prior_disagreement must have shape [B,H,N,1]")
                horizon = torch.linspace(0, 1, self.future_len, device=x.device).view(1, -1, 1, 1)
                context = torch.cat([context, alpha, disagreement,
                                     horizon.expand(batch, -1, nodes, -1)], dim=-1)
                # Logits can override history membership. Prior strength depends
                # on future hidden state and horizon, using no future labels.
                prior = 0.9 * memberships[:, None] + 0.1/3
                features = context.to(normalized.dtype)
                logits = (self.router_hidden(normalized)
                          + self.router_context(features)).float()
                strength = (torch.sigmoid(self.prior_strength(
                    torch.cat([normalized, features], dim=-1)).float())
                    if self.routing_mode == "state" else torch.zeros_like(logits[..., :1]))
                gates = torch.softmax(strength * prior.log() + logits, dim=-1)
                gates = (1-self.router_floor) * gates + self.router_floor/3
            baseline = torch.full_like(gates, 1/3)
            if self.expert_ablation == "uniform":
                gates = torch.full_like(gates, 1/3)
            elif self.expert_ablation.startswith("drop"):
                keep = torch.ones(3, device=gates.device)
                keep[int(self.expert_ablation[-1])] = 0
                gates = gates * keep
                gates = gates / gates.sum(-1, keepdim=True).clamp_min(1e-6)
                baseline = (keep / keep.sum()).expand_as(gates)
            z = torch.einsum("btnd,kdr->btnkr", normalized, self.expert_down)
            z = F.gelu(z + self.expert_down_bias)
            # Weight before the up-projection: avoids [B,H,N,3,D] materialization.
            # The shared FF handles common structure.  The positive soft mixture
            # is a conventional residual-MoE correction; no hard state label is
            # used to choose an expert.
            coefficients = gates - baseline if self.center_experts else gates
            weighted = z * coefficients.to(z.dtype)[..., None]
            expert_outputs = None
            if self.diagnostic_interval > 0 and self._diagnostic_calls % self.diagnostic_interval == 0:
                expert_outputs = (
                    torch.einsum("btnkr,krd->btnkd", z, self.expert_up)
                    + self.expert_up_bias[None, None, None, :, :]
                )
            correction = (torch.einsum("btnkr,krd->btnd", weighted, self.expert_up)
                          + torch.einsum("btnk,kd->btnd", coefficients.to(z.dtype), self.expert_up_bias))
            if self.expert_ablation == "disable":
                correction = torch.zeros_like(correction)
            result = shared + self.dropout(correction)
            if self.diagnostic_interval > 0 and self._diagnostic_calls % self.diagnostic_interval == 0:
                self._record(gates, condition_weight, condition_names, correction, shared,
                             strength, expert_outputs=expert_outputs, flow_mix=flow_mix)
            self._diagnostic_calls += 1
        # History decoder outputs are unused; preserving them avoids extra queries.
        return torch.cat([x[:, :self.history_len], result], dim=1)
