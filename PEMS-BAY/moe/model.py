"""STEFF-compatible shared encoder with selectable global-attention/MoE decoder."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from global_attention_moe import GlobalAttentionMoEDecoder


class FeedForward(nn.Module):
    def __init__(self, dims, residual=False):
        super().__init__()
        self.residual = residual
        self.linear = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1))
        self.ln = nn.LayerNorm(dims[-1], elementwise_affine=False)

    def forward(self, x):
        y = x
        for index, layer in enumerate(self.linear):
            y = layer(y)
            if index + 1 < len(self.linear):
                y = F.relu(y)
        return self.ln(y + x) if self.residual else y


class TemEmbedding(nn.Module):
    """Calendar/node embedding using exact lookup equivalents of one-hot MLPs."""
    def __init__(self, dim, cfg):
        super().__init__()
        self.cfg = cfg
        self.ff_te = FeedForward([cfg.slots_per_day + 7, dim, dim])
        self.ff_se = FeedForward([cfg.nodes, dim, dim])
        self.register_buffer("node_positions", torch.arange(cfg.nodes), persistent=False)

    def forward(self, te):
        day = te[..., 0, 0].long() % 7
        minute = te[..., 0, 1].long() % self.cfg.slots_per_day
        temporal_first, temporal_second = self.ff_te.linear
        temporal_hidden = (
            F.embedding(day, temporal_first.weight[:, :7].transpose(0, 1))
            + F.embedding(minute, temporal_first.weight[:, 7:].transpose(0, 1))
        )
        if temporal_first.bias is not None:
            temporal_hidden = temporal_hidden + temporal_first.bias
        temporal = temporal_second(F.relu(temporal_hidden)).unsqueeze(2)

        spatial_first, spatial_second = self.ff_se.linear
        spatial_hidden = F.embedding(self.node_positions, spatial_first.weight.transpose(0, 1))
        if spatial_first.bias is not None:
            spatial_hidden = spatial_hidden + spatial_first.bias
        spatial = spatial_second(F.relu(spatial_hidden)).view(1, 1, self.cfg.nodes, -1)
        return temporal + spatial


class TemporalAttention(nn.Module):
    """Unchanged causal/non-causal history encoder from the daily baseline."""
    def __init__(self, heads, dim):
        super().__init__()
        self.h, self.d = heads, dim
        features = heads * dim
        self.qfc = FeedForward([features, features])
        self.kfc = FeedForward([features, features])
        self.vfc = FeedForward([features, features])
        self.ofc = FeedForward([features, features])
        self.ln = nn.LayerNorm(features, elementwise_affine=False)
        self.ff = FeedForward([features, features, features], True)
        # Covers the 48-step history and 96-step decoder without a per-call
        # CUDA allocation. Non-persistent keeps old checkpoints compatible.
        self.register_buffer("_causal_mask_96", torch.tril(torch.ones(96, 96, dtype=torch.bool)), persistent=False)

    def forward(self, x, te=None, mask=True):
        if te is not None:
            x = x + te
        batch, steps, nodes, features = x.shape
        q = self.qfc(x).view(batch, steps, nodes, self.h, self.d).permute(0, 3, 2, 1, 4)
        k = self.kfc(x).view(batch, steps, nodes, self.h, self.d).permute(0, 3, 2, 4, 1)
        v = self.vfc(x).view(batch, steps, nodes, self.h, self.d).permute(0, 3, 2, 1, 4)
        attention = (q @ k) / math.sqrt(self.d)
        if mask:
            causal = (self._causal_mask_96[:steps, :steps] if steps <= 96
                      else torch.tril(torch.ones(steps, steps, dtype=torch.bool, device=x.device)))[None, None, None]
            attention = attention.masked_fill(~causal, torch.finfo(attention.dtype).min)
        y = (attention.softmax(-1) @ v).permute(0, 3, 2, 1, 4).reshape(batch, steps, nodes, features)
        return self.ff(self.ln(self.ofc(y) + x))


class FusedMambaDecoder(nn.Module):
    """One pre-normalized residual causal Mamba decoder over each sensor.

    This is a drop-in replacement for STEFF's causal ``STBlock_2``: it preserves
    the 96-token decoder interface and its direct condition path while replacing
    quadratic temporal attention with one fused selective state-space scan.
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=1, dropout=0.10):
        super().__init__()
        if d_state < 1 or d_conv < 2 or expand < 1 or not 0 <= dropout < 1:
            raise ValueError("invalid fused Mamba hyperparameters")
        try:
            import selective_scan_cuda  # noqa: F401
            from mamba_ssm.modules.mamba_simple import Mamba
        except Exception as exc:
            raise RuntimeError(
                "Fused Mamba requires mamba_ssm plus selective_scan_cuda. "
                "Install it with MAMBA_KEEP_CUDA_BUILD=TRUE and --no-build-isolation."
            ) from exc
        self.d_model = int(d_model)
        self.d_state, self.d_conv, self.expand = int(d_state), int(d_conv), int(expand)
        self.norm = nn.LayerNorm(d_model)
        self.mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, te=None, mask=True):
        del te
        if not mask:
            raise ValueError("FusedMambaDecoder only supports causal decoding")
        batch, steps, nodes, channels = x.shape
        if channels != self.d_model:
            raise ValueError(f"Mamba channels {channels} != configured {self.d_model}")
        sequence = self.norm(x).permute(0, 2, 1, 3).reshape(batch * nodes, steps, channels)
        output = self.dropout(self.mamba(sequence))
        output = output.reshape(batch, nodes, steps, channels).permute(0, 2, 1, 3)
        return x + output


class DynamicSTEFFEncoder(nn.Module):
    """Shared STEFF encoder with a configurable single-block prediction head."""
    def __init__(self, cfg, mean, std, decoder_layers=1, mamba_state=16,
                 mamba_conv=4, mamba_expand=1, mamba_dropout=0.10,
                 decoder_type="global_moe", attention_heads=8, expert_rank=16,
                 routing_mode="pattern", router_floor=0.05, center_experts=None,
                 pattern_expert_rank=8, flow_only=False):
        super().__init__()
        self.cfg = cfg
        self.mean, self.std = float(mean), float(std)
        self.STEmbedding = TemEmbedding(cfg.d_model, cfg)
        self.STBlock_1 = TemporalAttention(cfg.num_heads, cfg.d_model // cfg.num_heads)
        self.horizon_embedding = nn.Parameter(torch.empty(1, cfg.output_len, 1, cfg.d_model))
        nn.init.normal_(self.horizon_embedding, mean=0.0, std=0.02)
        if decoder_layers != 1:
            raise ValueError("single-block Mamba decoder requires decoder_layers=1")
        self.decoder_type = decoder_type
        if decoder_type == "mamba":
            self.STBlock_2 = FusedMambaDecoder(
                cfg.d_model, mamba_state, mamba_conv, mamba_expand, mamba_dropout
            )
        elif decoder_type in ("global_moe", "global"):
            self.STBlock_2 = GlobalAttentionMoEDecoder(
                cfg.d_model, cfg.input_len if hasattr(cfg, "input_len") else 48,
                cfg.output_len, attention_heads, expert_rank, mamba_dropout,
                use_experts=decoder_type == "global_moe", routing_mode=routing_mode,
                router_floor=router_floor, center_experts=center_experts,
                pattern_expert_rank=pattern_expert_rank, flow_only=flow_only,
            )
        else:
            raise ValueError(f"Unknown decoder_type: {decoder_type}")
        self.FC_1 = FeedForward([1, cfg.d_model, cfg.d_model])
        self.FC_2 = FeedForward([cfg.d_model, cfg.d_model, 1])
        self.dynamic_projection = nn.Sequential(nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, cfg.d_model))
        nn.init.eye_(self.dynamic_projection[-1].weight)
        nn.init.zeros_(self.dynamic_projection[-1].bias)
