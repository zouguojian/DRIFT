"""Causal METR-LA day field with STEFF full-history time and global spatial attention.

The exported tensor keeps the original [batch, nodes, d_model] contract.
Every operation reads only the supplied historical support window.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SteffFullHistoryTemporalAttention(nn.Module):
    """STEFF TemporalAttention equations over all observed history steps.

    Q/K/V projections, scaled multi-head attention, output projection,
    residual normalization, and residual two-layer ReLU FFN match STEFF.
    SDPA computes the same attention without materializing a huge 288x288
    matrix for every node on supported CUDA backends.
    """

    def __init__(self, d_model: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads
        self.qfc = nn.Linear(d_model, d_model)
        self.kfc = nn.Linear(d_model, d_model)
        self.vfc = nn.Linear(d_model, d_model)
        self.ofc = nn.Linear(d_model, d_model)
        self.ln = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ff_in = nn.Linear(d_model, d_model)
        self.ff_out = nn.Linear(d_model, d_model)
        self.ff_ln = nn.LayerNorm(d_model, elementwise_affine=False)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        batch_nodes, steps, channels = sequence.shape
        shape = (batch_nodes, steps, self.heads, self.head_dim)
        q = self.qfc(sequence).reshape(shape).transpose(1, 2)
        k = self.kfc(sequence).reshape(shape).transpose(1, 2)
        v = self.vfc(sequence).reshape(shape).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=False
        )
        attended = attended.transpose(1, 2).reshape(batch_nodes, steps, channels)
        state = self.ln(sequence + self.ofc(attended))
        return self.ff_ln(state + self.ff_out(F.relu(self.ff_in(state))))


class DailyDayEncoder(nn.Module):
    def __init__(self, nodes: int, d_model: int = 64, heads: int = 8,
                 dropout: float = 0.1, slots_per_day: int = 288,
                 adjacency: torch.Tensor | None = None,
                 global_temporal: bool = True,
                 global_spatial: bool = True,
                 local_spatial: bool = True,
                 local_temporal: bool = True,
                 local_branch: bool = True,
                 global_branch: bool = True) -> None:
        super().__init__()
        if d_model < 2 or d_model % heads:
            raise ValueError("d_model must be at least 2 and divisible by heads")
        self.nodes = int(nodes)
        self.d_model = int(d_model)
        self.slots_per_day = int(slots_per_day)
        self.global_temporal = bool(global_temporal)
        self.global_spatial = bool(global_spatial)
        self.local_spatial = bool(local_spatial)
        self.use_local_temporal = bool(local_temporal)
        self.local_branch = bool(local_branch)
        self.global_branch = bool(global_branch)
        if not (self.local_branch or self.global_branch):
            raise ValueError("at least one field branch must be active")

        if adjacency is None:
            adjacency = torch.eye(nodes, dtype=torch.float32)
        adjacency = torch.as_tensor(adjacency, dtype=torch.float32)
        if adjacency.shape != (nodes, nodes):
            raise ValueError(f"adjacency must be [{nodes},{nodes}]")
        # One-hop, physical-neighbor branch. Do not use this mask in the
        # semantic branch: it must be able to relate any two sensors.
        adjacency = adjacency + torch.eye(nodes, dtype=adjacency.dtype)
        degree = adjacency.sum(-1).clamp_min(1.0)
        inv_sqrt = degree.pow(-0.5)
        self.register_buffer("adjacency", inv_sqrt[:, None] * adjacency * inv_sqrt[None, :])

        self.input_projection = nn.Sequential(
            nn.Linear(4, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.node_embedding = nn.Embedding(nodes, d_model)
        self.time_embedding = nn.Parameter(torch.zeros(slots_per_day, d_model))
        self.input_norm = nn.LayerNorm(d_model)
        self.local_spatial_projection = nn.Linear(d_model, d_model)
        self.local_temporal = nn.Sequential(
            nn.Conv1d(d_model, d_model, 5, padding=2),
            nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, 3, padding=1),
        )
        self.local_ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model), nn.Dropout(dropout),
        )
        self.local_output = nn.Sequential(
            nn.LayerNorm(2 * d_model), nn.Linear(2 * d_model, d_model),
            nn.GELU(), nn.Linear(d_model, d_model),
        )

        # STEFF-style temporal attention reads every historical slot for each node.
        self.global_temporal_attention = (
            SteffFullHistoryTemporalAttention(d_model, heads)
            if self.global_temporal else None
        )

        # Dense attention across all sensors learns semantic associations
        # independent of the physical adjacency used by the local branch.
        self.global_spatial_attention = (
            nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
            if self.global_spatial else None
        )
        self.global_spatial_norm = nn.LayerNorm(d_model)
        self.global_output = nn.Sequential(
            nn.LayerNorm(2 * d_model), nn.Linear(2 * d_model, d_model),
            nn.GELU(), nn.Linear(d_model, d_model),
        )
        # Small initial global contribution protects the local path; training
        # may increase or decrease it through the same original objective.
        self.global_gain_logit = nn.Parameter(torch.tensor(-2.0))
        self.reconstruction_head = nn.Linear(d_model, 1)

    def forward(self, support: torch.Tensor) -> torch.Tensor:
        if support.ndim != 4 or support.shape[-1] != 3:
            raise ValueError("support must be [B,T,N,3]")
        batch, steps, nodes, _ = support.shape
        if nodes != self.nodes or steps < 2:
            raise ValueError("support nodes mismatch or history shorter than two steps")
        minute = support[..., 1].float().clamp(0, self.slots_per_day - 1)
        phase = 2.0 * math.pi * minute / float(self.slots_per_day)
        # Preserve the existing METR-LA field input convention. Zero-valued
        # readings remain in the historical input; the training and evaluation
        # objectives mask invalid future target speeds as before.
        observed = torch.ones_like(support[..., 0:1])
        features = torch.cat((support[..., 0:1], torch.sin(phase).unsqueeze(-1),
                              torch.cos(phase).unsqueeze(-1), observed), dim=-1)
        node = self.node_embedding.weight.view(1, 1, nodes, self.d_model)
        slot = self.time_embedding[minute.long()]
        hidden = self.input_norm(self.input_projection(features) + node + slot)

        if self.local_spatial:
            neighbor_context = torch.einsum("nm,btmc->btnc", self.adjacency, hidden)
            hidden = hidden + self.local_spatial_projection(neighbor_context)
        sequence = hidden.permute(0, 2, 3, 1).reshape(batch * nodes, self.d_model, steps)
        if self.use_local_temporal:
            sequence = sequence + self.local_temporal(sequence)
        sequence = sequence.transpose(1, 2)
        sequence = sequence + self.local_ffn(sequence)
        hidden = sequence.reshape(batch, nodes, steps, self.d_model)
        local_state = (self.local_output(torch.cat((hidden[:, :, -1], hidden.mean(dim=2)), dim=-1))
                       if self.local_branch else None)

        # Ablations remove exactly one global encoder block. Both switches
        # default to True, preserving the published Full computation.
        if self.global_branch:
            full_history = (self.global_temporal_attention(sequence)
                            if self.global_temporal else sequence)
            time_state = (full_history[:, -1] + full_history.mean(dim=1)).reshape(
                batch, nodes, self.d_model
            ) * 0.5
            if self.global_spatial:
                space_context, _ = self.global_spatial_attention(
                    time_state, time_state, time_state, need_weights=False
                )
                semantic_state = self.global_spatial_norm(time_state + space_context)
            else:
                semantic_state = self.global_spatial_norm(time_state)
            global_state = self.global_output(torch.cat((time_state, semantic_state), dim=-1))
        else:
            global_state = None
        if local_state is None:
            fused = global_state
        elif global_state is None:
            fused = local_state
        else:
            fused = local_state + torch.sigmoid(self.global_gain_logit) * global_state
        return F.normalize(fused, dim=-1)

    def predict_last(self, support: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.forward(support)
        prediction = self.reconstruction_head(embedding).squeeze(-1)
        return embedding, prediction
