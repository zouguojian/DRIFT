"""Self-contained Dynamic STEFF model used by the baseline v2 runner."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(self, dims, residual=False):
        super().__init__(); self.residual = residual
        self.linear = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.ln = nn.LayerNorm(dims[-1], elementwise_affine=False)
    def forward(self, x):
        y = x
        for i, layer in enumerate(self.linear):
            y = layer(y)
            if i + 1 < len(self.linear): y = F.relu(y)
        if self.residual: y = self.ln(y + x)
        return y


class TemEmbedding(nn.Module):
    def __init__(self, dim, cfg):
        super().__init__(); self.cfg = cfg
        self.ff_te = FeedForward([cfg.slots_per_day + 7, dim, dim])
        self.ff_se = FeedForward([cfg.nodes, dim, dim])
    def forward(self, te):
        b, t = te.shape[:2]; n = self.cfg.nodes; slots = self.cfg.slots_per_day
        day = F.one_hot(te[..., 0, 0].long() % 7, 7).float()
        minute = F.one_hot(te[..., 0, 1].long() % slots, slots).float()
        temporal = self.ff_te(torch.cat((day, minute), dim=-1)).unsqueeze(2)
        pos = torch.arange(n, device=te.device).view(1, n)
        spatial = self.ff_se(F.one_hot(pos, n).float()).unsqueeze(1)
        return temporal + spatial


class TemporalAttention(nn.Module):
    def __init__(self, heads, dim):
        super().__init__(); self.h = heads; self.d = dim; f = heads * dim
        self.qfc = FeedForward([f, f]); self.kfc = FeedForward([f, f]); self.vfc = FeedForward([f, f]); self.ofc = FeedForward([f, f])
        self.ln = nn.LayerNorm(f, elementwise_affine=False); self.ff = FeedForward([f, f, f], True)
        self.register_buffer("_causal_mask_96", torch.tril(torch.ones(96, 96, dtype=torch.bool)), persistent=False)
    def forward(self, x, te, mask=True):
        if te is not None: x = x + te
        b, t, n, f = x.shape
        q = self.qfc(x).view(b, t, n, self.h, self.d).permute(0, 3, 2, 1, 4)
        k = self.kfc(x).view(b, t, n, self.h, self.d).permute(0, 3, 2, 4, 1)
        v = self.vfc(x).view(b, t, n, self.h, self.d).permute(0, 3, 2, 1, 4)
        attn = (q @ k) / math.sqrt(self.d)
        if mask:
            causal = (self._causal_mask_96[:t, :t] if t <= 96
                      else torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool)))[None, None, None]
            attn = attn.masked_fill(~causal, torch.finfo(attn.dtype).min)
        y = (attn.softmax(-1) @ v).permute(0, 3, 2, 1, 4).reshape(b, t, n, f)
        return self.ff(self.ln(self.ofc(y) + x))


class DynamicSTEFFEncoder(nn.Module):
    def __init__(self, cfg, mean, std):
        super().__init__(); self.cfg = cfg; self.mean = float(mean); self.std = float(std)
        self.STEmbedding = TemEmbedding(cfg.d_model, cfg)
        self.STBlock_1 = TemporalAttention(cfg.num_heads, cfg.d_model // cfg.num_heads)
        self.STBlock_2 = TemporalAttention(cfg.num_heads, cfg.d_model // cfg.num_heads)
        self.FC_1 = FeedForward([1, cfg.d_model, cfg.d_model])
        self.FC_2 = FeedForward([cfg.d_model, cfg.d_model, 1])
        self.dynamic_projection = nn.Sequential(nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, cfg.d_model))
        nn.init.eye_(self.dynamic_projection[-1].weight); nn.init.zeros_(self.dynamic_projection[-1].bias)
    def _future_calendar(self, x):
        b, _, n, _ = x.shape; q = self.cfg.output_len
        minute = x[:, -1, :, 1].long(); day = x[:, -1, :, 2].long()
        if not torch.all(minute == minute[:, :1]) or not torch.all(day == day[:, :1]):
            raise ValueError("calendar channels must be consistent across nodes")
        total = day[:, :1] * self.cfg.slots_per_day + minute[:, :1] + torch.arange(1, q + 1, device=x.device)[None]
        fday = (total // self.cfg.slots_per_day) % 7; fminute = total % self.cfg.slots_per_day
        return fminute.unsqueeze(-1).expand(b, q, n), fday.unsqueeze(-1).expand(b, q, n)
    def forward(self, x, dynamic_context):
        b, p, n, _ = x.shape; q = self.cfg.output_len
        hist_cal = torch.stack((x[..., 2].long(), x[..., 1].long()), dim=-1)
        hist_ste = self.STEmbedding(hist_cal)
        history_speed = x[..., 0:1]
        # Keep legacy checkpoints on their original input scale. New runs can
        # standardize only the traffic channel using train-only statistics.
        if getattr(self.cfg, "normalize_input", False):
            history_speed = (history_speed - self.mean) / max(self.std, 1e-6)
        speed = self.FC_1(history_speed)
        # Legacy checkpoints used one daily field [B, N, D] replicated over
        # history.  The history-consistent variant supplies a causal sequence
        # [B, P, N, D], while keeping every learned module unchanged.
        if dynamic_context.ndim == 3:
            context = dynamic_context[:, None].expand(-1, p, -1, -1)
        elif dynamic_context.ndim == 4:
            if dynamic_context.shape[:3] != (b, p, n):
                raise ValueError(
                    f"dynamic_context must have shape [B,{p},{n},D], got {tuple(dynamic_context.shape)}"
                )
            context = dynamic_context
        else:
            raise ValueError("dynamic_context must have shape [B,N,D] or [B,P,N,D]")
        context = context.to(speed.dtype)
        # The same STEFF dynamic-field projection is used at every historical
        # position.  In sequence mode this is a genuinely time-varying,
        # causally available field rather than a repeated daily average.
        projected_context = self.dynamic_projection(context)
        hist_ste = hist_ste + projected_context
        hidden = self.STBlock_1(speed, hist_ste, mask=False)
        fminute, fday = self._future_calendar(x)
        future_cal = self.STEmbedding(torch.stack((fday, fminute), dim=-1))
        # Match the original STEFF decoder form ``STE_pred + ste_q`` without
        # introducing a new module.  The latest causal dynamic field is known
        # at forecast time, so it is safely used as a constant future prior.
        future_dynamic = projected_context[:, -1:].expand(-1, q, -1, -1)
        future_condition = future_cal + future_dynamic
        repeated = hidden[:, -1:].expand(-1, q, -1, -1)
        decoded = self.STBlock_2(torch.cat((repeated, future_condition), dim=1), None, mask=True)
        pred = self.FC_2(decoded[:, q:]) * self.std + self.mean
        return {"proposal": pred}
