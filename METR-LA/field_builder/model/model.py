import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import datetime



class Chomp1d(nn.Module):
    """
    extra dimension will be added by padding, remove it
    """

    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :, :-self.chomp_size].contiguous()


class FeedForward(nn.Module):
    def __init__(self, fea, res_ln=False):
        super(FeedForward, self).__init__()
        self.res_ln = res_ln
        self.L = len(fea) - 1
        self.linear = nn.ModuleList([nn.Linear(fea[i], fea[i + 1]) for i in range(self.L)])
        self.ln = nn.LayerNorm(fea[self.L], elementwise_affine=False)

    def forward(self, inputs):
        x = inputs
        for i in range(self.L):
            x = self.linear[i](x)
            if i != self.L - 1:
                x = F.relu(x)
        if self.res_ln:
            x = x + inputs
            x = self.ln(x)
        return x


class TemEmbedding(nn.Module):
    def __init__(self, D, cfg):
        super(TemEmbedding, self).__init__()
        self.cfg = cfg
        self.ff_te = FeedForward([self.cfg.slots_per_day + 7, D, D])
        self.ff_se = FeedForward([self.cfg.nodes, D, D])

    def forward(self, TE):
        '''
        TE: [B,T,2]
        return: [B,T,N,D]
        '''
        T = self.cfg.slots_per_day
        pos = torch.arange(self.cfg.nodes).unsqueeze(0).to(TE.device)
        SE = F.one_hot(pos.to(torch.int64), num_classes=self.cfg.nodes).unsqueeze(0).float()  # [1,N,N]
        SE = self.ff_se(SE)  # [1,1,N,D]

        # temporal embedding
        dayofweek = torch.empty(TE.shape[0], TE.shape[1], 7).to(TE.device)  # [B,T,7]
        timeofday = torch.empty(TE.shape[0], TE.shape[1], T).to(TE.device)  # [B,T,288]
        for i in range(TE.shape[0]):
            dayofweek[i] = F.one_hot(TE[:, :, 0, 0][i].to(torch.int64) % 7, 7)
        for j in range(TE.shape[0]):
            timeofday[j] = F.one_hot(TE[:, :, 0, 1][j].to(torch.int64) % T, T)
        TE = torch.cat((dayofweek, timeofday), dim=-1)  # [B,T,295]
        TE = TE.unsqueeze(dim=2)  # [B,T,1,295]
        TE = self.ff_te(TE)  # [B,T,1,F]

        return TE + SE  # [B,T,N,F]


class MinuteNodeEmbedding(nn.Module):
    """Calendar embedding for the daily experiment.

    It intentionally ignores ``day_of_week``.  The second input channel is
    still accepted in the same ``[day, minute]`` layout so old data archives
    remain readable, but only minute-of-day and node identity are encoded.
    """

    def __init__(self, D, cfg):
        super().__init__()
        self.cfg = cfg
        self.ff_te = FeedForward([self.cfg.slots_per_day, D, D])
        self.ff_se = FeedForward([self.cfg.nodes, D, D])

    def forward(self, TE):
        T = self.cfg.slots_per_day
        pos = torch.arange(self.cfg.nodes, device=TE.device).unsqueeze(0)
        SE = F.one_hot(pos.to(torch.int64), num_classes=self.cfg.nodes).float()
        SE = self.ff_se(SE).unsqueeze(1)  # [1,1,N,D]
        minute = TE[..., 1].long() % T
        timeofday = F.one_hot(minute, T).float()
        return self.ff_te(timeofday) + SE


class TemporalConvNet(nn.Module):
    def __init__(self, features, kernel_size=3, dropout=0.1, levels=1):
        super(TemporalConvNet, self).__init__()
        layers = []
        for i in range(levels):
            dilation_size = 2 ** i
            padding = (kernel_size - 1) * dilation_size
            self.conv = nn.Conv2d(features, features, (1, kernel_size), dilation=(1, dilation_size),
                                  padding=(0, padding))
            self.chomp = Chomp1d(padding)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(dropout)

            layers += [nn.Sequential(self.conv, self.chomp, self.relu, self.dropout)]
        self.tcn = nn.Sequential(*layers)

    def forward(self, xh):
        xh = self.tcn(xh.transpose(1, 3)).transpose(1, 3)
        return xh


class TemporalAttention(nn.Module):
    def __init__(self, heads, dims):
        super(TemporalAttention, self).__init__()
        features = heads * dims
        self.h = heads
        self.d = dims

        self.qfc = FeedForward([features, features])
        self.kfc = FeedForward([features, features])
        self.vfc = FeedForward([features, features])
        self.ofc = FeedForward([features, features])

        self.ln = nn.LayerNorm(features, elementwise_affine=False)
        self.ff = FeedForward([features, features, features], True)

    def forward(self, x, te, Mask=True):
        '''
        x: [B,T,N,F]
        te: [B,T,N,F]
        return: [B,T,N,F]
        '''
        if te is not None:
            x = x + te

        query = self.qfc(x)  # [B,T,N,F]
        key = self.kfc(x)  # [B,T,N,F]
        value = self.vfc(x)  # [B,T,N,F]

        query = torch.cat(torch.split(query, self.d, -1), 0).permute(0, 2, 1, 3)  # [k*B,T,N,d]
        key = torch.cat(torch.split(key, self.d, -1), 0).permute(0, 2, 3, 1)  # [k*B,N,d,T]
        value = torch.cat(torch.split(value, self.d, -1), 0).permute(0, 2, 1, 3)  # [k*B,N,T,d]

        attention = torch.matmul(query, key)  # [k*B,N,T,T]
        attention /= (self.d ** 0.5)  # scaled

        if Mask:
            batch_size = x.shape[0]
            num_steps = x.shape[1]
            num_vertexs = x.shape[2]
            mask = torch.ones(num_steps, num_steps).to(x.device)  # [T,T]
            mask = torch.tril(mask)  # [T,T]
            mask = torch.unsqueeze(torch.unsqueeze(mask, dim=0), dim=0)  # [1,1,T,T]
            mask = mask.repeat(self.h * batch_size, num_vertexs, 1, 1)  # [k*B,N,T,T]
            mask = mask.to(torch.bool)
            zero_vec = (-2 ** 15 + 1) * torch.ones_like(attention).to(x.device)  # [k*B,N,T,T]
            attention = torch.where(mask, attention, zero_vec)

        attention = F.softmax(attention, -1)  # [k*B,N,T,T]

        value = torch.matmul(attention, value)  # [k*B,N,T,d]

        value = torch.cat(torch.split(value, value.shape[0] // self.h, 0), -1).permute(0, 2, 1, 3)  # [B,T,N,F]
        value = self.ofc(value)
        value = value + x

        value = self.ln(value)

        return self.ff(value)


class STEFFTFormer(nn.Module):
    """
    输入:
        X: [B, P, N, 3]
           X[..., 0] = 历史交通速度/流量
           X[..., 1] = minute_of_day
           X[..., 2] = day_of_week
        E: [7, slots_per_day, N, d_model]
           外部提供的时空嵌入场

    输出:
        {
          'recon_past': [B, P, N, 1],
          'pred_future': [B, Q, N, 1],
          'full':       [B, P+Q, N, 1],
        }

    说明:
        1) 保持 3S-TBLN 的主体结构不变：Semantic Transformer + ST-Blocks +
           Bridge Attention + 双向重构/预测。
        2) 与原工程不同的是，forward 接口改为只接收 X 和 E。
        3) 原先由 last_week_speed + STEmbedding 提供的模式/时空条件，
           现在改为从外部时空嵌入场 E 中按时间索引检索得到。
        4) 具体卷积 / 线性映射参考 GMAN：统一改为 GMAN 风格的 Conv2d / FC。
    """

    def __init__(self, cfg, mean=0.0, std=1.0):
        super().__init__()
        self.cfg = cfg
        self.mean = mean
        self.std = std

        self.use_day_of_week = bool(getattr(cfg, "use_day_of_week", True))
        self.STEmbedding = (
            TemEmbedding(cfg.d_model, self.cfg)
            if self.use_day_of_week
            else MinuteNodeEmbedding(cfg.d_model, self.cfg)
        )
        self.STBlock_1 = TemporalAttention(cfg.num_heads, cfg.d_model // cfg.num_heads)
        self.STBlock_2 = TemporalAttention(cfg.num_heads, cfg.d_model // cfg.num_heads)
        # self.STBlock_1 = nn.Sequential(*[TemporalConvNet(cfg.d_model, kernel_size=3, dropout=0., levels=1) for _ in range(cfg.num_blocks)])
        # self.STBlock_2 = nn.Sequential(*[TemporalConvNet(cfg.d_model, kernel_size=3, dropout=0., levels=1) for _ in range(2)])
        self.FC_1 = FeedForward([1, cfg.d_model, cfg.d_model])
        self.FC_2 = FeedForward([cfg.d_model, cfg.d_model, 1])
        self.use_rast = bool(getattr(cfg, "use_rast", False))
        self.pattern_memory = None
        if self.use_rast:
            from .rast import RetrievalFusion

            self.retrieval_fusion = RetrievalFusion(
                d_model=cfg.d_model,
                num_heads=getattr(cfg, "rast_num_heads", cfg.num_heads),
                dropout=getattr(cfg, "dropout", 0.1),
            )

    def attach_pattern_memory(self, memory):
        """Attach a read-only training memory without putting it in state_dict."""
        from .rast import PatternMemory

        if not isinstance(memory, PatternMemory):
            raise TypeError("memory must be a model.rast.PatternMemory")
        if memory.dim != self.cfg.d_model:
            raise ValueError(
                f"Memory dim {memory.dim} must equal model dim {self.cfg.d_model}"
            )
        self.pattern_memory = memory

    def _gather_from_field(self, E, minute_of_day, day_of_week):
        """
        根据 day_of_week / minute_of_day 从时空嵌入场 E 中检索对应先验。

        minute_of_day: [B, T, N]
        day_of_week:   [B, T, N]
        返回:          [B, T, N, D]
        """
        b, t, n = minute_of_day.shape
        minute_idx = minute_of_day.long().clamp(0, self.cfg.slots_per_day - 1)
        day_idx = day_of_week.long().clamp(0, 7 - 1)
        node_idx = torch.arange(n, device=E.device).view(1, 1, n).expand(b, t, n)
        return E[day_idx, minute_idx, node_idx]

    def _infer_future_calendar_from_last_step(self, X):
        """
        根据历史最后一个时刻，推理未来 Q 步的 minute_of_day 和 day_of_week。
        """
        b, _, n, _ = X.shape
        q = self.cfg.output_len
        slots_per_day = self.cfg.slots_per_day
        days_per_week = 7

        last_minute_all = X[:, -1, :, 1].long()
        last_day_all = X[:, -1, :, 2].long()

        base_minute = last_minute_all[:, :1]
        base_day = last_day_all[:, :1]

        if not torch.all(last_minute_all == base_minute):
            raise ValueError("For each sample, minute_of_day at the last history step must be consistent across nodes")
        if not torch.all(last_day_all == base_day):
            raise ValueError("For each sample, day_of_week at the last history step must be consistent across nodes")

        last_minute = base_minute[:, 0]
        last_day = base_day[:, 0]

        offsets = torch.arange(1, q + 1, device=X.device).view(1, q)
        total_index = last_day[:, None] * slots_per_day + last_minute[:, None] + offsets

        future_day = (total_index // slots_per_day) % days_per_week
        future_minute = total_index % slots_per_day

        future_day = future_day.unsqueeze(-1).expand(b, q, n)
        future_minute = future_minute.unsqueeze(-1).expand(b, q, n)
        return future_minute, future_day

    def forward(self, X, E, pattern_query=None, query_time_index=None):

        p = self.cfg.input_len
        q = self.cfg.output_len

        if X.size(1) != p:
            raise ValueError('The temporal length of X must equal cfg.input_len')

        hist_speed = X[..., 0:1].float()
        hist_minute = X[..., 1].long()
        hist_day = X[..., 2].long()

        start_time = datetime.datetime.now()
        ste_p = self._gather_from_field(E, hist_minute, hist_day)
        future_minute, future_day = self._infer_future_calendar_from_last_step(X)
        ste_q = self._gather_from_field(E, future_minute, future_day)
        end_time = datetime.datetime.now()
        total_time = end_time - start_time

        # input
        x = self.FC_1(hist_speed)
        # STE
        ME, DE = torch.concatenate([hist_minute, future_minute], dim=1), torch.concatenate([hist_day, future_day],
                                                                                           dim=1)
        STE = self.STEmbedding(torch.cat((DE.unsqueeze(dim=-1), ME.unsqueeze(dim=-1)), dim=-1))
        STE_his = STE[:, :p]
        STE_pred = STE[:, p:]

        retrieval_info = None
        retrieval_condition = 0.0
        if self.use_rast:
            if self.pattern_memory is None:
                raise RuntimeError("RAST is enabled but no PatternMemory is attached")
            if pattern_query is None:
                raise ValueError(
                    "pattern_query [B,N,D] is required and must come from the "
                    "same parameter-fixed AlphaTraffic encoder used to build the memory"
                )
            result = self.pattern_memory.search(
                pattern_query,
                top_k=getattr(self.cfg, "rast_top_k", 8),
                query_time_index=query_time_index,
                candidate_scope=getattr(self.cfg, "rast_candidate_scope", "all"),
                exclusion_radius=getattr(self.cfg, "rast_exclusion_radius", 0),
                oversample=getattr(self.cfg, "rast_oversample", 16),
            )
            retrieval_condition, retrieval_gate = self.retrieval_fusion(
                pattern_query, result.values, result.scores
            )
            retrieval_condition = retrieval_condition[:, None, :, :]
            retrieval_info = {
                "indices": result.indices,
                "scores": result.scores,
                "gate": retrieval_gate,
            }

        # encoder
        enc_out = self.STBlock_1(x, ste_p + STE_his, Mask=False)  # [B, P, N, C_enc]
        B, P, N, D = enc_out.shape
        enc_out = enc_out[:, -1:]  # [B, 1, N, C_enc]
        enc_out = enc_out.expand(B, q, N, D)  # [B, Q, N, C_enc]
        # decoder
        future_condition = ste_q + STE_pred + retrieval_condition
        dec_out = self.STBlock_2(
            torch.concat([enc_out, future_condition], dim=1), None, Mask=True
        )  # [B, 2Q, N, C_enc]
        # output future
        pre_future = self.FC_2(dec_out[:, q:]) * self.std + self.mean

        return {
            'pred_future': pre_future,
            'infer_time': total_time,
            'retrieval': retrieval_info,
        }


class DynamicSTEFFEncoder(nn.Module):
    """STEFF core without any weekly embedding-field lookup.

    The module reuses the trainable STEFF blocks, but its forward signature has
    no ``E`` argument.  It consumes only the current observed traffic window
    and known calendar channels.  The calendar embedding is generated from the
    query itself; no weekly traffic template or weekly averaged field is read.

    ``proposal`` is exposed as an encoding feature/diagnostic only.  It is not
    added to the final prediction by :class:`DynamicDirectRAGForecaster`.
    """

    CORE_PREFIXES = (
        "STEmbedding.",
        "STBlock_1.",
        "STBlock_2.",
        "FC_1.",
        "FC_2.",
    )

    def __init__(self, cfg, mean=0.0, std=1.0):
        super().__init__()
        if cfg.input_len <= 0 or cfg.output_len <= 0:
            raise ValueError("input_len and output_len must be positive")
        if cfg.d_model <= 0 or cfg.d_model % cfg.num_heads != 0:
            raise ValueError("d_model must be positive and divisible by num_heads")
        self.cfg = cfg
        self.mean = float(mean)
        self.std = float(std)

        # Names intentionally match STEFFTFormer so its trained core weights
        # can be transplanted without touching the protected original code.
        self.use_day_of_week = bool(getattr(cfg, "use_day_of_week", True))
        self.STEmbedding = (
            TemEmbedding(cfg.d_model, cfg)
            if self.use_day_of_week
            else MinuteNodeEmbedding(cfg.d_model, cfg)
        )
        self.STBlock_1 = TemporalAttention(
            cfg.num_heads, cfg.d_model // cfg.num_heads
        )
        self.STBlock_2 = TemporalAttention(
            cfg.num_heads, cfg.d_model // cfg.num_heads
        )
        self.FC_1 = FeedForward([1, cfg.d_model, cfg.d_model])
        self.FC_2 = FeedForward([cfg.d_model, cfg.d_model, 1])
        self.query_projection = nn.Linear(cfg.d_model, cfg.d_model)
        nn.init.eye_(self.query_projection.weight)
        nn.init.zeros_(self.query_projection.bias)
        self.register_buffer("query_anchor_weight", torch.eye(cfg.d_model), persistent=False)
        self.register_buffer("query_anchor_bias", torch.zeros(cfg.d_model), persistent=False)
        self.dynamic_projection = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        nn.init.eye_(self.dynamic_projection[-1].weight)
        nn.init.zeros_(self.dynamic_projection[-1].bias)
        # Independent retrieval views.  Both views stay in the same 64-D
        # interface but emphasize different information before indexing:
        # temporal evolution versus cross-node spatial context.
        self.temporal_memory_projection = nn.Sequential(
            nn.LayerNorm(2 * cfg.d_model),
            nn.Linear(2 * cfg.d_model, cfg.d_model),
        )
        self.spatial_memory_projection = nn.Sequential(
            nn.LayerNorm(2 * cfg.d_model),
            nn.Linear(2 * cfg.d_model, cfg.d_model),
        )
        with torch.no_grad():
            for projection in (
                self.temporal_memory_projection[-1],
                self.spatial_memory_projection[-1],
            ):
                projection.weight.zero_()
                projection.weight[:, : cfg.d_model].copy_(
                    torch.eye(cfg.d_model)
                )
                projection.bias.zero_()

    def load_steff_core(self, checkpoint, *, include_dynamic_projection=False):
        """Load the STEFF core and, for the daily path, its trained field adapter."""

        if isinstance(checkpoint, nn.Module):
            source = checkpoint.state_dict()
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            source = checkpoint["state_dict"]
        elif isinstance(checkpoint, dict) and "model" in checkpoint:
            source = checkpoint["model"]
        elif isinstance(checkpoint, dict):
            source = checkpoint
        else:
            raise TypeError("checkpoint must be a module or state-dict mapping")

        transfer_prefixes = self.CORE_PREFIXES + (
            ("dynamic_projection.",) if include_dynamic_projection else ()
        )
        core = {
            name: value
            for name, value in source.items()
            if name.startswith(transfer_prefixes)
        }
        expected = {
            name
            for name in self.state_dict()
            if name.startswith(transfer_prefixes)
        }
        missing_core = sorted(expected.difference(core))
        unexpected_core = sorted(set(core).difference(expected))
        if missing_core or unexpected_core:
            raise ValueError(
                "incompatible STEFF core checkpoint; "
                f"missing={missing_core}, unexpected={unexpected_core}"
            )
        result = self.load_state_dict(core, strict=False)
        non_query_missing = [
            name
            for name in result.missing_keys
            if not (
                name.startswith("query_projection.")
                or name.startswith("dynamic_projection.")
                or name.startswith("temporal_memory_projection.")
                or name.startswith("spatial_memory_projection.")
            )
        ]
        if non_query_missing or result.unexpected_keys:
            raise ValueError(
                "failed to transplant STEFF core; "
                f"missing={non_query_missing}, "
                f"unexpected={result.unexpected_keys}"
            )
        return {
            "loaded_keys": len(core),
            "new_keys": sorted(result.missing_keys),
        }

    def snapshot_query_anchor(self):
        with torch.no_grad():
            self.query_anchor_weight.copy_(self.query_projection.weight)
            self.query_anchor_bias.copy_(self.query_projection.bias)

    def freeze_transplanted_core(self):
        """Freeze reused STEFF modules while leaving the new adapter trainable."""

        for name, parameter in self.named_parameters():
            if name.startswith(self.CORE_PREFIXES):
                parameter.requires_grad_(False)

    def _infer_future_calendar(self, X):
        b, _, n, _ = X.shape
        last_minute_all = X[:, -1, :, 1].long()
        last_day_all = X[:, -1, :, 2].long()
        base_minute = last_minute_all[:, :1]
        base_day = last_day_all[:, :1]
        if not torch.all(last_minute_all == base_minute):
            raise ValueError(
                "minute_of_day must be consistent across nodes per sample"
            )
        if not torch.all(last_day_all == base_day):
            raise ValueError(
                "day_of_week must be consistent across nodes per sample"
            )
        offsets = torch.arange(
            1, self.cfg.output_len + 1, device=X.device
        ).view(1, -1)
        total = (
            base_day[:, 0, None] * self.cfg.slots_per_day
            + base_minute[:, 0, None]
            + offsets
        )
        future_day = (total // self.cfg.slots_per_day) % 7
        future_minute = total % self.cfg.slots_per_day
        return (
            future_minute.unsqueeze(-1).expand(b, -1, n),
            future_day.unsqueeze(-1).expand(b, -1, n),
        )

    def build_causal_dynamic_field(self, X):
        """Build a dynamic field from the observed window only.

        This replaces the transitional ``rast_queries.npz`` path.  The field
        is deterministic given the current history and calendar channels, and
        its cumulative statistic is causal: timestep ``t`` never uses any
        observation after ``t``.  It is intentionally built before
        ``STBlock_1`` so it cannot depend on a future target or on a stale
        external query cache.
        """
        hist_speed = X[..., 0:1].float()
        hist_minute = X[..., 1].long()
        hist_day = X[..., 2].long()
        calendar = torch.stack((hist_day, hist_minute), dim=-1)
        speed_hidden = self.FC_1(hist_speed)
        calendar_hidden = self.STEmbedding(calendar)
        base = speed_hidden + calendar_hidden
        cumulative = torch.cumsum(base, dim=1)
        counts = torch.arange(
            1, X.shape[1] + 1, device=X.device, dtype=base.dtype
        ).view(1, -1, 1, 1)
        causal_mean = cumulative / counts
        return F.layer_norm(base + causal_mean, (base.shape[-1],))

    def encode_history(self, X, dynamic_context=None, daily_context=None):
        """Encode a dynamic history window into one normalized key per node."""

        if X.ndim != 4 or X.shape[-1] != 3:
            raise ValueError("X must be [B,P,N,3]")
        if X.shape[1] != self.cfg.input_len:
            raise ValueError(
                f"X history length {X.shape[1]} != {self.cfg.input_len}"
            )
        if X.shape[2] != self.cfg.nodes:
            raise ValueError(f"X nodes {X.shape[2]} != {self.cfg.nodes}")

        hist_speed = X[..., 0:1].float()
        hist_minute = X[..., 1].long()
        hist_day = X[..., 2].long()
        calendar = torch.stack((hist_day, hist_minute), dim=-1)
        dynamic_input = self.FC_1(hist_speed)
        calendar_node_encoding = self.STEmbedding(calendar)
        if dynamic_context is not None and daily_context is not None:
            raise ValueError("provide at most one of dynamic_context and daily_context")
        if daily_context is not None:
            expected_daily = (X.shape[0], self.cfg.nodes, self.cfg.d_model)
            if tuple(daily_context.shape) != expected_daily:
                raise ValueError(
                    "daily_context must be aligned [B,N,D]; "
                    f"got {tuple(daily_context.shape)}, expected {expected_daily}"
                )
            dynamic_context = daily_context[:, None].expand(
                -1, self.cfg.input_len, -1, -1
            )
        if dynamic_context is None:
            base = dynamic_input + calendar_node_encoding
            cumulative = torch.cumsum(base, dim=1)
            counts = torch.arange(
                1, X.shape[1] + 1, device=X.device, dtype=base.dtype
            ).view(1, -1, 1, 1)
            dynamic_context = F.layer_norm(
                base + cumulative / counts, (base.shape[-1],)
            )
        if dynamic_context is not None:
            expected = (
                X.shape[0],
                self.cfg.input_len,
                self.cfg.nodes,
                self.cfg.d_model,
            )
            if dynamic_context.shape != expected:
                raise ValueError(
                    "dynamic_context must be aligned [B,P,N,D]; "
                    f"got {tuple(dynamic_context.shape)}, expected {expected}"
                )
            dynamic_condition = self.dynamic_projection(
                dynamic_context.to(
                    device=X.device, dtype=dynamic_input.dtype
                )
            )
            calendar_node_encoding = (
                calendar_node_encoding + dynamic_condition
            )
        history_hidden = self.STBlock_1(
            dynamic_input, calendar_node_encoding, Mask=False
        )
        query = F.normalize(
            self.query_projection(history_hidden[:, -1]), dim=-1
        )
        query_anchor = F.normalize(
            F.linear(history_hidden[:, -1], self.query_anchor_weight, self.query_anchor_bias),
            dim=-1,
        )
        return {
            "history_hidden": history_hidden,
            "query": query,
            "query_anchor": query_anchor,
        }

    def encode_memory_banks(self, X, dynamic_context=None, daily_context=None):
        """Encode the shared Query and independent temporal/spatial Keys.

        The temporal view compares each node's recent evolution with historical
        evolution.  The spatial view compares each node against the current
        network-level context.  Both outputs are node-level [B,N,D] vectors;
        they are separate retrieval spaces and are never mixed with the old
        AlphaTraffic cache directly.
        """
        encoded = self.encode_history(
            X, dynamic_context=dynamic_context, daily_context=daily_context
        )
        hidden = encoded["history_hidden"]
        last_hidden = hidden[:, -1]
        temporal_reference = hidden.mean(dim=1)
        temporal_feature = torch.cat(
            (last_hidden, last_hidden - temporal_reference), dim=-1
        )
        network_reference = last_hidden.mean(dim=1, keepdim=True)
        spatial_feature = torch.cat(
            (last_hidden, last_hidden - network_reference), dim=-1
        )
        temporal_key = F.normalize(
            self.temporal_memory_projection(temporal_feature), dim=-1
        )
        spatial_key = F.normalize(
            self.spatial_memory_projection(spatial_feature), dim=-1
        )
        return {
            "query": encoded["query"],
            "temporal_key": temporal_key,
            "spatial_key": spatial_key,
            "history_hidden": hidden,
        }

    def forward(self, X, dynamic_context=None, daily_context=None):
        encoded = self.encode_history(
            X, dynamic_context=dynamic_context, daily_context=daily_context
        )
        future_minute, future_day = self._infer_future_calendar(X)
        future_calendar = torch.stack(
            (future_day, future_minute), dim=-1
        )
        future_condition = self.STEmbedding(future_calendar)
        last_hidden = encoded["history_hidden"][:, -1:]
        repeated_hidden = last_hidden.expand(
            -1, self.cfg.output_len, -1, -1
        )
        decoded = self.STBlock_2(
            torch.cat((repeated_hidden, future_condition), dim=1),
            None,
            Mask=True,
        )
        proposal_hidden = decoded[:, self.cfg.output_len :]
        proposal = self.FC_2(proposal_hidden) * self.std + self.mean
        return {
            **encoded,
            "proposal_hidden": proposal_hidden,
            "proposal": proposal,
        }


class DynamicTopKFusion(nn.Module):
    """Fuse Top-k keys and absolute futures with horizon-aware utility scores.

    The original implementation used one candidate distribution for all
    forecast steps.  This version keeps the old API but can additionally learn
    a candidate distribution for every horizon, a confidence/entropy gate, and
    a small utility score based on the retrieved trajectory itself.
    """

    def __init__(
        self,
        d_model,
        output_len,
        dropout=0.1,
        temperature=0.1,
        horizon_aware=True,
        node_horizon_gate=True,
        utility_weight=0.15,
        adapter_rank=16,
        use_gate=False,
        use_branch_gate=True,
        use_confidence_gate=False,
    ):
        super().__init__()
        if d_model <= 0 or output_len <= 0 or temperature <= 0:
            raise ValueError("invalid fusion dimensions or temperature")
        self.d_model = int(d_model)
        self.output_len = int(output_len)
        self.temperature = float(temperature)
        self.horizon_aware = bool(horizon_aware)
        self.node_horizon_gate = bool(node_horizon_gate)
        self.utility_weight = float(utility_weight)
        self.use_gate = bool(use_confidence_gate or use_gate)
        self.query_projection = nn.Linear(d_model, d_model, bias=False)
        self.key_projection = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.query_projection.weight)
        nn.init.eye_(self.key_projection.weight)
        self.score_prior_logit = nn.Parameter(
            torch.tensor(math.log(0.7 / 0.3), dtype=torch.float32)
        )
        rank = max(1, min(int(adapter_rank), int(d_model)))
        self.query_adapter = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, rank),
            nn.GELU(),
            nn.Linear(rank, d_model),
        )
        self.key_adapter = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, rank),
            nn.GELU(),
            nn.Linear(rank, d_model),
        )
        # Zero initialization makes the adapter an identity-preserving,
        # trainable retriever correction at the start of fine-tuning.
        nn.init.zeros_(self.query_adapter[-1].weight)
        nn.init.zeros_(self.query_adapter[-1].bias)
        nn.init.zeros_(self.key_adapter[-1].weight)
        nn.init.zeros_(self.key_adapter[-1].bias)
        self.value_encoder = nn.Sequential(
            nn.LayerNorm(output_len),
            nn.Linear(output_len, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.learned_score = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.horizon_score = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, output_len),
        )
        utility_hidden = max(8, d_model // 2)
        self.utility_score = nn.Sequential(
            nn.LayerNorm(6),
            nn.Linear(6, utility_hidden),
            nn.GELU(),
            nn.Linear(utility_hidden, 1),
        )
        self.context_projection = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.confidence_gate = nn.Sequential(
            nn.LayerNorm(2 * d_model + 2),
            nn.Linear(2 * d_model + 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, output_len if node_horizon_gate else 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        query,
        candidate_keys,
        candidate_values,
        candidate_scores=None,
        candidate_valid=None,
        candidate_quality=None,
    ):
        if query.ndim != 3:
            raise ValueError("query must be [B,N,D]")
        if candidate_keys.ndim != 4:
            raise ValueError("candidate_keys must be [B,N,K,D]")
        if candidate_values.ndim != 4:
            raise ValueError("candidate_values must be [B,N,K,Q]")
        b, n, k, d = candidate_keys.shape
        if k <= 0:
            raise ValueError("at least one candidate is required")
        if query.shape != (b, n, d) or d != self.d_model:
            raise ValueError("query/candidate key shapes are incompatible")
        if candidate_values.shape != (b, n, k, self.output_len):
            raise ValueError("candidate future shape is incompatible")

        if candidate_valid is None:
            candidate_valid = torch.ones(
                (b, n, k), dtype=torch.bool, device=query.device
            )
        else:
            candidate_valid = candidate_valid.to(
                device=query.device, dtype=torch.bool
            )
            if candidate_valid.shape != (b, n, k):
                raise ValueError("candidate_valid must be [B,N,K]")
        if candidate_quality is None:
            candidate_quality = torch.ones(
                (b, n, k), dtype=query.dtype, device=query.device
            )
        else:
            candidate_quality = candidate_quality.to(
                device=query.device, dtype=query.dtype
            )
            if candidate_quality.shape != (b, n, k):
                raise ValueError("candidate_quality must be [B,N,K]")

        q_base = self.query_projection(query)
        k_base = self.key_projection(candidate_keys)
        q_hidden = F.normalize(q_base + self.query_adapter(q_base), dim=-1)
        k_hidden = F.normalize(k_base + self.key_adapter(k_base), dim=-1)
        q_expanded = q_hidden.unsqueeze(2).expand(-1, -1, k, -1)
        interaction = q_expanded * k_hidden
        joint = torch.cat((q_expanded, k_hidden, interaction), dim=-1)
        learned_logits = self.learned_score(joint).squeeze(-1)
        current_scores = torch.sum(q_expanded * k_hidden, dim=-1)
        if candidate_scores is None:
            candidate_scores = (query.unsqueeze(2) * candidate_keys).sum(-1)
        if candidate_scores.shape != (b, n, k):
            raise ValueError("candidate_scores must be [B,N,K]")
        # Utility features are intentionally label-free: the retriever can
        # prefer trajectories with a coherent level, slope and endpoint while
        # the final forecast loss still trains the whole fusion layer.
        first = candidate_values[..., 0]
        last = candidate_values[..., -1]
        delta = candidate_values[..., 1:] - candidate_values[..., :-1]
        utility_features = torch.stack(
            (
                candidate_values.mean(dim=-1),
                candidate_values.std(dim=-1, unbiased=False),
                first,
                last,
                delta.mean(dim=-1) if candidate_values.shape[-1] > 1 else last - first,
                candidate_quality,
            ),
            dim=-1,
        )
        utility = self.utility_score(utility_features).squeeze(-1)
        score_prior_weight = torch.sigmoid(self.score_prior_logit)
        # Cached arrays use -inf for padded candidates.  Never multiply that
        # sentinel by a trainable score-prior weight: its derivative would be
        # non-finite even though the candidate is masked out later.
        finite_candidate_scores = torch.where(
            candidate_valid & torch.isfinite(candidate_scores),
            candidate_scores,
            current_scores,
        )
        mixed_scores = (
            score_prior_weight * finite_candidate_scores
            + (1.0 - score_prior_weight) * current_scores
        )
        logits = mixed_scores / self.temperature + learned_logits
        logits = logits + self.utility_weight * utility
        logits = logits.masked_fill(~candidate_valid, -torch.inf)
        any_valid = candidate_valid.any(dim=-1, keepdim=True)

        if self.horizon_aware:
            horizon_logits = self.horizon_score(joint).permute(0, 1, 3, 2)
            horizon_logits = horizon_logits + logits.unsqueeze(2)
            valid_horizon = candidate_valid.unsqueeze(2)
            safe_horizon_logits = torch.where(
                valid_horizon.any(dim=-1, keepdim=True),
                horizon_logits,
                torch.zeros_like(horizon_logits),
            )
            horizon_weights = torch.softmax(safe_horizon_logits, dim=-1)
            horizon_weights = horizon_weights * valid_horizon.to(horizon_weights.dtype)
            horizon_weights = horizon_weights / horizon_weights.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-12)
            weights = horizon_weights.mean(dim=2)
        else:
            safe_logits = torch.where(any_valid, logits, torch.zeros_like(logits))
            weights = torch.softmax(safe_logits, dim=-1)
            weights = weights * candidate_valid.to(weights.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            horizon_weights = weights.unsqueeze(2).expand(-1, -1, self.output_len, -1)

        value_hidden = self.value_encoder(candidate_values)
        key_context = torch.sum(weights.unsqueeze(-1) * k_hidden, dim=2)
        value_context = torch.sum(
            weights.unsqueeze(-1) * value_hidden, dim=2
        )
        context = self.context_projection(
            torch.cat((key_context, value_context), dim=-1)
        )
        context = context * any_valid.to(context.dtype)
        retrieved_curve = torch.einsum(
            "bnhk,bnkh->bnh", horizon_weights, candidate_values
        )
        # Retrieval evidence is also exposed to the cross-bank reliability
        # router.  These statistics are label-free and can be computed from a
        # cached candidate set, so they do not require rebuilding memory.
        valid_ratio = candidate_valid.to(query.dtype).mean(dim=-1)
        quality_mean = torch.sum(weights * candidate_quality, dim=-1)
        safe_candidate_scores = mixed_scores.masked_fill(~candidate_valid, -1e4)
        if k > 1:
            top_two_scores = torch.topk(safe_candidate_scores, k=2, dim=-1).values
            score_margin = top_two_scores[..., 0] - top_two_scores[..., 1]
            score_margin = score_margin * (candidate_valid.sum(dim=-1) > 1).to(score_margin.dtype)
        else:
            score_margin = torch.zeros_like(valid_ratio)
        candidate_curve = candidate_values.permute(0, 1, 3, 2)
        curve_delta = candidate_curve - retrieved_curve.unsqueeze(-1)
        horizon_disagreement = torch.sum(
            horizon_weights * curve_delta.square(), dim=-1
        )
        disagreement = horizon_disagreement.mean(dim=-1)
        confidence_h = torch.where(
            horizon_weights.sum(dim=-1) > 0,
            horizon_weights.max(dim=-1).values,
            torch.zeros_like(horizon_weights[..., 0]),
        )
        confidence = confidence_h.mean(dim=-1)
        safe_h = horizon_weights.clamp_min(1e-12)
        entropy_h = -torch.sum(horizon_weights * safe_h.log(), dim=-1)
        entropy = entropy_h.mean(dim=-1)
        # Cache-reusable evidence for the reliability router.  These features
        # use only the retrieved keys, scores and futures; no new spatial
        # index is required.  ``score_alignment`` is a soft semantic/dynamic
        # compatibility proxy, while ``horizon_consistency`` downweights
        # candidate sets whose futures disagree at a particular horizon.
        score_alignment = torch.sum(
            weights * mixed_scores.masked_fill(~candidate_valid, 0.0), dim=-1
        )
        score_alignment = ((score_alignment + 1.0) * 0.5).clamp(0.0, 1.0)
        horizon_consistency = 1.0 / (1.0 + horizon_disagreement.clamp_min(0.0))
        consistency = horizon_consistency.mean(dim=-1)
        if self.use_gate:
            gate = self.confidence_gate(
                torch.cat((query, context, confidence.unsqueeze(-1), entropy.unsqueeze(-1)), dim=-1)
            )
        else:
            gate = torch.zeros(
                (*query.shape[:2], self.output_len if self.node_horizon_gate else 1),
                dtype=query.dtype,
                device=query.device,
            )
        return {
            "context": context,
            "retrieved_curve": retrieved_curve,
            # Keep the cached candidate tensors available to the collaborative
            # router.  They are already present in memory and exposing them
            # here does not trigger another retrieval or cache rebuild.
            "candidate_keys": candidate_keys,
            "candidate_values": candidate_values,
            "candidate_scores": candidate_scores,
            "current_scores": current_scores,
            "mixed_scores": mixed_scores,
            "score_prior_weight": score_prior_weight,
            "candidate_valid": candidate_valid,
            "candidate_quality": candidate_quality,
            "weights": weights,
            "horizon_weights": horizon_weights,
            "confidence": confidence,
            "horizon_confidence": confidence_h,
            "entropy": entropy,
            "horizon_entropy": entropy_h,
            "utility_scores": utility,
            "valid_ratio": valid_ratio,
            "quality_mean": quality_mean,
            "score_margin": score_margin,
            "disagreement": disagreement,
            "horizon_disagreement": horizon_disagreement,
            "horizon_consistency": horizon_consistency,
            "consistency": consistency,
            "score_alignment": score_alignment,
            "gate": gate,
            "valid": any_valid.squeeze(-1),
        }


class DynamicDirectRAGForecaster(nn.Module):
    """Weekly-field-free STEFF encoding followed by direct RAG forecasting.

    Search is deliberately kept outside this module so exact cosine, FAISS,
    Top-4 and Top-8 retrieval can share the same predictor.  This module takes
    already retrieved dynamic keys and their *absolute* historical futures.
    The final forecast is produced by ``direct_head`` with no baseline-plus-
    residual path.
    """

    def __init__(
        self,
        cfg,
        mean=0.0,
        std=1.0,
        dropout=0.1,
        retrieval_temperature=0.1,
        fusion_mode="late",
        horizon_aware=True,
        node_horizon_gate=True,
        utility_weight=0.15,
        adapter_rank=16,
        use_gate=False,
        use_branch_gate=True,
        use_confidence_gate=False,
        loss_risk_gate=False,
        collaborative_gate=False,
        branch_dropout=0.0,
    ):
        super().__init__()
        if std <= 0:
            raise ValueError("std must be positive")
        self.cfg = cfg
        self.mean = float(mean)
        self.std = float(std)
        self.encoder = DynamicSTEFFEncoder(cfg, mean=mean, std=std)
        self.fusion_mode = str(fusion_mode)
        self.horizon_aware = bool(horizon_aware)
        self.node_horizon_gate = bool(node_horizon_gate)
        self.use_gate = bool(use_confidence_gate or use_gate)
        self.use_branch_gate = bool(use_branch_gate)
        self.loss_risk_gate = bool(loss_risk_gate)
        self.collaborative_gate = bool(collaborative_gate)
        self.branch_dropout = float(branch_dropout)
        if self.loss_risk_gate and self.collaborative_gate:
            raise ValueError("loss_risk_gate and collaborative_gate are mutually exclusive")
        if not 0.0 <= self.branch_dropout < 1.0:
            raise ValueError("branch_dropout must be in [0, 1)")
        fusion_kwargs = dict(
            dropout=dropout,
            temperature=retrieval_temperature,
            horizon_aware=horizon_aware,
            node_horizon_gate=node_horizon_gate,
            utility_weight=utility_weight,
            adapter_rank=adapter_rank,
            use_gate=use_confidence_gate or use_gate,
        )
        self.retrieval_fusion = DynamicTopKFusion(
            cfg.d_model,
            cfg.output_len,
            **fusion_kwargs,
        )
        self.temporal_fusion = DynamicTopKFusion(cfg.d_model, cfg.output_len, **fusion_kwargs)
        self.spatial_fusion = DynamicTopKFusion(cfg.d_model, cfg.output_len, **fusion_kwargs)
        branch_out = cfg.output_len if node_horizon_gate else 1
        self.branch_gate = nn.Sequential(
            nn.LayerNorm(3 * cfg.d_model + 2),
            nn.Linear(3 * cfg.d_model + 2, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, 2 * branch_out),
        )
        self.horizon_embedding = nn.Parameter(torch.zeros(cfg.output_len, cfg.d_model))
        self.curve_projection = nn.Linear(1, cfg.d_model)
        self.direct_decoder = nn.Sequential(
            nn.LayerNorm(4 * cfg.d_model),
            nn.Linear(4 * cfg.d_model, 2 * cfg.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * cfg.d_model, cfg.d_model),
            nn.GELU(),
        )
        self.direct_head = nn.Linear(cfg.d_model, 1)
        if self.loss_risk_gate:
            # Branch auxiliary predictions are diagnostics/optional regularizers.
            # The main forecast always uses the shared fused direct decoder.
            gate_feature_dim = 3 * cfg.d_model + 6
            self.low_rank_gate_node = nn.Sequential(
                nn.LayerNorm(gate_feature_dim),
                nn.Linear(gate_feature_dim, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, 2),
            )
            self.low_rank_gate_horizon = nn.Sequential(
                nn.LayerNorm(gate_feature_dim),
                nn.Linear(gate_feature_dim, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, 2 * cfg.output_len),
            )
            self.low_rank_gate_bias = nn.Parameter(torch.zeros(2))
            self.branch_decoder = nn.Sequential(
                nn.LayerNorm(4 * cfg.d_model),
                nn.Linear(4 * cfg.d_model, 2 * cfg.d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2 * cfg.d_model, cfg.d_model),
                nn.GELU(),
            )
            self.branch_aux_head = nn.Linear(cfg.d_model, 1)
            # Retained for checkpoint compatibility with the earlier
            # loss-risk implementation; the fused direct path below does not
            # use these modules for prediction.
            self.joint_decoder = nn.Sequential(
                nn.LayerNorm(3 * cfg.d_model),
                nn.Linear(3 * cfg.d_model, 2 * cfg.d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2 * cfg.d_model, cfg.d_model),
                nn.GELU(),
            )
            self.joint_head = nn.Linear(cfg.d_model, 1)
            # Start from equal retention and let the risk loss, not random
            # logits, determine the early temporal/spatial preference.
            nn.init.zeros_(self.low_rank_gate_node[-1].weight)
            nn.init.zeros_(self.low_rank_gate_node[-1].bias)
            nn.init.zeros_(self.low_rank_gate_horizon[-1].weight)
            nn.init.zeros_(self.low_rank_gate_horizon[-1].bias)
        if self.collaborative_gate:
            adapter_rank = max(4, min(16, cfg.d_model // 2))
            self.prediction_hidden_adapter = nn.Sequential(
                nn.LayerNorm(cfg.d_model),
                nn.Linear(cfg.d_model, adapter_rank),
                nn.GELU(),
                nn.Linear(adapter_rank, cfg.d_model),
            )
            self.prediction_query_adapter = nn.Sequential(
                nn.LayerNorm(cfg.d_model),
                nn.Linear(cfg.d_model, adapter_rank),
                nn.GELU(),
                nn.Linear(adapter_rank, cfg.d_model),
            )
            # Each branch receives an independent reliability estimate.  It is
            # intentionally a sigmoid rather than a two-way softmax: temporal
            # and spatial evidence may both be useful, while the frozen STEFF
            # proposal remains a safe no-memory fallback.
            # Each bank contributes six legacy evidence values plus
            # consistency and score-alignment features.  The extra features
            # are computed from cached candidates and preserve cache reuse.
            evidence_dim = 3 * cfg.d_model + 16
            self.pair_summary_dim = cfg.d_model + 6
            horizon_evidence_dim = 3 * cfg.d_model + 24 + self.pair_summary_dim
            self.collaborative_reliability_node = nn.Sequential(
                nn.LayerNorm(evidence_dim),
                nn.Linear(evidence_dim, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, 4),
            )
            self.collaborative_reliability_horizon = nn.Sequential(
                nn.LayerNorm(horizon_evidence_dim),
                nn.Linear(horizon_evidence_dim, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, 4),
            )
            self.horizon_gate_embedding = nn.Parameter(
                torch.zeros(cfg.output_len, 8)
            )
            self.collaborative_reliability_bias = nn.Parameter(
                torch.tensor([1.0, 0.0, 0.0, -0.5])
            )
            # Cache-reusable candidate-level temporal/spatial compatibility.
            # The pair router sees the current query scene and the already
            # retrieved candidate keys/future curves, so it can reject
            # semantically incompatible pairs before aggregation.
            self.pair_descriptor_dim = 6
            self.pair_feature_dim = 3 * cfg.d_model + 3 * self.pair_descriptor_dim
            self.pair_rank = 8
            self.pair_compatibility = nn.Sequential(
                nn.LayerNorm(self.pair_feature_dim),
                nn.Linear(self.pair_feature_dim, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, 1),
            )
            # Soft cache-reusable mask; zero initialization keeps the
            # starting pair distribution unchanged.
            self.pair_soft_mask = nn.Sequential(
                nn.LayerNorm(self.pair_feature_dim),
                nn.Linear(self.pair_feature_dim, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, 1),
            )
            self.pair_context_projection = nn.Sequential(
                nn.LayerNorm(self.pair_feature_dim),
                nn.Linear(self.pair_feature_dim, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model),
            )
            self.pair_horizon_coeff = nn.Linear(
                self.pair_feature_dim, self.pair_rank, bias=False
            )
            self.pair_horizon_basis = nn.Parameter(
                torch.zeros(cfg.output_len, self.pair_rank)
            )
            self.pair_compatibility_temperature = 0.20
            self.pair_compatibility_weight = 0.5
            self.pair_soft_mask_floor = 0.05
            self.pair_soft_mask_strength = 1.0
            self.spatial_delay_max_steps = 6
            self.spatial_delay_head = nn.Sequential(
                nn.LayerNorm(2 * cfg.d_model + self.pair_descriptor_dim),
                nn.Linear(2 * cfg.d_model + self.pair_descriptor_dim, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, self.spatial_delay_max_steps + 1),
            )
            self.shared_scene_projection = nn.Sequential(
                nn.LayerNorm(3 * cfg.d_model),
                nn.Linear(3 * cfg.d_model, cfg.d_model),
                nn.GELU(),
            )
            self.temporal_private_projection = nn.Sequential(
                nn.LayerNorm(2 * cfg.d_model),
                nn.Linear(2 * cfg.d_model, cfg.d_model),
                nn.GELU(),
            )
            self.spatial_private_projection = nn.Sequential(
                nn.LayerNorm(2 * cfg.d_model),
                nn.Linear(2 * cfg.d_model, cfg.d_model),
                nn.GELU(),
            )
            self.interaction_curve_head = nn.Sequential(
                nn.LayerNorm(2 * cfg.d_model + 4),
                nn.Linear(2 * cfg.d_model + 4, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, 1),
            )
            self.interaction_curve_router = nn.Sequential(
                nn.LayerNorm(2 * cfg.d_model + 4),
                nn.Linear(2 * cfg.d_model + 4, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, 3),
            )
            self.horizon_mixer_dilations = (1, 2, 4, 8)
            self.horizon_mixer_depthwise = nn.ModuleList(
                [nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3,
                           dilation=dilation, groups=cfg.d_model)
                 for dilation in self.horizon_mixer_dilations]
            )
            self.horizon_mixer_pointwise = nn.ModuleList(
                [nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=1)
                 for _ in self.horizon_mixer_dilations]
            )
            # Explicit candidate dynamics: level, first difference and
            # second difference are projected before decoding.  This is a
            # representation of retrieved trajectories, not a prediction
            # residual expert.
            self.curve_dynamics_projection = nn.Sequential(
                nn.LayerNorm(3),
                nn.Linear(3, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model),
            )
            # Horizon-conditioned decoder adapter.  Its last layer starts at
            # zero so the new decoder initially preserves the existing direct
            # decoder while learning horizon-specific behavior.
            self.horizon_conditioned_decoder = nn.Sequential(
                nn.LayerNorm(2 * cfg.d_model),
                nn.Linear(2 * cfg.d_model, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model),
            )
            self.horizon_head_scale = nn.Parameter(torch.ones(cfg.output_len, cfg.d_model))
            self.horizon_head_bias = nn.Parameter(torch.zeros(cfg.output_len, cfg.d_model))
            # Causal hidden-state update across the 48 decoder steps.  The
            # update is bounded and initialized close to identity, avoiding a
            # recursively accumulated value residual.
            self.causal_state_gate = nn.Sequential(
                nn.LayerNorm(2 * cfg.d_model),
                nn.Linear(2 * cfg.d_model, cfg.d_model),
            )
            self.causal_state_candidate = nn.Sequential(
                nn.LayerNorm(2 * cfg.d_model),
                nn.Linear(2 * cfg.d_model, cfg.d_model),
                nn.Tanh(),
            )
            nn.init.constant_(self.causal_state_gate[-1].bias, -2.0)
            # Direct prediction experts.  They predict absolute futures in
            # the same output space; no proposal-plus-correction residual is
            # used in the collaborative path.
            self.collaborative_temporal_head = nn.Linear(cfg.d_model, 1)
            self.collaborative_spatial_head = nn.Linear(cfg.d_model, 1)
            self.collaborative_interaction_head = nn.Linear(cfg.d_model, 1)
            nn.init.zeros_(self.collaborative_reliability_node[-1].weight)
            nn.init.zeros_(self.collaborative_reliability_node[-1].bias)
            nn.init.zeros_(self.collaborative_reliability_horizon[-1].weight)
            nn.init.zeros_(self.collaborative_reliability_horizon[-1].bias)
            nn.init.zeros_(self.prediction_hidden_adapter[-1].weight)
            nn.init.zeros_(self.prediction_hidden_adapter[-1].bias)
            nn.init.zeros_(self.prediction_query_adapter[-1].weight)
            nn.init.zeros_(self.prediction_query_adapter[-1].bias)
            nn.init.zeros_(self.interaction_curve_head[-1].weight)
            nn.init.zeros_(self.interaction_curve_head[-1].bias)
            nn.init.zeros_(self.interaction_curve_router[-1].weight)
            with torch.no_grad():
                self.interaction_curve_router[-1].bias.copy_(
                    torch.tensor([0.0, 0.0, -2.0])
                )
            nn.init.zeros_(self.pair_compatibility[-1].weight)
            nn.init.zeros_(self.pair_compatibility[-1].bias)
            nn.init.zeros_(self.pair_soft_mask[-1].weight)
            nn.init.zeros_(self.pair_soft_mask[-1].bias)
            nn.init.zeros_(self.pair_horizon_coeff.weight)
            nn.init.normal_(self.pair_horizon_basis, mean=0.0, std=0.02)
            nn.init.zeros_(self.spatial_delay_head[-1].weight)
            nn.init.zeros_(self.spatial_delay_head[-1].bias)
            with torch.no_grad():
                self.spatial_delay_head[-1].bias[0] = 2.0

    def load_steff_core(self, checkpoint, *, include_dynamic_projection=False):
        return self.encoder.load_steff_core(
            checkpoint, include_dynamic_projection=include_dynamic_projection
        )

    def freeze_steff_core(self):
        self.encoder.freeze_transplanted_core()

    def initialize_direct_head_from_steff(self):
        """Seed the single absolute-value head from the Daily STEFF FC_2 head."""
        source = self.encoder.FC_2.linear[-1]
        with torch.no_grad():
            self.direct_head.weight.copy_(source.weight)
            self.direct_head.bias.copy_(source.bias)
            if self.collaborative_gate:
                self.collaborative_temporal_head.weight.copy_(source.weight)
                self.collaborative_temporal_head.bias.copy_(source.bias)
                self.collaborative_spatial_head.weight.copy_(source.weight)
                self.collaborative_spatial_head.bias.copy_(source.bias)
                self.collaborative_interaction_head.weight.copy_(source.weight)
                self.collaborative_interaction_head.bias.copy_(source.bias)
            if self.loss_risk_gate:
                self.branch_aux_head.weight.copy_(source.weight)
                self.branch_aux_head.bias.copy_(source.bias)
                self.joint_head.weight.copy_(source.weight)
                self.joint_head.bias.copy_(source.bias)

    def encode_memory_key(self, X, dynamic_context=None, daily_context=None):
        """Use exactly the online Query encoder to build offline memory Keys."""

        return self.encoder.encode_history(
            X, dynamic_context=dynamic_context, daily_context=daily_context
        )["query"]

    def encode_memory_banks(self, X, dynamic_context=None, daily_context=None):
        return self.encoder.encode_memory_banks(
            X, dynamic_context=dynamic_context, daily_context=daily_context
        )

    def _branch_hidden(self, encoded, context, retrieved_curve):
        """Build one branch feature stream for the shared auxiliary decoder."""
        b, q, n, d = encoded["proposal_hidden"].shape
        query_steps = encoded["query"].unsqueeze(1).expand(-1, q, -1, -1)
        context_steps = context.unsqueeze(1).expand(-1, q, -1, -1)
        curve_steps = retrieved_curve.permute(0, 2, 1)
        curve_hidden = self.curve_projection(curve_steps.unsqueeze(-1))
        curve_hidden = curve_hidden + self.horizon_embedding.view(1, q, 1, d)
        return self.branch_decoder(
            torch.cat(
                (encoded["proposal_hidden"], query_steps, context_steps, curve_hidden),
                dim=-1,
            )
        )

    def _loss_risk_forward(self, encoded, temporal, spatial):
        """Fuse decoupled memories, then use the original direct decoder.

        Temporal/spatial decoupling is restricted to retrieval, gating and
        diagnostics.  The main prediction remains the historical joint path:
        fused context/curve -> direct_decoder -> direct_head.
        """
        query = encoded["query"]
        b, q, n, _ = encoded["proposal_hidden"].shape
        temporal_valid = temporal["valid"].to(dtype=torch.bool)
        spatial_valid = spatial["valid"].to(dtype=torch.bool)
        gate_features = torch.cat(
            (
                query,
                temporal["context"],
                spatial["context"],
                temporal["confidence"].unsqueeze(-1),
                spatial["confidence"].unsqueeze(-1),
                temporal["entropy"].unsqueeze(-1),
                spatial["entropy"].unsqueeze(-1),
                temporal_valid.unsqueeze(-1).to(query.dtype),
                spatial_valid.unsqueeze(-1).to(query.dtype),
            ),
            dim=-1,
        )
        node_logits = self.low_rank_gate_node(gate_features).unsqueeze(1)
        horizon_logits = self.low_rank_gate_horizon(gate_features.mean(dim=1))
        horizon_logits = horizon_logits.view(b, q, 2).unsqueeze(2)
        gate_logits = node_logits + horizon_logits + self.low_rank_gate_bias.view(1, 1, 1, 2)
        raw_gates = torch.softmax(gate_logits, dim=-1)
        temporal_valid_steps = temporal_valid.unsqueeze(1).expand(-1, q, -1)
        spatial_valid_steps = spatial_valid.unsqueeze(1).expand(-1, q, -1)
        only_temporal = temporal_valid_steps & ~spatial_valid_steps
        only_spatial = spatial_valid_steps & ~temporal_valid_steps
        neither = ~temporal_valid_steps & ~spatial_valid_steps
        temporal_gate = torch.where(
            only_temporal, torch.ones_like(raw_gates[..., 0]), raw_gates[..., 0]
        )
        temporal_gate = torch.where(
            only_spatial | neither, torch.zeros_like(temporal_gate), temporal_gate
        )
        spatial_gate = torch.where(
            only_spatial, torch.ones_like(raw_gates[..., 1]), raw_gates[..., 1]
        )
        spatial_gate = torch.where(
            only_temporal | neither, torch.zeros_like(spatial_gate), spatial_gate
        )
        branch_gates = torch.stack((temporal_gate, spatial_gate), dim=-1)
        risk_share = branch_gates

        temporal_hidden = self._branch_hidden(
            encoded, temporal["context"], temporal["retrieved_curve"]
        )
        spatial_hidden = self._branch_hidden(
            encoded, spatial["context"], spatial["retrieved_curve"]
        )
        temporal_aux_pred = self.branch_aux_head(temporal_hidden) * self.std + self.mean
        spatial_aux_pred = self.branch_aux_head(spatial_hidden) * self.std + self.mean
        # Horizon-dependent branch gates fuse the two retrieval contexts and
        # retrieved curves before entering the original direct decoder.
        context_temporal_weight = temporal_gate.mean(dim=1, keepdim=False).unsqueeze(-1)
        context_spatial_weight = spatial_gate.mean(dim=1, keepdim=False).unsqueeze(-1)
        fused_context = (
            context_temporal_weight * temporal["context"]
            + context_spatial_weight * spatial["context"]
        )
        temporal_curve = temporal["retrieved_curve"].permute(0, 2, 1)
        spatial_curve = spatial["retrieved_curve"].permute(0, 2, 1)
        fused_curve = (
            temporal_gate * temporal_curve + spatial_gate * spatial_curve
        ).permute(0, 2, 1)
        fused_retrieval_gate = (
            context_temporal_weight * temporal["gate"]
            + context_spatial_weight * spatial["gate"]
        )
        b, q, n, d = encoded["proposal_hidden"].shape
        retrieval_gate = fused_retrieval_gate
        if retrieval_gate.ndim == 3 and retrieval_gate.shape[-1] == q:
            gate_steps = retrieval_gate.permute(0, 2, 1).unsqueeze(-1)
        else:
            gate_steps = retrieval_gate.unsqueeze(1).expand(-1, q, -1, -1)
        query_steps = encoded["query"].unsqueeze(1).expand(-1, q, -1, -1)
        context_steps = fused_context.unsqueeze(1).expand(-1, q, -1, -1)
        query_steps = (1.0 - gate_steps) * query_steps + gate_steps * context_steps
        curve_steps = fused_curve.permute(0, 2, 1)
        curve_hidden = self.curve_projection(curve_steps.unsqueeze(-1))
        curve_hidden = curve_hidden + self.horizon_embedding.view(1, q, 1, d)
        direct_features = torch.cat(
            (
                encoded["proposal_hidden"],
                query_steps,
                context_steps,
                curve_hidden,
            ),
            dim=-1,
        )
        prediction = self.direct_head(self.direct_decoder(direct_features)) * self.std + self.mean
        return {
            "pred_future": prediction,
            "temporal_aux_pred": temporal_aux_pred,
            "spatial_aux_pred": spatial_aux_pred,
            "temporal_gate": branch_gates[..., 0],
            "spatial_gate": branch_gates[..., 1],
            "risk_share": risk_share,
            "gate_logits": gate_logits,
            "temporal_valid": temporal_valid,
            "spatial_valid": spatial_valid,
            "temporal_feature_norm": temporal_hidden.norm(dim=-1).mean(),
            "spatial_feature_norm": spatial_hidden.norm(dim=-1).mean(),
            "branch_weight": branch_gates[..., 0],
            "query": query,
            "steff_proposal_feature": encoded["proposal"],
            "retrieval_context": fused_context,
            "retrieved_curve_normalized": fused_curve,
            "retrieval_weights": None,
            "retrieval_confidence": None,
            "retrieval_gate": fused_retrieval_gate,
            "retrieval_valid": temporal_valid | spatial_valid,
        }

    @staticmethod
    def _expand_branch_valid(valid, output_len):
        return valid[:, None, :].expand(-1, output_len, -1)

    @staticmethod
    def _candidate_curve_descriptor(values):
        """Return causal/cache-safe descriptors for historical future curves."""
        first = values[..., 0]
        last = values[..., -1]
        if values.shape[-1] > 1:
            delta = values[..., 1:] - values[..., :-1]
            slope_mean = delta.mean(dim=-1)
            abs_slope = delta.abs().mean(dim=-1)
        else:
            slope_mean = last - first
            abs_slope = (last - first).abs()
        return torch.stack(
            (
                values.mean(dim=-1),
                values.std(dim=-1, unbiased=False),
                first,
                last,
                last - first,
                abs_slope + slope_mean.abs(),
            ),
            dim=-1,
        )

    def _pair_rerank(self, encoded, temporal, spatial):
        """Reweight cached temporal/spatial candidates before branch pooling.

        The operation is deliberately performed on the already materialized
        Top-K tensors.  It therefore adds no retrieval-cache dependency and
        can be trained with the existing causal candidate cache.
        """
        query = encoded["query"]
        b, n, d = query.shape
        q = self.cfg.output_len
        t_keys = temporal["candidate_keys"]
        s_keys = spatial["candidate_keys"]
        t_values = temporal["candidate_values"]
        s_values = spatial["candidate_values"]
        kt = t_keys.shape[2]
        ks = s_keys.shape[2]

        # Causal propagation-delay mixture over the already cached spatial
        # curves.  The initial bias favors zero delay, so this is a smooth
        # extension of the existing model and does not require cache rebuild.
        s_desc_for_delay = self._candidate_curve_descriptor(s_values)
        delay_features = torch.cat(
            (
                query.unsqueeze(2).expand(-1, -1, ks, -1),
                s_keys,
                s_desc_for_delay,
            ),
            dim=-1,
        )
        delay_logits = self.spatial_delay_head(delay_features)
        delay_weights = torch.softmax(delay_logits, dim=-1)
        delay_positions = torch.arange(
            self.spatial_delay_max_steps + 1,
            device=s_values.device,
            dtype=torch.long,
        )
        horizon_positions = torch.arange(q, device=s_values.device, dtype=torch.long)
        delayed_curves = []
        for delay in delay_positions:
            source_index = (horizon_positions - delay).clamp_min(0)
            delayed_curves.append(s_values.index_select(-1, source_index))
        delayed_stack = torch.stack(delayed_curves, dim=-1)
        s_values = torch.sum(delayed_stack * delay_weights.unsqueeze(-2), dim=-1)

        shared_scene = self.shared_scene_projection(
            torch.cat((query, temporal["context"], spatial["context"]), dim=-1)
        )
        temporal_private = self.temporal_private_projection(
            torch.cat((query, temporal["context"]), dim=-1)
        )
        spatial_private = self.spatial_private_projection(
            torch.cat((query, spatial["context"]), dim=-1)
        )

        t_desc = self._candidate_curve_descriptor(t_values)
        s_desc = self._candidate_curve_descriptor(s_values)
        t_key_conditioned = t_keys + temporal_private.unsqueeze(2)
        s_key_conditioned = s_keys + spatial_private.unsqueeze(2)
        pair_features = torch.cat(
            (
                shared_scene.unsqueeze(2).unsqueeze(3).expand(-1, -1, kt, ks, -1),
                t_key_conditioned.unsqueeze(3).expand(-1, -1, -1, ks, -1),
                s_key_conditioned.unsqueeze(2).expand(-1, -1, kt, -1, -1),
                t_desc.unsqueeze(3).expand(-1, -1, -1, ks, -1),
                s_desc.unsqueeze(2).expand(-1, -1, kt, -1, -1),
                (t_desc.unsqueeze(3) - s_desc.unsqueeze(2)).abs(),
            ),
            dim=-1,
        )
        pair_base = self.pair_compatibility(pair_features).squeeze(-1)
        pair_mask_logits = self.pair_soft_mask(pair_features).squeeze(-1)
        pair_mask = self.pair_soft_mask_floor + (
            1.0 - self.pair_soft_mask_floor
        ) * torch.sigmoid(pair_mask_logits)
        pair_coeff = self.pair_horizon_coeff(pair_features)
        pair_horizon = torch.einsum(
            "bnijr,hr->bhnij", pair_coeff, self.pair_horizon_basis
        )
        pair_logits = pair_horizon + self.pair_compatibility_weight * pair_base.unsqueeze(1)
        pair_logits = pair_logits + self.pair_soft_mask_strength * pair_mask.log().unsqueeze(1)
        pair_logits = pair_logits + temporal["mixed_scores"].unsqueeze(1).unsqueeze(-1)
        pair_logits = pair_logits + spatial["mixed_scores"].unsqueeze(1).unsqueeze(-2)
        pair_valid = (
            temporal["candidate_valid"].unsqueeze(-1)
            & spatial["candidate_valid"].unsqueeze(-2)
        )
        pair_valid_h = pair_valid.unsqueeze(1)
        any_pair = pair_valid_h.any(dim=(-1, -2), keepdim=True)
        safe_logits = torch.where(
            any_pair, pair_logits, torch.zeros_like(pair_logits)
        )
        pair_weights = torch.softmax(
            safe_logits.reshape(b, q, n, kt * ks)
            / self.pair_compatibility_temperature,
            dim=-1,
        ).reshape(b, q, n, kt, ks)
        pair_weights = pair_weights * pair_valid_h.to(pair_weights.dtype)
        pair_weights = pair_weights / pair_weights.sum(
            dim=(-1, -2), keepdim=True
        ).clamp_min(1e-6)
        temporal_pair_weights = pair_weights.sum(dim=-1)
        spatial_pair_weights = pair_weights.sum(dim=-2)

        def reweighted_context(fusion, keys, values, weights, valid):
            k_base = fusion.key_projection(keys)
            k_hidden = F.normalize(
                k_base + fusion.key_adapter(k_base), dim=-1
            )
            value_hidden = fusion.value_encoder(values)
            key_context = torch.sum(weights.unsqueeze(-1) * k_hidden, dim=2)
            value_context = torch.sum(
                weights.unsqueeze(-1) * value_hidden, dim=2
            )
            context = fusion.context_projection(
                torch.cat((key_context, value_context), dim=-1)
            )
            return context * valid.to(context.dtype).unsqueeze(-1)

        temporal_context = reweighted_context(
            self.temporal_fusion,
            t_keys,
            t_values,
            temporal_pair_weights.mean(dim=1),
            temporal["valid"],
        )
        spatial_context = reweighted_context(
            self.spatial_fusion,
            s_keys,
            s_values,
            spatial_pair_weights.mean(dim=1),
            spatial["valid"],
        )
        temporal_curve = (
            temporal_pair_weights
            * t_values.permute(0, 3, 1, 2)
        ).sum(dim=-1).permute(0, 2, 1)
        spatial_curve = (
            spatial_pair_weights
            * s_values.permute(0, 3, 1, 2)
        ).sum(dim=-1).permute(0, 2, 1)
        pair_context = self.pair_context_projection(pair_features)
        interaction_context = torch.einsum(
            "bqnij,bnijd->bqnd", pair_weights, pair_context
        )
        temporal_pair_curve = (
            pair_weights.sum(dim=-1)
            * t_values.permute(0, 3, 1, 2)
        ).sum(dim=-1).permute(0, 2, 1)
        spatial_pair_curve = (
            pair_weights.sum(dim=-2)
            * s_values.permute(0, 3, 1, 2)
        ).sum(dim=-1).permute(0, 2, 1)
        temporal_pair_curve_h = temporal_pair_curve.permute(0, 2, 1)
        spatial_pair_curve_h = spatial_pair_curve.permute(0, 2, 1)
        horizon_features = self.horizon_embedding.view(1, q, 1, d).expand(
            b, -1, n, -1
        )
        curve_features = torch.cat(
            (
                interaction_context,
                horizon_features,
                temporal_pair_curve_h.unsqueeze(-1),
                spatial_pair_curve_h.unsqueeze(-1),
                (temporal_pair_curve_h - spatial_pair_curve_h).unsqueeze(-1),
                (temporal_pair_curve_h * spatial_pair_curve_h).unsqueeze(-1),
            ),
            dim=-1,
        )
        direct_interaction_curve = self.interaction_curve_head(
            curve_features
        ).squeeze(-1)
        curve_route = torch.softmax(
            self.interaction_curve_router(curve_features), dim=-1
        )
        interaction_curve = (
            curve_route[..., 0] * temporal_pair_curve_h
            + curve_route[..., 1] * spatial_pair_curve_h
            + curve_route[..., 2] * direct_interaction_curve
        ).permute(0, 2, 1)
        pair_entropy = -torch.sum(
            pair_weights * pair_weights.clamp_min(1e-12).log(), dim=(-1, -2)
        )
        flat_pair_weights = pair_weights.reshape(b, q, n, kt * ks)
        top_pair_values = torch.topk(
            flat_pair_weights, k=min(2, kt * ks), dim=-1
        ).values
        pair_max = top_pair_values[..., 0]
        pair_margin = (
            top_pair_values[..., 0] - top_pair_values[..., 1]
            if kt * ks > 1 else torch.zeros_like(pair_max)
        )
        pair_mask_mean = pair_mask.mean(dim=(-1, -2)).unsqueeze(1).expand(-1, q, -1)
        pair_agreement = 1.0 / (
            1.0 + (temporal_pair_curve_h - spatial_pair_curve_h).abs()
        )
        delay_axis = torch.arange(
            self.spatial_delay_max_steps + 1,
            device=query.device,
            dtype=query.dtype,
        )
        delay_mean = torch.sum(delay_weights * delay_axis, dim=-1)
        delay_mean_h = torch.sum(
            spatial_pair_weights * delay_mean.unsqueeze(1), dim=-1
        )
        pair_summary = torch.cat(
            (
                interaction_context,
                pair_entropy.unsqueeze(-1),
                pair_max.unsqueeze(-1),
                pair_margin.unsqueeze(-1),
                pair_mask_mean.unsqueeze(-1),
                pair_agreement.unsqueeze(-1),
                delay_mean_h.unsqueeze(-1),
            ),
            dim=-1,
        )

        temporal = dict(temporal)
        spatial = dict(spatial)
        temporal["context"] = temporal_context
        spatial["context"] = spatial_context
        temporal["retrieved_curve"] = temporal_curve
        spatial["retrieved_curve"] = spatial_curve
        spatial["candidate_values"] = s_values
        spatial["delay_weights"] = delay_weights
        temporal["pair_weights"] = temporal_pair_weights
        spatial["pair_weights"] = spatial_pair_weights
        interaction = {
            "context": interaction_context,
            "retrieved_curve": interaction_curve,
            "valid": temporal["valid"] & spatial["valid"],
            "pair_weights": pair_weights,
            "pair_entropy": pair_entropy,
            "pair_mask": pair_mask,
            "delay_weights": delay_weights,
            "pair_summary": pair_summary,
            "curve_route": curve_route,
            "direct_curve": direct_interaction_curve,
            "temporal_private": temporal_private,
            "spatial_private": spatial_private,
        }
        return temporal, spatial, interaction

    def _collaborative_decode(
        self,
        encoded,
        temporal,
        spatial,
        interaction,
        proposal_reliability,
        temporal_reliability,
        spatial_reliability,
        interaction_reliability,
    ):
        """Fuse absolute expert predictions in one prediction-space pass.

        The proposal, temporal, spatial and interaction experts all produce
        absolute forecasts.  Reliability values are converted into normalized
        four-way weights; there is no iterative refinement and no
        ``proposal + memory_delta`` residual path.
        """
        b, q, n, d = encoded["proposal_hidden"].shape
        query_steps = encoded["query"].unsqueeze(1).expand(-1, q, -1, -1)

        def horizon_mix(hidden):
            x = hidden.permute(0, 2, 3, 1).reshape(b * n, d, q)
            for dilation, depthwise, pointwise in zip(
                self.horizon_mixer_dilations,
                self.horizon_mixer_depthwise,
                self.horizon_mixer_pointwise,
            ):
                mixed = depthwise(F.pad(x, (2 * dilation, 0)))
                x = x + pointwise(F.gelu(mixed))
            return x.reshape(b, n, d, q).permute(0, 3, 1, 2)

        def causal_state_update(hidden):
            states = []
            state = hidden[:, 0]
            for step in range(q):
                if step > 0:
                    current = hidden[:, step]
                    pair = torch.cat((current, state), dim=-1)
                    update = torch.sigmoid(self.causal_state_gate(pair))
                    candidate = self.causal_state_candidate(pair)
                    state = (1.0 - update) * state + update * candidate
                states.append(state)
            return torch.stack(states, dim=1)

        def direct_expert(context, retrieved_curve, head):
            if context.ndim == 4:
                context_steps = context
            else:
                context_steps = context.unsqueeze(1).expand(-1, q, -1, -1)
            curve_steps = retrieved_curve.permute(0, 2, 1).unsqueeze(-1)
            curve_hidden = self.curve_projection(curve_steps)
            curve_delta = torch.zeros_like(retrieved_curve)
            if q > 1:
                curve_delta[..., 1:] = retrieved_curve[..., 1:] - retrieved_curve[..., :-1]
            curve_accel = torch.zeros_like(curve_delta)
            if q > 1:
                curve_accel[..., 1:] = curve_delta[..., 1:] - curve_delta[..., :-1]
            curve_dynamics = torch.stack(
                (retrieved_curve, curve_delta, curve_accel), dim=-1
            ).permute(0, 2, 1, 3)
            curve_hidden = curve_hidden + self.curve_dynamics_projection(
                curve_dynamics
            )
            horizon_code = self.horizon_embedding.view(1, q, 1, d)
            curve_hidden = curve_hidden + horizon_code
            features = torch.cat(
                (encoded["proposal_hidden"], query_steps, context_steps, curve_hidden),
                dim=-1,
            )
            hidden = self.direct_decoder(features)
            hidden = hidden + self.horizon_conditioned_decoder(
                torch.cat((hidden, horizon_code.expand(b, -1, n, -1)), dim=-1)
            )
            hidden = horizon_mix(hidden)
            hidden = causal_state_update(hidden)
            hidden = hidden * self.horizon_head_scale.view(1, q, 1, d)
            hidden = hidden + self.horizon_head_bias.view(1, q, 1, d)
            return head(hidden) * self.std + self.mean

        proposal_prediction = encoded["proposal"]
        temporal_prediction = direct_expert(
            temporal["context"], temporal["retrieved_curve"],
            self.collaborative_temporal_head,
        )
        spatial_prediction = direct_expert(
            spatial["context"], spatial["retrieved_curve"],
            self.collaborative_spatial_head,
        )
        interaction_prediction = direct_expert(
            interaction["context"],
            interaction["retrieved_curve"],
            self.collaborative_interaction_head,
        )
        interaction_reliability = interaction_reliability.clamp(0.0, 1.0)
        expert_weights = torch.stack(
            (
                proposal_reliability,
                temporal_reliability,
                spatial_reliability,
                interaction_reliability,
            ),
            dim=-1,
        )
        expert_weights = expert_weights / expert_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        prediction = (
            expert_weights[..., 0:1] * proposal_prediction
            + expert_weights[..., 1:2] * temporal_prediction
            + expert_weights[..., 2:3] * spatial_prediction
            + expert_weights[..., 3:4] * interaction_prediction
        )
        context_weights = expert_weights[..., 1:3].mean(dim=1)
        fused_context = (
            context_weights[..., 0:1] * temporal["context"]
            + context_weights[..., 1:2] * spatial["context"]
        )
        return prediction, fused_context, expert_weights

    def _collaborative_forward(self, encoded, temporal, spatial,
                               return_counterfactuals=False):
        retrieval_query = encoded["query"]
        encoded = dict(encoded)
        encoded["query"] = F.normalize(
            retrieval_query + self.prediction_query_adapter(retrieval_query),
            dim=-1,
        )
        encoded["proposal_hidden"] = (
            encoded["proposal_hidden"]
            + self.prediction_hidden_adapter(encoded["proposal_hidden"])
        )
        query = encoded["query"]
        b, q, n, _ = encoded["proposal_hidden"].shape
        temporal, spatial, interaction = self._pair_rerank(
            encoded, temporal, spatial
        )
        temporal_valid = temporal["valid"].to(dtype=torch.bool)
        spatial_valid = spatial["valid"].to(dtype=torch.bool)
        temporal_evidence = torch.stack(
            (
                temporal["confidence"], temporal["entropy"],
                temporal["score_margin"], temporal["quality_mean"],
                temporal["valid_ratio"], temporal["disagreement"],
                temporal["consistency"], temporal["score_alignment"],
            ), dim=-1,
        )
        spatial_evidence = torch.stack(
            (
                spatial["confidence"], spatial["entropy"],
                spatial["score_margin"], spatial["quality_mean"],
                spatial["valid_ratio"], spatial["disagreement"],
                spatial["consistency"], spatial["score_alignment"],
            ), dim=-1,
        )
        gate_features = torch.cat(
            (query, temporal["context"], spatial["context"],
             temporal_evidence, spatial_evidence), dim=-1,
        )
        node_logits = self.collaborative_reliability_node(gate_features).unsqueeze(1)
        # True node-horizon evidence.  Each future step keeps its own
        # candidate confidence/entropy/disagreement/consistency and retrieved
        # curve value/slope.  We do not pool over nodes or horizons here.
        def horizon_branch_evidence(branch):
            curve = branch["retrieved_curve"]
            curve_slope = torch.zeros_like(curve)
            if q > 1:
                curve_slope[..., 1:] = curve[..., 1:] - curve[..., :-1]
            return torch.stack(
                (
                    branch["horizon_confidence"],
                    branch["horizon_entropy"],
                    branch["horizon_disagreement"],
                    branch["horizon_consistency"],
                    curve,
                    curve_slope,
                    branch["score_alignment"].unsqueeze(-1).expand(-1, -1, q),
                    branch["quality_mean"].unsqueeze(-1).expand(-1, -1, q),
                ),
                dim=-1,
            ).permute(0, 2, 1, 3)

        temporal_horizon_evidence = horizon_branch_evidence(temporal)
        spatial_horizon_evidence = horizon_branch_evidence(spatial)
        query_h = query.unsqueeze(1).expand(-1, q, -1, -1)
        temporal_context_h = temporal["context"].unsqueeze(1).expand(-1, q, -1, -1)
        spatial_context_h = spatial["context"].unsqueeze(1).expand(-1, q, -1, -1)
        horizon_embedding = self.horizon_gate_embedding.view(1, q, 1, -1).expand(
            b, -1, query.shape[1], -1
        )
        horizon_features = torch.cat(
            (
                query_h,
                temporal_context_h,
                spatial_context_h,
                temporal_horizon_evidence,
                spatial_horizon_evidence,
                horizon_embedding,
                interaction["pair_summary"],
            ),
            dim=-1,
        )
        horizon_logits = self.collaborative_reliability_horizon(
            horizon_features
        )
        reliability_logits = (
            node_logits + horizon_logits
            + self.collaborative_reliability_bias.view(1, 1, 1, 4)
        )
        temporal_valid_h = self._expand_branch_valid(temporal_valid, q)
        spatial_valid_h = self._expand_branch_valid(spatial_valid, q)
        expert_valid = torch.stack(
            (
                torch.ones_like(temporal_valid_h),
                temporal_valid_h,
                spatial_valid_h,
                temporal_valid_h & spatial_valid_h,
            ), dim=-1,
        )
        reliability_logits = reliability_logits.masked_fill(~expert_valid, -torch.inf)
        raw_reliability = torch.softmax(reliability_logits, dim=-1)
        proposal_reliability = raw_reliability[..., 0]
        temporal_reliability = raw_reliability[..., 1]
        spatial_reliability = raw_reliability[..., 2]
        interaction_reliability = raw_reliability[..., 3]
        dropout_mask_t = torch.ones((b, 1, n), dtype=query.dtype, device=query.device)
        dropout_mask_s = torch.ones((b, 1, n), dtype=query.dtype, device=query.device)
        # Counterfactual calibration must compare deterministic full and
        # ablated routes.  Branch dropout is therefore disabled on the sparse
        # calibration batches, while remaining active on ordinary batches.
        if self.training and self.branch_dropout > 0.0 and not return_counterfactuals:
            dropout_mask_t = (torch.rand_like(dropout_mask_t) >= self.branch_dropout).to(query.dtype)
            dropout_mask_s = (torch.rand_like(dropout_mask_s) >= self.branch_dropout).to(query.dtype)
            temporal_reliability = temporal_reliability * dropout_mask_t
            spatial_reliability = spatial_reliability * dropout_mask_s
            interaction_reliability = interaction_reliability * dropout_mask_t * dropout_mask_s
        # Counterfactual targets need comparable full/ablated predictions.  On
        # their sparse calibration batches, temporarily disable fusion/decoder
        # dropout for all routes; ordinary training batches keep dropout.
        deterministic_modules = (
            self.direct_decoder,
        )
        restore_training = []
        if return_counterfactuals and self.training:
            for module in deterministic_modules:
                restore_training.append(module.training)
                module.eval()
        prediction, fused_context, expert_weights = self._collaborative_decode(
            encoded,
            temporal,
            spatial,
            interaction,
            proposal_reliability,
            temporal_reliability,
            spatial_reliability,
            interaction_reliability,
        )
        actual_temporal_gate = expert_weights[..., 1]
        actual_spatial_gate = expert_weights[..., 2]

        def score_correlation(branch):
            valid = branch["candidate_valid"].to(query.dtype)
            cached_raw = branch["candidate_scores"]
            current = branch["current_scores"]
            cached = torch.where(
                torch.isfinite(cached_raw), cached_raw, torch.zeros_like(cached_raw)
            )
            count = valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
            cached_centered = cached - (cached * valid).sum(dim=-1, keepdim=True) / count
            current_centered = current - (current * valid).sum(dim=-1, keepdim=True) / count
            numerator = (cached_centered * current_centered * valid).sum(dim=-1)
            denominator = torch.sqrt((
                (cached_centered.square() * valid).sum(dim=-1)
                * (current_centered.square() * valid).sum(dim=-1)
            ).clamp_min(1e-12)).clamp_min(1e-6)
            return numerator / denominator

        output = {
            "pred_future": prediction,
            "proposal_reliability": raw_reliability[..., 0],
            "temporal_reliability": raw_reliability[..., 1],
            "spatial_reliability": raw_reliability[..., 2],
            "applied_temporal_reliability": temporal_reliability,
            "applied_spatial_reliability": spatial_reliability,
            "interaction_reliability": raw_reliability[..., 3],
            "applied_interaction_reliability": interaction_reliability,
            "expert_weights": expert_weights,
            "temporal_gate": actual_temporal_gate,
            "spatial_gate": actual_spatial_gate,
            "reliability_logits": reliability_logits,
            "temporal_valid": temporal_valid,
            "spatial_valid": spatial_valid,
            "retrieval_context": fused_context,
            "retrieved_curve_normalized": None,
            "retrieval_valid": temporal_valid | spatial_valid,
            "temporal_evidence": temporal_evidence,
            "spatial_evidence": spatial_evidence,
            "pair_entropy": interaction["pair_entropy"],
            "pair_weights": interaction["pair_weights"],
            "interaction_curve_route": interaction["curve_route"],
            "interaction_direct_curve": interaction["direct_curve"],
            "temporal_private": interaction["temporal_private"],
            "spatial_private": interaction["spatial_private"],
            "pair_mask_mean": interaction["pair_mask"].mean(dim=(-1, -2)),
            "pair_mask_low_rate": (
                interaction["pair_mask"] < 0.20
            ).to(query.dtype).mean(dim=(-1, -2)),
            "spatial_delay_mean": (
                interaction["delay_weights"]
                * torch.arange(
                    self.spatial_delay_max_steps + 1,
                    device=query.device,
                    dtype=query.dtype,
                ).view(1, 1, 1, -1)
            ).sum(dim=-1),
            "spatial_delay_entropy": -torch.sum(
                interaction["delay_weights"]
                * interaction["delay_weights"].clamp_min(1e-12).log(),
                dim=-1,
            ),
            "branch_dropout_temporal_rate": 1.0 - dropout_mask_t.mean(),
            "branch_dropout_spatial_rate": 1.0 - dropout_mask_s.mean(),
            "query": query,
            "retrieval_query": retrieval_query,
            "query_drift_cosine": torch.sum(query * retrieval_query, dim=-1),
            "encoder_query_anchor_cosine": torch.sum(
                retrieval_query * encoded["query_anchor"], dim=-1
            ),
            "temporal_score_correlation": score_correlation(temporal),
            "spatial_score_correlation": score_correlation(spatial),
            "temporal_score_prior_weight": temporal["score_prior_weight"],
            "spatial_score_prior_weight": spatial["score_prior_weight"],
            "steff_proposal_feature": encoded["proposal"],
        }
        if return_counterfactuals:
            with torch.no_grad():
                temporal_only, _, _ = self._collaborative_decode(
                    encoded, temporal, spatial,
                    interaction,
                    torch.ones_like(temporal_reliability),
                    self._expand_branch_valid(temporal_valid, q).to(query.dtype),
                    torch.zeros_like(spatial_reliability),
                    torch.zeros_like(spatial_reliability),
                )
                spatial_only, _, _ = self._collaborative_decode(
                    encoded, temporal, spatial,
                    interaction,
                    torch.ones_like(temporal_reliability),
                    torch.zeros_like(temporal_reliability),
                    self._expand_branch_valid(spatial_valid, q).to(query.dtype),
                    torch.zeros_like(spatial_reliability),
                )
                without_memory, _, _ = self._collaborative_decode(
                    encoded, temporal, spatial,
                    interaction,
                    torch.ones_like(temporal_reliability),
                    torch.zeros_like(temporal_reliability),
                    torch.zeros_like(spatial_reliability),
                    torch.zeros_like(spatial_reliability),
                )
                without_interaction, _, _ = self._collaborative_decode(
                    encoded, temporal, spatial,
                    interaction,
                    torch.ones_like(temporal_reliability),
                    self._expand_branch_valid(temporal_valid, q).to(query.dtype),
                    self._expand_branch_valid(spatial_valid, q).to(query.dtype),
                    torch.zeros_like(spatial_reliability),
                )
            output.update({
                "temporal_only_pred": temporal_only,
                "spatial_only_pred": spatial_only,
                "without_temporal_pred": spatial_only,
                "without_spatial_pred": temporal_only,
                "without_memory_pred": without_memory,
                "without_interaction_pred": without_interaction,
            })
        if restore_training:
            for module, was_training in zip(deterministic_modules, restore_training):
                module.train(was_training)
        return output

    def forward(
        self,
        X,
        candidate_keys,
        candidate_values,
        candidate_scores=None,
        candidate_valid=None,
        candidate_quality=None,
        dynamic_context=None,
        daily_context=None,
        temporal_candidate_keys=None,
        temporal_candidate_values=None,
        temporal_candidate_scores=None,
        temporal_candidate_valid=None,
        temporal_candidate_quality=None,
        spatial_candidate_keys=None,
        spatial_candidate_values=None,
        spatial_candidate_scores=None,
        spatial_candidate_valid=None,
        spatial_candidate_quality=None,
        return_counterfactuals=False,
    ):
        encoded = self.encoder(
            X, dynamic_context=dynamic_context, daily_context=daily_context
        )
        retrieval = None
        if (
            self.fusion_mode == "late"
            and temporal_candidate_keys is not None
            and spatial_candidate_keys is not None
        ):
            query = encoded["query"]
            t_values = (temporal_candidate_values.to(query.dtype) - self.mean) / self.std
            s_values = (spatial_candidate_values.to(query.dtype) - self.mean) / self.std
            temporal = self.temporal_fusion(
                query, temporal_candidate_keys, t_values,
                candidate_scores=temporal_candidate_scores,
                candidate_valid=temporal_candidate_valid,
                candidate_quality=temporal_candidate_quality,
            )
            spatial = self.spatial_fusion(
                query, spatial_candidate_keys, s_values,
                candidate_scores=spatial_candidate_scores,
                candidate_valid=spatial_candidate_valid,
                candidate_quality=spatial_candidate_quality,
            )
            if self.collaborative_gate:
                return self._collaborative_forward(
                    encoded, temporal, spatial,
                    return_counterfactuals=return_counterfactuals,
                )
            if self.loss_risk_gate:
                return self._loss_risk_forward(encoded, temporal, spatial)
            branch_features = torch.cat(
                (
                    query,
                    temporal["context"],
                    spatial["context"],
                    temporal["confidence"].unsqueeze(-1),
                    spatial["confidence"].unsqueeze(-1),
                ),
                dim=-1,
            )
            if self.use_branch_gate:
                branch_logits = self.branch_gate(branch_features)
                if self.node_horizon_gate:
                    branch_logits = branch_logits.view(
                        branch_logits.shape[0],
                        branch_logits.shape[1],
                        self.cfg.output_len,
                        2,
                    )
                    branch_weight = torch.softmax(branch_logits, dim=-1)[..., 0]
                else:
                    branch_weight = torch.softmax(branch_logits, dim=-1)[..., 0:1]
            else:
                branch_shape = (*query.shape[:2], self.cfg.output_len if self.node_horizon_gate else 1)
                branch_weight = torch.full(
                    branch_shape, 0.5, dtype=query.dtype, device=query.device
                )
            if self.node_horizon_gate:
                branch_weight_steps = branch_weight
                branch_weight_context = branch_weight.mean(dim=-1, keepdim=True)
            else:
                branch_weight_steps = branch_weight
                branch_weight_context = branch_weight
            context = (
                branch_weight_context * temporal["context"]
                + (1.0 - branch_weight_context) * spatial["context"]
            )
            curve = (
                branch_weight_steps * temporal["retrieved_curve"]
                + (1.0 - branch_weight_steps) * spatial["retrieved_curve"]
            )
            gate = (
                branch_weight_steps * temporal["gate"]
                + (1.0 - branch_weight_steps) * spatial["gate"]
            )
            retrieval = {
                "context": context,
                "retrieved_curve": curve,
                "weights": None,
                "confidence": (
                    branch_weight_context.squeeze(-1) * temporal["confidence"]
                    + (1.0 - branch_weight_context.squeeze(-1)) * spatial["confidence"]
                ),
                "gate": gate,
                "valid": temporal["valid"] | spatial["valid"],
                "temporal": temporal,
                "spatial": spatial,
                "branch_weight": branch_weight,
            }
        else:
            normalized_values = (
                candidate_values.to(dtype=encoded["query"].dtype) - self.mean
            ) / self.std
            retrieval = self.retrieval_fusion(
                encoded["query"],
                candidate_keys,
                normalized_values,
                candidate_scores=candidate_scores,
                candidate_valid=candidate_valid,
                candidate_quality=candidate_quality,
            )
        b, q, n, d = encoded["proposal_hidden"].shape
        gate = retrieval["gate"]
        if gate.ndim == 3 and gate.shape[-1] == q:
            gate_steps = gate.permute(0, 2, 1).unsqueeze(-1)
        else:
            gate_steps = gate.unsqueeze(1)
        query_steps = encoded["query"].unsqueeze(1).expand(-1, q, -1, -1)
        context_steps = retrieval["context"].unsqueeze(1).expand(
            -1, q, -1, -1
        )
        query_steps = (1.0 - gate_steps) * query_steps + gate_steps * context_steps
        curve_steps = retrieval["retrieved_curve"].permute(0, 2, 1)
        curve_hidden = self.curve_projection(curve_steps.unsqueeze(-1))
        curve_hidden = curve_hidden + self.horizon_embedding.view(1, q, 1, d)
        direct_features = torch.cat(
            (
                encoded["proposal_hidden"],
                query_steps,
                context_steps,
                curve_hidden,
            ),
            dim=-1,
        )
        prediction_normalized = self.direct_head(
            self.direct_decoder(direct_features)
        )
        prediction = prediction_normalized * self.std + self.mean
        return {
            "pred_future": prediction,
            "query": encoded["query"],
            "steff_proposal_feature": encoded["proposal"],
            "retrieval_context": retrieval["context"],
            "retrieved_curve_normalized": retrieval["retrieved_curve"],
            "retrieval_weights": retrieval["weights"],
            "retrieval_confidence": retrieval["confidence"],
            "retrieval_gate": retrieval["gate"],
            "branch_weight": retrieval.get("branch_weight"),
            "temporal_retrieval_confidence": (
                retrieval["temporal"]["confidence"]
                if "temporal" in retrieval
                else None
            ),
            "spatial_retrieval_confidence": (
                retrieval["spatial"]["confidence"]
                if "spatial" in retrieval
                else None
            ),
            "retrieval_valid": retrieval["valid"],
        }
