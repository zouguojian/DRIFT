# Frozen inherited encoder with the existing FPA-MoE and node-time RAG

This is a separate training copy of `20261004_NodeTimeRAG_FPA_Clock2h`.
The original FPA forward structure, six experts, dual-axis router, retrieval
logic, and output equation are unchanged. It does not add a frozen baseline
prediction branch and does not add baseline-plus-residual output fusion.

With `--freeze-inherited-encoder`, the checkpoint initializes the shared
STEFF representation (`STEmbedding`, `STBlock_1`, `FC_1`, and
`dynamic_projection`) and those inherited weights remain frozen for the full
run. The existing FPA decoder and prediction correction, retrieval adapters,
and confidence gate remain trainable. The baseline checkpoint's original
`STBlock_2` and `FC_2` are not part of the selected FPA structure and remain
reinitialized as in the source version. Therefore this freezes inherited
baseline parameters, but does not guarantee reproducing the standalone
baseline's predictions.

The same freeze scope is used for METR-LA, PEMS08, and PEMS-BAY. Existing
dataset-specific optimizer schedules are retained; no METR-LA-only branch is
added. The run starts from the daily baseline checkpoint, never from an
already-trained MoE checkpoint, and writes a new output directory.

The ablation copy is `train_ablation.py`. It accepts the same
`--freeze-inherited-encoder` switch and runs four separately trained
conditions: `full`, `no_dynamic_field`, `no_moe`, and `no_rag`. All FPA runs
keep the original flow and pattern axes. The `no_moe` condition removes the
MoE decoder. Every condition starts from the same dataset's daily baseline checkpoint and
freezes the same shared encoder. It uses that dataset's exact train-only
node-time cache with a 95-step exclusion zone. METR-LA uses the 18-slot
daily-clock constraint and its
`exact_node_time_trainonly_exclusion95_clock18slots_v1.npz` cache; PEMS08 and
PEMS-BAY retain unrestricted Top-1 retrieval and their `exclusion95_v1.npz`
caches. The launcher builds a cache if it is absent. The older ablation
directories and scripts are unchanged.
For the METR-LA `axisgrid6` run, override `RETRIEVAL_CACHE_PATH` with that cache
and set `RETRIEVAL_MAX_CLOCK_GAP_SLOTS=0`; this intentionally disables the
default clock18 filter so the cache protocol is used as stored.

Examples:

```bash
bash "/root/autodl-tmp/traffic_project/02 代码/20261006_NodeTimeRAG_FPA_FrozenEncoder/run_ablation_one.sh" PEMS08 full 42
bash "/root/autodl-tmp/traffic_project/02 代码/20261006_NodeTimeRAG_FPA_FrozenEncoder/run_ablation_one.sh" PEMS-BAY full 42
bash "/root/autodl-tmp/traffic_project/02 代码/20261006_NodeTimeRAG_FPA_FrozenEncoder/run_ablation_one.sh" PEMS08 no_dynamic_field 42
```

The METR-LA ablation launcher defaults to
`daily_dynamic_baseline_v2_adam_lr1e3_wd1e5_b32_ep60_seed42_schedpat2/best_daily_dynamic_baseline_v2.pt`.

For METR-LA, upload this complete directory to the server under `02 代码` and
run:

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate pems_mamba && bash "/root/autodl-tmp/traffic_project/02 代码/20261006_NodeTimeRAG_FPA_FrozenEncoder/run_frozen_encoder.sh" METR-LA 42 18
```

The script uses the standard `daily_dynamic_baseline_v2_adam_lr1e3_wd1e5_b32_ep60_seed42`
checkpoint for METR-LA and the existing train-only clock18 retrieval cache.
It writes `global_moe_v13_fpa_node_time_clock18slots_frozen_encoder_seed42`.
PEMS08 and PEMS-BAY use the same freeze scope by passing their dataset names
to the same runner.
