#!/usr/bin/env bash
# Fresh METR-LA local/global field -> daily baseline -> train-only RAG + flow MoE -> test predictions.
set -euo pipefail
stage="${1:-all}"
case "$stage" in all|field|baseline|moe) ;; *) echo 'Usage: bash run_metrla.sh [all|field|baseline|moe]' >&2; exit 2 ;; esac
source /root/miniconda3/etc/profile.d/conda.sh
conda activate pems_mamba
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT="${TRAFFIC_PROJECT_ROOT:-/root/autodl-tmp/traffic_project}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="$ROOT/01 data/METR-LA"
OUT="$ROOT/03 outputs/METR-LA"
FIELD="$OUT/day_encoder_288_futureaware48_stefffulltime_st_v2"
BASE="$OUT/daily_dynamic_baseline_v2_futureaware48_stefffulltime_st_v2_adam_schedpat4_earlypat24_seed42"
CACHE="$OUT/retrieval_cache/exact_node_time_futureaware48_stefffulltime_st_v2_trainonly_exclusion95_unrestricted.npz"
MOE="$OUT/fpa_node_time_futureaware48_stefffulltime_st_v2_flowonly_alpha025045_hend110_baseschedpat4_earlypat24_frozen_seed42"

if [[ "$stage" == all || "$stage" == field ]]; then
  for f in "$DATA/train.npz" "$DATA/val.npz" "$DATA/test.npz" "$DATA/adjacent.npz" "$CODE/field_builder/build_futureaware_daily_field.py"; do test -s "$f" || { echo "Missing $f" >&2; exit 1; }; done
  test ! -e "$FIELD" || { echo "Output already exists: $FIELD" >&2; exit 1; }
  PYTHONPATH="$CODE/field_builder${PYTHONPATH:+:$PYTHONPATH}" python3 -u "$CODE/field_builder/build_futureaware_daily_field.py" \
    --data_dir "$DATA" --out_dir "$FIELD" --adj_path "$DATA/adjacent.npz" \
    --support_len 288 --input_len 48 --output_len 48 --d_model 64 --num_heads 8 \
    --dropout 0.1 --batch_size 4 --epochs 10 \
    --lr 1e-3 --weight_decay 1e-4 --future_loss_weight 0.8 \
    --cache_dtype float16 --device cuda --seed 42
fi

if [[ "$stage" == all || "$stage" == baseline ]]; then
  for f in "$FIELD/manifest.json" "$FIELD/timeline.npy" "$FIELD/dynamic_day_field_train.npy" "$FIELD/dynamic_day_field_val.npy" "$FIELD/dynamic_day_field_test.npy" "$CODE/baseline/train.py"; do test -s "$f" || { echo "Missing $f" >&2; exit 1; }; done
  test ! -e "$BASE" || { echo "Output already exists: $BASE" >&2; exit 1; }
  python3 -u "$CODE/baseline/train.py" --field-dir "$FIELD" --out-dir "$BASE" \
    --context-mode history_sequence --device cuda --optimizer adam --lr 1e-3 \
    --weight-decay 1e-5 --batch-size 32 --epochs 60 --patience 24 \
    --scheduler-patience 4 --scheduler-factor 0.5 --scheduler-cooldown 0 \
    --min-lr 1e-6 --monitor mae --ema-decay 0 --seed 42
fi

if [[ "$stage" == all || "$stage" == moe ]]; then
  for f in "$FIELD/manifest.json" "$FIELD/timeline.npy" "$FIELD/dynamic_day_field_train.npy" "$FIELD/dynamic_day_field_val.npy" "$FIELD/dynamic_day_field_test.npy" "$FIELD/origin_index_train.npy" "$FIELD/origin_index_val.npy" "$FIELD/origin_index_test.npy" "$BASE/best_daily_dynamic_baseline_v2.pt" "$CODE/moe/train_ablation.py"; do test -s "$f" || { echo "Missing $f" >&2; exit 1; }; done
  for split in train val test; do for xy in x y; do test -s "$OUT/traffic_window_cache/${split}_${xy}.npy" || { echo "Missing window cache: $split $xy" >&2; exit 1; }; done; done
  test ! -e "$MOE" || { echo "Output already exists: $MOE" >&2; exit 1; }
  python3 - "$BASE/best_daily_dynamic_baseline_v2.pt" "$FIELD" <<'PY'
import sys
from pathlib import Path
import torch
checkpoint = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
training = checkpoint.get('training_args', {})
if Path(training.get('field_dir', '')).resolve() != Path(sys.argv[2]).resolve():
    raise SystemExit('Baseline checkpoint field_dir does not match the new field')
if training.get('context_mode') != 'history_sequence':
    raise SystemExit('Baseline context_mode mismatch')
print('Verified fresh METR-LA baseline:', checkpoint.get('epoch'))
PY
  python3 -u "$CODE/moe/train_ablation.py" --ablation full --field-dir "$FIELD" \
    --window-cache "$OUT/traffic_window_cache" \
    --checkpoint "$BASE/best_daily_dynamic_baseline_v2.pt" \
    --freeze-inherited-encoder --fpa-freeze-epochs 0 \
    --retrieval-cache "$CACHE" --out-dir "$MOE" \
    --decoder global_moe --attention-heads 8 --expert-rank 16 \
    --routing-mode fpa --router-floor 0.05 \
    --routing-diagnostic-interval 20 --device cuda --batch-size 8 \
    --epochs 80 --warmup-epochs 5 --rag-adapter-freeze-epochs 0 \
    --patience 20 --decoder-dropout 0.10 --monitor mae \
    --horizon-end-weight 1.10 --steff-dynamic-prior \
    --retrieval-alpha-min 0.25 --retrieval-alpha-max 0.45 \
    --fpa-recent-steps 12 --fpa-bandwidth-ratio 0.15 \
    --adapter-lr 1e-4 --predictor-lr 2e-4 --inherited-predictor-lr 2e-4 \
    --encoder-lr 5e-5 --reference-dropout 0.10 --min-lr-ratio 0.10 \
    --weight-decay-override 0 --no-decay-1d 0 --ema-decay 0 \
    --retrieval-exclusion-zone 95 --retrieval-max-clock-gap-slots 0 \
    --test-retrieval-bank train --score-calibration --fit-samples 200000 \
    --shrinkage 0.05 --transform-chunk 128 \
    --cross-node-query-chunk 4096 --cross-node-candidate-chunk 16384 --seed 42
  for f in "$MOE/best_global_attention.pt" "$MOE/metrics.json" "$MOE/test_predictions.npy"; do test -s "$f" || { echo "Expected test artifact missing: $f" >&2; exit 1; }; done
  echo "Done: $MOE/metrics.json and $MOE/test_predictions.npy"
  test -s "$MOE/router_metadata.json" || { echo "Missing router_metadata.json" >&2; exit 1; }
  python3 - "$MOE/router_metadata.json" <<'PY_AUDIT'
import json
import sys
from pathlib import Path
metadata = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
audit = metadata.get('fpa_structural_audit', {})
assert audit.get('active_axes') == ['flow'], audit
assert audit.get('inactive_axis') == 'pattern', audit
assert audit.get('inactive_axis_components_absent') is True, audit
assert metadata.get('fpa_active_axes') == {'flow': True, 'pattern': False}, metadata.get('fpa_active_axes')
print('FPA flow-only verified: pattern axis absent')
PY_AUDIT
fi
