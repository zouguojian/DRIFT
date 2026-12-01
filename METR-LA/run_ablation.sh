#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo 'Usage: bash run_ablation.sh {full|no_local_branch|no_global_branch|no_local_spatial|no_local_temporal|no_global_temporal|no_global_spatial|no_future_aux_loss|no_current_reconstruction_loss|no_masked_consistency_loss|no_horizon_weighting|no_dynamic_field|no_rag|no_flow_prior|no_moe}' >&2
  exit 2
fi
ABLATION="$1"
case "$ABLATION" in
  full|no_local_branch|no_global_branch|no_local_spatial|no_local_temporal|no_global_temporal|no_global_spatial|no_future_aux_loss|no_current_reconstruction_loss|no_masked_consistency_loss|no_horizon_weighting|no_dynamic_field|no_rag|no_flow_prior|no_moe) ;;
  *) echo "Unknown ablation: $ABLATION" >&2; exit 2 ;;
esac

source /root/miniconda3/etc/profile.d/conda.sh
conda activate pems_mamba
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT="${TRAFFIC_PROJECT_ROOT:-/root/autodl-tmp/traffic_project}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="$ROOT/01 data/METR-LA"
OUT="$ROOT/03 outputs/METR-LA"
RUNROOT="$OUT/20261113_metrla_branch_ablation15_seed42"
FIELD="${FIELD_DIR:-$OUT/day_encoder_288_futureaware48_stefffulltime_st_v2}"
BASE="${BASELINE_CHECKPOINT:-$OUT/daily_dynamic_baseline_v2_futureaware48_stefffulltime_st_v2_adam_earlypat24_seed42/best_daily_dynamic_baseline_v2.pt}"
CACHE="${RETRIEVAL_CACHE:-$OUT/retrieval_cache/exact_node_time_futureaware48_stefffulltime_st_v2_trainonly_exclusion95_unrestricted.npz}"
DEST="$RUNROOT/$ABLATION/moe"

FIELD_ABLATION=false
FIELD_ARGS=()
MODEL_ABLATION=full
HEND=1.10
GATE_SOURCE=blended
case "$ABLATION" in
  no_local_branch) FIELD_ABLATION=true; FIELD_ARGS+=(--no-local-branch) ;;
  no_global_branch) FIELD_ABLATION=true; FIELD_ARGS+=(--no-global-branch) ;;
  no_local_spatial) FIELD_ABLATION=true; FIELD_ARGS+=(--no-local-spatial) ;;
  no_local_temporal) FIELD_ABLATION=true; FIELD_ARGS+=(--no-local-temporal) ;;
  no_global_temporal) FIELD_ABLATION=true; FIELD_ARGS+=(--no-global-temporal) ;;
  no_global_spatial) FIELD_ABLATION=true; FIELD_ARGS+=(--no-global-spatial) ;;
  no_future_aux_loss) FIELD_ABLATION=true; FIELD_ARGS+=(--future_loss_weight 0) ;;
  no_current_reconstruction_loss) FIELD_ABLATION=true; FIELD_ARGS+=(--future_loss_weight 1) ;;
  no_masked_consistency_loss) FIELD_ABLATION=true; FIELD_ARGS+=(--consistency-loss-weight 0) ;;
  no_horizon_weighting) HEND=1.00 ;;
  no_rag) MODEL_ABLATION=no_rag ;;
  no_dynamic_field) MODEL_ABLATION=no_dynamic_field ;;
  no_flow_prior) GATE_SOURCE=learned_only ;;
  no_moe) MODEL_ABLATION=no_moe ;;
esac

if "$FIELD_ABLATION"; then
  FIELD="$RUNROOT/$ABLATION/field"
  BASE="$RUNROOT/$ABLATION/baseline/best_daily_dynamic_baseline_v2.pt"
  CACHE="$RUNROOT/$ABLATION/retrieval/exact_node_time_trainonly_exclusion95.npz"
  for f in train.npz val.npz test.npz adjacent.npz; do
    test -s "$DATA/$f" || { echo "Missing input: $DATA/$f" >&2; exit 1; }
  done
  if [[ ! -e "$FIELD" ]]; then
    python3 -u "$CODE/field_builder/build_futureaware_daily_field.py" \
      --data_dir "$DATA" --out_dir "$FIELD" --adj_path "$DATA/adjacent.npz" \
      --support_len 288 --input_len 48 --output_len 48 --d_model 64 \
      --num_heads 8 --dropout 0.1 --batch_size 4 --epochs 10 \
      --lr 1e-3 --weight_decay 1e-4 --future_loss_weight 0.8 \
      --cache_dtype float16 --device cuda --seed 42 "${FIELD_ARGS[@]}"
  elif [[ ! -s "$FIELD/manifest.json" ]]; then
    echo "Incomplete field output: $FIELD" >&2; exit 1
  fi
  if [[ ! -s "$BASE" ]]; then
    if [[ -e "${BASE%/*}" ]]; then
      echo "Incomplete baseline output: ${BASE%/*}" >&2; exit 1
    fi
    python3 -u "$CODE/baseline/train.py" --field-dir "$FIELD" \
      --out-dir "${BASE%/*}" --context-mode history_sequence --device cuda \
      --optimizer adam --lr 1e-3 --weight-decay 1e-5 --batch-size 32 \
      --epochs 60 --patience 24 --scheduler-patience 4 \
      --scheduler-factor 0.5 --scheduler-cooldown 0 --min-lr 1e-6 \
      --monitor mae --ema-decay 0 --seed 42
  fi
fi

for f in "$CODE/moe/train_ablation.py" "$CODE/verify_inputs.py" "$BASE" "$FIELD/manifest.json"; do
  test -s "$f" || { echo "Missing input: $f" >&2; exit 1; }
done
for split in train val test; do
  for xy in x y; do
    test -s "$OUT/traffic_window_cache/${split}_${xy}.npy" || {
      echo "Missing window cache: $split $xy" >&2; exit 1;
    }
  done
done
if [[ -e "$DEST" ]]; then
  echo "Output already exists: $DEST" >&2; exit 1
fi
VERIFY_ARGS=()
if "$FIELD_ABLATION"; then VERIFY_ARGS+=(--allow-cache-missing); fi
python3 -u "$CODE/verify_inputs.py" --field "$FIELD" --baseline "$BASE" \
  --cache "$CACHE" "${VERIFY_ARGS[@]}"

python3 -u "$CODE/moe/train_ablation.py" --ablation "$MODEL_ABLATION" \
  --field-dir "$FIELD" --window-cache "$OUT/traffic_window_cache" \
  --checkpoint "$BASE" --freeze-inherited-encoder --fpa-freeze-epochs 0 \
  --retrieval-cache "$CACHE" --out-dir "$DEST" --decoder global_moe \
  --attention-heads 8 --expert-rank 16 --routing-mode fpa --router-floor 0.05 \
  --fpa-gate-source "$GATE_SOURCE" \
  --routing-diagnostic-interval 20 --device cuda --batch-size 8 \
  --epochs 80 --warmup-epochs 5 --rag-adapter-freeze-epochs 0 \
  --patience 20 --decoder-dropout 0.10 --monitor mae \
  --horizon-end-weight "$HEND" --steff-dynamic-prior \
  --retrieval-alpha-min 0.25 --retrieval-alpha-max 0.45 \
  --fpa-recent-steps 12 --fpa-bandwidth-ratio 0.15 \
  --adapter-lr 1e-4 --predictor-lr 2e-4 --inherited-predictor-lr 2e-4 \
  --encoder-lr 5e-5 --reference-dropout 0.10 --min-lr-ratio 0.10 \
  --weight-decay-override 0 --no-decay-1d 0 --ema-decay 0 \
  --retrieval-exclusion-zone 95 --retrieval-max-clock-gap-slots 0 \
  --test-retrieval-bank train --score-calibration --fit-samples 200000 \
  --shrinkage 0.05 --transform-chunk 128 \
  --cross-node-query-chunk 4096 --cross-node-candidate-chunk 16384 \
  --seed 42
for f in best_global_attention.pt metrics.json test_predictions.npy; do
  test -s "$DEST/$f" || { echo "Missing final artifact: $DEST/$f" >&2; exit 1; }
done
echo "DONE: $ABLATION -> $DEST/metrics.json"
