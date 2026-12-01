#!/usr/bin/env python3
"""Run one PEMS-BAY ablation against the archived Encoder288 Full inputs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


VARIANTS = (
    "full", "no_local_branch", "no_global_branch", "no_local_spatial", "no_local_temporal", "no_local_st_operators",
    "no_global_temporal", "no_global_spatial", "no_global_st_operators",
    "no_masked_consistency_loss", "no_dynamic_field", "no_rag",
    "no_flow_prior", "no_moe", "no_horizon_weighting",
    "no_local_global_st_operators",
    "field_only", "backbone_only",
)
FIELD_VARIANTS = {
    "no_local_branch": ["--no-local-branch"],
    "no_global_branch": ["--no-global-branch"],
    "no_local_spatial": ["--no-local-spatial"],
    "no_local_temporal": ["--no-local-temporal"],
    "no_local_st_operators": ["--no-local-spatial", "--no-local-temporal"],
    "no_global_temporal": ["--no-global-temporal"],
    "no_global_spatial": ["--no-global-spatial"],
    "no_global_st_operators": ["--no-global-temporal", "--no-global-spatial"],
    "no_local_global_st_operators": [
        "--no-local-spatial", "--no-local-temporal",
        "--no-global-temporal", "--no-global-spatial",
    ],
    "no_masked_consistency_loss": ["--consistency-loss-weight", "0"],
}


def require(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)


def run(command: list[str], env: dict[str, str]) -> None:
    print("RUN " + shlex.join(command), flush=True)
    subprocess.run(command, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--project-root", type=Path,
                        default=Path("/root/autodl-tmp/traffic_project"))
    parser.add_argument("--run-root", type=Path, default=None,
                        help="directory for this ablation collection; original inputs remain under project-root")
    args = parser.parse_args()
    code = Path(__file__).resolve().parent
    root = args.project_root.resolve()
    data = root / "01 data/PEMS-BAY"
    out = root / "03 outputs/PEMS-BAY"
    runroot = (args.run_root.expanduser().resolve() if args.run_root is not None
               else out / "20261113_pemsbay_branch_ablation12_seed42")
    original_field = out / "day_encoder_288_stefffulltime_st_v2"
    original_baseline = (out / "daily_dynamic_baseline_v2_stefffulltime_st_v2_mae_earlypat30_seed42"
                         / "best_daily_dynamic_baseline_v2.pt")
    original_cache = (out / "retrieval_cache"
                      / "exact_node_time_stefffulltime_st_v2_trainonly_exclusion95.npz")
    dest = runroot / args.variant / "moe"
    if dest.exists():
        raise FileExistsError(f"Output already exists: {dest}")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    required = [code / "moe/train_ablation.py", code / "verify_inputs.py",
                original_field / "manifest.json"]
    if args.variant != "backbone_only":
        required.append(original_baseline)
    if args.variant not in ("field_only", "backbone_only"):
        required.append(original_cache)
    for path in required:
        require(path)
    for split in ("train", "val", "test"):
        for xy in ("x", "y"):
            require(out / "traffic_window_cache" / f"{split}_{xy}.npy")

    # Shared-field ablations must use exactly the original train-only Top-1 cache.
    if args.variant not in FIELD_VARIANTS:
        if args.variant != "backbone_only":
            verify = [sys.executable, "-u", str(code / "verify_inputs.py"),
                      "--field", str(original_field), "--baseline", str(original_baseline),
                      "--cache", str(original_cache)]
            if args.variant == "field_only":
                verify.append("--skip-cache")
            run(verify, env)
        field, baseline, cache = original_field, original_baseline, original_cache
    else:
        for name in ("train.npz", "val.npz", "test.npz", "adjacent.npz"):
            require(data / name)
        field = runroot / args.variant / "field"
        baseline = runroot / args.variant / "baseline/best_daily_dynamic_baseline_v2.pt"
        cache = runroot / args.variant / "retrieval/exact_node_time_trainonly_exclusion95.npz"
        if not field.exists():
            builder = code / "field_builder/build_daily_dynamic_field.py"
            require(builder)
            builder_env = env.copy()
            builder_env["PYTHONPATH"] = str(code / "field_builder") + (
                os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            run([sys.executable, "-u", str(builder),
                 "--data_dir", str(data), "--out_dir", str(field),
                 "--adj_path", str(data / "adjacent.npz"),
                 "--support_len", "288", "--input_len", "48", "--output_len", "48",
                 "--d_model", "64", "--num_heads", "8", "--dropout", "0.1",
                 "--batch_size", "4", "--epochs", "10", "--lr", "1e-3",
                 "--weight_decay", "1e-4", "--cache_dtype", "float16",
                 "--device", "cuda", "--seed", "42", *FIELD_VARIANTS[args.variant]], builder_env)
        require(field / "manifest.json")
        if not baseline.exists():
            trainer = code / "baseline/train.py"
            require(trainer)
            run([sys.executable, "-u", str(trainer), "--field-dir", str(field),
                 "--out-dir", str(baseline.parent), "--context-mode", "history_sequence",
                 "--device", "cuda", "--optimizer", "adamw", "--lr", "2e-4",
                 "--weight-decay", "1e-3", "--batch-size", "8", "--epochs", "100",
                 "--patience", "30", "--scheduler-patience", "5",
                 "--scheduler-factor", "0.5", "--scheduler-cooldown", "1",
                 "--min-lr", "1e-6", "--monitor", "mae", "--ema-decay", "0",
                 "--seed", "42"], env)
        require(baseline)
        verify = [sys.executable, "-u", str(code / "verify_inputs.py"),
                  "--field", str(field), "--baseline", str(baseline),
                  "--cache", str(cache)]
        if not cache.exists():
            verify.append("--allow-cache-missing")
        run(verify, env)

    model_variant = args.variant if args.variant in (
        "no_dynamic_field", "no_rag", "no_moe", "field_only", "backbone_only"
    ) else "full"
    gate_source = "learned_only" if args.variant == "no_flow_prior" else "blended"
    command = [
        sys.executable, "-u", str(code / "moe/train_ablation.py"),
        "--ablation", model_variant, "--field-dir", str(field),
        "--window-cache", str(out / "traffic_window_cache"),
        "--out-dir", str(dest), "--decoder",
        "global" if args.variant in ("field_only", "backbone_only") else "global_moe",
        "--attention-heads", "8", "--expert-rank", "16",
        "--routing-mode", "uniform" if args.variant in ("field_only", "backbone_only") else "fpa",
        "--router-floor", "0.05",
        "--fpa-gate-source", gate_source, "--routing-diagnostic-interval", "20",
        "--device", "cuda", "--batch-size", "8", "--epochs", "80",
        "--warmup-epochs", "5", "--rag-adapter-freeze-epochs", "0",
        "--patience", "20", "--decoder-dropout", "0.10", "--monitor", "mae",
        "--horizon-end-weight", "1.0", "--steff-dynamic-prior",
        "--uncentered-experts", "--fpa-recent-steps", "12",
        "--fpa-bandwidth-ratio", "0.15", "--adapter-lr", "1e-4",
        "--predictor-lr", "2e-4", "--inherited-predictor-lr", "2e-4",
        "--encoder-lr", "5e-5", "--reference-dropout", "0.10",
        "--min-lr-ratio", "0.10", "--weight-decay-override", "0",
        "--no-decay-1d", "0", "--ema-decay", "0",
        "--retrieval-exclusion-zone", "95", "--retrieval-max-clock-gap-slots", "0",
        "--test-retrieval-bank", "train", "--score-calibration",
        "--fit-samples", "200000", "--shrinkage", "0.05",
        "--transform-chunk", "128", "--cross-node-query-chunk", "4096",
        "--cross-node-candidate-chunk", "16384", "--seed", "42",
    ]
    if args.variant != "backbone_only":
        command.extend(["--checkpoint", str(baseline)])
    if args.variant not in ("field_only", "backbone_only"):
        command.extend(["--freeze-inherited-encoder", "--fpa-freeze-epochs", "0",
                        "--retrieval-cache", str(cache)])
    run(command, env)
    for name in ("best_global_attention.pt", "metrics.json", "test_predictions.npy"):
        require(dest / name)
    print(f"DONE {args.variant}: {dest / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
