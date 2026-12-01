"""Prepare DRIFT window inputs for PEMS08 or PEMS-BAY."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from window_cache_converter import convert


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("PEMS08", "PEMS-BAY"))
    parser.add_argument("--data-dir", required=True, type=Path,
                        help="directory containing train.npz, val.npz and test.npz")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    nodes = {"PEMS08": 170, "PEMS-BAY": 325}[args.dataset]
    convert(args.data_dir, args.out_dir, ROOT / args.dataset / "field_builder",
            expected_nodes=nodes, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
