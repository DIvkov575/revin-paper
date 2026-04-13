#!/usr/bin/env python3
"""
SageMaker entry point for the RevIN full sweep.

SageMaker injects hyperparameters as CLI args and sets environment variables:
  SM_MODEL_DIR        → /opt/ml/model       (uploaded to S3 after job)
  SM_OUTPUT_DATA_DIR  → /opt/ml/output/data (uploaded to S3 after job)
  SM_CHECKPOINTS      → /opt/ml/checkpoints (synced to S3 continuously for spot resuming)

Usage (locally for testing):
  python sagemaker_entry.py --tables 1 --epochs 2 --patience 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# ── SageMaker paths ───────────────────────────────────────────────────────────
CHECKPOINT_DIR = os.environ.get("SM_CHECKPOINTS", "/opt/ml/checkpoints")
OUTPUT_DIR     = os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data")
MODEL_DIR      = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
# Data is downloaded at runtime into /tmp (public URLs, no S3 staging needed)
DATA_DIR       = "/tmp/revin_data"

# ── parse hyperparameters injected by SageMaker ───────────────────────────────
parser = argparse.ArgumentParser(description="RevIN SageMaker entry point")
parser.add_argument("--tables",         default="1,2,3,4,5",
                    help="Comma-separated table numbers to run, e.g. '1,2,3'")
parser.add_argument("--dataset_filter", default=None,
                    help="Restrict Table 1 to a single dataset, e.g. 'ETTh1'")
parser.add_argument("--batch_size",  type=int,   default=32)
parser.add_argument("--epochs",      type=int,   default=100)
parser.add_argument("--patience",    type=int,   default=5)
parser.add_argument("--lr",          type=float, default=1e-4)
parser.add_argument("--weight_decay",type=float, default=1e-3)
parser.add_argument("--seeds",       type=int, nargs="+", default=[12, 22, 32, 42, 52])
parser.add_argument("--lr_search",   action="store_true")
parser.add_argument("--num_workers", type=int,   default=4)
parser.add_argument("--device",      default=None)
args = parser.parse_args()

# ── wire SageMaker paths back into main.py's namespace ───────────────────────
# We import main and monkey-patch args rather than shelling out, so that
# Python's process stays alive and SageMaker can capture all stdout/stderr.
sys.path.insert(0, str(Path(__file__).parent))
import torch
import main as m

args.data_dir       = DATA_DIR
args.checkpoint_dir = CHECKPOINT_DIR
args.output         = str(Path(OUTPUT_DIR) / "results.json")
args.figure_dir     = str(Path(OUTPUT_DIR) / "figures")
args.sweep_all      = True
args.eval_only      = False
args.model          = "nbeats"   # default; overridden per table
args.norm           = "revin"
args.pred_len       = 168
args.sweep          = False
args.dataset        = args.dataset_filter or "ETTh1"
args.lr_search      = True

if args.device is None:
    args.device = "cuda" if torch.cuda.is_available() else "cpu"

Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

print(f"Device  : {args.device}")
print(f"Tables  : {args.tables}")
print(f"Data dir: {DATA_DIR}")
print(f"Ckpt dir: {CHECKPOINT_DIR}")
print(f"Out dir : {OUTPUT_DIR}")

# ── run requested tables ──────────────────────────────────────────────────────
all_results: dict = {}
tables = [t.strip() for t in args.tables.split(",")]

for table in tables:
    print(f"\n{'#'*70}")
    print(f"# TABLE {table}")
    print(f"{'#'*70}\n")

    args.output = str(Path(OUTPUT_DIR) / f"table{table}_results.json")

    if table == "1":
        res = m.run_table1(args)
    elif table == "2":
        res = m.run_table2(args)
    elif table == "3":
        res = m.run_table3(args)
    elif table == "4":
        res = m.run_table4(args)
    elif table == "5":
        res = m.run_table5(args)
    else:
        print(f"Unknown table {table!r}, skipping.")
        continue

    all_results[f"table{table}"] = res

# ── write combined results to model dir (uploaded to S3) ─────────────────────
combined_path = Path(MODEL_DIR) / "all_results.json"
combined_path.parent.mkdir(parents=True, exist_ok=True)
combined_path.write_text(json.dumps(all_results, indent=2))
print(f"\nAll results written to {combined_path}")
