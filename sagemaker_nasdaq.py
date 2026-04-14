#!/usr/bin/env python3
"""
SageMaker entry point: train N-BEATS ± RevIN on Nasdaq-100 NDX series (univariate).
Saves checkpoints to SM_CHECKPOINTS and results JSON to SM_OUTPUT_DATA_DIR.
"""
import argparse, json, os, urllib.request
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

CHECKPOINT_DIR = os.environ.get("SM_CHECKPOINTS",       "/opt/ml/checkpoints")
OUTPUT_DIR     = os.environ.get("SM_OUTPUT_DATA_DIR",   "/opt/ml/output/data")
DATA_DIR       = Path("/tmp/nasdaq_data")

DATA_URL  = "https://cseweb.ucsd.edu/~yaq007/nasdaq100/small/nasdaq100_padding.csv"
COL       = 81       # NDX index column
INPUT_LEN = 60
NUM_VARS  = 1

parser = argparse.ArgumentParser()
parser.add_argument("--pred_len",     type=int,   default=60)
parser.add_argument("--epochs",       type=int,   default=100)
parser.add_argument("--patience",     type=int,   default=10)
parser.add_argument("--lr",           type=float, default=1e-4)
parser.add_argument("--weight_decay", type=float, default=1e-3)
parser.add_argument("--seed",         type=int,   default=12)
parser.add_argument("--batch_size",   type=int,   default=32)
parser.add_argument("--model",        type=str,   default="nbeats",
                    choices=["nbeats", "scinet", "informer"])
args = parser.parse_args()

import sys
sys.path.insert(0, str(Path(__file__).parent))
from models import NBeats, Informer, SCINet
from norms import wrap_with_norm
from train import Trainer, lr_grid_search

# ── data ──────────────────────────────────────────────────────────────────────
DATA_DIR.mkdir(exist_ok=True)
csv = DATA_DIR / "nasdaq100_padding.csv"
if not csv.exists():
    print(f"Downloading {DATA_URL} …")
    urllib.request.urlretrieve(DATA_URL, csv)

import pandas as pd
df     = pd.read_csv(csv, header=None, low_memory=False)
series = df.iloc[1:, COL].astype(float).values.astype(np.float32)
T      = len(series)
t1     = int(T * 0.70)
t2     = t1 + int(T * 0.10)
print(f"Series len={T}  train={t1}  val={t2-t1}  test={T-t2}")

tr_mean = series[:t1].mean()
tr_std  = series[:t1].std()

def make_loader(arr, shuffle):
    norm = (arr - tr_mean) / tr_std
    xs, ys = [], []
    for i in range(len(norm) - INPUT_LEN - args.pred_len + 1):
        xs.append(norm[i: i+INPUT_LEN])
        ys.append(norm[i+INPUT_LEN: i+INPUT_LEN+args.pred_len])
    X = torch.tensor(np.stack(xs))[:, :, None]
    Y = torch.tensor(np.stack(ys))[:, :, None]
    return DataLoader(TensorDataset(X, Y), batch_size=args.batch_size, shuffle=shuffle)

loaders = {
    "train": make_loader(series[:t1],   shuffle=True),
    "val":   make_loader(series[t1:t2], shuffle=False),
    "test":  make_loader(series[t2:],   shuffle=False),
}

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

def build_base(model_name, input_len, pred_len, num_vars):
    if model_name == "nbeats":
        return NBeats(input_len=input_len, pred_len=pred_len, num_vars=num_vars,
                      hidden_size=512, n_trend_blocks=3, n_seasonal_blocks=3, trend_degree=3)
    elif model_name == "informer":
        return Informer(input_len=input_len, pred_len=pred_len, num_vars=num_vars,
                        d_model=512, n_heads=8, n_enc_layers=2, n_dec_layers=1,
                        d_ff=2048, factor=5, dropout=0.05)
    elif model_name == "scinet":
        return SCINet(input_len=input_len, pred_len=pred_len, num_vars=num_vars,
                      n_levels=3, hidden_size=1, kernel_size=5, dropout=0.5)

results = {}

for norm in ("none", "revin"):
    print(f"\n=== {args.model} norm={norm} ===")
    tag      = f"Nasdaq_ndx_{args.model}_{norm}_{args.pred_len}_{args.seed}"
    ckpt_dir = Path(CHECKPOINT_DIR) / tag

    def model_fn():
        base = build_base(args.model, INPUT_LEN, args.pred_len, NUM_VARS)
        return wrap_with_norm(base, norm, NUM_VARS).to(device)

    torch.manual_seed(args.seed)
    best_lr = lr_grid_search(
        model_fn=model_fn,
        loaders=loaders,
        lr_candidates=[1e-5, 1e-4, 1e-3],
        epochs=3,
        weight_decay=args.weight_decay,
        device=device,
        tmp_dir=f"/tmp/lrsearch_{norm}",
    )

    torch.manual_seed(args.seed)
    trainer = Trainer(
        model_fn(), loaders,
        lr=best_lr, weight_decay=args.weight_decay,
        device=device,
        checkpoint_dir=ckpt_dir,
        use_amp=True,
    )
    trainer.fit(epochs=args.epochs, patience=args.patience)
    res = trainer.evaluate("test")
    print(f"  test MSE={res['mse']:.4f}  MAE={res['mae']:.4f}")

    # save forecast sample for plotting
    T_te   = len(series[t2:])
    fs     = T_te - args.pred_len
    ctx    = (series[t2 + fs - INPUT_LEN: t2 + fs] - tr_mean) / tr_std
    x      = torch.tensor(ctx[:, None][None]).to(device)
    trainer._load("best.pt")
    trainer.model.eval()
    with torch.no_grad():
        out = trainer.model(x)
        if isinstance(out, (tuple, list)): out = out[0]
    pred_norm = out.squeeze().cpu().numpy()
    pred_raw  = pred_norm * tr_std + tr_mean

    results[norm] = {
        "mse": res["mse"], "mae": res["mae"],
        "forecast": pred_raw.tolist(),
        "ground_truth": series[t2 + fs:].tolist(),
        "test_series": series[t2:].tolist(),
        "forecast_start": int(fs),
        "tr_mean": float(tr_mean), "tr_std": float(tr_std),
    }

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
out_json = Path(OUTPUT_DIR) / f"nasdaq_results_{args.model}.json"
out_json.write_text(json.dumps(results))
print(f"\nSaved {out_json}")
