#!/usr/bin/env python3
"""
Download checkpoints from S3, run a single forecast on ETTh1 test set,
and produce a Fig-1-style plot: full test series as ground truth (left ~3/4),
with each model's one-shot prediction overlaid on the final pred_len steps.
One panel per model.

Usage:
    python plot_forecasts.py --pred_len 720
    python plot_forecasts.py --pred_len 24
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from models import NBeats, Informer, SCINet
from norms import wrap_with_norm
from data import get_dataloaders, SPLIT_BOUNDS

# ── config ────────────────────────────────────────────────────────────────────
BUCKET     = "revin-paper-627657103080-us-east-1"
S3_PREFIX  = "revin-paper/checkpoints"
CKPT_DIR   = Path("checkpoints")
DATA_DIR   = Path("data")
OUT_DIR    = Path("paper_output")

INPUT_LENS = {24: 48, 168: 168, 336: 336, 720: 360, 960: 336}

NUM_VARS   = 7
SEED       = 12

# best norm per model per pred_len (whichever gave lower MSE)
# populated from our results
BEST_NORM  = {
    "informer": "revin",
    "nbeats":   "revin",
    "scinet":   "revin",
}

MODEL_LABELS = {"informer": "Informer", "nbeats": "N-BEATS", "scinet": "SCINet"}
COLORS = {
    "gt":       "#d62728",
    "informer": "#1f77b4",
    "nbeats":   "#2ca02c",
    "scinet":   "#ff7f0e",
}

# ── helpers ───────────────────────────────────────────────────────────────────

def download_checkpoint(model, norm, pred_len, seed=SEED):
    tag  = f"ETTh1_{model}_{norm}_{pred_len}_{seed}"
    dest = CKPT_DIR / tag / "best.pt"
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    s3_path = f"s3://{BUCKET}/{S3_PREFIX}/{tag}/best.pt"
    print(f"Downloading {s3_path} …")
    r = subprocess.run(["aws", "s3", "cp", s3_path, str(dest)], capture_output=True)
    if r.returncode != 0:
        print(f"  Failed: {r.stderr.decode().strip()}")
        return None
    return dest


def build_model(model_name, norm, input_len, pred_len):
    if model_name == "nbeats":
        base = NBeats(input_len=input_len, pred_len=pred_len, num_vars=NUM_VARS,
                      hidden_size=512, n_trend_blocks=3, n_seasonal_blocks=3,
                      trend_degree=3)
    elif model_name == "informer":
        base = Informer(input_len=input_len, pred_len=pred_len, num_vars=NUM_VARS,
                        d_model=512, n_heads=8, n_enc_layers=2, n_dec_layers=1,
                        d_ff=2048, factor=5, dropout=0.05)
    elif model_name == "scinet":
        base = SCINet(input_len=input_len, pred_len=pred_len, num_vars=NUM_VARS,
                      n_levels=3, hidden_size=1, kernel_size=5, dropout=0.5)
    return wrap_with_norm(base, norm, NUM_VARS)


def load_etth1_test(data_dir, input_len, pred_len):
    """Return (data, train_mean, train_std) numpy arrays, normalised as during training."""
    df = pd.read_csv(data_dir / "ETTh1.csv", parse_dates=["date"], index_col="date")
    data = df.select_dtypes(include=[np.number]).values.astype(np.float32)

    bounds = SPLIT_BOUNDS["ETTh1"]
    tr_s, tr_e = bounds["train"]
    te_s, te_e = bounds["test"]

    tr_mean = data[tr_s:tr_e].mean(0, keepdims=True)
    tr_std  = data[tr_s:tr_e].std(0,  keepdims=True)
    tr_std  = np.where(tr_std < 1e-8, 1.0, tr_std)

    test_raw  = data[te_s:te_e]
    test_norm = (test_raw - tr_mean) / tr_std
    return test_norm, test_raw, tr_mean.squeeze(), tr_std.squeeze()


def single_forecast(model, test_norm, input_len, pred_len, device):
    """Run one forecast starting from (T - pred_len - input_len).
    Returns predictions in normalised space, shape (pred_len, num_vars).
    """
    model.eval()
    T = len(test_norm)
    # forecast window starts so it ends exactly at T
    forecast_start = T - pred_len
    context_start  = forecast_start - input_len
    assert context_start >= 0, "test set too short for input_len + pred_len"
    x = torch.tensor(test_norm[context_start: forecast_start]).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
    return out.squeeze(0).cpu().numpy()   # (pred_len, num_vars)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_len", type=int, default=720)
    parser.add_argument("--var",      type=int, default=0,
                        help="Which variable to plot (0=HUFL)")
    parser.add_argument("--device",   default=None)
    args = parser.parse_args()

    pred_len  = args.pred_len
    input_len = INPUT_LENS[pred_len]
    device    = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    var       = args.var

    # download data if needed
    DATA_DIR.mkdir(exist_ok=True)
    if not (DATA_DIR / "ETTh1.csv").exists():
        subprocess.run(["python3", "-c",
            "from data import _download_ett; from pathlib import Path; _download_ett(Path('data'))"])

    test_norm, test_raw, tr_mean, tr_std = load_etth1_test(DATA_DIR, input_len, pred_len)

    MODELS = ["informer", "nbeats", "scinet"]
    all_preds = {}   # model -> normalised predictions array

    T = len(test_norm)
    forecast_start = T - pred_len   # index into test_raw where forecast begins

    for model_name in MODELS:
        norm = BEST_NORM[model_name]
        ckpt = download_checkpoint(model_name, norm, pred_len)
        if ckpt is None:
            print(f"Skipping {model_name} — checkpoint not found")
            continue
        model = build_model(model_name, norm, input_len, pred_len).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state)
        pred_norm = single_forecast(model, test_norm, input_len, pred_len, device)
        # denormalise
        all_preds[model_name] = pred_norm * tr_std + tr_mean   # (pred_len, num_vars)
        print(f"  {model_name}: forecast {pred_len} steps starting at test[{forecast_start}]")

    if not all_preds:
        print("No predictions generated.")
        return

    # full ground truth over test set
    gt_full = test_raw[:, var]                          # (T,)
    gt_fore = test_raw[forecast_start:, var]            # (pred_len,) — overlap region
    x_full  = np.arange(T)
    x_fore  = np.arange(forecast_start, T)

    # ── plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(len(all_preds), 1,
                             figsize=(13, 2.8 * len(all_preds)),
                             sharex=True)
    if len(all_preds) == 1:
        axes = [axes]

    for ax, model_name in zip(axes, all_preds):
        pred_v = all_preds[model_name][:, var]          # (pred_len,)

        # full ground truth (thin, light)
        ax.plot(x_full, gt_full, color=COLORS["gt"], lw=0.8, alpha=0.5,
                label="Ground Truth")
        # ground truth in forecast region (thick, same colour)
        ax.plot(x_fore, gt_fore, color=COLORS["gt"], lw=1.4, zorder=3)
        # model prediction
        ax.plot(x_fore, pred_v, color=COLORS[model_name], lw=1.2,
                label=MODEL_LABELS[model_name] + " + RevIN", alpha=0.9)
        # vertical line at forecast start
        ax.axvline(forecast_start, color="gray", lw=0.8, ls="--")

        ax.set_ylabel(f"var {var}", fontsize=8)
        ax.set_title(MODEL_LABELS[model_name], fontsize=9, loc="left")
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=7)

    axes[-1].set_xlabel(f"Test timestep  (pred_len={pred_len})", fontsize=8)
    fig.suptitle(f"ETTh1 — One-shot forecast  |  pred={pred_len}  |  var {var}",
                 fontsize=10)
    fig.tight_layout()

    out_png = OUT_DIR / f"fig1_forecast_pred{pred_len}.png"
    out_pdf = OUT_DIR / f"fig1_forecast_pred{pred_len}.pdf"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out_png}")
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    main()
