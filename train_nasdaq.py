#!/usr/bin/env python3
"""
Train N-BEATS ± RevIN on a single Nasdaq-100 series (NDX index, 5-min data)
and produce a Fig-6-style one-shot forecast plot.

Data: nasdaq100_padding.csv — 82 stocks + NDX index, 5-min intervals, ~141 days.
We train univariate N-BEATS (num_vars=1) on the NDX column (col 81).
pred=60 → 5 hours ahead (matches paper's pred=60 steps).

Usage:
    python train_nasdaq.py
    python train_nasdaq.py --pred_len 30
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import NBeats
from norms import wrap_with_norm
from train import Trainer, lr_grid_search
from torch.utils.data import DataLoader, TensorDataset

# ── config ────────────────────────────────────────────────────────────────────
DATA_URL   = "https://cseweb.ucsd.edu/~yaq007/nasdaq100/small/nasdaq100_padding.csv"
DATA_FILE  = Path("data/nasdaq100_padding.csv")
CKPT_DIR   = Path("checkpoints")
OUT_DIR    = Path("paper_output")
OUT_DIR.mkdir(exist_ok=True)

NUM_VARS   = 1        # univariate — NDX index column
COL        = 81       # column index for NDX (last column)
INPUT_LEN  = 60       # paper Appendix A: input=60 for Nasdaq
SEED       = 12

COLORS = {
    "gt":    "#d62728",
    "none":  "#ff7f0e",
    "revin": "#1f77b4",
}


# ── data ──────────────────────────────────────────────────────────────────────

def load_ndx_series():
    """Return raw NDX price series as float32 array, shape (T,)."""
    if not DATA_FILE.exists():
        import urllib.request
        print(f"Downloading {DATA_URL} …")
        DATA_FILE.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    df = pd.read_csv(DATA_FILE, header=None, low_memory=False)
    series = df.iloc[1:, COL].astype(float).values.astype(np.float32)
    return series


def make_loaders(series, input_len, pred_len, batch_size=32):
    """Build train/val/test DataLoaders from a 1-D series using 70/10/20 split."""
    T  = len(series)
    t1 = int(T * 0.70)
    t2 = t1 + int(T * 0.10)

    splits = {
        "train": series[:t1],
        "val":   series[t1:t2],
        "test":  series[t2:],
    }

    # normalise with train stats
    tr_mean = splits["train"].mean()
    tr_std  = splits["train"].std()
    if tr_std < 1e-8:
        tr_std = 1.0

    def windows(arr):
        arr_norm = (arr - tr_mean) / tr_std
        xs, ys = [], []
        for i in range(len(arr_norm) - input_len - pred_len + 1):
            xs.append(arr_norm[i: i + input_len])
            ys.append(arr_norm[i + input_len: i + input_len + pred_len])
        if not xs:
            return None
        X = torch.tensor(np.stack(xs))[:, :, None]   # (N, T_x, 1)
        Y = torch.tensor(np.stack(ys))[:, :, None]   # (N, T_y, 1)
        return DataLoader(TensorDataset(X, Y), batch_size=batch_size, shuffle=(arr is splits["train"]))

    loaders = {k: windows(v) for k, v in splits.items()}
    return loaders, tr_mean, tr_std


# ── model ─────────────────────────────────────────────────────────────────────

def build_nbeats(input_len, pred_len, norm):
    base = NBeats(
        input_len=input_len, pred_len=pred_len, num_vars=NUM_VARS,
        hidden_size=512, n_trend_blocks=3, n_seasonal_blocks=3, trend_degree=3,
    )
    return wrap_with_norm(base, norm, NUM_VARS)


# ── train ─────────────────────────────────────────────────────────────────────

def train_one(norm, input_len, pred_len, loaders, device):
    tag      = f"Nasdaq_ndx_nbeats_{norm}_{pred_len}_{SEED}"
    ckpt_dir = CKPT_DIR / tag
    best_pt  = ckpt_dir / "best.pt"

    if best_pt.exists():
        print(f"  [{norm}] checkpoint exists, skipping")
        return ckpt_dir

    print(f"  [{norm}] LR grid search …")
    best_lr = lr_grid_search(
        model_fn=lambda: build_nbeats(input_len, pred_len, norm).to(device),
        loaders=loaders,
        lr_candidates=[1e-5, 1e-4, 1e-3],
        epochs=3,
        weight_decay=1e-3,
        device=device,
        tmp_dir=f"/tmp/nasdaq_lrsearch_{norm}",
    )

    print(f"  [{norm}] training lr={best_lr:.0e} …")
    torch.manual_seed(SEED)
    model = build_nbeats(input_len, pred_len, norm).to(device)
    trainer = Trainer(
        model, loaders,
        lr=best_lr, weight_decay=1e-3,
        device=device,
        checkpoint_dir=ckpt_dir,
        use_amp=False,
    )
    trainer.fit(epochs=100, patience=10)
    result = trainer.evaluate("test")
    print(f"  [{norm}] test MSE={result['mse']:.4f}  MAE={result['mae']:.4f}")
    return ckpt_dir


# ── forecast ──────────────────────────────────────────────────────────────────

def one_shot_forecast(norm, input_len, pred_len, test_series, tr_mean, tr_std, device):
    """Load checkpoint, run one forecast at end of test set. Returns raw-scale arrays."""
    tag   = f"Nasdaq_ndx_nbeats_{norm}_{pred_len}_{SEED}"
    ckpt  = CKPT_DIR / tag / "best.pt"
    model = build_nbeats(input_len, pred_len, norm).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    T              = len(test_series)
    forecast_start = T - pred_len
    context_start  = forecast_start - input_len
    context_norm   = (test_series[context_start:forecast_start] - tr_mean) / tr_std

    x = torch.tensor(context_norm[:, None][None]).to(device)   # (1, input_len, 1)
    with torch.no_grad():
        out = model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
    pred_norm = out.squeeze().cpu().numpy()                    # (pred_len,)
    pred_raw  = pred_norm * tr_std + tr_mean
    return pred_raw, forecast_start


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_len", type=int, default=60)
    parser.add_argument("--device",   default=None)
    args = parser.parse_args()

    pred_len  = args.pred_len
    input_len = INPUT_LEN
    device    = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  pred_len={pred_len}  |  input_len={input_len}")

    series = load_ndx_series()
    print(f"NDX series: {len(series)} timesteps (5-min), range [{series.min():.1f}, {series.max():.1f}]")

    loaders, tr_mean, tr_std = make_loaders(series, input_len, pred_len)

    T  = len(series)
    t2 = int(T * 0.70) + int(T * 0.10)
    test_series = series[t2:]

    for norm in ("none", "revin"):
        print(f"\n=== N-BEATS norm={norm} ===")
        train_one(norm, input_len, pred_len, loaders, device)

    # ── plot ──────────────────────────────────────────────────────────────────
    print("\nGenerating forecast plot …")
    pred_none,  fs = one_shot_forecast("none",  input_len, pred_len, test_series, tr_mean, tr_std, device)
    pred_revin, _  = one_shot_forecast("revin", input_len, pred_len, test_series, tr_mean, tr_std, device)

    T_te  = len(test_series)
    x_full = np.arange(T_te)
    x_fore = np.arange(fs, T_te)
    gt_full = test_series
    gt_fore = test_series[fs:]

    fig, axes = plt.subplots(2, 1, figsize=(13, 5.0), sharex=True)
    for ax, norm, pred, label in [
        (axes[0], "none",  pred_none,  "N-BEATS (baseline)"),
        (axes[1], "revin", pred_revin, "N-BEATS + RevIN"),
    ]:
        ax.plot(x_full, gt_full, color=COLORS["gt"], lw=0.8, alpha=0.45, label="Ground Truth")
        ax.plot(x_fore, gt_fore, color=COLORS["gt"], lw=1.6, zorder=3)
        ax.plot(x_fore, pred,    color=COLORS[norm],  lw=1.2, alpha=0.9, label=label)
        ax.axvline(fs, color="gray", lw=0.8, ls="--")
        ax.set_title(label, fontsize=9, loc="left")
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=7)
        ax.set_ylabel("NDX price", fontsize=8)

    axes[1].set_xlabel(f"Test timestep (5-min intervals, pred={pred_len} steps)", fontsize=8)
    fig.suptitle(f"Nasdaq-100 NDX — N-BEATS forecast  |  pred={pred_len} steps (~{pred_len*5//60}h)",
                 fontsize=10)
    fig.tight_layout()

    out_png = OUT_DIR / f"fig6_nasdaq_pred{pred_len}.png"
    out_pdf = OUT_DIR / f"fig6_nasdaq_pred{pred_len}.pdf"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out_png}")
    print(f"Saved {out_pdf}")

    # ── zoomed: context window + forecast only ────────────────────────────────
    context = 120   # steps of history to show before forecast
    zoom_start = max(0, fs - context)

    x_zoom = np.arange(zoom_start, T_te)
    gt_zoom = test_series[zoom_start:]
    x_fore_zoom = np.arange(fs, T_te)

    fig2, axes2 = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True)
    for ax, norm, pred, label in [
        (axes2[0], "none",  pred_none,  "N-BEATS (baseline)"),
        (axes2[1], "revin", pred_revin, "N-BEATS + RevIN"),
    ]:
        ax.plot(x_zoom,      gt_zoom,  color=COLORS["gt"],   lw=1.2, label="Ground Truth")
        ax.plot(x_fore_zoom, pred,     color=COLORS[norm],   lw=1.4, alpha=0.9, label=label, ls="--")
        ax.axvline(fs, color="gray", lw=0.8, ls=":")
        ax.set_title(label, fontsize=9, loc="left")
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=7)
        ax.set_ylabel("NDX price", fontsize=8)

    axes2[1].set_xlabel(f"Test timestep (5-min intervals, pred={pred_len} steps)", fontsize=8)
    fig2.suptitle(f"Nasdaq-100 NDX — zoomed forecast region  |  pred={pred_len} steps (~{pred_len*5//60}h)",
                  fontsize=10)
    fig2.tight_layout()

    out_zoom_png = OUT_DIR / f"fig6_nasdaq_pred{pred_len}_zoom.png"
    out_zoom_pdf = OUT_DIR / f"fig6_nasdaq_pred{pred_len}_zoom.pdf"
    fig2.savefig(out_zoom_png, dpi=150, bbox_inches="tight")
    fig2.savefig(out_zoom_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_zoom_png}")
    print(f"Saved {out_zoom_pdf}")


if __name__ == "__main__":
    main()
