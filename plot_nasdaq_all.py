#!/usr/bin/env python3
"""
Plot one-shot Nasdaq-100 NDX forecasts for all 3 models (N-BEATS, SCINet, Informer).
Shows last 1000 steps of test set + 60-step one-shot forecast.
One panel per model, baseline (dashed) vs +RevIN (solid).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import NBeats, Informer, SCINet
from norms import wrap_with_norm

DATA_FILE = Path("data/nasdaq100_padding.csv")
CKPT_DIR  = Path("checkpoints")
OUT_DIR   = Path("paper_output")
OUT_DIR.mkdir(exist_ok=True)

COL       = 81    # NDX index column
NUM_VARS  = 1
INPUT_LEN = 60
PRED_LEN  = 60
SEED      = 12
ZOOM      = 1000  # last N test steps to show before forecast

COLORS = {
    "gt":             "#d62728",
    "nbeats_none":    "#98df8a",
    "nbeats_revin":   "#2ca02c",
    "scinet_none":    "#ffbb78",
    "scinet_revin":   "#ff7f0e",
    "informer_none":  "#aec7e8",
    "informer_revin": "#1f77b4",
}

MODELS = [
    ("nbeats",   "N-BEATS"),
    ("scinet",   "SCINet"),
    ("informer", "Informer"),
]

COMBINED_MODELS = [
    ("scinet",   "SCINet",   "#ff7f0e"),
    ("informer", "Informer", "#1f77b4"),
]


def load_ndx_test():
    df = pd.read_csv(DATA_FILE, header=None, low_memory=False)
    series = df.iloc[1:, COL].astype(float).values.astype(np.float32)
    T  = len(series)
    t1 = int(T * 0.70)
    t2 = t1 + int(T * 0.10)
    tr_mean = series[:t1].mean()
    tr_std  = series[:t1].std()
    if tr_std < 1e-8:
        tr_std = 1.0
    return series[t2:], tr_mean, tr_std


def build_model(model_name, norm):
    if model_name == "nbeats":
        base = NBeats(INPUT_LEN, PRED_LEN, NUM_VARS,
                      hidden_size=512, n_trend_blocks=3, n_seasonal_blocks=3, trend_degree=3)
    elif model_name == "scinet":
        base = SCINet(INPUT_LEN, PRED_LEN, NUM_VARS,
                      n_levels=3, hidden_size=1, kernel_size=5, dropout=0.5)
    elif model_name == "informer":
        base = Informer(INPUT_LEN, PRED_LEN, NUM_VARS,
                        d_model=512, n_heads=8, n_enc_layers=2, n_dec_layers=1,
                        d_ff=2048, factor=5, dropout=0.05,
                        token_len=min(48, INPUT_LEN // 2))
    return wrap_with_norm(base, norm, NUM_VARS)


def one_shot(model_name, norm, test_series, tr_mean, tr_std):
    tag  = f"Nasdaq_ndx_{model_name}_{norm}_{PRED_LEN}_{SEED}"
    ckpt = CKPT_DIR / tag / "best.pt"
    if not ckpt.exists():
        print(f"  Missing checkpoint: {ckpt}")
        return None

    model = build_model(model_name, norm)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    T  = len(test_series)
    fs = T - PRED_LEN
    ctx_norm = (test_series[fs - INPUT_LEN:fs] - tr_mean) / tr_std
    x = torch.tensor(ctx_norm[:, None][None])   # (1, input_len, 1)
    with torch.no_grad():
        out = model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
    pred_norm = out.squeeze().cpu().numpy()
    return pred_norm * tr_std + tr_mean, fs


def main():
    test_series, tr_mean, tr_std = load_ndx_test()
    T = len(test_series)

    # gather all forecasts
    forecasts = {}
    fs = None
    for model_name, _ in MODELS:
        result = one_shot(model_name, "none", test_series, tr_mean, tr_std)
        if result is not None:
            forecasts[model_name], fs = result

    zoom_start = max(0, fs - ZOOM)
    x_hist = np.arange(zoom_start, fs)
    x_fore = np.arange(fs, T)
    gt_hist = test_series[zoom_start:fs]
    gt_fore = test_series[fs:]

    model_styles = [
        ("nbeats",   "N-BEATS",   COLORS["nbeats_none"]),
        ("scinet",   "SCINet",    COLORS["scinet_none"]),
        ("informer", "Informer",  COLORS["informer_none"]),
    ]

    fig, ax = plt.subplots(1, 1, figsize=(13, 3.2))
    for ax in [ax]:
        ax.plot(x_hist, gt_hist, color=COLORS["gt"], lw=1.0, label="Ground Truth")
        ax.plot(x_fore, gt_fore, color=COLORS["gt"], lw=1.5, zorder=4)
        for model_name, label, color in model_styles:
            if model_name in forecasts:
                ax.plot(x_fore, forecasts[model_name],
                        color=color, lw=1.2, ls="--", alpha=0.9, label=f"{label} (baseline)")
        ax.axvline(fs, color="gray", lw=0.8, ls="--")
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=7)
        ax.set_ylabel("NDX price", fontsize=8)

    ax.set_xlabel(f"Test timestep (5-min bars, last {ZOOM} shown + {PRED_LEN}-step forecast)", fontsize=8)
    fig.suptitle(f"Nasdaq-100 NDX — one-shot baseline forecasts, pred={PRED_LEN} steps (~{PRED_LEN*5//60}h)", fontsize=10)
    fig.tight_layout()

    out_png = OUT_DIR / "fig_nasdaq_all_models.png"
    out_pdf = OUT_DIR / "fig_nasdaq_all_models.pdf"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png}")
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    main()
