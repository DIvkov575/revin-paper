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

MODEL_LABELS = {"informer": "Informer", "nbeats": "N-BEATS", "scinet": "SCINet"}

# Per model: (base_color, revin_color)
COLORS = {
    "gt":               "#d62728",
    "informer_none":    "#aec7e8",   # light blue  — baseline
    "informer_revin":   "#1f77b4",   # blue        — +RevIN
    "nbeats_none":      "#98df8a",   # light green — baseline
    "nbeats_revin":     "#2ca02c",   # green       — +RevIN
    "scinet_none":      "#ffbb78",   # light orange — baseline
    "scinet_revin":     "#ff7f0e",   # orange       — +RevIN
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


def detect_input_len_from_checkpoint(ckpt_path, model_name):
    """Read input_len from saved weights to handle checkpoints from different training runs."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if model_name == "nbeats":
        # fc.0.weight shape: [hidden, input_len]
        for key in ("trend_blocks.0.fc.0.weight", "model.trend_blocks.0.fc.0.weight"):
            if key in state:
                return state[key].shape[1]
    elif model_name == "scinet":
        # out_proj.weight shape: [pred_len*num_vars, padded_len*num_vars]
        # padded_len == input_len when input_len is a multiple of 2^n_levels (=8)
        for key in ("out_proj.weight", "model.out_proj.weight"):
            if key in state:
                padded_x_vars = state[key].shape[1]
                return padded_x_vars // NUM_VARS  # padded_len; equals input_len when pad==0
    # Informer: input_len not directly recoverable from weights; rely on INPUT_LENS
    return None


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
    NORMS  = ["none", "revin"]
    # all_preds[(model, norm)] = denormalised predictions (pred_len, num_vars)
    all_preds = {}

    T = len(test_norm)
    forecast_start = T - pred_len   # index into test_raw where forecast begins

    for model_name in MODELS:
        for norm in NORMS:
            ckpt = download_checkpoint(model_name, norm, pred_len)
            if ckpt is None:
                print(f"Skipping {model_name}/{norm} — checkpoint not found")
                continue
            # Use input_len from checkpoint if detectable, otherwise fall back to table
            detected = detect_input_len_from_checkpoint(ckpt, model_name)
            eff_input_len = detected if detected is not None else input_len
            if detected and detected != input_len:
                print(f"  {model_name}/{norm}: checkpoint input_len={detected} "
                      f"(differs from table={input_len}), using {detected}")
            model = build_model(model_name, norm, eff_input_len, pred_len).to(device)
            state = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(state)
            pred_norm = single_forecast(model, test_norm, eff_input_len, pred_len, device)
            all_preds[(model_name, norm)] = pred_norm * tr_std + tr_mean
            print(f"  {model_name}/{norm}: forecast {pred_len} steps starting at test[{forecast_start}]")

    if not all_preds:
        print("No predictions generated.")
        return

    # full ground truth over test set
    gt_full = test_raw[:, var]                          # (T,)
    gt_fore = test_raw[forecast_start:, var]            # (pred_len,) — overlap region
    x_full  = np.arange(T)
    x_fore  = np.arange(forecast_start, T)

    # ── plot: one subplot per model, baseline vs +RevIN overlaid ─────────────
    present_models = [m for m in MODELS if any(k[0] == m for k in all_preds)]
    fig, axes = plt.subplots(len(present_models), 1,
                             figsize=(13, 2.8 * len(present_models)),
                             sharex=True)
    if len(present_models) == 1:
        axes = [axes]

    for ax, model_name in zip(axes, present_models):
        # full ground truth (thin, faded)
        ax.plot(x_full, gt_full, color=COLORS["gt"], lw=0.8, alpha=0.4,
                label="Ground Truth")
        # ground truth in forecast region (thick)
        ax.plot(x_fore, gt_fore, color=COLORS["gt"], lw=1.5, zorder=4)

        # baseline (dashed)
        if (model_name, "none") in all_preds:
            pred_v = all_preds[(model_name, "none")][:, var]
            ax.plot(x_fore, pred_v,
                    color=COLORS[f"{model_name}_none"], lw=1.2, ls="--", alpha=0.9,
                    label=f"{MODEL_LABELS[model_name]} (baseline)", zorder=3)

        # +RevIN (solid)
        if (model_name, "revin") in all_preds:
            pred_v = all_preds[(model_name, "revin")][:, var]
            ax.plot(x_fore, pred_v,
                    color=COLORS[f"{model_name}_revin"], lw=1.4, ls="-", alpha=0.95,
                    label=f"{MODEL_LABELS[model_name]} + RevIN", zorder=3)

        # vertical separator
        ax.axvline(forecast_start, color="gray", lw=0.8, ls="--")

        ax.set_ylabel(f"var {var}", fontsize=8)
        ax.set_title(MODEL_LABELS[model_name], fontsize=9, loc="left")
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=7)

    axes[-1].set_xlabel(f"Test timestep  (pred_len={pred_len}, dashed line = forecast start)", fontsize=8)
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
