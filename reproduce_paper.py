#!/usr/bin/env python3
"""
Complete reproduction of Kim et al., "Reversible Instance Normalization for
Accurate Time-Series Forecasting Against Distribution Shift", ICLR 2022.

Usage
-----
# Fast mode: 1 seed, fewer epochs, subset of pred_lens → ~30 min on CPU
python reproduce_paper.py --mode fast

# Full mode: 5 seeds, 100 epochs, all pred_lens → hours/days
python reproduce_paper.py --mode full

# Only generate figures (requires existing checkpoints)
python reproduce_paper.py --mode figures

# Specific table or figure
python reproduce_paper.py --table 1 --dataset ETTh1 --model nbeats
python reproduce_paper.py --figure 3 --dataset ETTh1
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── imports from our codebase ──────────────────────────────────────────────
from data import get_dataloaders
from models import NBeats, Informer, SCINet
from norms import wrap_with_norm, NORM_NAMES
from train import Trainer, mse, mae

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

NUM_VARS = {"ETTh1": 7, "ETTh2": 7, "ETTm1": 7, "ECL": 321,
            "AirQuality": 13, "Nasdaq": 82}

# Table 1 prediction lengths per dataset
TABLE1_PRED_LENS = {
    "ETTh1": [24, 48, 168, 336, 720, 960],
    "ETTh2": [24, 48, 168, 336, 720, 960],
    "ETTm1": [24, 48, 96, 288, 672, 1344],
    "ECL":   [24, 48, 168, 336, 720, 960],
}

# Input lengths (Appendix A.11)
INPUT_LENS = {
    "ETTh1":  {24:48, 48:96, 168:168, 336:336, 720:360, 960:336},
    "ETTh2":  {24:48, 48:96, 168:168, 336:336, 720:360, 960:336},
    "ETTm1":  {24:48, 48:96, 96:192,  288:288, 672:336, 1344:336},
    "ECL":    {24:48, 48:96, 168:168, 336:336, 720:360, 960:336},
    "AirQuality": {24:48, 48:96, 168:168, 336:168, 720:360},
    "Nasdaq": {30:60, 60:60, 120:60},
}

TABLE3_PRED_LENS = {
    "ETTh1": [168, 960], "ETTh2": [168, 960],
    "ETTm1": [96, 1344], "ECL": [168, 960],
}

ALL_NORMS = ["minmax", "zscore", "layernorm", "dain",
             "batchnorm", "revbn", "instancenorm", "revin"]

FAST_CONFIG = {
    "seeds": [12],
    "epochs": 30,
    "patience": 5,
    "pred_lens": {
        "ETTh1": [24, 168, 960], "ETTh2": [24, 168, 960],
        "ETTm1": [24, 96, 672],  "ECL":   [24, 168, 960],
    },
    "datasets": ["ETTh1"],
    "models": ["nbeats"],
}

FULL_CONFIG = {
    "seeds": [12, 22, 32, 42, 52],
    "epochs": 100,
    "patience": 5,
    "pred_lens": TABLE1_PRED_LENS,
    "datasets": ["ETTh1", "ETTh2", "ETTm1", "ECL"],
    "models": ["nbeats", "informer", "scinet"],
}


# ══════════════════════════════════════════════════════════════════════════════
# MODEL FACTORY
# ══════════════════════════════════════════════════════════════════════════════

def build_model(model_name: str, norm: str,
                input_len: int, pred_len: int, num_vars: int) -> nn.Module:
    if model_name == "nbeats":
        base = NBeats(input_len, pred_len, num_vars,
                      hidden_size=512, n_trend_blocks=3, n_seasonal_blocks=3,
                      trend_degree=3)
    elif model_name == "informer":
        base = Informer(input_len, pred_len, num_vars,
                        d_model=512, n_heads=8, n_enc_layers=2, n_dec_layers=1,
                        d_ff=2048, factor=5, dropout=0.05,
                        token_len=min(48, input_len // 2))
    elif model_name == "scinet":
        base = SCINet(input_len, pred_len, num_vars,
                      n_levels=3, hidden_size=1, kernel_size=5, dropout=0.5)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return wrap_with_norm(base, norm, num_vars)


def load_checkpoint(model: nn.Module, ckpt_dir: Path, device: str) -> bool:
    p = ckpt_dir / "best.pt"
    if p.exists():
        model.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        return True
    return False


# ══════════════════════════════════════════════════════════════════════════════
# SINGLE TRAINING RUN
# ══════════════════════════════════════════════════════════════════════════════

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def run_single(dataset, model_name, norm, pred_len, input_len,
               seed, args, config) -> dict:
    set_seed(seed)
    num_vars = NUM_VARS[dataset]
    tag = f"{dataset}_{model_name}_{norm}_{pred_len}_{seed}"
    ckpt_dir = Path(args.checkpoint_dir) / tag

    loaders = get_dataloaders(
        dataset_name=dataset, input_len=input_len, pred_len=pred_len,
        data_dir=args.data_dir, batch_size=args.batch_size,
    )

    # LR search for N-BEATS (Appendix A.12)
    if model_name == "nbeats" and config.get("lr_search", False):
        from train import lr_grid_search
        lr = lr_grid_search(
            model_fn=lambda: build_model(model_name, norm, input_len, pred_len, num_vars),
            loaders=loaders, lr_candidates=[1e-5, 5e-5, 1e-4, 5e-4, 1e-3],
            epochs=5, device=args.device, tmp_dir=ckpt_dir / "lrs"
        )
    else:
        lr = {"nbeats": 1e-4, "informer": 1e-4, "scinet": 1e-3}.get(model_name, 1e-4)

    model = build_model(model_name, norm, input_len, pred_len, num_vars)
    trainer = Trainer(
        model=model, loaders=loaders, lr=lr,
        weight_decay=1e-3,
        device=args.device, checkpoint_dir=ckpt_dir,
        ilt_weight=0.5 if model_name == "scinet" else 0.0,
        clip_grad=1.0 if model_name == "informer" else None,
    )

    if not args.eval_only:
        trainer.fit(epochs=config["epochs"], patience=config["patience"])

    r = trainer.evaluate("test", load_best=True)
    return r


def run_sweep(dataset, model_name, norm, pred_lens, args, config,
              input_len_override=None) -> dict:
    results = {}
    num_vars = NUM_VARS[dataset]

    for pred_len in pred_lens:
        input_len = input_len_override or INPUT_LENS[dataset].get(pred_len, pred_len * 2)
        print(f"\n  ▸ {dataset} | {model_name}+{norm} | "
              f"pred={pred_len} input={input_len}")

        seed_res = []
        for seed in config["seeds"]:
            t0 = time.time()
            r = run_single(dataset, model_name, norm, pred_len, input_len,
                           seed, args, config)
            elapsed = time.time() - t0
            r["seed"] = seed
            seed_res.append(r)
            print(f"    seed={seed:2d} MSE={r['mse']:.4f} MAE={r['mae']:.4f} "
                  f"({elapsed:.0f}s)")

        mses = [r["mse"] for r in seed_res]
        maes = [r["mae"] for r in seed_res]
        avg = dict(pred_len=pred_len,
                   mse_mean=float(np.mean(mses)), mse_std=float(np.std(mses)),
                   mae_mean=float(np.mean(maes)), mae_std=float(np.std(maes)))
        results[f"pred{pred_len}"] = dict(per_seed=seed_res, avg=avg)
        print(f"    avg MSE={avg['mse_mean']:.4f}±{avg['mse_std']:.4f}  "
              f"MAE={avg['mae_mean']:.4f}±{avg['mae_std']:.4f}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# TABLE 1  — Main results
# ══════════════════════════════════════════════════════════════════════════════

def table1(args, config) -> dict:
    """Informer / N-BEATS / SCINet ± RevIN on ETTh1/h2/m1/ECL."""
    all_results = {}

    for dataset in config["datasets"]:
        for model_name in config["models"]:
            for norm in ["none", "revin"]:
                key = f"{dataset}/{model_name}/{norm}"
                print(f"\n{'='*65}")
                print(f"  TABLE 1 | {key}")
                print(f"{'='*65}")
                res = run_sweep(dataset, model_name, norm,
                                config["pred_lens"][dataset], args, config)
                all_results[key] = res
                _save(all_results, args.out_dir / "table1_results.json")

    print_table1(all_results, config["datasets"], config["models"])
    return all_results


# ══════════════════════════════════════════════════════════════════════════════
# TABLE 2  — Long sequence (fixed input=48)
# ══════════════════════════════════════════════════════════════════════════════

def table2(args, config) -> dict:
    """ETTh1, fixed input=48, pred=[48,168,336,720,960]."""
    dataset = "ETTh1"
    pred_lens = [48, 168, 336, 720, 960]
    all_results = {}

    for model_name in config["models"]:
        for norm in ["none", "revin"]:
            key = f"{model_name}/{norm}"
            print(f"\n{'='*65}\n  TABLE 2 | {key} (fixed input=48)\n{'='*65}")
            res = run_sweep(dataset, model_name, norm, pred_lens, args, config,
                            input_len_override=48)
            all_results[key] = res
            _save(all_results, args.out_dir / "table2_results.json")

    print_table2(all_results, config["models"])
    return all_results


# ══════════════════════════════════════════════════════════════════════════════
# TABLE 3  — Normalization comparison
# ══════════════════════════════════════════════════════════════════════════════

def table3(args, config) -> dict:
    """All 8 normalization methods with N-BEATS on ETTh1/h2/m1/ECL."""
    norms_to_test = ALL_NORMS
    all_results = {}

    for dataset in config["datasets"]:
        for norm in norms_to_test:
            key = f"{dataset}/{norm}"
            print(f"\n{'='*65}\n  TABLE 3 | {key}\n{'='*65}")
            pred_lens = TABLE3_PRED_LENS[dataset]
            res = run_sweep(dataset, "nbeats", norm, pred_lens, args, config)
            all_results[key] = res
            _save(all_results, args.out_dir / "table3_results.json")

    print_table3(all_results, config["datasets"], norms_to_test)
    return all_results


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE GENERATION (from trained models)
# ══════════════════════════════════════════════════════════════════════════════

def generate_figures(args, config):
    """Generate all 6 figures from trained model checkpoints."""
    from figures import (figure2_architecture, figure4_per_timestep_mse,
                         figure5_feature_divergence)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    # ── Figure 2: architecture (no data needed) ────────────────────────────
    figure2_architecture(fig_dir)

    # ── Figure 1: qualitative forecast comparison ──────────────────────────
    _figure1(args, config, fig_dir, device)

    # ── Figure 3: distribution plots ──────────────────────────────────────
    _figure3(args, config, fig_dir, device)

    # ── Figure 4: per-timestep MSE ─────────────────────────────────────────
    _figure4(args, config, fig_dir, device)

    # ── Figure 5: feature divergence (Informer only) ──────────────────────
    if "informer" in config["models"]:
        _figure5(args, config, fig_dir, device)

    # ── Figure 6: Nasdaq qualitative ──────────────────────────────────────
    _figure6(args, config, fig_dir, device)

    print(f"\nAll figures saved to {fig_dir}/")


def _load_best(model_name, norm, dataset, pred_len, seed, args, device):
    """Load a trained model from checkpoint. Returns None if not found."""
    num_vars = NUM_VARS[dataset]
    input_len = INPUT_LENS[dataset].get(pred_len, pred_len * 2)
    tag = f"{dataset}_{model_name}_{norm}_{pred_len}_{seed}"
    ckpt_dir = Path(args.checkpoint_dir) / tag
    model = build_model(model_name, norm, input_len, pred_len, num_vars)
    if load_checkpoint(model, ckpt_dir, device):
        model.to(device).eval()
        return model, input_len
    return None, input_len


def _figure1(args, config, fig_dir, device):
    """Fig 1: Qualitative ECL (or ETTh1) forecast showing shift/scale vs RevIN."""
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    COLORS = {"gt": "#2166ac", "base": "#d7191c", "revin": "#1a9641"}

    dataset = "ETTh1"
    model_name = "nbeats"
    pred_len = 168    # 7-day prediction
    seed = config["seeds"][0]

    model_base,  il = _load_best(model_name, "none",  dataset, pred_len, seed, args, device)
    model_revin, il = _load_best(model_name, "revin", dataset, pred_len, seed, args, device)
    if model_base is None or model_revin is None:
        print("  [Fig 1] Skipped — checkpoints not found.")
        return

    loaders = get_dataloaders(dataset, il, pred_len, args.data_dir, batch_size=8)
    x, y = next(iter(loaders["test"]))
    x, y = x.to(device), y.to(device)

    with torch.no_grad():
        pb = model_base(x)
        pr = model_revin(x)

    # Pick sample with most visible shift (highest baseline error)
    idx = ((pb - y) ** 2).mean(dim=(1, 2)).argmax().item()
    var = 0   # variable index (OT = oil temperature)

    x_np  = x[idx, :, var].cpu().numpy()
    y_np  = y[idx, :, var].cpu().numpy()
    pb_np = pb[idx, :, var].cpu().numpy()
    pr_np = pr[idx, :, var].cpu().numpy()

    t_in  = np.arange(len(x_np))
    t_out = np.arange(len(x_np), len(x_np) + len(y_np))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    for ax, pred_np, label in zip(axes,
                                   [pb_np, pr_np],
                                   ["N-BEATS (baseline)", "N-BEATS + RevIN"]):
        ax.plot(t_in,  x_np,  color=COLORS["gt"],   lw=1.5, label="Input")
        ax.plot(t_out, y_np,  color=COLORS["gt"],   lw=1.5, label="Ground Truth", ls="--")
        ax.plot(t_out, pred_np,
                color=COLORS["base"] if "RevIN" not in label else COLORS["revin"],
                lw=1.5, label=label, ls="-.")
        ax.axvline(len(x_np), color="#aaa", lw=1.0, ls=":")
        ax.set_xlabel("Time step (hours)", fontsize=10)
        ax.set_ylabel("Normalised OT", fontsize=10)
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=8)

    axes[0].set_title("(a) Prediction without normalisation", fontsize=10)
    axes[1].set_title("(b) Prediction with RevIN", fontsize=10)
    fig.suptitle(f"Figure 1 — ETTh1 {pred_len}-step forecast comparison", fontsize=11, y=1.01)
    plt.tight_layout()
    _savefig(fig, fig_dir, "fig1_forecast_comparison")


def _figure3(args, config, fig_dir, device):
    """Fig 3: KDE distribution at each RevIN stage for multiple datasets."""
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde
    from revin import RevIN

    COLORS = {"train": "#2166ac", "test": "#d6604d"}
    datasets = [d for d in ["ETTh1", "ETTm1", "ECL"] if d in config["datasets"]]
    if not datasets:
        datasets = ["ETTh1"]

    model_name = "nbeats"
    pred_len_map = {"ETTh1": 168, "ETTm1": 96, "ECL": 168}
    seed = config["seeds"][0]

    fig, big_axes = plt.subplots(
        len(datasets), 4, figsize=(13, 2.8 * len(datasets))
    )
    if len(datasets) == 1:
        big_axes = [big_axes]

    stage_labels = ["(a) Original input", "(b) RevIN-normalised",
                    "(c) Model output", "(d) RevIN-denorm."]

    for row_idx, dataset in enumerate(datasets):
        pred_len = pred_len_map.get(dataset, 168)
        model, il = _load_best(model_name, "revin", dataset, pred_len, seed, args, device)
        if model is None:
            print(f"  [Fig 3] Skipping {dataset} — checkpoint not found.")
            continue

        loaders = get_dataloaders(dataset, il, pred_len, args.data_dir, batch_size=64)

        # Find the RevIN module
        revin_mod = next((m for m in model.modules() if isinstance(m, RevIN)), None)

        def collect_stages(loader, n_batches=80):
            s_orig, s_norm, s_out, s_denorm = [], [], [], []
            with torch.no_grad():
                for i, (x, _) in enumerate(loader):
                    if i >= n_batches: break
                    x = x.to(device)
                    s_orig.append(x.cpu().flatten())
                    if revin_mod:
                        xn = revin_mod.normalize(x)
                        s_norm.append(xn.cpu().flatten())
                        y_hat = model(x)     # already denorm'd by RevINWrapper
                        s_denorm.append(y_hat.cpu().flatten())
                        # model output before denorm: run inner model
                        inner = model.model if hasattr(model, 'model') else model
                        yn = inner(xn)
                        s_out.append(yn.cpu().flatten())
                    else:
                        s_norm.append(x.cpu().flatten())
                        y_hat = model(x)
                        s_out.append(y_hat.cpu().flatten())
                        s_denorm.append(y_hat.cpu().flatten())
            return [torch.cat(s).numpy() for s in [s_orig, s_norm, s_out, s_denorm]]

        tr_stages = collect_stages(loaders["train"])
        te_stages = collect_stages(loaders["test"])

        for col, (ax, tr, te, slabel) in enumerate(
            zip(big_axes[row_idx], tr_stages, te_stages, stage_labels)
        ):
            for data, color, label in [(tr, COLORS["train"], "Train"),
                                        (te, COLORS["test"],  "Test")]:
                data = data[np.isfinite(data)]
                if len(data) < 20: continue
                lo, hi = np.percentile(data, 1), np.percentile(data, 99)
                xs = np.linspace(lo, hi, 200)
                try:
                    kde = gaussian_kde(data, bw_method=0.25)
                    ax.fill_between(xs, kde(xs), alpha=0.25, color=color)
                    ax.plot(xs, kde(xs), color=color, lw=1.5, label=label)
                except Exception:
                    pass

            ax.set_title(slabel, fontsize=8.5)
            ax.tick_params(labelsize=7)
            if col == 0:
                ax.set_ylabel(dataset, fontsize=9, fontweight="bold")
            if row_idx == len(datasets) - 1:
                ax.set_xlabel("Value", fontsize=8)
            if col == 0 and row_idx == 0:
                ax.legend(fontsize=7)

    fig.suptitle("Figure 3 — Distribution at each RevIN stage (train vs test)",
                 fontsize=11, y=1.01)
    plt.tight_layout()
    _savefig(fig, fig_dir, "fig3_distributions")


def _figure4(args, config, fig_dir, device):
    """Fig 4: Per-timestep MSE curves for pred_len=960 on ETTh1."""
    import matplotlib.pyplot as plt

    dataset   = "ETTh1"
    pred_len  = 960
    seed      = config["seeds"][0]
    COLORS = {"base": "#d7191c", "revin": "#1a9641",
              "nb_base": "#f4a582", "nb_revin": "#92c5de",
              "sc_base": "#b2abd2", "sc_revin": "#5e3c99"}

    model_styles = [
        ("informer", "none",  "Informer",      COLORS["base"],    "-"),
        ("informer", "revin", "Informer+RevIN",COLORS["revin"],   "--"),
        ("nbeats",   "none",  "N-BEATS",       COLORS["nb_base"], "-"),
        ("nbeats",   "revin", "N-BEATS+RevIN", COLORS["nb_revin"],"--"),
        ("scinet",   "none",  "SCINet",        COLORS["sc_base"], "-"),
        ("scinet",   "revin", "SCINet+RevIN",  COLORS["sc_revin"],"--"),
    ]

    fig, ax = plt.subplots(figsize=(9, 4))
    has_any = False

    for mn, norm, label, color, ls in model_styles:
        if mn not in config["models"]: continue
        model, il = _load_best(mn, norm, dataset, pred_len, seed, args, device)
        if model is None: continue

        loaders = get_dataloaders(dataset, il, pred_len, args.data_dir, batch_size=64)
        trainer = Trainer(model, loaders, device=device,
                          checkpoint_dir=Path(args.checkpoint_dir) / "_fig4_tmp")
        ts_mse = trainer.per_timestep_mse("test", load_best=False)

        ax.plot(np.arange(1, len(ts_mse)+1), ts_mse,
                color=color, ls=ls, lw=1.5, label=label)
        has_any = True

    if not has_any:
        print("  [Fig 4] Skipped — no pred=960 checkpoints found.")
        plt.close(fig)
        return

    ax.set_xlabel("Forecast step", fontsize=11)
    ax.set_ylabel("MSE", fontsize=11)
    ax.set_title("Figure 4 — Per-timestep MSE (ETTh1, pred=960)", fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    _savefig(fig, fig_dir, "fig4_per_timestep_mse")


def _figure5(args, config, fig_dir, device):
    """Fig 5: Feature divergence at intermediate Informer encoder layers."""
    import matplotlib.pyplot as plt

    dataset  = "ETTh1"
    pred_len = 168
    seed     = config["seeds"][0]

    divs = {}
    for norm in ["none", "revin"]:
        label = "Informer" if norm == "none" else "Informer + RevIN"
        model, il = _load_best("informer", norm, dataset, pred_len, seed, args, device)
        if model is None: continue

        loaders = get_dataloaders(dataset, il, pred_len, args.data_dir, batch_size=32)
        trainer = Trainer(model, loaders, device=device,
                          checkpoint_dir=Path(args.checkpoint_dir) / "_fig5_tmp")
        d = trainer.compute_feature_divergence(
            layer_names=["encoder.0", "encoder.1"],
            max_batches=40,
        )
        divs[label] = d

    if len(divs) < 2:
        print("  [Fig 5] Skipped — need both Informer and Informer+RevIN checkpoints.")
        return

    from figures import figure5_feature_divergence
    figure5_feature_divergence(divs, fig_dir)


def _figure6(args, config, fig_dir, device):
    """Fig 6: Nasdaq qualitative predictions."""
    import matplotlib.pyplot as plt

    dataset = "Nasdaq"
    pred_len = 60
    seed = config["seeds"][0]

    if dataset not in NUM_VARS:
        return

    model_base,  il = _load_best("nbeats", "none",  dataset, pred_len, seed, args, device)
    model_revin, il = _load_best("nbeats", "revin", dataset, pred_len, seed, args, device)
    if model_base is None or model_revin is None:
        print("  [Fig 6] Skipped — Nasdaq checkpoints not found.")
        return

    try:
        loaders = get_dataloaders(dataset, il, pred_len, args.data_dir, batch_size=64)
    except Exception as e:
        print(f"  [Fig 6] Skipped — Nasdaq data error: {e}")
        return

    COLORS = {"gt": "#2166ac", "base": "#d7191c", "revin": "#1a9641"}
    var_names = ["Close (index 0)", "DTB6 (index 1)", "DE1 (index 2)"]
    var_idxs  = [0, 1, 2]

    fig, axes = plt.subplots(3, 1, figsize=(12, 7))
    all_x, all_y, all_pb, all_pr = [], [], [], []

    with torch.no_grad():
        for batch in loaders["test"]:
            x, y = batch[0].to(device), batch[1].to(device)
            all_x.append(x.cpu()); all_y.append(y.cpu())
            all_pb.append(model_base(x).cpu())
            all_pr.append(model_revin(x).cpu())

    X  = torch.cat(all_x)
    Y  = torch.cat(all_y)
    PB = torch.cat(all_pb)
    PR = torch.cat(all_pr)

    for ax, vi, vn in zip(axes, var_idxs, var_names):
        # non-overlapping test windows
        stride = pred_len
        idxs = range(0, len(X), stride)

        xv = np.concatenate([X[i, :, min(vi, X.shape[2]-1)].numpy() for i in idxs])
        yv = np.concatenate([Y[i, :, min(vi, Y.shape[2]-1)].numpy() for i in idxs])
        pb = np.concatenate([PB[i, :, min(vi, PB.shape[2]-1)].numpy() for i in idxs])
        pr = np.concatenate([PR[i, :, min(vi, PR.shape[2]-1)].numpy() for i in idxs])

        t_in  = np.arange(len(xv))
        t_out = np.arange(len(xv), len(xv) + len(yv))

        ax.plot(t_in,  xv, color=COLORS["gt"],   lw=1.0, label="Train (input)")
        ax.plot(t_out, yv, color=COLORS["gt"],   lw=1.0, ls="--", label="Test (ground truth)")
        ax.plot(t_out, pb, color=COLORS["base"],  lw=1.2, ls="-.", label="N-BEATS")
        ax.plot(t_out, pr, color=COLORS["revin"], lw=1.2, ls="-.", label="N-BEATS+RevIN")
        ax.axvline(len(xv), color="#aaa", lw=1.0, ls=":")
        ax.set_title(vn, fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=8)

    fig.suptitle("Figure 6 — Nasdaq qualitative predictions (pred=60 days)", fontsize=11)
    plt.tight_layout()
    _savefig(fig, fig_dir, "fig6_nasdaq")


# ══════════════════════════════════════════════════════════════════════════════
# PRINT / SAVE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _savefig(fig, out_dir, name):
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", dpi=150)
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved {out_dir / name}.pdf/.png")


def _save(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))


def print_table1(all_results, datasets, models):
    pairs = [(m, n) for m in models for n in ["none", "revin"]]
    col_labels = [f"{m}{'±RevIN' if n=='revin' else ''}" for m, n in pairs]

    for dataset in datasets:
        pl_list = TABLE1_PRED_LENS.get(dataset, [])
        print(f"\n{'─'*80}")
        print(f"  TABLE 1  |  {dataset}")
        print(f"{'─'*80}")
        hdr = f"  {'pred':>5}"
        for cl in col_labels:
            hdr += f"  {cl:>16}"
        print(hdr)
        print(f"{'─'*80}")

        for pl in pl_list:
            row = f"  {pl:>5}"
            for model_name, norm in pairs:
                key = f"{dataset}/{model_name}/{norm}"
                avg = all_results.get(key, {}).get(f"pred{pl}", {}).get("avg", {})
                mse_ = avg.get("mse_mean", float("nan"))
                mae_ = avg.get("mae_mean", float("nan"))
                row += f"  {mse_:>7.4f}/{mae_:>7.4f}"
            print(row)
        print(f"{'─'*80}")


def print_table2(all_results, models):
    print(f"\n{'─'*70}\n  TABLE 2  |  ETTh1 (fixed input=48)\n{'─'*70}")
    pairs = [(m, n) for m in models for n in ["none", "revin"]]
    for pl in [48, 168, 336, 720, 960]:
        row = f"  {pl:>5}"
        for mn, norm in pairs:
            avg = all_results.get(f"{mn}/{norm}", {}).get(f"pred{pl}", {}).get("avg", {})
            row += f"  {avg.get('mse_mean',float('nan')):>7.4f}/{avg.get('mae_mean',float('nan')):>7.4f}"
        print(row)


def print_table3(all_results, datasets, norms):
    for dataset in datasets:
        pls = TABLE3_PRED_LENS.get(dataset, [168, 960])
        print(f"\n{'─'*60}\n  TABLE 3  |  {dataset}  (N-BEATS baseline)\n{'─'*60}")
        hdr = f"  {'Norm':<16}"
        for pl in pls:
            hdr += f"  pred={pl}(MSE)"
        print(hdr)
        for norm in norms:
            key = f"{dataset}/{norm}"
            row = f"  {norm:<16}"
            for pl in pls:
                avg = all_results.get(key, {}).get(f"pred{pl}", {}).get("avg", {})
                row += f"  {avg.get('mse_mean', float('nan')):>10.4f}"
            print(row)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="RevIN paper full reproduction")
    p.add_argument("--mode", default="fast",
                   choices=["fast", "full", "figures", "table1", "table2", "table3"],
                   help="Reproduction mode")
    p.add_argument("--table", choices=["1","2","3","4","5"])
    p.add_argument("--figure", choices=["1","2","3","4","5","6","all"])
    p.add_argument("--dataset", default="ETTh1")
    p.add_argument("--model",   default="nbeats")
    p.add_argument("--data_dir",       default="./data")
    p.add_argument("--checkpoint_dir", default="./checkpoints")
    p.add_argument("--out_dir",        default="./paper_output",
                   help="Where to write figures, tables, JSON")
    p.add_argument("--batch_size",     type=int, default=32)
    p.add_argument("--device",         default=None)
    p.add_argument("--eval_only",      action="store_true")
    args = p.parse_args()

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out_dir = Path(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'━'*65}")
    print(f"  RevIN Paper Reproduction — mode={args.mode}")
    print(f"  device={args.device}  data={args.data_dir}  out={args.out_dir}")
    print(f"{'━'*65}\n")

    config = FAST_CONFIG.copy() if args.mode == "fast" else FULL_CONFIG.copy()

    if args.mode in ("fast", "full", "table1"):
        r = table1(args, config)
    if args.mode in ("full", "table2"):
        r = table2(args, config)
    if args.mode in ("full", "table3"):
        r = table3(args, config)
    if args.mode in ("fast", "full", "figures"):
        generate_figures(args, config)

    print(f"\n{'━'*65}")
    print(f"  Done. Output in: {args.out_dir}")
    print(f"{'━'*65}")


if __name__ == "__main__":
    main()
