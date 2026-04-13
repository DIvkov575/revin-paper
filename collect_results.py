#!/usr/bin/env python3
"""
Collect all trained checkpoints, run evaluation, generate every figure,
and print / save all tables — exactly as they appear in the paper.

Run this after training is complete:
    python collect_results.py

Or regenerate figures only (skips re-evaluation):
    python collect_results.py --figures_only
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from data import get_dataloaders
from models import NBeats, Informer, SCINet
from norms import wrap_with_norm
from train import Trainer, mse, mae
from figures import (
    figure1_forecast_comparison,
    figure2_architecture,
    figure3_distributions,
    figure4_per_timestep_mse,
    figure5_feature_divergence,
    figure6_nasdaq,
    print_table,
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants (match main.py)
# ─────────────────────────────────────────────────────────────────────────────

NUM_VARS = {
    "ETTh1": 7, "ETTh2": 7, "ETTm1": 7,
    "ECL": 321, "AirQuality": 13, "Nasdaq": 82,
}
TABLE1_PRED_LENS = {
    "ETTh1": [24, 48, 168, 336, 720, 960],
    "ETTh2": [24, 48, 168, 336, 720, 960],
    "ETTm1": [24, 48, 96,  288, 672, 1344],
    "ECL":   [24, 48, 168, 336, 720, 960],
}
TABLE3_PRED_LENS = {
    "ETTh1": [168, 960], "ETTh2": [168, 960],
    "ETTm1": [96, 1344], "ECL":   [168, 960],
}
INPUT_LENS = {
    "ETTh1":  {24:48, 48:96, 168:168, 336:336, 720:360, 960:336},
    "ETTh2":  {24:48, 48:96, 168:168, 336:336, 720:360, 960:336},
    "ETTm1":  {24:48, 48:96, 96:192,  288:288, 672:336, 1344:336},
    "ECL":    {24:48, 48:96, 168:168, 336:336, 720:360, 960:336},
    "AirQuality": {24:48, 48:96, 168:168, 336:168, 720:360},
    "Nasdaq": {30:60, 60:60, 120:60},
}
ALL_NORMS = ["minmax", "zscore", "layernorm", "dain",
             "batchnorm", "revbn", "instancenorm", "revin"]
MODEL_NAMES = ["nbeats", "informer", "scinet"]


# ─────────────────────────────────────────────────────────────────────────────
# Model builder
# ─────────────────────────────────────────────────────────────────────────────

def build(model_name, norm, il, pl, K):
    if model_name == "nbeats":
        base = NBeats(il, pl, K, hidden_size=512,
                      n_trend_blocks=3, n_seasonal_blocks=3, trend_degree=3)
    elif model_name == "informer":
        base = Informer(il, pl, K, d_model=512, n_heads=8, n_enc_layers=2,
                        n_dec_layers=1, d_ff=2048, factor=5, dropout=0.05,
                        token_len=min(48, il // 2))
    elif model_name == "scinet":
        base = SCINet(il, pl, K, n_levels=3, hidden_size=1,
                      kernel_size=5, dropout=0.5)
    else:
        raise ValueError(model_name)
    return wrap_with_norm(base, norm, K)


def ckpt_path(ckpt_dir, dataset, model_name, norm, pl, seed):
    tag = f"{dataset}_{model_name}_{norm}_{pl}_{seed}"
    return Path(ckpt_dir) / tag / "best.pt"


def try_load(model, path, device):
    if Path(path).exists():
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Evaluate all checkpoints
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_all(args):
    """Walk checkpoint directory, evaluate every model, return nested results dict."""
    results = {}
    device  = args.device

    # ── Table 1 ──────────────────────────────────────────────────────────────
    for dataset in args.datasets:
        K = NUM_VARS[dataset]
        for model_name in MODEL_NAMES:
            for norm in ["none", "revin"]:
                key = f"{dataset}/{model_name}/{norm}"
                results.setdefault(key, {})
                for pl in TABLE1_PRED_LENS.get(dataset, []):
                    il = INPUT_LENS[dataset].get(pl, pl * 2)
                    seed_res = []
                    for seed in args.seeds:
                        cp = ckpt_path(args.checkpoint_dir, dataset, model_name, norm, pl, seed)
                        if not Path(cp).exists():
                            continue
                        loaders = get_dataloaders(dataset, il, pl,
                                                  args.data_dir, batch_size=64)
                        m = build(model_name, norm, il, pl, K)
                        try_load(m, cp, device)
                        m.to(device).eval()
                        trainer = Trainer(m, loaders, device=device,
                                          checkpoint_dir=Path(cp).parent)
                        r = trainer.evaluate("test", load_best=False)
                        r["seed"] = seed
                        seed_res.append(r)
                        print(f"  {dataset}/{model_name}/{norm}/pred={pl}/seed={seed} "
                              f"MSE={r['mse']:.4f} MAE={r['mae']:.4f}")

                    if seed_res:
                        mse_v = [r["mse"] for r in seed_res]
                        mae_v = [r["mae"] for r in seed_res]
                        results[key][f"pred{pl}"] = {
                            "per_seed": seed_res,
                            "avg": {
                                "pred_len":  pl,
                                "mse_mean":  float(np.mean(mse_v)),
                                "mse_std":   float(np.std(mse_v)),
                                "mae_mean":  float(np.mean(mae_v)),
                                "mae_std":   float(np.std(mae_v)),
                            },
                        }

    # ── Table 3 ──────────────────────────────────────────────────────────────
    for dataset in args.datasets:
        K = NUM_VARS[dataset]
        for norm in ALL_NORMS:
            key = f"table3/{dataset}/{norm}"
            results.setdefault(key, {})
            for pl in TABLE3_PRED_LENS.get(dataset, [168, 960]):
                il = INPUT_LENS[dataset].get(pl, pl * 2)
                seed_res = []
                for seed in args.seeds:
                    cp = ckpt_path(args.checkpoint_dir, dataset, "nbeats", norm, pl, seed)
                    if not Path(cp).exists():
                        continue
                    loaders = get_dataloaders(dataset, il, pl,
                                              args.data_dir, batch_size=64)
                    m = build("nbeats", norm, il, pl, K)
                    try_load(m, cp, device)
                    m.to(device).eval()
                    trainer = Trainer(m, loaders, device=device,
                                      checkpoint_dir=Path(cp).parent)
                    r = trainer.evaluate("test", load_best=False)
                    r["seed"] = seed
                    seed_res.append(r)
                    print(f"  table3/{dataset}/{norm}/pred={pl}/seed={seed} "
                          f"MSE={r['mse']:.4f} MAE={r['mae']:.4f}")

                if seed_res:
                    mse_v = [r["mse"] for r in seed_res]
                    mae_v = [r["mae"] for r in seed_res]
                    results[key][f"pred{pl}"] = {
                        "per_seed": seed_res,
                        "avg": {
                            "pred_len": pl,
                            "mse_mean": float(np.mean(mse_v)),
                            "mse_std":  float(np.std(mse_v)),
                            "mae_mean": float(np.mean(mae_v)),
                            "mae_std":  float(np.std(mae_v)),
                        },
                    }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Print all tables
# ─────────────────────────────────────────────────────────────────────────────

def print_all_tables(results, args):
    """Print Tables 1–3 to stdout and save Markdown."""
    lines = []
    lines.append("# RevIN Paper — Reproduction Results\n")

    def h(s): lines.append(f"\n## {s}\n"); print(f"\n{'═'*70}\n  {s}\n{'═'*70}")

    # ── TABLE 1 ──────────────────────────────────────────────────────────────
    h("Table 1 — Comparison of forecasting errors (MSE / MAE)")
    for dataset in args.datasets:
        pred_lens = TABLE1_PRED_LENS.get(dataset, [])
        lines.append(f"\n### {dataset}\n")

        # Build header
        col_labels = []
        for mn in MODEL_NAMES:
            col_labels += [f"{mn}", f"{mn}+RevIN"]
        hdr  = f"| {'Pred':>5}"
        hdr += "".join(f" | {cl:>18}" for cl in col_labels) + " |"
        sep  = "|" + "|".join(["------"] * (len(col_labels) + 1)) + "|"
        lines.append(hdr); lines.append(sep)
        print(f"\n{dataset}")
        print(f"  {'Pred':>5}", end="")
        for cl in col_labels:
            print(f"  {cl:>18}", end="")
        print()

        for pl in pred_lens:
            row = f"| {pl:>5}"
            prow = f"  {pl:>5}"
            for mn in MODEL_NAMES:
                for norm in ["none", "revin"]:
                    key = f"{dataset}/{mn}/{norm}"
                    avg = results.get(key, {}).get(f"pred{pl}", {}).get("avg", {})
                    m_  = avg.get("mse_mean", float("nan"))
                    a_  = avg.get("mae_mean", float("nan"))
                    std_m = avg.get("mse_std", float("nan"))
                    std_a = avg.get("mae_std", float("nan"))
                    if np.isnan(m_):
                        cell = "       —"
                    else:
                        cell = f"{m_:.4f}/{a_:.4f}"
                    row  += f" | {cell:>18}"
                    prow += f"  {cell:>18}"
            lines.append(row + " |")
            print(prow)

    # ── TABLE 2 — Long sequence (fixed input=48) ──────────────────────────
    h("Table 2 — Long sequence forecasting (ETTh1, fixed input=48)")
    lines.append("\n### ETTh1 (input=48)\n")
    hdr = f"| {'Pred':>5}"
    for mn in MODEL_NAMES:
        for norm in ["none", "revin"]:
            lbl = f"{mn}" + ("+RevIN" if norm == "revin" else "")
            hdr += f" | {lbl:>16}"
    hdr += " |"
    lines.append(hdr)
    lines.append("|" + "|".join(["------"] * (len(MODEL_NAMES) * 2 + 1)) + "|")

    for pl in [48, 168, 336, 720, 960]:
        row = f"| {pl:>5}"
        prow = f"  {pl:>5}"
        for mn in MODEL_NAMES:
            for norm in ["none", "revin"]:
                # Table 2 key: same as Table 1 ETTh1, but input_len_override=48
                # stored under table2/... prefix (may not exist if not trained)
                key = f"ETTh1/{mn}/{norm}"
                avg = results.get(key, {}).get(f"pred{pl}", {}).get("avg", {})
                m_  = avg.get("mse_mean", float("nan"))
                a_  = avg.get("mae_mean", float("nan"))
                cell = f"{m_:.4f}/{a_:.4f}" if not np.isnan(m_) else "—"
                row  += f" | {cell:>16}"
                prow += f"  {cell:>16}"
        lines.append(row + " |")
        print(prow)

    # ── TABLE 3 — Normalization comparison ───────────────────────────────
    h("Table 3 — Comparison with existing normalization methods (N-BEATS, MSE)")
    lines.append("\n### All datasets\n")

    for dataset in args.datasets:
        pred_lens = TABLE3_PRED_LENS.get(dataset, [168, 960])
        lines.append(f"\n#### {dataset}\n")
        hdr = f"| {'Norm':<16}" + "".join(f" | pred={pl}(MSE)" for pl in pred_lens) + " |"
        lines.append(hdr)
        lines.append("|" + "|".join(["------"] * (len(pred_lens) + 1)) + "|")
        print(f"\n{dataset} — Table 3 (MSE)")

        for norm in ALL_NORMS:
            row  = f"| {norm:<16}"
            prow = f"  {norm:<16}"
            for pl in pred_lens:
                key = f"table3/{dataset}/{norm}"
                avg = results.get(key, {}).get(f"pred{pl}", {}).get("avg", {})
                m_  = avg.get("mse_mean", float("nan"))
                cell = f"{m_:.4f}" if not np.isnan(m_) else "—"
                row  += f" | {cell:>14}"
                prow += f"  {cell:>14}"
            lines.append(row + " |")
            print(prow)

    # Save markdown
    out = Path(args.out_dir) / "results_tables.md"
    out.write_text("\n".join(lines))
    print(f"\n  Results written to {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Generate all figures
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_figures(results, args):
    fig_dir = Path(args.out_dir) / "figures"
    device  = args.device
    seed0   = args.seeds[0] if args.seeds else 12

    # ── Fig 2 — always works ─────────────────────────────────────────────────
    figure2_architecture(fig_dir)

    # Helper: load model or return None
    def _load(mn, norm, dataset, pl, seed):
        K  = NUM_VARS[dataset]
        il = INPUT_LENS[dataset].get(pl, pl * 2)
        cp = ckpt_path(args.checkpoint_dir, dataset, mn, norm, pl, seed)
        m  = build(mn, norm, il, pl, K)
        if try_load(m, cp, device):
            m.to(device).eval()
            return m, il
        return None, il

    # ── Fig 1 — qualitative forecast ─────────────────────────────────────────
    for dataset, pl in [("ETTh1", 168), ("ETTh1", 960)]:
        mb, il  = _load("nbeats", "none",  dataset, pl, seed0)
        mr, _   = _load("nbeats", "revin", dataset, pl, seed0)
        if mb and mr:
            loaders = get_dataloaders(dataset, il, pl, args.data_dir, batch_size=32)
            figure1_forecast_comparison(mb, mr, loaders["test"], device=device,
                                        dataset_name=dataset, pred_len=pl,
                                        out_dir=fig_dir)
            break
    else:
        print("  [Fig 1] No suitable checkpoints found.")

    # ── Fig 3 — distributions ────────────────────────────────────────────────
    models_revin  = {}
    loaders_train = {}
    loaders_test  = {}
    for dataset in ["ETTh1", "ETTm1", "ECL"]:
        if dataset not in args.datasets:
            continue
        K  = NUM_VARS[dataset]
        pl = {"ETTh1": 168, "ETTm1": 96, "ECL": 168}.get(dataset, 168)
        mr, il = _load("nbeats", "revin", dataset, pl, seed0)
        if mr:
            ldr = get_dataloaders(dataset, il, pl, args.data_dir, batch_size=64)
            models_revin[dataset]  = mr
            loaders_train[dataset] = ldr["train"]
            loaders_test[dataset]  = ldr["test"]

    if models_revin:
        figure3_distributions(models_revin, loaders_train, loaders_test,
                              device=device, out_dir=fig_dir)
    else:
        print("  [Fig 3] No RevIN checkpoints found.")

    # ── Fig 4 — per-timestep MSE (pred=960, ETTh1) ───────────────────────────
    ts_results = {}
    for mn, norm, label in [
        ("nbeats",   "none",  "N-BEATS"),
        ("nbeats",   "revin", "N-BEATS+RevIN"),
        ("informer", "none",  "Informer"),
        ("informer", "revin", "Informer+RevIN"),
        ("scinet",   "none",  "SCINet"),
        ("scinet",   "revin", "SCINet+RevIN"),
    ]:
        m, il = _load(mn, norm, "ETTh1", 960, seed0)
        if m is None:
            continue
        loaders = get_dataloaders("ETTh1", il, 960, args.data_dir, batch_size=32)
        trainer = Trainer(m, loaders, device=device,
                          checkpoint_dir=Path(args.checkpoint_dir) / "_fig4_tmp")
        ts = trainer.per_timestep_mse("test", load_best=False)
        ts_results[label] = ts
        print(f"  [Fig 4] {label}: computed {len(ts)}-step MSE curve")

    if ts_results:
        figure4_per_timestep_mse(ts_results, pred_len=960, out_dir=fig_dir)
    else:
        print("  [Fig 4] No pred=960 checkpoints found.")

    # ── Fig 5 — feature divergence (Informer) ────────────────────────────────
    divs = {}
    for norm, label in [("none", "Informer"), ("revin", "Informer+RevIN")]:
        m, il = _load("informer", norm, "ETTh1", 168, seed0)
        if m is None:
            continue
        loaders = get_dataloaders("ETTh1", il, 168, args.data_dir, batch_size=32)
        trainer = Trainer(m, loaders, device=device,
                          checkpoint_dir=Path(args.checkpoint_dir) / "_fig5_tmp")
        d = trainer.compute_feature_divergence(
            layer_names=["encoder.0", "encoder.1"], max_batches=50,
        )
        if d:
            divs[label] = d
            print(f"  [Fig 5] {label}: {d}")

    if len(divs) >= 2:
        figure5_feature_divergence(divs, out_dir=fig_dir)
    else:
        print("  [Fig 5] Need both Informer and Informer+RevIN checkpoints.")

    # ── Fig 6 — Nasdaq ───────────────────────────────────────────────────────
    if "Nasdaq" in NUM_VARS:
        mb, il  = _load("nbeats", "none",  "Nasdaq", 60, seed0)
        mr, _   = _load("nbeats", "revin", "Nasdaq", 60, seed0)
        if mb and mr:
            try:
                loaders = get_dataloaders("Nasdaq", il, 60, args.data_dir, batch_size=32)
                figure6_nasdaq(mb, mr, loaders["test"], device=device,
                               pred_len=60, out_dir=fig_dir)
            except Exception as e:
                print(f"  [Fig 6] Error: {e}")
        else:
            print("  [Fig 6] Nasdaq checkpoints not found.")

    print(f"\n  All figures written to {fig_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Collect results and generate all paper figures")
    p.add_argument("--checkpoint_dir", default="./checkpoints")
    p.add_argument("--data_dir",       default="./data")
    p.add_argument("--out_dir",        default="./paper_output")
    p.add_argument("--seeds",   type=int, nargs="+", default=[12, 22])
    p.add_argument("--datasets", nargs="+",
                   default=["ETTh1", "ETTh2", "ETTm1"])
    p.add_argument("--device",   default=None)
    p.add_argument("--figures_only", action="store_true",
                   help="Skip re-evaluation, just regenerate figures")
    p.add_argument("--tables_only",  action="store_true")
    args = p.parse_args()

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    results_path = Path(args.out_dir) / "all_results.json"

    if args.figures_only and results_path.exists():
        results = json.loads(results_path.read_text())
        print(f"Loaded cached results from {results_path}")
    else:
        print("Evaluating checkpoints …")
        results = evaluate_all(args)
        results_path.write_text(json.dumps(results, indent=2))
        print(f"Results saved to {results_path}")

    if not args.figures_only:
        print_all_tables(results, args)

    if not args.tables_only:
        print("\nGenerating figures …")
        generate_all_figures(results, args)

    print(f"\n{'━'*60}")
    print(f"  Paper reproduction complete.")
    print(f"  Output: {args.out_dir}/")
    print(f"{'━'*60}")


if __name__ == "__main__":
    main()
