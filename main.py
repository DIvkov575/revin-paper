#!/usr/bin/env python3
"""
CLI entry point for the RevIN paper reproduction.

Examples
--------
# Table 1 — main results (N-BEATS + RevIN on ETTh1)
python main.py --table 1 --dataset ETTh1 --model nbeats

# Table 1 — all three models on all four datasets
python main.py --table 1 --sweep_all

# Table 2 — long sequence forecasting (fixed input=48, varying pred)
python main.py --table 2 --dataset ETTh1 --model nbeats

# Table 3 — normalization comparison (all 8 norms, N-BEATS baseline)
python main.py --table 3 --dataset ETTh1

# Table 4 — additional datasets (AirQuality, Nasdaq, M4)
python main.py --table 4 --model nbeats

# Table 5 — cross-domain forecasting
python main.py --table 5

# Single run
python main.py --dataset ETTh1 --pred_len 168 --model nbeats --norm revin

# Generate all figures (requires trained checkpoints)
python main.py --figure all
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from data import get_dataloaders, get_m4_loaders, SPLIT_BOUNDS
from models import NBeats, Informer, SCINet, LinearModel
from norms import wrap_with_norm, NORM_NAMES
from train import Trainer, lr_grid_search, mse, mae

# ─────────────────────────────────────────────────────────────────────────────
# Experiment configuration
# ─────────────────────────────────────────────────────────────────────────────

NUM_VARS = {
    "ETTh1": 7, "ETTh2": 7, "ETTm1": 7,
    "ECL": 321, "AirQuality": 13, "Nasdaq": 82,
}

# Prediction lengths per dataset (Table 1)
# Pruned to 3 representative horizons: short / medium / long
PRED_LENS = {
    "ETTh1":      [168, 336, 960],   # 24 and 720 already done
    "ETTh2":      [24, 720],
    "ETTm1":      [24, 672],
    "ECL":        [24, 168, 720],
    "AirQuality": [24, 168, 720],
    "Nasdaq":     [30, 60, 120],
}

# Table 2: fixed input=48, varying pred on ETTh1
TABLE2_PRED_LENS = [48, 168, 336, 720, 960]

# Input lengths (ratio-based, from Appendix A.11)
# Maps dataset → {pred_len: input_len}
INPUT_LENS: dict[str, dict[int, int]] = {
    "ETTh1": {24:48, 48:96, 168:168, 336:336, 720:360, 960:336},
    "ETTh2": {24:48, 48:96, 168:168, 336:336, 720:360, 960:336},
    "ETTm1": {24:48, 48:96, 96:192, 288:288, 672:336, 1344:336},
    "ECL":   {24:48, 48:96, 168:168, 336:336, 720:360, 960:336},
    "AirQuality": {24:48, 48:96, 168:168, 336:168, 720:360},
    "Nasdaq": {30:60, 60:60, 120:60},
}

SEEDS = [12]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────────────────────────────────────

def build_base_model(
    name: str,
    input_len: int,
    pred_len: int,
    num_vars: int,
) -> torch.nn.Module:
    name = name.lower()
    if name == "nbeats":
        return NBeats(input_len=input_len, pred_len=pred_len, num_vars=num_vars,
                      hidden_size=512, n_trend_blocks=3, n_seasonal_blocks=3,
                      trend_degree=3)
    elif name == "informer":
        return Informer(input_len=input_len, pred_len=pred_len, num_vars=num_vars,
                        d_model=512, n_heads=8, n_enc_layers=2, n_dec_layers=1,
                        d_ff=2048, factor=5, dropout=0.05)
    elif name == "scinet":
        return SCINet(input_len=input_len, pred_len=pred_len, num_vars=num_vars,
                      n_levels=3, hidden_size=1, kernel_size=5, dropout=0.5)
    elif name == "linear":
        return LinearModel(input_len, pred_len, num_vars)
    else:
        raise ValueError(f"Unknown model: {name!r}. Choices: nbeats, informer, scinet, linear")


def build_model(name: str, norm: str, input_len: int, pred_len: int, num_vars: int):
    base = build_base_model(name, input_len, pred_len, num_vars)
    return wrap_with_norm(base, norm, num_vars)


# ─────────────────────────────────────────────────────────────────────────────
# Single run
# ─────────────────────────────────────────────────────────────────────────────

def run_single(
    dataset: str,
    model_name: str,
    norm: str,
    pred_len: int,
    input_len: int,
    seed: int,
    args,
) -> dict:
    set_seed(seed)
    num_vars = NUM_VARS[dataset]

    loaders = get_dataloaders(
        dataset_name=dataset,
        input_len=input_len,
        pred_len=pred_len,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=getattr(args, "num_workers", 0),
    )

    ckpt_tag = f"{dataset}_{model_name}_{norm}_{pred_len}_{seed}"
    ckpt_dir = Path(args.checkpoint_dir) / ckpt_tag

    # Per-model learning rates (paper Appendix A)
    MODEL_LRS = {"informer": 1e-4, "scinet": 1e-3, "nbeats": 1e-4}

    # LR grid search for N-BEATS (Appendix A.12)
    if model_name == "nbeats" and args.lr_search:
        lr = lr_grid_search(
            model_fn=lambda: build_model(model_name, norm, input_len, pred_len, num_vars),
            loaders=loaders,
            lr_candidates=[1e-5, 1e-4, 1e-3],
            epochs=3,
            weight_decay=1e-3,
            device=args.device,
            tmp_dir=ckpt_dir / "lrsearch",
        )
    else:
        lr = MODEL_LRS.get(model_name, args.lr)

    model = build_model(model_name, norm, input_len, pred_len, num_vars)
    ilt_w = 0.5 if model_name == "scinet" else 0.0

    trainer = Trainer(
        model=model,
        loaders=loaders,
        lr=lr,
        weight_decay=args.weight_decay,
        device=args.device,
        checkpoint_dir=ckpt_dir,
        ilt_weight=ilt_w,
        clip_grad=1.0 if model_name == "informer" else None,
    )

    if not args.eval_only:
        trainer.fit(epochs=args.epochs, patience=args.patience)

    results = trainer.evaluate("test")
    results["seed"] = seed

    # Save a small forecast sample for inspection (first batch only)
    forecasts = trainer.collect_forecasts("test", max_batches=1)
    results["forecast_sample"] = forecasts

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Sweep helpers (multi-seed averaging)
# ─────────────────────────────────────────────────────────────────────────────

def sweep(
    dataset: str,
    model_name: str,
    norm: str,
    pred_lens: list[int],
    args,
    input_len_override: int | None = None,
) -> dict:
    all_results = {}
    for pred_len in pred_lens:
        input_len = input_len_override or INPUT_LENS[dataset].get(pred_len, pred_len * 2)
        print(f"\n{'='*60}")
        print(f"  {dataset} | {model_name}+{norm} | pred={pred_len} input={input_len}")
        print(f"{'='*60}")

        seed_results = []
        for seed in args.seeds:
            r = run_single(dataset, model_name, norm, pred_len, input_len, seed, args)
            seed_results.append(r)
            print(f"  seed={seed} MSE={r['mse']:.4f} MAE={r['mae']:.4f}")

        key = f"{model_name}_{norm}_pred{pred_len}"
        mse_vals = [r["mse"] for r in seed_results]
        mae_vals = [r["mae"] for r in seed_results]
        all_results[key] = {
            "per_seed": seed_results,
            "avg": {
                "pred_len": pred_len,
                "mse_mean": float(np.mean(mse_vals)),
                "mse_std":  float(np.std(mse_vals)),
                "mae_mean": float(np.mean(mae_vals)),
                "mae_std":  float(np.std(mae_vals)),
            },
        }
        avg = all_results[key]["avg"]
        print(f"  avg MSE={avg['mse_mean']:.4f}±{avg['mse_std']:.4f}  "
              f"MAE={avg['mae_mean']:.4f}±{avg['mae_std']:.4f}")

    return all_results


# ─────────────────────────────────────────────────────────────────────────────
# Table runners
# ─────────────────────────────────────────────────────────────────────────────

TABLE1_PAIRS = [
    ("informer", "none"), ("informer", "revin"),
    ("nbeats",   "none"), ("nbeats",   "revin"),
    ("scinet",   "none"), ("scinet",   "revin"),
]
TABLE1_DATASETS = ["ETTh1"]


def run_table1(args) -> dict:
    """Table 1: Informer / N-BEATS / SCINet ± RevIN on 4 datasets."""
    all_results = {}
    datasets = TABLE1_DATASETS if args.sweep_all else [args.dataset]
    if getattr(args, "dataset_filter", None):
        datasets = [d for d in datasets if d == args.dataset_filter]
    pairs = TABLE1_PAIRS if args.sweep_all else [
        (args.model, "none"), (args.model, args.norm)
    ]

    for dataset in datasets:
        for model_name, norm in pairs:
            res = sweep(dataset, model_name, norm, PRED_LENS[dataset], args)
            all_results[f"{dataset}/{model_name}/{norm}"] = res

    _save_results(all_results, args.output, "table1")
    _print_table1_summary(all_results, datasets)
    return all_results


def run_table2(args) -> dict:
    """Table 2: Long sequence forecasting (fixed input=48 on ETTh1)."""
    dataset = "ETTh1"
    pairs = [("informer","none"),("informer","revin"),
             ("nbeats","none"),  ("nbeats","revin"),
             ("scinet","none"),  ("scinet","revin")]
    all_results = {}
    for model_name, norm in pairs:
        res = sweep(dataset, model_name, norm, TABLE2_PRED_LENS, args,
                    input_len_override=48)
        all_results[f"{model_name}/{norm}"] = res

    _save_results(all_results, args.output, "table2")
    return all_results


# ─────────────────────────────────────────────────────────────────────────────
# Figure runners
# ─────────────────────────────────────────────────────────────────────────────

def run_figures(args):
    from figures import (figure1_forecast_comparison, figure2_architecture,
                         figure3_distributions, figure4_per_timestep_mse,
                         figure5_feature_divergence, figure6_nasdaq)

    out_dir = Path(args.figure_dir)
    device  = args.device
    dataset = args.dataset
    num_vars = NUM_VARS[dataset]
    pred_len = args.pred_len
    input_len = INPUT_LENS[dataset].get(pred_len, pred_len)

    # Figure 2 needs no data
    if args.figure in ("2", "all"):
        figure2_architecture(out_dir)

    if args.figure not in ("2",):
        loaders = get_dataloaders(dataset, input_len, pred_len,
                                  data_dir=args.data_dir, batch_size=32)
        seed = args.seeds[0]
        set_seed(seed)

        def _load(norm):
            m = build_model(args.model, norm, input_len, pred_len, num_vars)
            ckpt = (Path(args.checkpoint_dir)
                    / f"{dataset}_{args.model}_{norm}_{pred_len}_{seed}" / "best.pt")
            if ckpt.exists():
                m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            return m.to(device)

        model_base  = _load("none")
        model_revin = _load("revin")

        if args.figure in ("1", "all"):
            figure1_forecast_comparison(model_base, model_revin,
                                        loaders["test"], device=device, out_dir=out_dir)

        if args.figure in ("3", "all"):
            figure3_distributions(model_revin, loaders["train"], loaders["test"],
                                  device=device, out_dir=out_dir)

        if args.figure in ("4", "all"):
            trainer_base  = Trainer(model_base,  loaders, device=device,
                                    checkpoint_dir="/tmp/_fig4_base")
            trainer_revin = Trainer(model_revin, loaders, device=device,
                                    checkpoint_dir="/tmp/_fig4_revin")
            results = {}
            for label, trainer in [("Baseline", trainer_base), ("+RevIN", trainer_revin)]:
                ts_mse = trainer.per_timestep_mse("test", load_best=False)
                results[label] = ts_mse
            figure4_per_timestep_mse(results, out_dir=out_dir)

        if args.figure in ("5", "all") and args.model == "informer":
            trainer_base  = Trainer(model_base,  loaders, device=device,
                                    checkpoint_dir="/tmp/_fig5_base")
            trainer_revin = Trainer(model_revin, loaders, device=device,
                                    checkpoint_dir="/tmp/_fig5_revin")
            divs = {}
            layer_names = ["encoder.0", "encoder.1"]
            for label, tr in [("Informer", trainer_base), ("+RevIN", trainer_revin)]:
                divs[label] = tr.compute_feature_divergence(
                    layer_names, max_batches=30)
            figure5_feature_divergence(divs, out_dir=out_dir)

        if args.figure in ("6", "all") and dataset == "Nasdaq":
            figure6_nasdaq(model_base, model_revin, loaders["test"],
                           device=device, pred_len=pred_len, out_dir=out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Output helpers
# ─────────────────────────────────────────────────────────────────────────────

def _save_results(results: dict, output: str, prefix: str):
    p = Path(output).with_name(f"{prefix}_{Path(output).name}")
    p.write_text(json.dumps(results, indent=2))
    print(f"\nResults written to {p}")


def _print_table1_summary(results: dict, datasets: list):
    for ds in datasets:
        print(f"\n{'─'*70}")
        print(f"  Dataset: {ds}")
        print(f"{'Model':<20} {'pred':>6} {'MSE':>9} {'MAE':>9}")
        print(f"{'─'*70}")
        for key, res in results.items():
            if not key.startswith(f"{ds}/"):
                continue
            for run_key, run_res in res.items():
                avg = run_res.get("avg", {})
                model_norm = key.split("/")[1] + "+" + key.split("/")[2]
                print(f"{model_norm:<20} {avg.get('pred_len',''):>6} "
                      f"{avg.get('mse_mean', 0):>9.4f} {avg.get('mae_mean', 0):>9.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RevIN paper reproduction")

    # What to run
    parser.add_argument("--table",  default=None, choices=["1","2"],
                        help="Run a full table experiment")
    parser.add_argument("--figure", default=None,
                        choices=["1","2","3","4","5","6","all"],
                        help="Generate a figure")

    # Single-run options
    parser.add_argument("--dataset", default="ETTh1",
                        choices=list(NUM_VARS.keys()))
    parser.add_argument("--model",   default="nbeats",
                        choices=["nbeats","informer","scinet","linear"])
    parser.add_argument("--norm",    default="revin",  choices=NORM_NAMES)
    parser.add_argument("--pred_len",type=int, default=168)
    parser.add_argument("--sweep",   action="store_true",
                        help="Sweep all pred_lens for the dataset")
    parser.add_argument("--sweep_all", action="store_true",
                        help="Sweep all datasets (Table 1 / Table 3)")

    # Paths
    parser.add_argument("--data_dir",       default="./data")
    parser.add_argument("--checkpoint_dir", default="./checkpoints")
    parser.add_argument("--output",         default="results.json")
    parser.add_argument("--figure_dir",     default="./figures_out")

    # Training
    parser.add_argument("--batch_size",  type=int,   default=32)
    parser.add_argument("--lr",          type=float, default=1e-4)
    parser.add_argument("--weight_decay",type=float, default=1e-3)
    parser.add_argument("--epochs",      type=int,   default=100)
    parser.add_argument("--patience",    type=int,   default=5)
    parser.add_argument("--seeds",       type=int, nargs="+", default=SEEDS)
    parser.add_argument("--lr_search",   action="store_true",
                        help="LR grid search for N-BEATS (Appendix A.12)")
    parser.add_argument("--eval_only",   action="store_true")
    parser.add_argument("--device",      default=None,
                        help="'cuda' or 'cpu' (auto-detected if omitted)")

    args = parser.parse_args()
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.table == "1":
        run_table1(args)
    elif args.table == "2":
        run_table2(args)
    elif args.figure:
        run_figures(args)
    else:
        # Single run or sweep
        pred_lens = PRED_LENS[args.dataset] if args.sweep else [args.pred_len]
        all_res = sweep(args.dataset, args.model, args.norm, pred_lens, args)
        Path(args.output).write_text(json.dumps(all_res, indent=2))
        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
