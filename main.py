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
PRED_LENS = {
    "ETTh1":      [24, 48, 168, 336, 720, 960],
    "ETTh2":      [24, 48, 168, 336, 720, 960],
    "ETTm1":      [24, 48, 96,  288, 672, 1344],
    "ECL":        [24, 48, 168, 336, 720, 960],
    "AirQuality": [24, 48, 168, 336, 720],
    "Nasdaq":     [30, 60, 120],
}

# Table 3 prediction lengths
TABLE3_PRED_LENS = {
    "ETTh1": [168, 960],
    "ETTh2": [168, 960],
    "ETTm1": [96,  1344],
    "ECL":   [168, 960],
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

SEEDS = [12, 22, 32, 42, 52]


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

    # LR grid search for N-BEATS (Appendix A.12)
    if model_name == "nbeats" and args.lr_search:
        lr = lr_grid_search(
            model_fn=lambda: build_model(model_name, norm, input_len, pred_len, num_vars),
            loaders=loaders,
            lr_candidates=[1e-5, 5e-5, 1e-4, 5e-4, 1e-3],
            epochs=5,
            weight_decay=1e-3,
            device=args.device,
            tmp_dir=ckpt_dir / "lrsearch",
        )
    else:
        lr = args.lr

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
TABLE1_DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ECL"]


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


def run_table3(args) -> dict:
    """Table 3: All 8 normalization methods with N-BEATS baseline."""
    norms = ["minmax", "zscore", "layernorm", "dain",
             "batchnorm", "revbn", "instancenorm", "revin"]
    datasets = TABLE1_DATASETS if args.sweep_all else [args.dataset]
    all_results = {}

    for dataset in datasets:
        for norm in norms:
            res = sweep(dataset, "nbeats", norm,
                        TABLE3_PRED_LENS[dataset], args)
            all_results[f"{dataset}/{norm}"] = res

    _save_results(all_results, args.output, "table3")
    _print_table3_summary(all_results, datasets, norms)
    return all_results


def run_table4(args) -> dict:
    """Table 4: Additional datasets — AirQuality, Nasdaq, M4."""
    all_results = {}
    extra_datasets = ["AirQuality", "Nasdaq"]
    pairs = [("informer","none"),("informer","revin"),
             ("nbeats","none"),  ("nbeats","revin"),
             ("scinet","none"),  ("scinet","revin")]

    for dataset in extra_datasets:
        for model_name, norm in pairs:
            try:
                res = sweep(dataset, model_name, norm, PRED_LENS[dataset], args)
                all_results[f"{dataset}/{model_name}/{norm}"] = res
            except Exception as e:
                print(f"  Skipping {dataset}/{model_name}/{norm}: {e}")

    # M4 is handled separately (univariate, different eval protocol)
    try:
        from data import get_m4_loaders, M4_HORIZONS
        m4_results = {}
        for freq in ["Yearly", "Quarterly", "Monthly", "Weekly", "Daily", "Hourly"]:
            for norm in ["none", "revin"]:
                try:
                    loaders = get_m4_loaders(freq, data_dir=args.data_dir,
                                             batch_size=args.batch_size)
                    # M4 is univariate (K=1)
                    pred_len = M4_HORIZONS[freq]
                    input_len = pred_len * 2
                    base = build_base_model("nbeats", input_len, pred_len, 1)
                    model = wrap_with_norm(base, norm, 1)
                    trainer = Trainer(model, loaders, lr=1e-4, device=args.device,
                                      checkpoint_dir=Path(args.checkpoint_dir) / f"M4_{freq}_{norm}")
                    if not args.eval_only:
                        trainer.fit(epochs=args.epochs, patience=args.patience)
                    r = trainer.evaluate("test")
                    m4_results[f"{freq}/{norm}"] = r
                    print(f"  M4 {freq} {norm}: MSE={r['mse']:.4f} MAE={r['mae']:.4f}")
                except Exception as e:
                    print(f"  M4 {freq}/{norm} failed: {e}")
        all_results["M4"] = m4_results
    except Exception as e:
        print(f"  M4 skipped: {e}")

    _save_results(all_results, args.output, "table4")
    return all_results


def run_table5(args) -> dict:
    """Table 5: Cross-domain ETT forecasting."""
    import numpy as np, pandas as pd
    from data import _download_ett, SPLIT_BOUNDS
    from data import TimeSeriesDataset
    from torch.utils.data import DataLoader

    data_dir = Path(args.data_dir)
    _download_ett(data_dir)

    def load_raw(name):
        df = pd.read_csv(data_dir / f"{name}.csv", parse_dates=["date"], index_col="date")
        return df.values.astype(np.float32)

    # Cross-domain pairs used in the paper
    pairs = [
        ("ETTh1", "ETTh2"), ("ETTh2", "ETTh1"),
        ("ETTh2", "ETTm1"), ("ETTm1", "ETTh1"),
        ("ETTh1", "ETTm1"), ("ETTm1", "ETTh2"),
    ]
    pred_lens = [336, 960]
    all_results = {}

    for src, tgt in pairs:
        src_data = load_raw(src)
        tgt_data = load_raw(tgt)
        # Use last 4 months of target as test
        tgt_b = SPLIT_BOUNDS.get(tgt, {})
        te_s, te_e = tgt_b.get("test", (int(len(tgt_data)*0.8), len(tgt_data)))
        tgt_test = tgt_data[te_s:min(te_e, len(tgt_data))]

        for pred_len in pred_lens:
            input_len = min(336, pred_len)
            num_vars = min(src_data.shape[1], tgt_data.shape[1])

            # Normalise with src train stats
            tr_s, tr_e = SPLIT_BOUNDS.get(src, {}).get("train", (0, int(len(src_data)*0.7)))
            tr_mean = src_data[tr_s:tr_e, :num_vars].mean(0, keepdims=True)
            tr_std  = src_data[tr_s:tr_e, :num_vars].std(0,  keepdims=True)
            tr_std  = np.where(tr_std < 1e-8, 1.0, tr_std)

            def _make_ds(raw, split_indices):
                return TimeSeriesDataset(raw[:, :num_vars], input_len, pred_len,
                                         split_indices, tr_mean[:, :num_vars],
                                         tr_std[:, :num_vars])

            tr_ds = _make_ds(src_data, (tr_s, tr_e))
            va_s, va_e = SPLIT_BOUNDS.get(src, {}).get("val", (tr_e, tr_e + 2880))
            va_ds = _make_ds(src_data, (va_s, min(va_e, len(src_data))))
            te_ds = _make_ds(tgt_data, (te_s, min(te_e, len(tgt_data))))

            loaders = {
                "train": DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True),
                "val":   DataLoader(va_ds, batch_size=args.batch_size),
                "test":  DataLoader(te_ds, batch_size=args.batch_size),
            }

            for norm in ["none", "revin"]:
                for seed in args.seeds[:1]:   # 1 seed for cross-domain
                    set_seed(seed)
                    model = build_model("scinet", norm, input_len, pred_len, num_vars)
                    tag = f"crossdomain_{src}to{tgt}_{pred_len}_{norm}_{seed}"
                    trainer = Trainer(model, loaders, lr=1e-3, device=args.device,
                                      checkpoint_dir=Path(args.checkpoint_dir) / tag,
                                      ilt_weight=0.5)
                    if not args.eval_only:
                        trainer.fit(epochs=args.epochs, patience=args.patience)
                    r = trainer.evaluate("test")
                    key = f"{src}→{tgt}/pred{pred_len}/{norm}"
                    all_results[key] = r
                    print(f"  {key}: MSE={r['mse']:.4f} MAE={r['mae']:.4f}")

    _save_results(all_results, args.output, "table5")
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


def _print_table3_summary(results: dict, datasets: list, norms: list):
    for ds in datasets:
        print(f"\n{'─'*60}\n  Dataset: {ds}\n{'─'*60}")
        print(f"{'Norm':<16}", end="")
        for pl in TABLE3_PRED_LENS[ds]:
            print(f"  pred={pl:>4} MSE  MAE", end="")
        print()
        for norm in norms:
            key = f"{ds}/{norm}"
            if key not in results:
                continue
            print(f"{norm:<16}", end="")
            for pl in TABLE3_PRED_LENS[ds]:
                rkey = f"nbeats_{norm}_pred{pl}"
                avg = results[key].get(rkey, {}).get("avg", {})
                print(f"  {avg.get('mse_mean',0):>8.4f} "
                      f"{avg.get('mae_mean',0):>5.4f}", end="")
            print()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RevIN paper reproduction")

    # What to run
    parser.add_argument("--table",  default=None, choices=["1","2","3","4","5"],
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
    elif args.table == "3":
        run_table3(args)
    elif args.table == "4":
        run_table4(args)
    elif args.table == "5":
        run_table5(args)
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
