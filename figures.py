"""
Figure generation for Kim et al., ICLR 2022 — Reversible Instance Normalization.

All figures are generated from real trained model checkpoints where available.

Figures
-------
Fig 1  — Qualitative forecast: shifted/scaled baseline vs RevIN correction
Fig 2  — RevIN architecture schematic (no model needed)
Fig 3  — KDE distribution at each RevIN processing stage (train vs test)
Fig 4  — Per-timestep MSE curves for 960-step forecasting on ETTh1
Fig 5  — Symmetric KL feature divergence at Informer encoder layers
Fig 6  — Nasdaq qualitative predictions for 3 variables

Each function saves both PDF and PNG to `out_dir`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

try:
    from scipy.stats import gaussian_kde
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# ── colour palette (matches the paper's style) ────────────────────────────────
C = {
    "train":       "#2166ac",
    "test":        "#d6604d",
    "gt":          "#2166ac",
    "informer":    "#d7191c",
    "informer_rv": "#1a9641",
    "nbeats":      "#f4a582",
    "nbeats_rv":   "#92c5de",
    "scinet":      "#b2abd2",
    "scinet_rv":   "#5e3c99",
    "gray":        "#888888",
}

LW   = 1.6
FS   = 10     # font size
FS_S = 8.5    # small


def _savefig(fig, out_dir: Path, stem: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  ✓  {out_dir / stem}.pdf/.png")


def _kde_plot(ax, data: np.ndarray, color: str, label: str,
              bw: float = 0.25, alpha: float = 0.25):
    """Plot a KDE density curve."""
    data = data[np.isfinite(data)]
    if len(data) < 20:
        return
    lo, hi = np.percentile(data, 0.5), np.percentile(data, 99.5)
    if lo >= hi:
        return
    xs = np.linspace(lo, hi, 300)
    if HAS_SCIPY:
        kde = gaussian_kde(data, bw_method=bw)
        ys = kde(xs)
    else:
        # fallback: histogram-based density
        counts, edges = np.histogram(data, bins=50, density=True)
        centers = (edges[:-1] + edges[1:]) / 2
        ys = np.interp(xs, centers, counts)
    ax.fill_between(xs, ys, alpha=alpha, color=color)
    ax.plot(xs, ys, color=color, lw=LW, label=label)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — Qualitative forecast comparison
# ══════════════════════════════════════════════════════════════════════════════

def figure1_forecast_comparison(
    model_base: nn.Module,
    model_revin: nn.Module,
    loader,
    device: str = "cpu",
    variable_idx: int = 0,
    dataset_name: str = "ETTh1",
    pred_len: int = 168,
    out_dir: Path = Path("figures_out"),
):
    """
    Reproduce Fig 1: baseline prediction is shifted/scaled; RevIN corrects this.
    Selects the sample with the most visible distribution mismatch.
    """
    model_base.eval(); model_revin.eval()
    all_x, all_y, all_pb, all_pr = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device), batch[1].to(device)
            all_x.append(x.cpu()); all_y.append(y.cpu())
            all_pb.append(model_base(x).cpu())
            all_pr.append(model_revin(x).cpu())

    X  = torch.cat(all_x)
    Y  = torch.cat(all_y)
    PB = torch.cat(all_pb)
    PR = torch.cat(all_pr)

    vi = min(variable_idx, X.shape[2] - 1)

    # Pick the sample where the baseline makes the biggest error (most visible shift)
    errs = ((PB[:, :, vi] - Y[:, :, vi]) ** 2).mean(dim=1)
    idx  = int(errs.argmax().item())

    x_np  = X[idx, :, vi].numpy()
    y_np  = Y[idx, :, vi].numpy()
    pb_np = PB[idx, :, vi].numpy()
    pr_np = PR[idx, :, vi].numpy()

    t_in  = np.arange(len(x_np))
    t_out = np.arange(len(x_np), len(x_np) + len(y_np))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=False)

    for ax, pred, label, col, subtitle in [
        (axes[0], pb_np, "Baseline",     C["informer"],    "(a) Without RevIN"),
        (axes[1], pr_np, "With RevIN",   C["informer_rv"], "(b) With RevIN"),
    ]:
        ax.plot(t_in,  x_np, color=C["gt"], lw=LW,   label="Input",         zorder=3)
        ax.plot(t_out, y_np, color=C["gt"], lw=LW,   label="Ground truth",
                ls="--", zorder=3)
        ax.plot(t_out, pred, color=col, lw=LW,       label=label,
                ls="-.", zorder=3)
        ax.axvline(len(x_np), color=C["gray"], lw=1.0, ls=":")
        ax.set_xlabel("Time step", fontsize=FS_S)
        ax.set_ylabel("Value (z-scored)", fontsize=FS_S)
        ax.set_title(subtitle, fontsize=FS)
        ax.legend(fontsize=FS_S - 1, loc="best")
        ax.tick_params(labelsize=FS_S - 1)

    fig.suptitle(
        f"Figure 1 — {dataset_name} ({pred_len}-step forecast). "
        "Baseline predictions are inaccurately shifted/scaled; RevIN corrects this.",
        fontsize=FS, y=1.01,
    )
    plt.tight_layout()
    _savefig(fig, out_dir, "fig1_forecast_comparison")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — Architecture diagram
# ══════════════════════════════════════════════════════════════════════════════

def figure2_architecture(out_dir: Path = Path("figures_out")):
    """RevIN architecture schematic (Fig 2 of the paper)."""

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.set_xlim(0, 13); ax.set_ylim(0, 4.5)
    ax.axis("off")

    def rounded_box(x, y, w, h, label, fc="#dce9f5", fs=9, bold=False):
        rect = FancyBboxPatch((x, y), w, h,
                              boxstyle="round,pad=0.08",
                              linewidth=1.3, edgecolor="#444", facecolor=fc)
        ax.add_patch(rect)
        weight = "bold" if bold else "normal"
        ax.text(x + w/2, y + h/2, label,
                ha="center", va="center", fontsize=fs,
                fontweight=weight, multialignment="center")

    def arrow(x1, x2, y, label="", color="#333"):
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="-|>", color=color,
                                   lw=1.3, mutation_scale=14))
        if label:
            mx = (x1 + x2) / 2
            ax.text(mx, y + 0.13, label, ha="center", va="bottom",
                    fontsize=8, color=color)

    # ── (b-1) Source distribution ──────────────────────────────────────────
    def mini_hist(ax, cx, cy, color, title, skewed=False):
        """Draw a tiny inline distribution sketch."""
        xs = np.linspace(-3, 3, 60)
        if skewed:
            ys = 0.4 * np.exp(-0.5 * ((xs - 1.2) / 0.8) ** 2) + \
                 0.2 * np.exp(-0.5 * ((xs + 0.8) / 1.2) ** 2)
        else:
            ys = np.exp(-0.5 * xs ** 2)
        ys = ys / ys.max() * 0.6
        # scale to axes units
        sx = cx + xs / 3 * 0.55
        sy = cy + ys * 0.55
        ax.fill_between(sx, cy, sy, alpha=0.35, color=color)
        ax.plot(sx, sy, color=color, lw=1.1)
        ax.text(cx, cy - 0.12, title, ha="center", fontsize=7.5, color="#333")

    # Row positions
    Y_TOP    = 2.8
    Y_BOTTOM = 1.6
    Y_DIST   = 0.7    # y for distribution sketches

    # Input box
    rounded_box(0.2, Y_BOTTOM, 1.2, 1.0, "Input\n$x^{(i)}$", fc="#f0f0f0")
    arrow(1.4, 2.1, Y_BOTTOM + 0.5)

    # RevIN Normalize
    rounded_box(2.1, Y_BOTTOM - 0.2, 2.0, 1.4,
                "RevIN\nNormalize\n$\\hat{x}^{(i)} = \\gamma \\cdot "
                "\\frac{x-\\mu}{\\sigma+\\varepsilon} + \\beta$",
                fc="#d4e8f7", fs=8)
    arrow(4.1, 4.8, Y_BOTTOM + 0.5)

    # Forecasting model
    rounded_box(4.8, Y_BOTTOM - 0.2, 2.0, 1.4,
                "Forecasting\nModel  $g_\\theta$\n(Informer / N-BEATS\n/ SCINet)",
                fc="#fdebd0", fs=8)
    arrow(6.8, 7.5, Y_BOTTOM + 0.5)

    # RevIN Denormalize
    rounded_box(7.5, Y_BOTTOM - 0.2, 2.0, 1.4,
                "RevIN\nDenorm.\n$\\hat{y}^{(i)} = \\sigma \\cdot "
                "\\frac{\\tilde{y}-\\beta}{\\gamma} + \\mu$",
                fc="#d4e8f7", fs=8)
    arrow(9.5, 10.4, Y_BOTTOM + 0.5)

    # Output box
    rounded_box(10.4, Y_BOTTOM, 1.2, 1.0, "Output\n$\\hat{y}^{(i)}$", fc="#f0f0f0")

    # Distribution sketches (b-1 to b-4)
    Y_D = 0.25
    mini_hist(ax, 0.8,  Y_D, C["train"], "(b-1) Source dist.", skewed=True)
    mini_hist(ax, 3.1,  Y_D, C["train"], "(b-2) Centred dist.", skewed=False)
    mini_hist(ax, 5.8,  Y_D, C["gt"],    "(b-3) Pred. dist.",   skewed=False)
    mini_hist(ax, 8.5,  Y_D, C["gt"],    "(b-4) Restored dist.",skewed=True)

    # Curved arrow: statistics flow (μ, σ, γ, β) from norm to denorm
    ax.annotate(
        "", xy=(8.5, 1.3), xytext=(3.1, 1.3),
        arrowprops=dict(arrowstyle="-|>", color="#777", lw=1.2,
                        connectionstyle="arc3,rad=0.35"),
    )
    ax.text(5.8, 0.95, "statistics  $\\mu,\\,\\sigma,\\,\\gamma,\\,\\beta$",
            ha="center", fontsize=8.5, color="#555", style="italic")

    # Labels (a-1) to (a-3)
    for label, x in [("(a-1)\nInstance norm.", 3.1), ("(a-2)\nDenorm.", 8.5)]:
        ax.text(x, 3.15, label, ha="center", fontsize=8, color="#333")
    ax.text(5.8, 3.6, "(a-3) Non-stationary\ninformation  $\\mu,\\sigma,\\gamma,\\beta$",
            ha="center", fontsize=8, color="#333")

    ax.set_title("Figure 2 — Overview of Reversible Instance Normalization (RevIN)",
                 fontsize=FS + 1, pad=8)
    plt.tight_layout()
    _savefig(fig, out_dir, "fig2_architecture")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 — KDE distribution plots
# ══════════════════════════════════════════════════════════════════════════════

def figure3_distributions(
    models_revin: dict[str, nn.Module],   # {"ETTh1": model, "ETTm1": model, ...}
    loaders_train: dict[str, any],
    loaders_test:  dict[str, any],
    device: str = "cpu",
    variable_idx: int = 0,
    max_batches: int = 120,
    out_dir: Path = Path("figures_out"),
):
    """
    Reproduce Fig 3: KDE of (a) original, (b) RevIN-norm'd, (c) model output,
    (d) RevIN-denorm'd, for both train and test splits.
    """
    from revin import RevIN

    datasets = list(models_revin.keys())
    n_rows   = len(datasets)
    stage_labels = [
        "(a) original input $x$",
        "(b) RevIN-normalised $\\hat{x}$",
        "(c) model output $\\tilde{y}$",
        "(d) RevIN-denormalised $\\hat{y}$",
    ]

    fig, axes = plt.subplots(n_rows, 4, figsize=(13, 2.9 * n_rows),
                              squeeze=False)

    for row, dataset in enumerate(datasets):
        model = models_revin[dataset]
        model.eval()

        # Find RevIN module and inner model
        revin_mod  = next((m for m in model.modules() if isinstance(m, RevIN)), None)
        inner_model = getattr(model, "model", model)

        def collect(loader):
            s_orig, s_norm, s_out, s_denorm = [], [], [], []
            with torch.no_grad():
                for i, (x, _) in enumerate(loader):
                    if i >= max_batches:
                        break
                    x = x.to(device)
                    vi = min(variable_idx, x.shape[2] - 1)

                    s_orig.append(x[:, :, vi].cpu().flatten())

                    if revin_mod is not None:
                        xn = revin_mod.normalize(x)
                        s_norm.append(xn[:, :, vi].cpu().flatten())
                        # model output in normalised space
                        yn_raw = inner_model(xn)
                        s_out.append(yn_raw[:, :, vi].cpu().flatten() if yn_raw.dim() == 3
                                     else yn_raw[:, :].cpu().flatten())
                        # full model output (with denorm)
                        y_hat = model(x)
                        s_denorm.append(y_hat[:, :, vi].cpu().flatten())
                    else:
                        s_norm.append(x[:, :, vi].cpu().flatten())
                        y_hat = model(x)
                        s_out.append(y_hat[:, :, vi].cpu().flatten())
                        s_denorm.append(y_hat[:, :, vi].cpu().flatten())

            return [torch.cat(s).numpy() for s in [s_orig, s_norm, s_out, s_denorm]]

        tr_stages = collect(loaders_train[dataset])
        te_stages = collect(loaders_test[dataset])

        for col in range(4):
            ax = axes[row][col]
            _kde_plot(ax, tr_stages[col], C["train"], "Train")
            _kde_plot(ax, te_stages[col], C["test"],  "Test")

            ax.set_title(stage_labels[col], fontsize=FS_S)
            ax.tick_params(labelsize=FS_S - 1)
            ax.set_yticks([])

            if col == 0:
                ax.set_ylabel(dataset, fontsize=FS, fontweight="bold")
            if row == n_rows - 1:
                ax.set_xlabel("Value", fontsize=FS_S)
            if col == 0 and row == 0:
                ax.legend(fontsize=FS_S - 1)

    fig.suptitle(
        "Figure 3 — Effect of RevIN on distribution discrepancy between "
        "training and test data",
        fontsize=FS + 0.5, y=1.01,
    )
    plt.tight_layout()
    _savefig(fig, out_dir, "fig3_distributions")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 — Per-timestep MSE
# ══════════════════════════════════════════════════════════════════════════════

def figure4_per_timestep_mse(
    results: dict[str, np.ndarray],
    # keys like "Informer", "Informer+RevIN", "N-BEATS", ...
    pred_len: int = 960,
    out_dir: Path = Path("figures_out"),
):
    """
    Reproduce Fig 4: MSE at each of 1…pred_len forecast steps on ETTh1.
    Shows that RevIN stabilises error growth over long horizons.
    """
    STYLES = {
        "Informer":         (C["informer"],    "-",  LW),
        "Informer+RevIN":   (C["informer_rv"], "--", LW),
        "N-BEATS":          (C["nbeats"],      "-",  LW),
        "N-BEATS+RevIN":    (C["nbeats_rv"],   "--", LW),
        "SCINet":           (C["scinet"],       "-",  LW),
        "SCINet+RevIN":     (C["scinet_rv"],   "--", LW),
    }

    fig, ax = plt.subplots(figsize=(9, 4))
    for label, arr in results.items():
        col, ls, lw = STYLES.get(label, ("#555", "-", 1.2))
        xs = np.arange(1, len(arr) + 1)
        ax.plot(xs, arr, color=col, ls=ls, lw=lw, label=label)

    ax.set_xlabel("Forecast step $t$", fontsize=FS)
    ax.set_ylabel("MSE at step $t$", fontsize=FS)
    ax.set_title(
        f"Figure 4 — Forecasting error at each time step "
        f"(ETTh1, pred={pred_len})",
        fontsize=FS,
    )
    ax.legend(fontsize=FS_S, ncol=2, loc="upper left")
    ax.tick_params(labelsize=FS_S)
    plt.tight_layout()
    _savefig(fig, out_dir, "fig4_per_timestep_mse")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5 — Feature divergence
# ══════════════════════════════════════════════════════════════════════════════

def figure5_feature_divergence(
    divergences: dict[str, dict[str, float]],
    # e.g. {"Informer": {"encoder.0": 1.8, "encoder.1": 2.1},
    #        "Informer+RevIN": {"encoder.0": 0.4, "encoder.1": 0.6}}
    datasets: Sequence[str] = ("ETTh1", "ETTh2", "ETTm1", "ECL"),
    out_dir: Path = Path("figures_out"),
):
    """
    Reproduce Fig 5: symmetric KL divergence between train/test features at
    each encoder layer, showing RevIN reduces distribution shift internally.
    """
    all_layers = []
    for d in divergences.values():
        for k in d:
            if k not in all_layers:
                all_layers.append(k)

    n_models = len(divergences)
    x = np.arange(len(all_layers))
    width = 0.7 / n_models
    colors_list = [C["informer"], C["informer_rv"], C["nbeats"], C["nbeats_rv"]]

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (label, div_dict) in enumerate(divergences.items()):
        vals   = [div_dict.get(l, 0.0) for l in all_layers]
        offset = (i - n_models / 2 + 0.5) * width
        ax.bar(x + offset, vals, width,
               label=label, color=colors_list[i % len(colors_list)],
               alpha=0.85, edgecolor="#444", lw=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Layer-{i+1}" for i in range(len(all_layers))],
                       fontsize=FS_S)
    ax.set_ylabel("Feature divergence\n(symmetric KL)", fontsize=FS)
    ax.set_title(
        "Figure 5 — Train–test feature divergence at intermediate encoder layers\n"
        "(Informer, ETTh1/ETTh2/ETTm1/ECL)",
        fontsize=FS,
    )
    ax.legend(fontsize=FS_S)
    ax.tick_params(labelsize=FS_S)
    plt.tight_layout()
    _savefig(fig, out_dir, "fig5_feature_divergence")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 6 — Nasdaq qualitative predictions
# ══════════════════════════════════════════════════════════════════════════════

def figure6_nasdaq(
    model_base: nn.Module,
    model_revin: nn.Module,
    loader,
    pred_len: int = 60,
    variable_names: Sequence[str] = ("Close", "DTB6", "DE1"),
    variable_indices: Sequence[int] = (0, 1, 2),
    device: str = "cpu",
    out_dir: Path = Path("figures_out"),
):
    """
    Reproduce Fig 6: Nasdaq predictions for 3 variables showing how RevIN
    tracks the changing mean of non-stationary series.
    """
    model_base.eval(); model_revin.eval()
    all_x, all_y, all_pb, all_pr = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device), batch[1].to(device)
            all_x.append(x.cpu()); all_y.append(y.cpu())
            all_pb.append(model_base(x).cpu())
            all_pr.append(model_revin(x).cpu())

    X  = torch.cat(all_x)
    Y  = torch.cat(all_y)
    PB = torch.cat(all_pb)
    PR = torch.cat(all_pr)
    K  = X.shape[2]

    fig, axes = plt.subplots(len(variable_indices), 1,
                             figsize=(12, 2.8 * len(variable_indices)))
    if len(variable_indices) == 1:
        axes = [axes]

    for ax, vi, vn in zip(axes, variable_indices, variable_names):
        vi = min(vi, K - 1)
        # Non-overlapping windows across the test set
        idxs = list(range(0, len(X), pred_len))

        xv  = np.concatenate([X[i, :, vi].numpy()  for i in idxs])
        yv  = np.concatenate([Y[i, :, vi].numpy()  for i in idxs])
        pb  = np.concatenate([PB[i, :, vi].numpy() for i in idxs])
        pr  = np.concatenate([PR[i, :, vi].numpy() for i in idxs])

        t_in  = np.arange(len(xv))
        t_out = np.arange(len(xv), len(xv) + len(yv))

        ax.plot(t_in,  xv, color=C["gt"],         lw=1.2, label="Input (train)")
        ax.plot(t_out, yv, color=C["gt"],          lw=1.2, ls="--",
                label="Ground truth (test)")
        ax.plot(t_out, pb, color=C["informer"],    lw=1.4, ls="-.",
                label="N-BEATS (baseline)")
        ax.plot(t_out, pr, color=C["informer_rv"], lw=1.4, ls="-.",
                label="N-BEATS + RevIN")
        ax.axvline(len(xv), color=C["gray"], lw=1.0, ls=":",
                   label="Train/test split")
        ax.set_ylabel(vn, fontsize=FS_S)
        ax.tick_params(labelsize=FS_S - 1)
        if vi == variable_indices[0]:
            ax.legend(fontsize=FS_S - 1, loc="upper left", ncol=2)

    axes[-1].set_xlabel("Day", fontsize=FS_S)
    fig.suptitle(
        "Figure 6 — Nasdaq predictions. RevIN tracks the shifting mean "
        "of non-stationary financial series.",
        fontsize=FS, y=1.01,
    )
    plt.tight_layout()
    _savefig(fig, out_dir, "fig6_nasdaq")


# ══════════════════════════════════════════════════════════════════════════════
# Table printing utilities
# ══════════════════════════════════════════════════════════════════════════════

def print_table(
    results: dict,
    title: str,
    pred_lens: list[int],
    models: list[str],
    metric: str = "mse",
):
    cw = 9
    header = f"{'Pred':<6}" + "".join(f"{m:>{cw}}" for m in models)
    sep = "─" * len(header)
    print(f"\n{sep}\n  {title}  ({metric.upper()})\n{sep}")
    print(header); print(sep)
    for pl in pred_lens:
        row = f"{pl:<6}"
        for m in models:
            key = f"{m}_pred{pl}"
            val = results.get(key, {}).get("avg", {}).get(f"{metric}_mean", float("nan"))
            row += f"{val:>{cw}.4f}"
        print(row)
    print(sep)
