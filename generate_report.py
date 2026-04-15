#!/usr/bin/env python3
"""
Generate figures and LaTeX comparison report from completed training results.
Produces:
  paper_output/fig1_forecast.pdf   — Fig 1 equivalent
  paper_output/table1_partial.tex  — Table 1 (all available pred lengths)
  paper_output/comparison.tex      — Full LaTeX document
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path("paper_output")
OUT.mkdir(exist_ok=True)

# ── load and merge all ETTh1 results ─────────────────────────────────────────
# Each file contributes a subset of models / pred lengths; merge them all.
RESULT_FILES = [
    ("results/job1/all_results.json",          "table1"),
    ("results/job2/all_results.json",           "table1"),
    ("results/job2/table1_informer_scinet.json", None),   # top-level is already the section
    ("results/job2/table1_extended.json",        None),
]

results: dict = {}   # "ETTh1/{model}/{norm}" -> {run_key -> {per_seed, avg}}

for fpath, section in RESULT_FILES:
    p = Path(fpath)
    if not p.exists():
        print(f"Warning: {fpath} not found, skipping")
        continue
    raw = json.load(open(p))
    # Some files have a top-level section key; others are already the section dict
    blob = raw[section] if section and section in raw else raw
    for key, runs in blob.items():
        # Normalise keys: job1/job2 use "ETTh1/model/norm"; extended files use same format
        if not key.startswith("ETTh1/"):
            key = f"ETTh1/{key}"
        if key not in results:
            results[key] = {}
        results[key].update(runs)

# Table 2 (fixed input_len=48) — separate dict
table2: dict = {}   # "{model}/{norm}" -> {run_key -> {avg}}
t2_path = Path("results/job2/table2.json")
if t2_path.exists():
    raw2 = json.load(open(t2_path))
    blob2 = raw2.get("table2", raw2)
    for key, runs in blob2.items():
        table2[key] = runs

# ── helper accessors ──────────────────────────────────────────────────────────
def get_avg(model, norm, pred, table="table1"):
    if table == "table1":
        key = f"ETTh1/{model}/{norm}"
        run_key = f"{model}_{norm}_pred{pred}"
        return results[key][run_key]["avg"]
    else:
        key = f"{model}/{norm}"
        run_key = f"{model}_{norm}_pred{pred}"
        return table2[key][run_key]["avg"]

def has_result(model, norm, pred, table="table1"):
    try:
        get_avg(model, norm, pred, table)
        return True
    except (KeyError, TypeError):
        return False

def get_forecast(model, norm, pred):
    key = f"ETTh1/{model}/{norm}"
    run_key = f"{model}_{norm}_pred{pred}"
    seed_data = results[key][run_key]["per_seed"][0]["forecast_sample"]
    return np.array(seed_data["preds"]), np.array(seed_data["targets"])


# ── Fig 1: Forecast comparison ────────────────────────────────────────────────
MODELS = ["informer", "nbeats", "scinet"]
LABELS = ["Informer", "N-BEATS", "SCINet"]
COLOR_GT   = "#e41a1c"
COLOR_BASE = "#ff7f00"
COLOR_REV  = "#377eb8"

fig, axes = plt.subplots(2, 3, figsize=(13, 4.5))
fig.suptitle("Figure 1 reproduction — ETTh1, pred=24, variable 0\n"
             "Row (a): baseline vs ground truth  |  Row (b): +RevIN vs ground truth",
             fontsize=9)

for col, (model, label) in enumerate(zip(MODELS, LABELS)):
    for row, (norm, norm_label) in enumerate([("none", model), ("revin", f"{label} + RevIN")]):
        ax = axes[row, col]
        try:
            p_base, t_base = get_forecast(model, "none",  24)
            p_rev,  _      = get_forecast(model, "revin", 24)
        except Exception:
            ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes)
            continue

        var   = 0
        n_win = min(8, p_base.shape[0])
        gt    = t_base[:n_win, :, var].flatten()
        base  = p_base[:n_win, :, var].flatten()
        rev   = p_rev[:n_win,  :, var].flatten()
        x     = np.arange(len(gt))

        ax.plot(x, gt,   color=COLOR_GT,   lw=1.2, label="Ground Truth")
        ax.plot(x, base, color=COLOR_BASE, lw=1.0, ls="--", label=label,            alpha=0.85)
        ax.plot(x, rev,  color=COLOR_REV,  lw=1.0, ls="-",  label=f"{label}+RevIN", alpha=0.85)
        ax.set_title(f"({['a','b'][row]}) {label}", fontsize=8, loc="left")
        ax.tick_params(labelsize=6)
        ax.set_xlim(0, len(gt))
        if col == 0:
            ax.set_ylabel(["Baseline", "+RevIN"][row], fontsize=7)
        if row == 0 and col == 1:
            ax.legend(fontsize=6, loc="upper center", ncol=3,
                      bbox_to_anchor=(0.5, 1.35))

axes[1][1].set_xlabel("timestep", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig1_forecast.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig1_forecast.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig1_forecast.pdf/png")


# ── Shared formatting helpers ─────────────────────────────────────────────────
def fmt(val):
    return f"{val:.3f}"

def bold(val, ref):
    return f"\\textbf{{{fmt(val)}}}" if val < ref else fmt(val)


# ── Table 1: Our results, all available pred lengths ─────────────────────────
ALL_PREDS   = [24, 48, 168, 336, 720, 960]
PRED_LENS   = [p for p in ALL_PREDS if all(has_result(m, n, p)
               for m in MODELS for n in ("none", "revin"))]
print(f"Table 1 pred lengths with full coverage: {PRED_LENS}")

lines = []
lines.append(r"\begin{table}[t]")
lines.append(r"\centering")
lines.append(r"\caption{Ours --- ETTh\textsubscript{1}, all pred lengths, 1 seed. "
             r"Bold = better of baseline vs +RevIN.}")
lines.append(r"\label{tab:table1_ours}")
lines.append(r"\small")
lines.append(r"\begin{tabular}{ll" + "cc" * len(MODELS) + "}")
lines.append(r"\toprule")

header1 = r"Pred & Metric"
for lbl in LABELS:
    header1 += f" & \\multicolumn{{2}}{{c}}{{{lbl}}}"
lines.append(header1 + r" \\")

header2 = r" & "
for _ in MODELS:
    header2 += r" & Base & +RevIN"
lines.append(header2 + r" \\")
lines.append(r"\midrule")

for pi, pred in enumerate(PRED_LENS):
    for i, metric in enumerate(["MSE", "MAE"]):
        mr = f"\\multirow{{2}}{{*}}{{{pred}}}" if i == 0 else ""
        row = f"{mr} & {metric}"
        for model in MODELS:
            base_avg = get_avg(model, "none",  pred)
            rev_avg  = get_avg(model, "revin", pred)
            key = "mse_mean" if metric == "MSE" else "mae_mean"
            bv, rv = base_avg[key], rev_avg[key]
            row += f" & {bold(bv, rv)} & {bold(rv, bv)}"
        lines.append(row + r" \\")
    lines.append(r"\midrule" if pi < len(PRED_LENS) - 1 else r"\bottomrule")

lines.append(r"\end{tabular}")
lines.append(r"\end{table}")
table_tex = "\n".join(lines)

(OUT / "table1_partial.tex").write_text(table_tex)
print("Saved table1_partial.tex")


# ── Paper reference Table 1 ────────────────────────────────────────────────
PAPER_TABLE1_ETTH1 = {
    24:  [(.550,.456), (.504,.472), (.478,.505), (.330,.373), (.338,.373), (.308,.347)],
    48:  [(.772,.668), (.646,.547), (.536,.542), (.372,.400), (.436,.459), (.365,.389)],
    168: [(1.278,.853),(1.058,.693),(1.005,.782), (.515,.483), (.527,.513), (.467,.471)],
    336: [(1.418,.938), (.849,.642),(1.178,.832), (.515,.483), (.527,.513), (.513,.474)],
    720: [(1.357,.945), (.926,.717),(1.389,.932), (.576,.534), (.571,.596), (.507,.505)],
    960: [(1.383,.990), (.902,.712),(1.383,.932), (.678,.575), (.604,.621), (.545,.526)],
}

def _build_paper_table():
    avail = [p for p in PRED_LENS if p in PAPER_TABLE1_ETTH1]
    rows = [r"\begin{table}[h]\centering\small",
            r"\caption{Paper Table 1 (ETTh\textsubscript{1}, 5 seeds)}",
            r"\begin{tabular}{ll" + "cc" * 3 + "}",
            r"\toprule",
            r"Pred & Metric & Informer & +RevIN & N-BEATS & +RevIN & SCINet & +RevIN \\",
            r"\midrule"]
    for pi, pred in enumerate(avail):
        vals = PAPER_TABLE1_ETTH1[pred]
        for mi, metric in enumerate(["MSE", "MAE"]):
            pre = (f"\\multirow{{2}}{{*}}{{{pred}}}" if mi == 0 else "")
            row = f"{pre} & {metric}"
            for i in range(3):
                b, r = vals[i*2][mi], vals[i*2+1][mi]
                bb = f"\\textbf{{{b:.3f}}}" if b < r else f"{b:.3f}"
                rb = f"\\textbf{{{r:.3f}}}" if r < b else f"{r:.3f}"
                row += f" & {bb} & {rb}"
            rows.append(row + r" \\")
        if pi < len(avail) - 1:
            rows.append(r"\midrule")
    rows += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(rows)


def _build_delta_table():
    avail = [p for p in PRED_LENS if p in PAPER_TABLE1_ETTH1]
    models_info = [("informer", "Informer", 0), ("nbeats", "N-BEATS", 1), ("scinet", "SCINet", 2)]
    cols = len(avail)
    rows = [r"\begin{table}[h]\centering\small",
            r"\caption{Our MSE $-$ Paper MSE (ETTh\textsubscript{1}). Negative = we are better.}",
            r"\begin{tabular}{l" + "cc" * cols + "}",
            r"\toprule",
            "Model" + "".join(f" & \\multicolumn{{2}}{{c}}{{pred={p}}}" for p in avail) + r" \\",
            " & " + " & ".join(["Base & +RevIN"] * cols) + r" \\",
            r"\midrule"]
    for model, label, pidx in models_info:
        row = label
        for pred in avail:
            try:
                our_b = get_avg(model, "none",  pred)["mse_mean"]
                our_r = get_avg(model, "revin", pred)["mse_mean"]
                pb = PAPER_TABLE1_ETTH1[pred][pidx*2][0]
                pr = PAPER_TABLE1_ETTH1[pred][pidx*2+1][0]
                row += f" & {our_b - pb:+.3f} & {our_r - pr:+.3f}"
            except Exception:
                row += " & --- & ---"
        rows.append(row + r" \\")
    rows += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(rows)


# ── Table 2: fixed input_len=48 ───────────────────────────────────────────────
PAPER_TABLE2_ETTH1 = {
    48:  [(.772,.668), (.646,.547), (.536,.542), (.372,.400), (.436,.459), (.365,.389)],
    168: [(1.278,.853),(1.058,.693),(1.005,.782), (.515,.483), (.527,.513), (.467,.471)],
    336: [(1.418,.938), (.849,.642),(1.178,.832), (.515,.483), (.527,.513), (.513,.474)],
    720: [(1.357,.945), (.926,.717),(1.389,.932), (.576,.534), (.571,.596), (.507,.505)],
    960: [(1.383,.990), (.902,.712),(1.383,.932), (.678,.575), (.604,.621), (.545,.526)],
}

def _build_table2():
    avail = [p for p in ALL_PREDS if has_result("informer", "none", p, "table2")]
    if not avail:
        return ""
    rows = [r"\begin{table}[h]\centering\small",
            r"\caption{Ours vs Paper --- ETTh\textsubscript{1}, fixed input=48 (Table 2 setting). "
            r"Bold = better of baseline vs +RevIN.}",
            r"\begin{tabular}{ll" + "cc" * len(MODELS) + "}",
            r"\toprule"]
    h1 = r"Pred & Metric"
    for lbl in LABELS:
        h1 += f" & \\multicolumn{{2}}{{c}}{{{lbl}}}"
    rows.append(h1 + r" \\")
    rows.append(r" &  & Base & +RevIN & Base & +RevIN & Base & +RevIN \\")
    rows.append(r"\midrule")
    for pi, pred in enumerate(avail):
        for i, metric in enumerate(["MSE", "MAE"]):
            mr = f"\\multirow{{2}}{{*}}{{{pred}}}" if i == 0 else ""
            row = f"{mr} & {metric}"
            for model in MODELS:
                try:
                    ba = get_avg(model, "none",  pred, "table2")
                    ra = get_avg(model, "revin", pred, "table2")
                    k = "mse_mean" if metric == "MSE" else "mae_mean"
                    bv, rv = ba[k], ra[k]
                    row += f" & {bold(bv, rv)} & {bold(rv, bv)}"
                except Exception:
                    row += " & --- & ---"
            rows.append(row + r" \\")
        if pi < len(avail) - 1:
            rows.append(r"\midrule")
    rows += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(rows)


# ── Nasdaq results table ──────────────────────────────────────────────────────
def _build_nasdaq_table():
    ndx_dir = Path("results/nasdaq")
    nasdaq_files = {
        "N-BEATS":  ndx_dir / "nasdaq_results.json",
        "SCINet":   ndx_dir / "nasdaq_results_scinet.json",
        "Informer": ndx_dir / "nasdaq_results_informer.json",
    }
    rows = [
        r"\begin{table}[H]\centering\small",
        r"\caption{Nasdaq-100 (NDX), pred=60, 5-min bars --- baseline vs +RevIN. "
        r"Bold = better of the pair.}",
        r"\label{tab:nasdaq}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model & Base MSE & +RevIN MSE & Base MAE & +RevIN MAE \\",
        r"\midrule",
    ]
    for model_label, fpath in nasdaq_files.items():
        if not fpath.exists():
            rows.append(f"{model_label} & --- & --- & --- & --- \\\\")
            continue
        data = json.load(open(fpath))
        b_mse, r_mse = data["none"]["mse"], data["revin"]["mse"]
        b_mae, r_mae = data["none"]["mae"], data["revin"]["mae"]
        def _b(v, ref): return f"\\textbf{{{v:.4f}}}" if v < ref else f"{v:.4f}"
        rows.append(
            f"{model_label} & {_b(b_mse, r_mse)} & {_b(r_mse, b_mse)}"
            f" & {_b(b_mae, r_mae)} & {_b(r_mae, b_mae)} \\\\"
        )
    rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(rows)


# ── Full LaTeX document ───────────────────────────────────────────────────────
t2_tex = _build_table2()

doc = r"""\documentclass[11pt]{article}
\usepackage[margin=0.85in]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{caption}
\usepackage{subcaption}
\usepackage{float}

\title{RevIN Reproduction --- Kim et al., ICLR 2022}
\date{\today}

\begin{document}
\maketitle

%% ── Long-horizon forecast ────────────────────────────────────────────────────
\begin{figure}[H]
  \centering
  \includegraphics[width=\linewidth]{fig1_forecast_pred720.png}
  \caption{ETTh\textsubscript{1}, pred=720, seed=12 --- baseline vs +RevIN vs ground truth
  (Informer, N-BEATS, SCINet).}
\end{figure}

%% ── Our results (Table 1) ────────────────────────────────────────────────────
""" + table_tex + r"""

%% ── Paper reference (Table 1) ───────────────────────────────────────────────
""" + _build_paper_table() + r"""

%% ── Delta (Ours − Paper) ─────────────────────────────────────────────────────
""" + _build_delta_table() + (r"""

%% ── Table 2: fixed input_len=48 ─────────────────────────────────────────────
""" + t2_tex if t2_tex else "") + r"""

%% ── Nasdaq-100 ───────────────────────────────────────────────────────────────
\begin{figure}[H]
  \centering
  \includegraphics[width=\linewidth]{fig6_nasdaq_paper_style.png}
  \caption{Nasdaq-100 NDX --- Fig~6 style. N-BEATS baseline vs +RevIN, pred=60,
  seed=12. RevIN tracks the shifting price mean; baseline drifts.}
\end{figure}

""" + _build_nasdaq_table() + r"""

\end{document}
"""

(OUT / "comparison.tex").write_text(doc)
print("Saved comparison.tex")
print("\nTo compile: cd paper_output && pdflatex comparison.tex")
