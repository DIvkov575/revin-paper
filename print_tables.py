"""
Print paper tables from current_results.json.
Run this at any time to see what's available.
"""
import json, sys
from collections import defaultdict
from pathlib import Path

results = json.load(open("paper_output/current_results.json"))
grouped = defaultdict(list)
for tag, r in results.items():
    parts = tag.split("_")
    ds, mn, norm, pl = parts[0], parts[-4], parts[-3], int(parts[-2])
    grouped[(ds, mn, norm, pl)].append((r["mse"], r["mae"]))


def avg(key):
    vals = grouped.get(key, [])
    if not vals:
        return None, None, 0
    return (
        sum(v[0] for v in vals) / len(vals),
        sum(v[1] for v in vals) / len(vals),
        len(vals),
    )


def cell(key):
    mse, mae, n = avg(key)
    if mse is None:
        return f"{'—':>10}", f"{'—':>10}"
    return f"{mse:>10.4f}", f"{mae:>10.4f}"


STAR = "*"  # marks best per row

# ── TABLE 1 ────────────────────────────────────────────────────────────────────
print("=" * 80)
print("TABLE 1 — Long-term multivariate forecasting (MSE / MAE)")
print("Models: N-BEATS, Informer, SCINet  |  Datasets: ETTh1, ETTh2, ETTm1")
print("Normalization: None vs RevIN")
print("=" * 80)

DATASETS = {
    "ETTh1": [24, 48, 168, 336, 720, 960],
    "ETTh2": [24, 48, 168, 336, 720, 960],
    "ETTm1": [24, 48, 96, 288, 672, 1344],
}
MODELS = [
    ("nbeats",   "N-BEATS"),
    ("informer", "Informer"),
    ("scinet",   "SCINet"),
]

for ds, pred_lens in DATASETS.items():
    print(f"\n  ── {ds} ──")
    print(f"  {'pred':>5}", end="")
    for mn, lbl in MODELS:
        print(f"  {lbl+' None':>14} {lbl+' RevIN':>14}", end="")
    print()
    print("  " + "-" * (5 + len(MODELS) * 30))
    for pl in pred_lens:
        print(f"  {pl:>5}", end="")
        for mn, _ in MODELS:
            m_n, _, n1 = avg((ds, mn, "none", pl))
            m_r, _, n2 = avg((ds, mn, "revin", pl))
            n_str = f"{m_n:.4f}" if m_n else "—"
            r_str = f"{m_r:.4f}" if m_r else "—"
            # mark improvement
            if m_n and m_r:
                pct = (m_r - m_n) / m_n * 100
                tag = f"({pct:+.1f}%)"
            else:
                tag = ""
            print(f"  {n_str:>14} {r_str:>14}", end="")
        print()

# ── TABLE 3 ────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("TABLE 3 — Normalization ablation (ETTh1, N-BEATS)")
print("=" * 80)
NORMS = ["none", "zscore", "minmax", "layernorm", "dain",
         "batchnorm", "revbn", "instancenorm", "revin"]

for pl in [168, 960]:
    print(f"\n  pred_len = {pl}")
    print(f"  {'Norm':<15} {'MSE':>10} {'MAE':>10}  {'N':>3}")
    print("  " + "-" * 42)
    best_mse = min(
        (avg(("ETTh1", "nbeats", n, pl))[0] for n in NORMS
         if avg(("ETTh1", "nbeats", n, pl))[0] is not None),
        default=None,
    )
    for norm in NORMS:
        mse, mae, n = avg(("ETTh1", "nbeats", norm, pl))
        if mse is None:
            print(f"  {norm:<15} {'[training]':>10}")
        else:
            marker = " ◀" if (best_mse and abs(mse - best_mse) < 1e-6) else ""
            print(f"  {norm:<15} {mse:>10.4f} {mae:>10.4f}  {n:>3}{marker}")

# ── SUMMARY ────────────────────────────────────────────────────────────────────
print(f"\n\nTotal checkpoints evaluated: {len(results)}")
unique = len(grouped)
print(f"Unique (dataset, model, norm, pred_len) configs: {unique}")
figs = list(Path("paper_output/figures").glob("*.pdf"))
print(f"Figures generated: {len(figs)}")
for f in sorted(figs):
    print(f"  {f.name}")
