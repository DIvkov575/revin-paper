"""
Generate paper figures from trained checkpoints.
Run after enough checkpoints have been saved.
"""
import torch, json, numpy as np
from pathlib import Path
from data import get_dataloaders
from models import NBeats, Informer, SCINet
from norms import wrap_with_norm
from train import Trainer
from figures import (
    figure1_forecast_comparison,
    figure2_architecture,
    figure3_distributions,
    figure4_per_timestep_mse,
    figure5_feature_divergence,
)

OUT = Path("paper_output/figures")
OUT.mkdir(parents=True, exist_ok=True)

CKPT = Path("checkpoints")
INPUT_LENS = {
    "ETTh1": {24: 48, 48: 96, 168: 168, 336: 336, 720: 360, 960: 336},
    "ETTh2": {24: 48, 48: 96, 168: 168, 336: 336, 720: 360, 960: 336},
    "ETTm1": {24: 48, 48: 96, 96: 192, 288: 288, 672: 336, 1344: 336},
}


def load_model(ds, mn, norm, pl, seed=12):
    il = INPUT_LENS[ds][pl]
    K = 7
    if mn == "nbeats":
        base = NBeats(il, pl, K)
    elif mn == "informer":
        base = Informer(il, pl, K, d_model=64, n_heads=2, n_enc_layers=2,
                        n_dec_layers=1, d_ff=128, factor=5, dropout=0.05,
                        token_len=min(48, il // 2))
    elif mn == "scinet":
        base = SCINet(il, pl, K, n_levels=3, hidden_size=1, kernel_size=5, dropout=0.5)
    model = wrap_with_norm(base, norm, K)
    tag = f"{ds}_{mn}_{norm}_{pl}_{seed}"
    ckpt = CKPT / tag / "best.pt"
    if not ckpt.exists():
        return None, None
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()
    loaders = get_dataloaders(ds, il, pl, "./data", batch_size=64)
    return model, loaders


# ── Figure 1 ──────────────────────────────────────────────────────────────────
# Use the longest pred_len available for best visual effect
for pl in [168, 960, 48, 24]:
    m_none, loaders = load_model("ETTh1", "nbeats", "none", pl)
    m_revin, _ = load_model("ETTh1", "nbeats", "revin", pl)
    if m_none is not None and m_revin is not None:
        print(f"Generating Figure 1 (pred={pl})...")
        figure1_forecast_comparison(m_none, m_revin, loaders["test"],
                                    dataset_name="ETTh1", pred_len=pl, out_dir=OUT)
        break
else:
    print("Fig 1: insufficient checkpoints.")

# ── Figure 2 ──────────────────────────────────────────────────────────────────
print("Generating Figure 2 (architecture)...")
figure2_architecture(out_dir=OUT)

# ── Figure 3 ──────────────────────────────────────────────────────────────────
models_revin, loaders_train, loaders_test = {}, {}, {}
for ds in ["ETTh1", "ETTh2", "ETTm1"]:
    pl_list = list(INPUT_LENS[ds].keys())
    for pl in pl_list:
        m, ld = load_model(ds, "nbeats", "revin", pl)
        if m is not None:
            models_revin[ds] = m
            loaders_train[ds] = ld["train"]
            loaders_test[ds] = ld["test"]
            break

if models_revin:
    print(f"Generating Figure 3 (datasets: {list(models_revin.keys())})...")
    figure3_distributions(models_revin, loaders_train, loaders_test, out_dir=OUT)
else:
    print("Fig 3: no revin checkpoints found.")

# ── Figure 4 ──────────────────────────────────────────────────────────────────
# Need per-timestep MSE from pred=960 checkpoints
fig4_results = {}
MODEL_LABELS = [
    ("nbeats",   "none",  "N-BEATS"),
    ("nbeats",   "revin", "N-BEATS+RevIN"),
    ("informer", "none",  "Informer"),
    ("informer", "revin", "Informer+RevIN"),
    ("scinet",   "none",  "SCINet"),
    ("scinet",   "revin", "SCINet+RevIN"),
]
for mn, norm, label in MODEL_LABELS:
    for pl in [960, 720, 336, 168, 48, 24]:  # use longest available
        m, ld = load_model("ETTh1", mn, norm, pl)
        if m is not None:
            il = INPUT_LENS["ETTh1"][pl]
            trainer = Trainer(m, ld, device="cpu",
                              checkpoint_dir=CKPT / f"ETTh1_{mn}_{norm}_{pl}_12")
            arr = trainer.per_timestep_mse("test")
            fig4_results[label] = arr
            print(f"  Fig4 {label}: pred={pl}, shape={arr.shape}")
            break

if len(fig4_results) >= 2:
    pred_len = max(len(v) for v in fig4_results.values())
    print(f"Generating Figure 4 (pred_len={pred_len})...")
    figure4_per_timestep_mse(fig4_results, pred_len=pred_len, out_dir=OUT)
else:
    print(f"Fig 4: only {len(fig4_results)} series available, skipping.")

# ── Figure 5 ──────────────────────────────────────────────────────────────────
# Compute symmetric KL divergence between train and test features at encoder layers
def compute_kl_divergence(p_vals, q_vals, n_bins=50):
    """Symmetric KL divergence between empirical distributions."""
    lo = min(p_vals.min(), q_vals.min())
    hi = max(p_vals.max(), q_vals.max())
    bins = np.linspace(lo, hi, n_bins + 1)
    p_hist, _ = np.histogram(p_vals, bins=bins, density=True)
    q_hist, _ = np.histogram(q_vals, bins=bins, density=True)
    p_hist = p_hist + 1e-10
    q_hist = q_hist + 1e-10
    kl_pq = np.sum(p_hist * np.log(p_hist / q_hist)) * (bins[1] - bins[0])
    kl_qp = np.sum(q_hist * np.log(q_hist / p_hist)) * (bins[1] - bins[0])
    return (kl_pq + kl_qp) / 2


def compute_informer_feature_divergence(ds, norm, pl=168, seed=12):
    """Collect activations from Informer encoder layers."""
    m, ld = load_model(ds, "informer", norm, pl, seed)
    if m is None:
        return None

    # Find the inner Informer
    inner = getattr(m, "model", m)

    # Collect flattened features per split
    enc_layers = list(inner.encoder)  # ModuleList
    activations = {}
    for split, loader in [("train", ld["train"]), ("test", ld["test"])]:
        acts = {}
        handles = []
        for i, layer in enumerate(enc_layers):
            lname = f"enc_{i}"
            def _hook(mod, inp, out, _name=lname, _acts=acts):
                t = out[0] if isinstance(out, tuple) else out
                _acts.setdefault(_name, []).append(t.detach().cpu().numpy().flatten())
            handles.append(layer.register_forward_hook(_hook))
        with torch.no_grad():
            for j, (x, _) in enumerate(loader):
                if j >= 30:
                    break
                m(x)
        for h in handles:
            h.remove()
        activations[split] = {k: np.concatenate(v) for k, v in acts.items()}

    # Compute symmetric KL per layer
    divs = {}
    for lname in activations.get("train", {}):
        if lname in activations.get("test", {}):
            divs[lname] = compute_kl_divergence(
                activations["train"][lname],
                activations["test"][lname],
            )
    return divs


fig5_divs = {}
for ds in ["ETTh1"]:
    for norm, label in [("none", "Informer"), ("revin", "Informer+RevIN")]:
        for pl in [168, 48, 24, 336, 720, 960]:
            divs = compute_informer_feature_divergence(ds, norm, pl)
            if divs:
                print(f"  Fig5 {label} {ds} pred={pl}: {divs}")
                fig5_divs[label] = divs
                break

if len(fig5_divs) >= 2:
    print("Generating Figure 5 (feature divergence)...")
    figure5_feature_divergence(fig5_divs, datasets=["ETTh1"], out_dir=OUT)
else:
    print(f"Fig 5: only {len(fig5_divs)} configs, skipping.")

print(f"\nFigures saved to {OUT}/")
print("Done.")
