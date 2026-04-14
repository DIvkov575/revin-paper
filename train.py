"""
Training and evaluation infrastructure for RevIN experiments.

Features
--------
- Standard train/val/test loop with early stopping
- Per-timestep MSE tracking (for Fig 4)
- Feature divergence hooks (for Fig 5)
- ILT auxiliary loss support (for SCINet)
- LR grid search (for N-BEATS per Appendix A.12)
- sMAPE / OWA metrics (for M4 evaluation)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

Split = Literal["train", "val", "test"]


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((pred - target) ** 2).mean()


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().mean()


def smape(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Symmetric Mean Absolute Percentage Error (used in M4 competition)."""
    denom = (pred.abs() + target.abs()) / 2.0 + eps
    return ((pred - target).abs() / denom).mean() * 100.0


def owa(smape_val: float, mase_val: float,
        naive_smape: float, naive_mase: float) -> float:
    """Overall Weighted Average (M4 competition metric)."""
    return 0.5 * (smape_val / naive_smape + mase_val / naive_mase)


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    """General-purpose trainer supporting all RevIN paper experiments.

    Args:
        model: Any model accepting (B, T_x, K) → (B, T_y, K).
        loaders: Dict with "train", "val", "test" DataLoaders.
        lr: Learning rate.
        weight_decay: L2 penalty (N-BEATS uses 1e-3 per Appendix A.12).
        device: Auto-detected if None.
        checkpoint_dir: Best-val checkpoint is saved here.
        ilt_weight: Weight for SCINet ILT auxiliary loss (0 = disabled).
        clip_grad: Gradient clipping norm (None = disabled).
    """

    def __init__(
        self,
        model: nn.Module,
        loaders: dict[Split, DataLoader],
        lr: float = 1e-4,
        weight_decay: float = 1e-3,
        device: str | None = None,
        checkpoint_dir: str | Path = "./checkpoints",
        ilt_weight: float = 0.0,
        clip_grad: float | None = None,
        use_amp: bool = True,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model  = model.to(self.device)
        self.loaders = loaders
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_mse = float("inf")
        self.ilt_weight   = ilt_weight
        self.clip_grad    = clip_grad
        # AMP: only on CUDA; T4/V100 get 2-3× throughput from FP16 Tensor Cores
        self._amp_enabled = use_amp and str(self.device).startswith("cuda")
        self._scaler = torch.cuda.amp.GradScaler(enabled=self._amp_enabled)

    # ── public API ────────────────────────────────────────────────────────────

    def fit(self, epochs: int = 100, patience: int = 5) -> list[dict]:
        """Train with early stopping. Returns epoch history list."""
        history: list[dict] = []
        wait = 0
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            tr = self._epoch("train")
            va = self._epoch("val",   train=False)
            elapsed = time.time() - t0

            rec = dict(epoch=epoch,
                       train_mse=tr["mse"], train_mae=tr["mae"],
                       val_mse=va["mse"],   val_mae=va["mae"],
                       time_s=elapsed)
            history.append(rec)
            print(f"Ep {epoch:03d} | "
                  f"Tr MSE={tr['mse']:.4f} MAE={tr['mae']:.4f} | "
                  f"Va MSE={va['mse']:.4f} MAE={va['mae']:.4f} | "
                  f"{elapsed:.1f}s")

            if va["mse"] < self.best_val_mse:
                self.best_val_mse = va["mse"]
                wait = 0
                self._save("best.pt")
            else:
                wait += 1
                if wait >= patience:
                    print(f"Early stop at epoch {epoch}.")
                    break
        return history

    def evaluate(self, split: Split = "test", load_best: bool = True) -> dict:
        """Return MSE and MAE on a split. Loads best checkpoint by default."""
        if load_best:
            self._load("best.pt")
        return self._epoch(split, train=False)

    def collect_forecasts(self, split: Split = "test", load_best: bool = True,
                          max_batches: int = 1) -> dict:
        """Return a sample of predictions and targets (first max_batches batches).
        Shape: preds/targets are (N, T_y, K) as nested lists."""
        if load_best:
            self._load("best.pt")
        self.model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for i, batch in enumerate(self.loaders[split]):
                if i >= max_batches:
                    break
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                pred = self._forward(x)
                preds.extend(pred.cpu().float().numpy().tolist())
                targets.extend(y.cpu().float().numpy().tolist())
        return {"preds": preds, "targets": targets}

    def per_timestep_mse(self, split: Split = "test", load_best: bool = True) -> np.ndarray:
        """Return MSE at each forecast timestep. Shape: (T_y,)."""
        if load_best:
            self._load("best.pt")
        self.model.eval()
        accum: list[torch.Tensor] = []
        with torch.no_grad():
            for batch in self.loaders[split]:
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                pred = self._forward(x)
                # (B, T_y, K) squared error, mean over B and K
                sq = ((pred - y) ** 2).mean(dim=(0, 2))   # (T_y,)
                accum.append(sq.cpu())
        return torch.stack(accum).mean(0).numpy()

    def compute_feature_divergence(
        self,
        layer_names: list[str],
        train_split: Split = "train",
        test_split: Split = "test",
        max_batches: int = 50,
    ) -> dict[str, float]:
        """Symmetric KL divergence between train and test feature distributions
        at named intermediate layers. Used for Fig 5.

        Assumes the model has named sub-modules accessible via `layer_names`
        (e.g. ["encoder.0", "encoder.1"]).
        Returns a dict mapping layer_name → divergence value.
        """
        self._load("best.pt")
        self.model.eval()

        hooks: dict[str, list[torch.Tensor]] = {n: [] for n in layer_names}
        handles = []

        def make_hook(name):
            def hook(module, inp, out):
                # out may be a tensor or tuple; grab first tensor
                t = out[0] if isinstance(out, (tuple, list)) else out
                hooks[name].append(t.detach().cpu().mean(dim=1))  # (B, d_model)
            return hook

        for name in layer_names:
            mod = dict(self.model.named_modules()).get(name)
            if mod is not None:
                handles.append(mod.register_forward_hook(make_hook(name)))

        def _collect(split, n_batches):
            feats: dict[str, list] = {n: [] for n in layer_names}
            for i, batch in enumerate(self.loaders[split]):
                if i >= n_batches:
                    break
                x = batch[0].to(self.device)
                with torch.no_grad():
                    self._forward(x)
                for name in layer_names:
                    if hooks[name]:
                        feats[name].append(hooks[name].pop())
            return {n: torch.cat(v, 0) for n, v in feats.items() if v}

        train_feats = _collect(train_split, max_batches)
        test_feats  = _collect(test_split,  max_batches)

        for h in handles:
            h.remove()

        divergences = {}
        for name in layer_names:
            if name not in train_feats or name not in test_feats:
                continue
            tr = train_feats[name].numpy()
            te = test_feats[name].numpy()
            divs = []
            for k in range(tr.shape[1]):
                mu_a, sig_a = tr[:, k].mean(), tr[:, k].std() + 1e-8
                mu_b, sig_b = te[:, k].mean(), te[:, k].std() + 1e-8
                # Symmetric KL between two Gaussians (Eq. 10-11 in paper)
                kl_ab = (np.log(sig_b / sig_a)
                         + (sig_a ** 2 + (mu_a - mu_b) ** 2) / (2 * sig_b ** 2)
                         - 0.5)
                kl_ba = (np.log(sig_a / sig_b)
                         + (sig_b ** 2 + (mu_b - mu_a) ** 2) / (2 * sig_a ** 2)
                         - 0.5)
                divs.append(kl_ab + kl_ba)
            divergences[name] = float(np.mean(divs))

        return divergences

    # ── internal ─────────────────────────────────────────────────────────────

    def _forward(self, x: torch.Tensor):
        """Call model, handle SCINet (pred, intermediates) tuple."""
        out = self.model(x)
        if isinstance(out, (tuple, list)):
            return out[0]
        return out

    def _forward_with_ilt(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward + ILT auxiliary loss for SCINet. Returns (loss, pred)."""
        out = self.model(x, return_intermediates=True) if self.ilt_weight > 0 else self.model(x)
        if isinstance(out, tuple):
            pred, intermediates = out
            aux = sum(mse(il[:, -y.size(1):, :], y) if il.size(1) >= y.size(1)
                      else mse(il, y[:, :il.size(1), :])
                      for il in intermediates)
            return mse(pred, y) + self.ilt_weight * aux, pred
        return mse(out, y), out

    def _epoch(self, split: Split, train: bool | None = None) -> dict:
        if train is None:
            train = (split == "train")
        self.model.train(train)
        loader = self.loaders[split]
        tot_mse = tot_mae = n = 0.0

        ctx = torch.enable_grad() if train else torch.no_grad()
        amp_ctx = torch.autocast(device_type="cuda", enabled=self._amp_enabled)
        with ctx:
            for batch in loader:
                x = batch[0].to(self.device)
                y = batch[1].to(self.device)

                if train:
                    self.optimizer.zero_grad()
                    with amp_ctx:
                        loss, pred = self._forward_with_ilt(x, y)
                    self._scaler.scale(loss).backward()
                    if self.clip_grad is not None:
                        self._scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)
                    self._scaler.step(self.optimizer)
                    self._scaler.update()
                    pred = pred.detach().float()
                else:
                    with amp_ctx:
                        pred = self._forward(x)
                    pred = pred.float()

                with torch.no_grad():
                    tot_mse += mse(pred, y).item()
                    tot_mae += mae(pred, y).item()
                    n += 1

        return {"mse": tot_mse / max(n, 1), "mae": tot_mae / max(n, 1)}

    def _save(self, name: str):
        torch.save(self.model.state_dict(), self.checkpoint_dir / name)

    def _load(self, name: str):
        p = self.checkpoint_dir / name
        if p.exists():
            self.model.load_state_dict(torch.load(p, map_location=self.device,
                                                   weights_only=True))


# ─────────────────────────────────────────────────────────────────────────────
# LR grid search (N-BEATS per Appendix A.12)
# ─────────────────────────────────────────────────────────────────────────────

def lr_grid_search(
    model_fn: Callable[[], nn.Module],
    loaders: dict,
    lr_candidates: list[float] = [1e-5, 1e-4, 1e-3],
    epochs: int = 3,
    weight_decay: float = 1e-3,
    device: str | None = None,
    tmp_dir: str | Path = "/tmp/revin_lrsearch",
) -> float:
    """Run short training runs for each LR; return the best-val-MSE LR.

    Used for N-BEATS per Appendix A.12 which prescribes a grid search in
    [1e-5, 1e-3].
    """
    best_lr  = lr_candidates[0]
    best_mse = float("inf")
    for lr in lr_candidates:
        model = model_fn()
        t = Trainer(model, loaders, lr=lr, weight_decay=weight_decay,
                    device=device, checkpoint_dir=Path(tmp_dir) / f"lr_{lr}")
        t.fit(epochs=epochs, patience=epochs)
        result = t.evaluate("val", load_best=True)
        print(f"  LR={lr:.0e}  val_MSE={result['mse']:.4f}")
        if result["mse"] < best_mse:
            best_mse = result["mse"]
            best_lr  = lr
    print(f"  → Best LR: {best_lr:.0e}")
    return best_lr
