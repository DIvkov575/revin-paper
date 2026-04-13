"""
All normalization wrappers compared in Table 3 of the RevIN paper.

Each wrapper conforms to the interface:
    forward(x: Tensor[B, T_x, K]) -> Tensor[B, T_y, K]

Wrappers (Table 3, column order)
---------------------------------
1. MinMaxWrapper      — per-instance min-max → [0, 1], reversed at output
2. ZScoreWrapper      — per-instance z-score without learnable affine
3. LayerNormWrapper   — LayerNorm over K at each timestep (not reversible across T)
4. DAINWrapper        — Deep Adaptive Input Normalization (Passalis et al., 2019)
5. BatchNormWrapper   — global batch norm (BatchNorm1d) on input, no denorm
6. RevBNWrapper       — reversible batch norm (RevIN idea applied with batch stats)
7. InstanceNormWrapper— PyTorch InstanceNorm1d (per-sample per-channel, no denorm)
8. RevINWrapper       — our method (imported from models.py)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from revin import RevIN


# ─────────────────────────────────────────────────────────────────────────────
# 1. Min-max (per-instance)
# ─────────────────────────────────────────────────────────────────────────────

class MinMaxWrapper(nn.Module):
    """Per-instance min-max normalisation to [0, 1], reversed after prediction."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self._min: torch.Tensor | None = None
        self._range: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._min   = x.min(dim=1, keepdim=True).values   # (B, 1, K)
        self._range = x.max(dim=1, keepdim=True).values - self._min
        self._range = self._range.clamp(min=1e-8)

        x_norm = (x - self._min) / self._range
        y_norm = self.model(x_norm)
        return y_norm * self._range + self._min


# ─────────────────────────────────────────────────────────────────────────────
# 2. Z-score (per-instance, no affine)
# ─────────────────────────────────────────────────────────────────────────────

class ZScoreWrapper(nn.Module):
    """Per-instance z-score normalisation without learnable affine parameters."""

    def __init__(self, model: nn.Module, eps: float = 1e-5):
        super().__init__()
        self.model = model
        self.eps = eps
        self._mean: torch.Tensor | None = None
        self._std:  torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._mean = x.mean(dim=1, keepdim=True)
        self._std  = x.std(dim=1,  keepdim=True, unbiased=False).clamp(min=self.eps)

        x_norm = (x - self._mean) / self._std
        y_norm = self.model(x_norm)
        return y_norm * self._std + self._mean


# ─────────────────────────────────────────────────────────────────────────────
# 3. Layer Norm (over feature dimension K)
# ─────────────────────────────────────────────────────────────────────────────

class LayerNormWrapper(nn.Module):
    """Apply LayerNorm over the channel dimension at each time step.

    Not reversible when T_x ≠ T_y, so no denormalization is applied.
    The paper includes this as a comparison baseline without denorm.
    """

    def __init__(self, model: nn.Module, num_features: int):
        super().__init__()
        self.model = model
        self.ln = nn.LayerNorm(num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T_x, K) — apply LayerNorm over K at each timestep
        x_norm = self.ln(x)
        return self.model(x_norm)


# ─────────────────────────────────────────────────────────────────────────────
# 4. DAIN — Deep Adaptive Input Normalization (Passalis et al., 2019)
# ─────────────────────────────────────────────────────────────────────────────

class DAINWrapper(nn.Module):
    """Deep Adaptive Input Normalization.

    Passalis et al., "Deep adaptive input normalization for time series
    forecasting", IEEE TNNLS, 2019.

    A small network (GRU) reads the input and predicts per-channel shift,
    scale, and gating parameters:
        x̂_k = gate_k · (x_k - shift_k) / (scale_k + ε)

    Parameters per channel: 3 GRU hidden units → 3 projections → 3K params.
    Total extra parameters ≥ 3K² (as noted in paper comparison).
    """

    def __init__(
        self,
        model: nn.Module,
        num_features: int,
        hidden_size: int | None = None,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.model = model
        self.num_features = num_features
        self.eps = eps
        hidden_size = hidden_size or num_features

        # GRU reads (B, T_x, K) transposed to (B, K, T_x) — process per channel
        # For efficiency: one shared GRU across all channels
        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_size,
            batch_first=True,
        )
        self.shift_proj = nn.Linear(hidden_size, num_features)
        self.scale_proj = nn.Linear(hidden_size, num_features)
        self.gate_proj  = nn.Linear(hidden_size, num_features)

        self._shift: torch.Tensor | None = None
        self._scale: torch.Tensor | None = None
        self._gate:  torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T_x, K)
        _, h = self.gru(x)           # h: (1, B, hidden)
        h = h.squeeze(0)             # (B, hidden)

        shift = self.shift_proj(h).unsqueeze(1)          # (B, 1, K)
        scale = F.softplus(self.scale_proj(h)).unsqueeze(1) + self.eps  # (B, 1, K)
        gate  = torch.sigmoid(self.gate_proj(h)).unsqueeze(1)           # (B, 1, K)

        self._shift = shift
        self._scale = scale
        self._gate  = gate

        x_norm = gate * (x - shift) / scale
        y_norm = self.model(x_norm)

        # Denormalize: reverse gate & scale, restore shift
        return y_norm / gate * scale + shift


# ─────────────────────────────────────────────────────────────────────────────
# 5. Batch Norm (standard, no denorm)
# ─────────────────────────────────────────────────────────────────────────────

class BatchNormWrapper(nn.Module):
    """Standard BatchNorm1d applied channel-wise over the input.

    Uses global training statistics (no denormalization), so distribution
    shift is NOT corrected at test time.
    """

    def __init__(self, model: nn.Module, num_features: int):
        super().__init__()
        self.model = model
        # BatchNorm1d expects (B, C, L); we treat K as C, T as L
        self.bn = nn.BatchNorm1d(num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T_x, K) → (B, K, T_x) for BatchNorm1d
        x_t = x.transpose(1, 2)          # (B, K, T_x)
        x_norm_t = self.bn(x_t)
        x_norm   = x_norm_t.transpose(1, 2)  # (B, T_x, K)
        return self.model(x_norm)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Reversible Batch Norm (RevBN)
# ─────────────────────────────────────────────────────────────────────────────

class RevBNWrapper(nn.Module):
    """Reversible Batch Normalization.

    Same idea as RevIN but uses batch statistics instead of instance statistics.
    At training time: mean/std from the batch. At test time: running mean/std
    from BatchNorm1d's accumulated buffers.

    As the paper notes, batch statistics fail to reduce instance-level
    distribution discrepancy — unlike RevIN's per-instance approach.
    """

    def __init__(self, model: nn.Module, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.model = model
        self.eps = eps
        self.bn = nn.BatchNorm1d(num_features, affine=True, eps=eps)

        self._mean: torch.Tensor | None = None
        self._std:  torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T_x, K)
        x_t = x.transpose(1, 2)          # (B, K, T_x)

        if self.training:
            # Use batch mean/std for normalisation and cache for denorm
            self._mean = x_t.mean(dim=(0, 2), keepdim=True)          # (1, K, 1)
            self._std  = x_t.std(dim=(0, 2), keepdim=True).clamp(min=self.eps)
        else:
            # Use running stats from BatchNorm
            mu  = self.bn.running_mean.view(1, -1, 1)
            var = self.bn.running_var.view(1, -1, 1)
            self._mean = mu
            self._std  = (var + self.eps).sqrt()

        x_norm_t = self.bn(x_t)
        x_norm   = x_norm_t.transpose(1, 2)  # (B, T_x, K)

        y_norm = self.model(x_norm)           # (B, T_y, K)

        # Denormalize
        y_t = y_norm.transpose(1, 2)         # (B, K, T_y)
        # Reverse learnable affine then restore batch stats
        gamma = self.bn.weight.view(1, -1, 1)
        beta  = self.bn.bias.view(1, -1, 1)
        y_denorm_t = (y_t - beta) / (gamma + self.eps) * self._std + self._mean
        return y_denorm_t.transpose(1, 2)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Instance Norm (no denorm)
# ─────────────────────────────────────────────────────────────────────────────

class InstanceNormWrapper(nn.Module):
    """PyTorch InstanceNorm1d applied to input; NO denormalization.

    This produces the shifted/scaled outputs shown in Fig 1 of the paper:
    the model cannot reconstruct the original distribution from the
    normalized input alone.
    """

    def __init__(self, model: nn.Module, num_features: int):
        super().__init__()
        self.model = model
        self.inst_norm = nn.InstanceNorm1d(num_features, affine=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t    = x.transpose(1, 2)               # (B, K, T_x)
        x_norm = self.inst_norm(x_t).transpose(1, 2)  # (B, T_x, K)
        return self.model(x_norm)


# ─────────────────────────────────────────────────────────────────────────────
# 8. RevIN (our method) — re-export from models for uniform import
# ─────────────────────────────────────────────────────────────────────────────

class RevINWrapper(nn.Module):
    """Reversible Instance Normalization wrapper (the paper's proposed method)."""

    def __init__(self, model: nn.Module, num_features: int, affine: bool = True):
        super().__init__()
        self.revin = RevIN(num_features, affine=affine)
        self.model = model

    def forward(self, x: torch.Tensor, **kwargs):
        x_norm = self.revin(x, mode="norm")
        out = self.model(x_norm, **kwargs)
        if isinstance(out, tuple):
            y_norm, intermediates = out
            y_denorm = self.revin(y_norm, mode="denorm")
            ints_denorm = [self.revin(il, mode="denorm") for il in intermediates]
            return (y_denorm, ints_denorm)
        return self.revin(out, mode="denorm")


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

NORM_NAMES = [
    "none", "revin", "zscore", "minmax", "layernorm",
    "dain", "batchnorm", "revbn", "instancenorm",
]


def wrap_with_norm(
    model: nn.Module,
    norm: str,
    num_features: int,
) -> nn.Module:
    """Wrap *model* with the requested normalisation strategy.

    Args:
        model: Base forecasting model (B, T_x, K) → (B, T_y, K).
        norm:  One of the strings in ``NORM_NAMES``.
        num_features: Number of variables K.

    Returns:
        Wrapped model (or the model itself when norm='none').
    """
    norm = norm.lower()
    if norm == "none":
        return model
    elif norm == "revin":
        return RevINWrapper(model, num_features)
    elif norm == "zscore":
        return ZScoreWrapper(model)
    elif norm == "minmax":
        return MinMaxWrapper(model)
    elif norm == "layernorm":
        return LayerNormWrapper(model, num_features)
    elif norm == "dain":
        return DAINWrapper(model, num_features)
    elif norm == "batchnorm":
        return BatchNormWrapper(model, num_features)
    elif norm == "revbn":
        return RevBNWrapper(model, num_features)
    elif norm == "instancenorm":
        return InstanceNormWrapper(model, num_features)
    else:
        raise ValueError(f"Unknown norm: {norm!r}. Choices: {NORM_NAMES}")
