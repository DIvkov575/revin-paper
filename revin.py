"""
Reversible Instance Normalization (RevIN)

Kim et al., "Reversible Instance Normalization for Accurate Time-Series
Forecasting Against Distribution Shift", ICLR 2022.

The module is symmetrically structured:
  1. Normalization  (input layer)  : remove mean/std per-instance, apply learned γ/β
  2. Denormalization (output layer) : undo γ/β, restore original mean/std
"""

import torch
import torch.nn as nn


class RevIN(nn.Module):
    """Reversible Instance Normalization layer.

    Args:
        num_features: Number of variables / channels (K in the paper).
        eps: Small constant for numerical stability.
        affine: If True, learns per-channel affine parameters γ and β.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine

        if affine:
            # γ, β ∈ R^K — learnable per-channel scale and shift
            self.gamma = nn.Parameter(torch.ones(num_features))
            self.beta = nn.Parameter(torch.zeros(num_features))

        # Cached statistics from the normalisation step, reused in denormalisation
        self._mean: torch.Tensor | None = None
        self._std: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize an input sequence.

        Args:
            x: Input tensor of shape (B, T, K) — batch, time, channels.

        Returns:
            x̂ of the same shape, with per-instance mean removed and std
            scaled, followed by the learned affine transform γ·x̂ + β.
        """
        # Compute per-instance, per-channel statistics across the time axis
        self._mean = x.mean(dim=1, keepdim=True)          # (B, 1, K)
        self._std  = x.std(dim=1, keepdim=True, unbiased=False)  # (B, 1, K)

        x_norm = (x - self._mean) / (self._std + self.eps)

        if self.affine:
            x_norm = x_norm * self.gamma + self.beta

        return x_norm

    def denormalize(self, y: torch.Tensor) -> torch.Tensor:
        """Denormalize a model output sequence.

        Args:
            y: Model output tensor of shape (B, T', K).
               T' need not equal T (prediction horizon can differ from input).

        Returns:
            ŷ with the original distribution restored.
        """
        if self._mean is None or self._std is None:
            raise RuntimeError(
                "RevIN.denormalize() called before RevIN.normalize(). "
                "Call normalize() on the input first."
            )

        if self.affine:
            y = (y - self.beta) / self.gamma.clamp(min=self.eps)

        y_denorm = y * (self._std + self.eps) + self._mean
        return y_denorm

    def forward(self, x: torch.Tensor, mode: str = "norm") -> torch.Tensor:
        """Convenience forward pass.

        Args:
            x: Input tensor of shape (B, T, K).
            mode: ``"norm"`` for normalization, ``"denorm"`` for denormalization.
        """
        if mode == "norm":
            return self.normalize(x)
        elif mode == "denorm":
            return self.denormalize(x)
        else:
            raise ValueError(f"mode must be 'norm' or 'denorm', got '{mode}'")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def extra_repr(self) -> str:
        return f"num_features={self.num_features}, eps={self.eps}, affine={self.affine}"
