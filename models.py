"""
Forecasting model implementations for the RevIN paper.

Models
------
NBeats       — N-BEATS-I (interpretable) with trend + seasonality bases
Informer     — ProbSparse attention with distilling encoder (Zhou et al., 2021)
SCINet       — Sample Convolution and Interaction Network (Liu et al., 2021)
LinearModel  — Simple MLP baseline for sanity checks

All models accept (B, T_x, K) and return (B, T_y, K).
Apply normalization wrappers via norms.py.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════════════════════
# N-BEATS-I  (Oreshkin et al., 2020)
# ══════════════════════════════════════════════════════════════════════════════

class NBeatsBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        theta_size: int,
        basis: nn.Module,
        hidden_size: int = 512,
        n_layers: int = 4,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_size
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden_size), nn.ReLU()]
            in_dim = hidden_size
        layers.append(nn.Linear(hidden_size, theta_size))
        self.fc    = nn.Sequential(*layers)
        self.basis = basis

    def forward(self, x: torch.Tensor):
        return self.basis(self.fc(x))


class TrendBasis(nn.Module):
    def __init__(self, degree: int, backcast_size: int, forecast_size: int):
        super().__init__()
        t_b = torch.linspace(0, 1, backcast_size)
        t_f = torch.linspace(0, 1, forecast_size)
        T_b = torch.stack([t_b ** i for i in range(degree + 1)], dim=1)
        T_f = torch.stack([t_f ** i for i in range(degree + 1)], dim=1)
        self.register_buffer("T_b", T_b)
        self.register_buffer("T_f", T_f)
        self.p = degree + 1

    def forward(self, theta: torch.Tensor):
        theta_b, theta_f = theta[:, :self.p], theta[:, self.p:]
        return theta_b @ self.T_b.T, theta_f @ self.T_f.T


class SeasonalityBasis(nn.Module):
    def __init__(self, harmonics: int, backcast_size: int, forecast_size: int):
        super().__init__()
        t_b = torch.linspace(0, 1, backcast_size)
        t_f = torch.linspace(0, 1, forecast_size)
        freq = torch.arange(1, harmonics + 1).float()
        S_b = torch.cat([
            torch.cos(2 * math.pi * freq[None, :] * t_b[:, None]),
            torch.sin(2 * math.pi * freq[None, :] * t_b[:, None]),
        ], dim=1)
        S_f = torch.cat([
            torch.cos(2 * math.pi * freq[None, :] * t_f[:, None]),
            torch.sin(2 * math.pi * freq[None, :] * t_f[:, None]),
        ], dim=1)
        self.register_buffer("S_b", S_b)
        self.register_buffer("S_f", S_f)
        self.h2 = 2 * harmonics

    def forward(self, theta: torch.Tensor):
        theta_b, theta_f = theta[:, :self.h2], theta[:, self.h2:]
        return theta_b @ self.S_b.T, theta_f @ self.S_f.T


class NBeats(nn.Module):
    """N-BEATS-I (interpretable variant) for multivariate forecasting.

    Each variable is forecast independently with stacked trend + seasonality
    blocks (doubly residual stacking). Follows hyperparameters in Appendix A.12.
    """

    def __init__(
        self,
        input_len: int,
        pred_len: int,
        num_vars: int,
        hidden_size: int = 512,
        n_trend_blocks: int = 3,
        n_seasonal_blocks: int = 3,
        trend_degree: int = 3,
        harmonics: int | None = None,
    ):
        super().__init__()
        self.input_len = input_len
        self.pred_len  = pred_len
        self.num_vars  = num_vars
        harmonics = harmonics or max(1, pred_len // 2)

        trend_theta  = 2 * (trend_degree + 1)
        season_theta = 4 * harmonics

        def _trend():
            return NBeatsBlock(
                input_len, trend_theta,
                TrendBasis(trend_degree, input_len, pred_len),
                hidden_size,
            )
        def _season():
            return NBeatsBlock(
                input_len, season_theta,
                SeasonalityBasis(harmonics, input_len, pred_len),
                hidden_size,
            )

        self.trend_blocks    = nn.ModuleList([_trend()  for _ in range(n_trend_blocks)])
        self.seasonal_blocks = nn.ModuleList([_season() for _ in range(n_seasonal_blocks)])

    def _forward_one(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        forecast = torch.zeros(x.size(0), self.pred_len, device=x.device, dtype=x.dtype)
        for blk in self.trend_blocks:
            backcast, f = blk(residual)
            residual = residual - backcast
            forecast = forecast + f
        for blk in self.seasonal_blocks:
            backcast, f = blk(residual)
            residual = residual - backcast
            forecast = forecast + f
        return forecast

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T_x, K) — process each variable independently
        return torch.stack(
            [self._forward_one(x[:, :, k]) for k in range(self.num_vars)],
            dim=-1,
        )  # (B, T_y, K)


# ══════════════════════════════════════════════════════════════════════════════
# INFORMER  (Zhou et al., 2021)
# ══════════════════════════════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class TokenEmbedding(nn.Module):
    """1-D convolution token embedding (matches Informer official code)."""

    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.conv = nn.Conv1d(c_in, d_model, kernel_size=3, padding=1,
                              padding_mode="circular", bias=False)
        nn.init.kaiming_normal_(self.conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, K) → (B, T, d_model)
        return self.conv(x.transpose(1, 2)).transpose(1, 2)


class DataEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int, dropout: float = 0.05):
        super().__init__()
        self.token_emb = TokenEmbedding(c_in, d_model)
        self.pos_enc   = PositionalEncoding(d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pos_enc(self.token_emb(x))


class ProbAttention(nn.Module):
    """ProbSparse self-attention (O(L log L)).

    Selects the top-u "active" queries by comparing each query's attention
    distribution to a uniform baseline (max-mean sparsity measure).
    Inactive queries receive the mean of V.
    """

    def __init__(self, mask_flag: bool = True, factor: int = 5, scale: float | None = None,
                 attention_dropout: float = 0.1):
        super().__init__()
        self.factor  = factor
        self.scale   = scale
        self.mask_flag = mask_flag
        self.dropout = nn.Dropout(attention_dropout)

    def _prob_qk(self, Q: torch.Tensor, K: torch.Tensor, sample_k: int, n_top: int):
        # Q: (B, H, L_Q, d)   K: (B, H, L_K, d)
        B, H, L_K, d = K.shape
        L_Q = Q.shape[2]

        # Sample keys randomly for the sparsity measure
        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, d)
        idx = torch.randint(L_K, (L_Q, sample_k), device=Q.device)
        K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), idx, :]  # (B,H,L_Q,s,d)

        Q_K_sample = torch.einsum("bhld,bhlsd->bhls", Q, K_sample)  # (B,H,L_Q,s)

        # Sparsity measure: max - mean
        M = Q_K_sample.max(-1).values - Q_K_sample.mean(-1)  # (B, H, L_Q)
        M_top = M.topk(n_top, dim=-1).indices                 # (B, H, n_top)

        # Reduced Q
        Q_reduce = Q[
            torch.arange(B)[:, None, None],
            torch.arange(H)[None, :, None],
            M_top, :
        ]   # (B, H, n_top, d)
        return Q_reduce, M_top

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        attn_mask=None,
    ):
        B, L_Q, H, d = Q.shape
        _, L_K, _, _ = K.shape

        Q = Q.transpose(2, 1)   # (B, H, L_Q, d)
        K = K.transpose(2, 1)
        V = V.transpose(2, 1)

        U_part  = self.factor * math.ceil(math.log(L_K + 1))
        u       = self.factor * math.ceil(math.log(L_Q + 1))
        U_part  = min(U_part, L_K)
        u       = min(u, L_Q)

        scores_top, index = self._prob_qk(Q, K, sample_k=U_part, n_top=u)

        scale = self.scale or 1.0 / math.sqrt(d)
        scores_top = scores_top * scale

        # Sparse attention: fill context with mean of V
        V_sum = V.mean(dim=-2, keepdim=True).expand(B, H, L_Q, d)  # (B, H, L_Q, d)
        context = V_sum.clone()

        # Full attention for top queries
        attn = torch.softmax(
            torch.einsum(
                "bhnd,bhld->bhnl",
                Q[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], index, :],
                K,
            ),
            dim=-1,
        )
        attn = self.dropout(attn)
        context[
            torch.arange(B)[:, None, None],
            torch.arange(H)[None, :, None],
            index, :
        ] = torch.einsum("bhnl,bhld->bhnd", attn, V)

        return context.transpose(2, 1)   # (B, L_Q, H, d)


class AttentionLayer(nn.Module):
    def __init__(self, attention: nn.Module, d_model: int, n_heads: int):
        super().__init__()
        d_keys   = d_model // n_heads
        d_values = d_model // n_heads
        self.inner_attention = attention
        self.q_proj = nn.Linear(d_model, d_keys * n_heads)
        self.k_proj = nn.Linear(d_model, d_keys * n_heads)
        self.v_proj = nn.Linear(d_model, d_values * n_heads)
        self.out_proj = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask=None):
        B, L, _ = q.shape
        H = self.n_heads
        Q = self.q_proj(q).view(B, L, H, -1)
        K = self.k_proj(k).view(B, k.size(1), H, -1)
        V = self.v_proj(v).view(B, v.size(1), H, -1)
        out = self.inner_attention(Q, K, V, attn_mask)
        return self.out_proj(out.reshape(B, L, -1))


class InformerEncoderLayer(nn.Module):
    def __init__(self, attention: nn.Module, d_model: int, d_ff: int,
                 dropout: float = 0.05, activation: str = "gelu"):
        super().__init__()
        self.attention = attention
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        # Distilling: MaxPool1d with kernel=3, stride=2
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1,
                              padding_mode="circular")
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        self.activation = nn.ELU()

    def forward(self, x: torch.Tensor, attn_mask=None):
        # Self-attention with residual
        x = x + self.dropout(self.attention(x, x, x, attn_mask))
        x = self.norm1(x)
        # Feed-forward with residual
        x = x + self.dropout(self.ff(x))
        x = self.norm2(x)
        # Distilling: halve sequence length
        x = self.activation(self.conv(x.transpose(1, 2)))
        x = self.pool(x).transpose(1, 2)
        return x


class InformerDecoderLayer(nn.Module):
    def __init__(self, self_attention: nn.Module, cross_attention: nn.Module,
                 d_model: int, d_ff: int, dropout: float = 0.05, activation: str = "gelu"):
        super().__init__()
        self.self_attention  = self_attention
        self.cross_attention = cross_attention
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, enc_out: torch.Tensor,
                self_mask=None, cross_mask=None):
        x = x + self.dropout(self.self_attention(x, x, x, self_mask))
        x = self.norm1(x)
        x = x + self.dropout(self.cross_attention(x, enc_out, enc_out, cross_mask))
        x = self.norm2(x)
        x = x + self.dropout(self.ff(x))
        x = self.norm3(x)
        return x


class Informer(nn.Module):
    """Informer: Beyond Efficient Transformer for Long Sequence Forecasting.

    Zhou et al., AAAI 2021.

    Hyperparameters follow Appendix A.12 of the RevIN paper:
        d_model=512, d_ff=2048, n_heads=8, n_enc_layers=2, n_dec_layers=1
        dropout=0.05, factor=5 (ProbSparse sampling factor)
    """

    def __init__(
        self,
        input_len: int,
        pred_len: int,
        num_vars: int,
        d_model: int = 512,
        n_heads: int = 8,
        n_enc_layers: int = 2,
        n_dec_layers: int = 1,
        d_ff: int = 2048,
        factor: int = 5,
        dropout: float = 0.05,
        activation: str = "gelu",
        token_len: int | None = None,     # start-token length (default: input_len // 2)
    ):
        super().__init__()
        self.input_len = input_len
        self.pred_len  = pred_len
        self.num_vars  = num_vars
        self.token_len = token_len or (input_len // 2)

        self.enc_embedding = DataEmbedding(num_vars, d_model, dropout)
        self.dec_embedding = DataEmbedding(num_vars, d_model, dropout)

        def _prob_attn(mask=True):
            return AttentionLayer(
                ProbAttention(mask_flag=mask, factor=factor,
                              attention_dropout=dropout),
                d_model, n_heads,
            )
        def _full_attn(mask=True):
            # Standard (full) attention for decoder self-attention
            return AttentionLayer(
                _FullAttention(mask_flag=mask, attention_dropout=dropout),
                d_model, n_heads,
            )

        self.encoder = nn.ModuleList([
            InformerEncoderLayer(_prob_attn(mask=False), d_model, d_ff, dropout, activation)
            for _ in range(n_enc_layers)
        ])
        self.decoder = nn.ModuleList([
            InformerDecoderLayer(
                _full_attn(mask=True), _prob_attn(mask=False),
                d_model, d_ff, dropout, activation,
            )
            for _ in range(n_dec_layers)
        ])

        self.enc_norm = nn.LayerNorm(d_model)
        self.dec_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, num_vars)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T_x, K)
        B, T_x, K = x.shape

        # Encoder
        enc = self.enc_embedding(x)
        for layer in self.encoder:
            enc = layer(enc)
        enc = self.enc_norm(enc)

        # Decoder input: last token_len steps of input + zero-pad for prediction
        dec_inp = torch.cat([
            x[:, -self.token_len:, :],
            torch.zeros(B, self.pred_len, K, device=x.device, dtype=x.dtype),
        ], dim=1)   # (B, token_len + pred_len, K)

        dec = self.dec_embedding(dec_inp)
        for layer in self.decoder:
            dec = layer(dec, enc)
        dec = self.dec_norm(dec)

        # Take only the pred_len portion
        out = self.out_proj(dec[:, -self.pred_len:, :])   # (B, T_y, K)
        return out


class _FullAttention(nn.Module):
    """Standard scaled dot-product attention (for decoder self-attention)."""

    def __init__(self, mask_flag: bool = True, scale: float | None = None,
                 attention_dropout: float = 0.1):
        super().__init__()
        self.mask_flag = mask_flag
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, attn_mask=None):
        # Q,K,V: (B, L, H, d)
        B, L, H, d = Q.shape
        scale = self.scale or 1.0 / math.sqrt(d)
        Q = Q.transpose(1, 2)  # (B, H, L, d)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        scores = torch.einsum("bhld,bhmd->bhlm", Q, K) * scale
        if self.mask_flag:
            mask = torch.triu(torch.ones(L, K.size(2), device=Q.device), diagonal=1).bool()
            scores = scores.masked_fill(mask, float("-inf"))
        attn = self.dropout(torch.softmax(scores, dim=-1))
        return (attn @ V).transpose(1, 2)   # (B, L, H, d)


# ══════════════════════════════════════════════════════════════════════════════
# SCINET  (Liu et al., 2021)
# ══════════════════════════════════════════════════════════════════════════════

class SCIBlock(nn.Module):
    """A single SCI (Sample Convolution and Interaction) block.

    Splits the input into even/odd subsequences, applies interactive
    exponential modulation, then sums with a learned residual correction.

    Follows the architecture in "Time Series is a Special Sequence:
    Forecasting with Sample Convolution and Interaction", Liu et al. 2021.
    """

    def __init__(
        self,
        in_channels: int,
        kernel_size: int = 5,
        dropout: float = 0.5,
        hidden_size: int = 1,           # channel multiplier inside SCI
    ):
        super().__init__()
        h = max(1, int(in_channels * hidden_size))

        def _conv(pad):
            return nn.Sequential(
                nn.ReplicationPad1d(pad),
                nn.Conv1d(in_channels, h, kernel_size=kernel_size),
                nn.LeakyReLU(0.01),
                nn.Dropout(dropout),
                nn.Conv1d(h, in_channels, kernel_size=3, padding=1),
                nn.Tanh(),
            )

        pad = (kernel_size - 1) // 2
        self.phi  = _conv(pad)   # even → modulate odd
        self.psi  = _conv(pad)   # odd  → modulate even
        self.rho  = _conv(pad)   # even → additive correction
        self.eta  = _conv(pad)   # odd  → additive correction

    def _apply_conv(self, conv: nn.Module, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) → conv expects (B, C, T)
        return conv(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, x: torch.Tensor):
        # x: (B, T, C)
        even = x[:, 0::2, :]   # (B, T//2, C)
        odd  = x[:, 1::2, :]   # (B, T//2, C)

        # Interactive modulation
        even_mod = even * torch.exp(self._apply_conv(self.phi, odd))
        odd_mod  = odd  * torch.exp(self._apply_conv(self.psi, even_mod))

        # Additive correction
        even_out = even_mod + self._apply_conv(self.rho, even_mod)
        odd_out  = odd_mod  + self._apply_conv(self.eta, odd_mod)

        return even_out, odd_out   # each (B, T//2, C)


class SCITree(nn.Module):
    """Recursive binary tree of SCI blocks.

    Level 0: root — processes the full sequence.
    Level l: 2^l nodes, each sees a subsequence of length T/2^l.
    """

    def __init__(
        self,
        in_channels: int,
        n_levels: int,
        kernel_size: int = 5,
        dropout: float = 0.5,
        hidden_size: int = 1,
        current_level: int = 0,
    ):
        super().__init__()
        self.n_levels = n_levels
        self.current_level = current_level
        self.block = SCIBlock(in_channels, kernel_size, dropout, hidden_size)

        if current_level + 1 < n_levels:
            self.left  = SCITree(in_channels, n_levels, kernel_size, dropout,
                                 hidden_size, current_level + 1)
            self.right = SCITree(in_channels, n_levels, kernel_size, dropout,
                                 hidden_size, current_level + 1)
        else:
            self.left  = None
            self.right = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        even, odd = self.block(x)

        if self.left is not None:
            even = self.left(even)
            odd  = self.right(odd)

        # Interleave even/odd back into original order
        B, T_half, C = even.shape
        out = torch.zeros(B, T_half * 2, C, device=x.device, dtype=x.dtype)
        out[:, 0::2, :] = even
        out[:, 1::2, :] = odd
        return out


class SCINet(nn.Module):
    """SCINet: hierarchical convolution for multivariate time-series forecasting.

    Liu et al., 2021. Hyperparameters from Appendix A.12 of the RevIN paper:
        n_levels=3, hidden_size=1, kernel_size=5, dropout=0.5
        Stacked iterations=1 (we expose n_stacks for completeness)
    """

    def __init__(
        self,
        input_len: int,
        pred_len: int,
        num_vars: int,
        n_levels: int = 3,
        hidden_size: int = 1,
        kernel_size: int = 5,
        dropout: float = 0.5,
        n_stacks: int = 1,
    ):
        super().__init__()
        self.input_len = input_len
        self.pred_len  = pred_len
        self.num_vars  = num_vars
        self.n_stacks  = n_stacks

        # Pad input_len to nearest multiple of 2^n_levels
        factor = 2 ** n_levels
        self._pad = (factor - input_len % factor) % factor
        padded_len = input_len + self._pad

        self.stacks = nn.ModuleList([
            SCITree(num_vars, n_levels, kernel_size, dropout, hidden_size)
            for _ in range(n_stacks)
        ])
        # Output projection: (B, padded_len, K) → (B, pred_len, K)
        self.out_proj = nn.Linear(padded_len * num_vars, pred_len * num_vars)
        self.dropout  = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_intermediates: bool = False):
        # x: (B, T_x, K)
        B, T, K = x.shape

        # Pad to power-of-2^n_levels length
        if self._pad > 0:
            x = F.pad(x, (0, 0, 0, self._pad))   # pad along time dim

        intermediates = []
        out = x
        for stack in self.stacks:
            residual = out
            out = stack(out) + residual
            intermediates.append(out)

        out = self.dropout(out)
        # Flatten and project
        pred = self.out_proj(out.reshape(B, -1)).reshape(B, self.pred_len, K)

        if return_intermediates:
            return pred, intermediates
        return pred


# ══════════════════════════════════════════════════════════════════════════════
# Linear baseline
# ══════════════════════════════════════════════════════════════════════════════

class LinearModel(nn.Module):
    """Flat linear model: (B, T_x, K) → MLP → (B, T_y, K)."""

    def __init__(self, input_len: int, pred_len: int, num_vars: int):
        super().__init__()
        self.pred_len = pred_len
        self.num_vars = num_vars
        self.fc = nn.Linear(input_len * num_vars, pred_len * num_vars)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        return self.fc(x.reshape(B, -1)).reshape(B, self.pred_len, self.num_vars)
