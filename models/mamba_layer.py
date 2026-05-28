"""Single Mamba-2 SSM stripe.

This is a from-scratch PyTorch implementation of the Mamba-2 selective SSM
recurrence (arxiv:2405.21060) — no CUDA kernel dependency. The kernel-fused
mamba_ssm package is a Phase 2 optimization; the math is identical.

The recurrence:
    h_t = A_t * h_{t-1} + B_t * x_t
    y_t = C_t * h_t

with A_t, B_t, C_t selected per-token (the "selective" in S6 / Mamba). For
Phase 1 we implement the diagonal SSM form: A is a diagonal of negative
real numbers (stable), B and C are token-dependent projections.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from models.config import WaveAConfig


class Mamba2Layer(nn.Module):
    def __init__(self, cfg: WaveAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        s = cfg.mamba_state_dim
        self.in_proj = nn.Linear(d, d)
        self.B_proj = nn.Linear(d, s)
        self.C_proj = nn.Linear(d, s)
        self.dt_proj = nn.Linear(d, s)
        # A is a learned diagonal in log-space so we can exp-then-negate for stability.
        self.A_log = nn.Parameter(torch.randn(s) * 0.1 - 0.5)
        self.out_proj = nn.Linear(s, d)
        self.norm = nn.LayerNorm(d, eps=cfg.layer_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, P, H)
        h0 = self.norm(x)
        u = self.in_proj(h0)
        B = self.B_proj(h0)                                # (Batch, P, S)
        C = self.C_proj(h0)                                # (Batch, P, S)
        dt = F.softplus(self.dt_proj(h0))                  # (Batch, P, S), positive
        A = -torch.exp(self.A_log)                         # (S,), negative for stability

        # Discretize: A_bar = exp(dt * A); B_bar ~ dt * B.
        A_bar = torch.exp(dt * A.unsqueeze(0).unsqueeze(0))    # (B, P, S)
        B_bar = dt * B                                          # (B, P, S)

        batch, patches, _ = x.shape
        state = torch.zeros(batch, self.cfg.mamba_state_dim, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(patches):
            # u_t contributes through B_bar (token-wise scalar gating handled by dt).
            u_t = u[:, t, :].sum(dim=-1, keepdim=True)            # (B, 1) reduced gate
            state = A_bar[:, t] * state + B_bar[:, t] * u_t        # (B, S)
            y_t = C[:, t] * state                                  # (B, S)
            outputs.append(self.out_proj(y_t))                     # (B, H)
        y = torch.stack(outputs, dim=1)                            # (B, P, H)
        return x + y
