"""Prelude — 4-layer byte-local transformer that turns patches into Loop input."""

from __future__ import annotations

import torch
from torch import nn

from models.config import WaveAConfig


class TransformerBlock(nn.Module):
    def __init__(self, cfg: WaveAConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_dim, eps=cfg.layer_norm_eps)
        self.attn = nn.MultiheadAttention(
            cfg.hidden_dim, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(cfg.hidden_dim, eps=cfg.layer_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim * 4),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim * 4, cfg.hidden_dim),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class Prelude(nn.Module):
    def __init__(self, cfg: WaveAConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.prelude_layers)])

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, mask=mask)
        return x
