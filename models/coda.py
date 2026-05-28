"""Coda — 4-layer byte-local decoder that projects back to byte logits."""

from __future__ import annotations

import torch
from torch import nn

from models.config import WaveAConfig
from models.prelude import TransformerBlock


class Coda(nn.Module):
    def __init__(self, cfg: WaveAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.coda_layers)])
        # Unpatch: each patch slot expands to patch_size byte slots.
        self.unpatch = nn.Linear(cfg.hidden_dim, cfg.hidden_dim * cfg.patch_size)
        self.byte_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, P, H)
        for block in self.blocks:
            x = block(x)
        batch, patches, hidden = x.shape
        x = self.unpatch(x).view(batch, patches * self.cfg.patch_size, hidden)
        return self.byte_head(x)                                       # (B, S, V)
