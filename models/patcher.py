"""Fixed 4-byte BLT-style patcher.

The entropy patcher (arxiv:2412.09871) is deferred per wave_a_architecture.md §Q2
— the first three weeks of Wave A use fixed-length patches to isolate base-loss
problems from patcher problems.
"""

from __future__ import annotations

import torch
from torch import nn

from models.config import WaveAConfig


class BytePatcher(nn.Module):
    """Embed raw bytes and group them into fixed-size patches.

    Input:  byte_ids of shape (batch, seq_bytes), values in [0, vocab_size).
    Output: patch embeddings of shape (batch, num_patches, hidden_dim),
            num_patches = ceil(seq_bytes / patch_size).
    """

    def __init__(self, cfg: WaveAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.byte_embed = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        # patch aggregator: simple learned linear over patch_size byte embeddings
        self.patch_proj = nn.Linear(cfg.hidden_dim * cfg.patch_size, cfg.hidden_dim)
        self.position_embed = nn.Embedding(cfg.max_patches, cfg.hidden_dim)

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_bytes = byte_ids.shape
        patch_size = self.cfg.patch_size
        pad = (patch_size - seq_bytes % patch_size) % patch_size
        if pad:
            padding = torch.zeros(batch, pad, dtype=byte_ids.dtype, device=byte_ids.device)
            byte_ids = torch.cat([byte_ids, padding], dim=1)
        embedded = self.byte_embed(byte_ids)                       # (B, S, H)
        num_patches = embedded.shape[1] // patch_size
        embedded = embedded.view(batch, num_patches, patch_size * self.cfg.hidden_dim)
        patches = self.patch_proj(embedded)                        # (B, P, H)

        positions = torch.arange(num_patches, device=byte_ids.device)
        patches = patches + self.position_embed(positions).unsqueeze(0)
        return patches
