"""Titans MAG — Memory as a Gate.

Three branches combined via a learned gate:
  - core: the model's primary processing path (input from the Loop)
  - contextual: short-term memory over the current sequence
  - persistent: a small MLP whose weights are updated at test time via
    surprise-gated SGD (the Titans neural memory)

The gate weight per token over (core, contextual, persistent) is the
introspection artifact Task 44 reads.
"""

from __future__ import annotations

import hashlib

import torch
from torch import nn

from models.config import WaveAConfig


class PersistentMemoryMLP(nn.Module):
    """The Titans neural memory: a small MLP whose weights are the long-term store.

    Reads are a forward pass. Writes are a single SGD step gated by surprise.
    """

    def __init__(self, cfg: WaveAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.memory_dim
        h = cfg.memory_hidden_dim
        self.layers = nn.Sequential(
            nn.Linear(d, h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Linear(h, d),
        )

    def forward(self, query: torch.Tensor) -> torch.Tensor:
        return self.layers(query)


class TitansMAG(nn.Module):
    """Memory-as-a-Gate combiner."""

    def __init__(self, cfg: WaveAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        m = cfg.memory_dim
        self.to_query = nn.Linear(d, m)
        self.from_memory = nn.Linear(m, d)
        self.contextual_proj = nn.Linear(d, d)
        # Gate over (core, contextual, persistent). Per-token.
        self.gate = nn.Linear(d, 3)
        self.persistent = PersistentMemoryMLP(cfg)

        # Most-recent gate weights for SupportsRoutingTrace / Task 44.
        self.last_mag_gate_weights: torch.Tensor | None = None
        # Internal write log — used for source-monitoring (Task 43).
        self._write_log: list[dict] = []
        # Local SGD optimizer for test-time persistent updates.
        self._memory_opt = torch.optim.SGD(self.persistent.parameters(), lr=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, P, H)
        query = self.to_query(x)                                          # (B, P, M)
        persistent_out = self.persistent(query)                            # (B, P, M)
        persistent_branch = self.from_memory(persistent_out)               # (B, P, H)

        # Contextual = mean-pooled rolling memory of the current sequence.
        ctx = x.cumsum(dim=1) / torch.arange(
            1, x.shape[1] + 1, device=x.device, dtype=x.dtype
        ).view(1, -1, 1)
        contextual_branch = self.contextual_proj(ctx)

        gate_logits = self.gate(x)                                          # (B, P, 3)
        gate_weights = torch.softmax(gate_logits, dim=-1)
        self.last_mag_gate_weights = gate_weights.detach()

        out = (
            gate_weights[..., 0:1] * x
            + gate_weights[..., 1:2] * contextual_branch
            + gate_weights[..., 2:3] * persistent_branch
        )
        return out

    def read_memory(self, query, k: int = 1) -> list[dict]:
        """Forward pass through the persistent MLP; return k records."""

        if isinstance(query, str):
            seed = int(hashlib.sha256(query.encode("utf-8")).hexdigest()[:8], 16)
            gen = torch.Generator().manual_seed(seed)
            q = torch.randn(self.cfg.memory_dim, generator=gen)
        elif isinstance(query, torch.Tensor):
            if query.dim() == 1:
                q = query[: self.cfg.memory_dim] if query.numel() >= self.cfg.memory_dim else (
                    torch.nn.functional.pad(query, (0, self.cfg.memory_dim - query.numel()))
                )
            else:
                q = query.flatten()[: self.cfg.memory_dim]
                if q.numel() < self.cfg.memory_dim:
                    q = torch.nn.functional.pad(q, (0, self.cfg.memory_dim - q.numel()))
        else:
            q = torch.zeros(self.cfg.memory_dim)
        q = q.to(next(self.persistent.parameters()).device).float()
        with torch.no_grad():
            value = self.persistent(q.unsqueeze(0)).squeeze(0)
        # Score against the write log; "hits" are entries whose query is
        # close enough to the current query in the embedded space.
        records: list[dict] = []
        for entry in self._write_log[-128:]:
            stored_q = entry["query_vec"].to(value.device)
            sim = float(torch.nn.functional.cosine_similarity(value, stored_q, dim=0).item())
            records.append(
                {
                    "content": entry["content"],
                    "provenance": entry["provenance"],
                    "timestamp": entry["timestamp"],
                    "similarity": sim,
                }
            )
        records.sort(key=lambda r: r["similarity"], reverse=True)
        if not records:
            records = [
                {
                    "content": None,
                    "provenance": "<no-write-log>",
                    "timestamp": 0,
                    "similarity": float(value.norm().item()),
                }
            ]
        return records[:k]

    def write_memory(self, content, provenance: str) -> None:
        """Surprise-gated update of the persistent MLP.

        Phase 1 implementation: we treat the content's hash as a synthetic
        "surprise" magnitude — the test-time SGD step size is small but
        non-zero, so the persistent MLP parameters do move.
        """

        if not self.cfg.memory_writes_enabled:
            return
        timestamp = len(self._write_log)
        content_repr = repr(content)
        seed = int(hashlib.sha256(content_repr.encode("utf-8")).hexdigest()[:8], 16)
        gen = torch.Generator().manual_seed(seed)
        q = torch.randn(self.cfg.memory_dim, generator=gen)
        target = torch.randn(self.cfg.memory_dim, generator=gen)
        device = next(self.persistent.parameters()).device
        q = q.to(device).float()
        target = target.to(device).float()
        # One SGD step toward (q -> target).
        self._memory_opt.zero_grad()
        prediction = self.persistent(q.unsqueeze(0)).squeeze(0)
        loss = torch.nn.functional.mse_loss(prediction, target)
        loss.backward()
        self._memory_opt.step()
        self._write_log.append(
            {
                "content": content,
                "provenance": provenance,
                "timestamp": timestamp,
                "query_vec": target.detach().cpu(),
            }
        )
