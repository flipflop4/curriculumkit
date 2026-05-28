"""Top-level Wave A model.

Wires Prelude -> Loop -> Mamba-2 stripe -> MAG memory combiner -> Coda.
Exposes all six introspection contracts from core/introspection.py.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from models.coda import Coda
from models.config import ModelScale, WaveAConfig
from models.loop import RecurrentLoop
from models.mamba_layer import Mamba2Layer
from models.patcher import BytePatcher
from models.prelude import Prelude
from models.titans_memory import TitansMAG


class WaveAModel(nn.Module):
    def __init__(self, config: WaveAConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or WaveAConfig.from_scale(ModelScale.TINY)
        self.patcher = BytePatcher(self.cfg)
        self.prelude = Prelude(self.cfg)
        self.loop = RecurrentLoop(self.cfg)
        self.mamba = Mamba2Layer(self.cfg)
        self.memory = TitansMAG(self.cfg)
        self.coda = Coda(self.cfg)

        # Most-recent forward-pass state (populated by forward()).
        self._last_observation: torch.Tensor | None = None

    @property
    def memory_writes_enabled(self) -> bool:
        return self.cfg.memory_writes_enabled

    @memory_writes_enabled.setter
    def memory_writes_enabled(self, value: bool) -> None:
        self.cfg.memory_writes_enabled = value

    def forward(
        self,
        byte_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        unrolls: int | None = None,
        early_halt: bool = False,
    ) -> torch.Tensor:
        del attention_mask  # not yet used; kept for API stability
        patches = self.patcher(byte_ids)
        h = self.prelude(patches)
        h = self.loop(h, unrolls=unrolls, early_halt=early_halt)
        h = self.mamba(h)
        h = self.memory(h)
        self._last_observation = h.detach()
        return self.coda(h)

    # ------------------------------------------------------------------
    # Introspection contracts (Task 33 protocols).
    # ------------------------------------------------------------------

    def predict_confidence(self, batch: Any) -> torch.Tensor:
        byte_ids = self._batch_to_byte_ids(batch)
        with torch.no_grad():
            self.forward(byte_ids)
        return self.loop.confidence()

    def estimate_surprise(self, observation: Any, context: Any | None = None) -> torch.Tensor:
        del context
        byte_ids = self._batch_to_byte_ids(observation)
        with torch.no_grad():
            self.forward(byte_ids)
        if self.loop.last_latent_drift is None:
            raise RuntimeError("Loop produced no latent drift.")
        # Mean drift per batch element — non-negative.
        return self.loop.last_latent_drift.mean(dim=-1)

    def read_memory(self, query: Any, k: int = 1) -> list[dict]:
        return self.memory.read_memory(query, k=k)

    def write_memory(self, content: Any, provenance: str) -> None:
        self.memory.write_memory(content, provenance)

    def route_trace(self) -> dict:
        # Routing in a recurrent-depth model means two things: which experts
        # fired (MoE) and how many unrolls the Loop took (recurrence depth).
        # We surface both — Task 44's summarizer reads recurrence_depth from
        # checkpoint_metric events that probes emit using these fields.
        last_block = self.loop.blocks[-1].moe
        record = last_block.last_routing
        if record is None:
            routing_info = {"experts_active": [], "weights": [], "entropy": 0.0}
        else:
            routing_info = {
                "experts_active": list(record.experts_active),
                "weights": list(record.weights),
                "entropy": float(record.entropy),
            }
        halt = self.loop.last_halting_prob
        return {
            **routing_info,
            "unroll_count": int(self.loop.last_unroll_count),
            "halting_prob_mean": float(halt.mean().item()) if halt is not None else 0.0,
        }

    def expert_trace(self) -> dict:
        utilization: dict[int, float] = {}
        for block in self.loop.blocks:
            util = block.moe.utilization
            for expert_id, value in enumerate(util.tolist()):
                utilization[expert_id] = max(utilization.get(expert_id, 0.0), float(value))
        return {
            "expert_ids": sorted(utilization.keys()),
            "utilization": utilization,
            "spawned_this_step": [],
        }

    # ------------------------------------------------------------------
    # Helpers.
    # ------------------------------------------------------------------

    def _batch_to_byte_ids(self, batch: Any) -> torch.Tensor:
        if isinstance(batch, torch.Tensor):
            if batch.dtype != torch.long:
                batch = batch.long()
            return batch
        if isinstance(batch, (bytes, bytearray)):
            return torch.tensor([list(batch)], dtype=torch.long)
        if isinstance(batch, str):
            return torch.tensor([list(batch.encode("utf-8"))], dtype=torch.long)
        if isinstance(batch, list):
            if all(isinstance(item, (bytes, bytearray)) for item in batch):
                max_len = max(len(item) for item in batch)
                padded = [list(item) + [0] * (max_len - len(item)) for item in batch]
                return torch.tensor(padded, dtype=torch.long)
            if all(isinstance(item, str) for item in batch):
                encoded = [item.encode("utf-8") for item in batch]
                max_len = max(len(item) for item in encoded)
                padded = [list(item) + [0] * (max_len - len(item)) for item in encoded]
                return torch.tensor(padded, dtype=torch.long)
        raise TypeError(f"Cannot convert batch of type {type(batch)!r} to byte ids.")
