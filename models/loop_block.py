"""Loop block — attention + fine-grained MoE feed-forward.

MoE balancing follows the DeepSeek-V3 "auxiliary-loss-free" recipe: each expert
holds a learned scalar bias added to its router logit. The bias is updated each
step to push utilization toward uniform, without an auxiliary loss term.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from models.config import WaveAConfig


@dataclass
class RoutingRecord:
    """The most-recent routing decision for the SupportsRoutingTrace contract."""

    experts_active: list[int]
    weights: list[float]
    entropy: float


class Expert(nn.Module):
    def __init__(self, cfg: WaveAConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.expert_hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.expert_hidden_dim, cfg.hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FineGrainedMoE(nn.Module):
    """DeepSeek-V3-style fine-grained MoE with aux-loss-free bias balancing."""

    def __init__(self, cfg: WaveAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.experts = nn.ModuleList([Expert(cfg) for _ in range(cfg.num_experts)])
        self.router = nn.Linear(cfg.hidden_dim, cfg.num_experts)
        # The learned-but-not-gradient-updated balancing bias.
        self.register_buffer("balance_bias", torch.zeros(cfg.num_experts))
        # Rolling utilization for bias updates.
        self.register_buffer("utilization", torch.zeros(cfg.num_experts))
        # Most-recent routing record (for SupportsRoutingTrace).
        self.last_routing: RoutingRecord | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, P, H). Flatten tokens for routing.
        batch, patches, hidden = x.shape
        flat = x.reshape(-1, hidden)                                     # (T, H)
        logits = self.router(flat) + self.balance_bias.to(flat.dtype).unsqueeze(0)  # (T, E)
        weights, expert_idx = torch.topk(logits, self.cfg.top_k_experts, dim=-1)
        weights = F.softmax(weights, dim=-1)                              # (T, K)

        out = torch.zeros_like(flat)
        for k in range(self.cfg.top_k_experts):
            idx_k = expert_idx[:, k]                                       # (T,)
            w_k = weights[:, k].unsqueeze(-1)                              # (T, 1)
            for e in range(self.cfg.num_experts):
                mask = (idx_k == e)
                if mask.any():
                    out[mask] = out[mask] + w_k[mask] * self.experts[e](flat[mask])

        self._update_balance_bias(expert_idx)
        self._record_routing(weights, expert_idx)
        return out.reshape(batch, patches, hidden)

    @torch.no_grad()
    def _update_balance_bias(self, expert_idx: torch.Tensor) -> None:
        # expert_idx: (T, K). Count how often each expert was selected, push
        # the bias toward giving rarer experts more router score.
        counts = torch.bincount(expert_idx.reshape(-1), minlength=self.cfg.num_experts).float()
        counts = counts / counts.sum().clamp(min=1.0)
        self.utilization = 0.9 * self.utilization + 0.1 * counts
        target = 1.0 / self.cfg.num_experts
        # If utilization > target, reduce bias; if utilization < target, raise it.
        self.balance_bias = self.balance_bias - 0.001 * (self.utilization - target)

    @torch.no_grad()
    def _record_routing(self, weights: torch.Tensor, expert_idx: torch.Tensor) -> None:
        # Aggregate routing decision across the batch.
        active = torch.unique(expert_idx).tolist()
        # Mean weight per expert across tokens that selected it.
        weight_per_expert = {e: 0.0 for e in active}
        for k in range(self.cfg.top_k_experts):
            for e in active:
                mask = (expert_idx[:, k] == e)
                if mask.any():
                    weight_per_expert[e] = max(
                        weight_per_expert[e], float(weights[:, k][mask].mean().item())
                    )
        ordered_weights = [weight_per_expert[e] for e in active]
        ws = torch.tensor(ordered_weights).clamp(min=1e-12)
        ws = ws / ws.sum()
        entropy = float(-(ws * ws.log()).sum().item())
        self.last_routing = RoutingRecord(
            experts_active=[int(e) for e in active],
            weights=[float(w) for w in ordered_weights],
            entropy=entropy,
        )


class LoopBlock(nn.Module):
    """One block of the recurrent core: attention + fine-grained MoE."""

    def __init__(self, cfg: WaveAConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_dim, eps=cfg.layer_norm_eps)
        self.attn = nn.MultiheadAttention(
            cfg.hidden_dim, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(cfg.hidden_dim, eps=cfg.layer_norm_eps)
        self.moe = FineGrainedMoE(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.moe(self.norm2(x))
        return x
