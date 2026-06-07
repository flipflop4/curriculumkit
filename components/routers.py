from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class RouterStats:
    """Utilization summary for a top-k router."""

    entropy: float
    max_share: float
    shares: list[float]
    total_hits: int


def expert_mlp(hidden_dim: int, expert_dim: int | None = None) -> nn.Sequential:
    width = hidden_dim if expert_dim is None else expert_dim
    return nn.Sequential(
        nn.Linear(hidden_dim, width),
        nn.ReLU(),
        nn.Linear(width, hidden_dim),
        nn.ReLU(),
    )


class TopKRouter(nn.Module):
    """OpenMythos-style top-k router with optional shared experts.

    The router computes ``softmax(router(x) + router_bias)``, selects the top-k
    routed experts per sample, and adds the mean output of always-on shared
    experts. It tracks top-k slot utilization so experiments can distinguish
    useful routing from expert collapse.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_experts: int = 4,
        top_k: int = 2,
        num_shared_experts: int = 1,
        expert_dim: int | None = None,
        balance_coef: float = 0.01,
    ):
        super().__init__()
        if num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        if top_k < 1 or top_k > num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        if num_shared_experts < 0:
            raise ValueError("num_shared_experts must be >= 0")
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.balance_coef = balance_coef
        self.router = nn.Linear(hidden_dim, num_experts)
        self.router_bias = nn.Parameter(torch.zeros(num_experts))
        self.routed_experts = nn.ModuleList(
            [expert_mlp(hidden_dim, expert_dim) for _ in range(num_experts)]
        )
        self.shared_experts = nn.ModuleList(
            [expert_mlp(hidden_dim, expert_dim) for _ in range(num_shared_experts)]
        )
        self._last_scores: torch.Tensor | None = None
        self.register_buffer("_hits", torch.zeros(num_experts, dtype=torch.long))
        self._total_hits = 0

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits = self.router(features) + self.router_bias
        scores = F.softmax(logits, dim=-1)
        self._last_scores = scores
        top_weights, top_idx = torch.topk(scores, k=self.top_k, dim=-1)
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)

        with torch.no_grad():
            counts = torch.bincount(
                top_idx.reshape(-1).detach().cpu(),
                minlength=self.num_experts,
            ).to(self._hits.device)
            self._hits += counts
            self._total_hits += int(top_idx.numel())

        expert_outputs = torch.stack(
            [expert(features) for expert in self.routed_experts],
            dim=1,
        )
        selected = torch.gather(
            expert_outputs,
            dim=1,
            index=top_idx.unsqueeze(-1).expand(-1, -1, self.hidden_dim),
        )
        routed = (selected * top_weights.unsqueeze(-1)).sum(dim=1)
        if self.shared_experts:
            shared = torch.stack(
                [expert(features) for expert in self.shared_experts],
                dim=0,
            ).mean(dim=0)
            routed = routed + shared
        return routed

    def balance_loss(self) -> torch.Tensor:
        if self._last_scores is None:
            return torch.zeros((), device=self.router_bias.device)
        mean_scores = self._last_scores.mean(dim=0)
        uniform = torch.full_like(mean_scores, 1.0 / self.num_experts)
        return self.balance_coef * F.mse_loss(mean_scores, uniform)

    def reset_stats(self) -> None:
        self._hits.zero_()
        self._total_hits = 0

    def stats(self) -> RouterStats:
        if self._total_hits <= 0:
            return RouterStats(
                entropy=0.0,
                max_share=0.0,
                shares=[0.0 for _ in range(self.num_experts)],
                total_hits=0,
            )
        shares = self._hits.float() / float(self._total_hits)
        nz = shares[shares > 0]
        entropy = float((-(nz * nz.log()).sum() / math.log(self.num_experts)).item())
        return RouterStats(
            entropy=entropy,
            max_share=float(shares.max().item()),
            shares=[float(item) for item in shares.tolist()],
            total_hits=self._total_hits,
        )
