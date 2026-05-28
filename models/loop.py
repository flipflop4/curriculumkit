"""Loop — 6-block recurrent core with ACT-style halting head.

The halting head produces a per-patch probability of stopping; cumulative
probabilities exceeding the halting threshold cause the unroll to stop early.
The halting confidence is exposed via SupportsConfidence.

The per-step latent drift `||h_t - h_{t-1}||` is the surprise signal exposed
via SupportsSurprise.
"""

from __future__ import annotations

import torch
from torch import nn

from models.config import WaveAConfig
from models.loop_block import LoopBlock


class RecurrentLoop(nn.Module):
    def __init__(self, cfg: WaveAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList([LoopBlock(cfg) for _ in range(cfg.loop_blocks)])
        # ACT-style halting + abstain head.
        self.halting_head = nn.Linear(cfg.hidden_dim, 1)
        self.abstain_head = nn.Linear(cfg.hidden_dim, 1)

        # Most-recent forward-pass state, read by the model's introspection methods.
        self.last_unroll_count: int = 0
        self.last_halting_prob: torch.Tensor | None = None
        self.last_abstain_prob: torch.Tensor | None = None
        self.last_latent_drift: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        unrolls: int | None = None,
        early_halt: bool = False,
    ) -> torch.Tensor:
        unrolls = unrolls if unrolls is not None else self.cfg.train_unrolls
        unrolls = max(1, min(unrolls, self.cfg.max_unrolls))

        prev_h = x
        cumulative_halt = torch.zeros(x.shape[0], x.shape[1], device=x.device)
        for step in range(unrolls):
            h = prev_h
            for block in self.blocks:
                h = block(h)

            # Latent drift = patch-wise distance from previous step.
            drift = (h - prev_h).norm(dim=-1)                  # (B, P)
            self.last_latent_drift = drift.detach()

            halt_logit = self.halting_head(h).squeeze(-1)      # (B, P)
            halt_prob = torch.sigmoid(halt_logit)
            cumulative_halt = cumulative_halt + halt_prob
            self.last_halting_prob = halt_prob.detach()
            abstain_logit = self.abstain_head(h).squeeze(-1)   # (B, P)
            self.last_abstain_prob = torch.sigmoid(abstain_logit).detach()

            prev_h = h
            self.last_unroll_count = step + 1
            if early_halt and (cumulative_halt > self.cfg.halting_threshold).all():
                break

        return prev_h

    def confidence(self) -> torch.Tensor:
        """Per-batch confidence from the most recent forward pass.

        Combines the halting probability with an abstain head. The halting
        head says "we are done"; the abstain head says "we should not commit
        to an answer." High abstain probability reduces confidence even when
        halting probability is high.
        """

        if self.last_halting_prob is None or self.last_abstain_prob is None:
            raise RuntimeError("Loop has not run yet; cannot report confidence.")
        halt = self.last_halting_prob.mean(dim=-1)
        abstain = self.last_abstain_prob.mean(dim=-1)
        return (halt * (1.0 - abstain)).clamp(0.0, 1.0)
