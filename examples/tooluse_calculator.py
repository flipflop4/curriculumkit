"""Worked example: run a single curriculum stage on the calculator tool node.

Trains a tiny embedding + GRU classifier to predict the answer token for a
random arithmetic prompt. The whole script stays on CPU and runs in a
handful of seconds — useful for sanity-checking a tool-use stage end-to-end.
"""
from __future__ import annotations

import torch
import torch.nn as nn

import curriculumkit
from adapters.tooluse_adapter import (
    CalculatorToolAdapter,
    TOOLUSE_VOCAB_SIZE,
)


class TinyCalculatorAgent(nn.Module):
    def __init__(self, num_classes: int = CalculatorToolAdapter.NUM_CLASSES):
        super().__init__()
        self.embed = nn.Embedding(TOOLUSE_VOCAB_SIZE, 32)
        self.gru = nn.GRU(input_size=32, hidden_size=64, batch_first=True)
        self.head = nn.Linear(64, num_classes)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        emb = self.embed(observation)
        _, hidden = self.gru(emb)
        return self.head(hidden.squeeze(0))


def main() -> None:
    model = TinyCalculatorAgent()
    results = curriculumkit.run(
        ["tooluse.calculator.v1"],
        model=model,
        max_epochs=3,
        batch_size=16,
        device="cpu",
        save_checkpoints=False,
        trace_dir=False,
    )
    final = results[-1]
    print(
        f"calculator stage done — primary_score={final.evaluation.primary_score:.3f} "
        f"epochs_run={final.epochs_run}"
    )


if __name__ == "__main__":
    main()
