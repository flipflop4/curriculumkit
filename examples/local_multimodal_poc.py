"""No-download local proof of concept across several node modalities.

This trains one small routed PyTorch model through six shipped curriculum
nodes spanning six families:

  1. symbolic.logic.boolean
  2. memory.nback.v1
  3. tooluse.shell.v1
  4. quantity.compare_counts.v1
  5. temporal.periodicity_detection.v1
  6. analogy.copycat.v1

The point is not benchmark quality. It is a fast sanity check that the engine
can carry one model through heterogeneous curriculum stages without downloading
datasets or requiring optional dependencies.

Run from the repo root:

    .venv/bin/python examples/local_multimodal_poc.py --device cpu
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn

import curriculumkit as curriculum
from adapters.tooluse_adapter import TOOLUSE_VOCAB_SIZE


Route = Literal[
    "symbolic_logic",
    "memory_nback",
    "tooluse_shell",
    "quantity_compare",
    "temporal_periodicity",
    "analogy_copycat",
]


class RoutedProofModel(nn.Module):
    """Tiny multi-head model routed by observation contract.

    The curriculum engine intentionally keeps the model under user ownership.
    This example therefore uses a model that knows how to consume the input
    shapes used by the chosen nodes and keeps separate heads where the target
    spaces differ.

    Routing is by the per-sample observation shape (the leading batch
    dimension is stripped first). The shapes were chosen so they do not
    collide across families; in particular ``memory.nback.v1`` (``[6, 8]``)
    and ``analogy.copycat.v1`` (``[3, 16]``) both flatten to 48 elements, so
    we cannot route by flat dimension alone.
    """

    SHAPE_ROUTES: dict[tuple[int, ...], Route] = {
        (7,): "symbolic_logic",
        (6, 8): "memory_nback",
        (2, 16): "quantity_compare",
        (64,): "temporal_periodicity",
        (3, 16): "analogy_copycat",
    }

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.logic_projector = nn.Sequential(
            nn.Linear(7, hidden_dim),
            nn.ReLU(),
        )
        self.nback_projector = nn.Sequential(
            nn.Linear(6 * 8, hidden_dim),
            nn.ReLU(),
        )
        self.quantity_projector = nn.Sequential(
            nn.Linear(2 * 16, hidden_dim),
            nn.ReLU(),
        )
        self.temporal_projector = nn.Sequential(
            nn.Linear(64, hidden_dim),
            nn.ReLU(),
        )
        self.analogy_projector = nn.Sequential(
            nn.Linear(3 * 16, hidden_dim),
            nn.ReLU(),
        )
        self.tool_embedding = nn.Embedding(TOOLUSE_VOCAB_SIZE, 32)
        self.tool_encoder = nn.GRU(
            input_size=32,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.heads = nn.ModuleDict(
            {
                "symbolic_logic": nn.Linear(hidden_dim, 2),
                "memory_nback": nn.Linear(hidden_dim, 2),
                "tooluse_shell": nn.Linear(hidden_dim, 20),
                "quantity_compare": nn.Linear(hidden_dim, 3),
                "temporal_periodicity": nn.Linear(hidden_dim, 5),
                "analogy_copycat": nn.Linear(hidden_dim, 16),
            }
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        route = self._route(observation)
        if route == "tooluse_shell":
            embedded = self.tool_embedding(observation.long())
            _, hidden = self.tool_encoder(embedded)
            features = hidden.squeeze(0)
        else:
            flat = observation.float().reshape(observation.shape[0], -1)
            if route == "symbolic_logic":
                features = self.logic_projector(flat)
            elif route == "memory_nback":
                features = self.nback_projector(flat)
            elif route == "quantity_compare":
                features = self.quantity_projector(flat)
            elif route == "temporal_periodicity":
                features = self.temporal_projector(flat)
            elif route == "analogy_copycat":
                features = self.analogy_projector(flat)
            else:
                raise ValueError(f"Unhandled non-tool route: {route}")
        return self.heads[route](self.shared(features))

    @classmethod
    def _route(cls, observation: torch.Tensor) -> Route:
        if observation.dtype in {
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        }:
            return "tooluse_shell"
        sample_shape = tuple(observation.shape[1:])
        route = cls.SHAPE_ROUTES.get(sample_shape)
        if route is None:
            raise ValueError(f"Unsupported observation shape: {tuple(observation.shape)}")
        return route


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--lr", type=float, default=6e-3)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("/tmp/curriculumkit-local-poc"),
        help="Where curriculumkit should write its small TrainingState file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is false")

    model = RoutedProofModel()
    results = curriculum.run(
        [
            "symbolic.logic.boolean",
            "memory.nback.v1",
            "tooluse.shell.v1",
            "quantity.compare_counts.v1",
            "temporal.periodicity_detection.v1",
            "analogy.copycat.v1",
        ],
        model=model,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        lr=args.lr,
        save_checkpoints=False,
        checkpoint_dir=args.checkpoint_dir,
        trace_dir=False,
        seed=7,
    )

    print("\n--- Local multi-node proof complete ---")
    for result in results:
        print(
            f"{result.node_id:40s} "
            f"{result.evaluation.primary_metric}={result.evaluation.primary_score:.3f} "
            f"threshold_met={result.evaluation.threshold_met} "
            f"epochs={result.epochs_run}"
        )


if __name__ == "__main__":
    main()
