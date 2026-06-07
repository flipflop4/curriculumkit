"""Runnable backing for ``docs/concepts/transfer-accounting.md``.

Runs the four controlled cells from the page on a small synthetic temporal
pair and prints a compact mean ± std table:

  cold                    : target only.
  cold_double             : target run twice in a row (compute-matched cold).
  scaffold                : two upstream temporal scaffolds, then target.
  scaffold_double_target  : two upstream temporal scaffolds, then target twice
                            (compute-matched scaffold).

The model is a tiny shared-trunk MLP with per-input-shape projectors and
per-node heads so it can absorb the heterogeneous schemas of the temporal
nodes without any external configuration. No dataset downloads; everything
is synthetic.

Usage::

    .venv/bin/python examples/transfer_accounting_demo.py --device cpu --seeds 2

Defaults are sized to finish in roughly two minutes on a CPU and around one
minute on a small GPU. Pass ``--seeds 5`` for tighter spreads.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import torch
import torch.nn as nn

import curriculumkit as curriculum


SCAFFOLDS = [
    "temporal.periodicity_detection.v1",
    "temporal.tempo_invariance.v1",
]
TARGET = "temporal.next_event_prediction.v1"


def stages_for(condition: str) -> list[str]:
    if condition == "cold":
        return [TARGET]
    if condition == "cold_double":
        return [TARGET, TARGET]
    if condition == "scaffold":
        return [*SCAFFOLDS, TARGET]
    if condition == "scaffold_double_target":
        return [*SCAFFOLDS, TARGET, TARGET]
    raise ValueError(f"Unknown condition: {condition}")


def module_key(text: str) -> str:
    return text.replace(".", "__").replace("-", "_")


class SharedTrunkMLP(nn.Module):
    """Per-input-shape projectors, a shared trunk, per-node heads.

    Heterogeneous schemas are handled by the projector keyed on input
    dimensionality; the shared trunk is what scaffolds and target both touch.
    """

    def __init__(self, hidden_dim: int = 96):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.projectors = nn.ModuleDict()
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.heads = nn.ModuleDict()

    def bind_stage(self, node_spec: dict) -> curriculum.StageBinding:
        node_key = module_key(node_spec["id"])
        input_dim = math.prod(node_spec["input_schema"]["shape"])
        input_key = f"dim_{input_dim}"
        num_classes = int(node_spec["target_schema"]["classes"])

        if input_key not in self.projectors:
            self.projectors[input_key] = nn.Sequential(
                nn.Linear(input_dim, self.hidden_dim),
                nn.ReLU(),
            )
        if node_key not in self.heads:
            self.heads[node_key] = nn.Linear(self.hidden_dim, num_classes)

        def prepare_batch(batch: dict, device) -> dict:
            obs = batch["observation"].to(device).float()
            return {
                "observation": obs.reshape(obs.shape[0], -1),
                "target": batch["target"].to(device).long(),
                "metadata": batch.get("metadata"),
            }

        def forward(model, batch: dict):
            features = model.projectors[input_key](batch["observation"])
            features = model.shared(features)
            return model.heads[node_key](features)

        return curriculum.StageBinding(
            module=self,
            prepare_batch=prepare_batch,
            forward=forward,
            optimizer_parameters=self.parameters,
        )


@dataclass(frozen=True)
class Cell:
    condition: str
    seed: int
    score: float


def run_one(condition: str, seed: int, *, hidden_dim: int, epochs: int, device: str) -> Cell:
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = SharedTrunkMLP(hidden_dim=hidden_dim)
    results = curriculum.run(
        stages_for(condition),
        model=model,
        max_epochs=epochs,
        batch_size=128,
        device=device,
        lr=3e-3,
        seed=seed,
        save_checkpoints=False,
        trace_dir=False,
    )
    # The target stage may appear twice (in the *_double conditions); take the
    # last evaluation on it.
    target_results = [r for r in results if r.node_id.startswith(TARGET)]
    final = target_results[-1] if target_results else results[-1]
    return Cell(condition=condition, seed=seed, score=float(final.evaluation.primary_score))


def summarise(cells: list[Cell]) -> dict[str, tuple[float, float, int]]:
    groups: dict[str, list[float]] = {}
    for cell in cells:
        groups.setdefault(cell.condition, []).append(cell.score)
    out = {}
    for condition, scores in groups.items():
        t = torch.tensor(scores, dtype=torch.float32)
        out[condition] = (float(t.mean()), float(t.std(unbiased=False)), len(scores))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--conditions",
        nargs="+",
        default=["cold", "cold_double", "scaffold", "scaffold_double_target"],
    )
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--hidden-dim", type=int, default=96)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is false")

    cells: list[Cell] = []
    for condition in args.conditions:
        for seed in range(args.seeds):
            cell = run_one(
                condition,
                seed,
                hidden_dim=args.hidden_dim,
                epochs=args.epochs,
                device=device,
            )
            cells.append(cell)
            print(f"{condition:25s} seed={seed} score={cell.score:.3f}")

    print()
    print(f"{'condition':25s} {'mean':>7s} {'std':>7s} {'n':>3s}")
    summary = summarise(cells)
    cold_pair = ("cold", "scaffold")
    matched_pair = ("cold_double", "scaffold_double_target")
    for condition in args.conditions:
        if condition not in summary:
            continue
        mean, std, n = summary[condition]
        print(f"{condition:25s} {mean:7.3f} {std:7.3f} {n:>3d}")

    def gap(label: str, a: str, b: str) -> None:
        if a in summary and b in summary:
            ma, _, _ = summary[a]
            mb, _, _ = summary[b]
            print(f"  {label:35s} {ma - mb:+.3f}")

    print()
    print("Compute-unmatched gap (the naive read):")
    gap(f"{cold_pair[0]} - {cold_pair[1]}", *cold_pair)
    print("Compute-matched gap (the honest read):")
    gap(f"{matched_pair[0]} - {matched_pair[1]}", *matched_pair)


if __name__ == "__main__":
    main()
