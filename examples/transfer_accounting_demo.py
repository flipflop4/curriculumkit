"""Runnable backing for ``docs/concepts/transfer-accounting.md``.

Runs the four controlled cells from the page on a small synthetic pair
and prints a compact mean ± std table:

  cold                    : target only.
  cold_double             : target run twice in a row (compute-matched cold).
  scaffold                : upstream scaffold(s), then target.
  scaffold_double_target  : upstream scaffold(s), then target twice
                            (compute-matched scaffold).

Three pairs ship by default and illustrate the regimes in the docs:

  --pair temporal          : neutral transfer (cold and scaffold within 1 σ).
  --pair analogy_copycat   : warmup-class positive (scaffold_double_target beats
                             cold_double by ~+0.1, but unrelated scaffolds match
                             — see ``--ablate-content``).
  --pair analogy_scan      : content-driven positive at hd=96 (related scaffold
                             beats unrelated ones — pass ``--ablate-content``).

Add ``--ablate-content`` to also run two unrelated-modality scaffolds
(memory.delayed_recall, quantity.subitizing) at the same compute budget,
so the third confound from the docs page is checkable in one command.

The model is a tiny shared-trunk MLP with per-input-shape projectors and
per-node heads so it can absorb the heterogeneous schemas of the chosen
nodes without any external configuration. No dataset downloads; everything
is synthetic.

Usage::

    .venv/bin/python examples/transfer_accounting_demo.py --pair temporal --device cpu --seeds 2
    .venv/bin/python examples/transfer_accounting_demo.py --pair analogy_copycat --device cpu --seeds 2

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


UNRELATED_SCAFFOLDS = {
    "unrelated_memory": "memory.delayed_recall.v1",
    "unrelated_quantity": "quantity.subitizing.v1",
}

PAIRS = {
    "temporal": {
        "scaffolds": [
            "temporal.periodicity_detection.v1",
            "temporal.tempo_invariance.v1",
        ],
        "target": "temporal.next_event_prediction.v1",
        "expected_regime": "neutral",
    },
    "analogy_copycat": {
        "scaffolds": ["analogy.induction_rule_from_examples.v1"],
        "target": "analogy.copycat.v1",
        "expected_regime": "warmup-class positive",
    },
    "analogy_scan": {
        "scaffolds": ["analogy.induction_rule_from_examples.v1"],
        "target": "analogy.scan.v1",
        "expected_regime": "content-driven positive (at hd=96)",
    },
}


def stages_for(condition: str, pair: dict) -> list[str]:
    target = pair["target"]
    scaffolds = pair["scaffolds"]
    if condition == "cold":
        return [target]
    if condition == "cold_double":
        return [target, target]
    if condition == "scaffold":
        return [*scaffolds, target]
    if condition == "scaffold_double_target":
        return [*scaffolds, target, target]
    if condition in UNRELATED_SCAFFOLDS:
        # Single unrelated stage + target × 2, matching the related scaffold's
        # total compute budget.
        return [UNRELATED_SCAFFOLDS[condition], target, target]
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


def run_one(
    condition: str,
    seed: int,
    *,
    pair: dict,
    hidden_dim: int,
    epochs: int,
    device: str,
) -> Cell:
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = SharedTrunkMLP(hidden_dim=hidden_dim)
    results = curriculum.run(
        stages_for(condition, pair),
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
    target = pair["target"]
    target_results = [r for r in results if r.node_id.startswith(target)]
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
    p.add_argument("--pair", choices=list(PAIRS), default="temporal")
    p.add_argument(
        "--conditions",
        nargs="+",
        default=["cold", "cold_double", "scaffold", "scaffold_double_target"],
    )
    p.add_argument(
        "--ablate-content",
        action="store_true",
        help=(
            "Also run unrelated-modality scaffolds (memory.delayed_recall, "
            "quantity.subitizing) at the same compute budget so the related "
            "scaffold can be compared against generic-warmup controls."
        ),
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

    pair = PAIRS[args.pair]
    conditions = list(args.conditions)
    if args.ablate_content:
        for extra in UNRELATED_SCAFFOLDS:
            if extra not in conditions:
                conditions.append(extra)
    print(
        f"pair={args.pair} (expected regime: {pair['expected_regime']}) "
        f"target={pair['target']} scaffolds={pair['scaffolds']}"
    )
    if args.ablate_content:
        print(f"content ablation against: {UNRELATED_SCAFFOLDS}")
    cells: list[Cell] = []
    for condition in conditions:
        for seed in range(args.seeds):
            cell = run_one(
                condition,
                seed,
                pair=pair,
                hidden_dim=args.hidden_dim,
                epochs=args.epochs,
                device=device,
            )
            cells.append(cell)
            print(f"{condition:25s} seed={seed} score={cell.score:.3f}")

    print()
    print(f"{'condition':25s} {'mean':>7s} {'std':>7s} {'n':>3s}")
    summary = summarise(cells)
    for condition in conditions:
        if condition not in summary:
            continue
        mean, std, n = summary[condition]
        print(f"{condition:25s} {mean:7.3f} {std:7.3f} {n:>3d}")

    def signed_gap(label: str, cold_key: str, scaffold_key: str) -> float | None:
        if cold_key not in summary or scaffold_key not in summary:
            return None
        cold_mean, _, _ = summary[cold_key]
        scaffold_mean, _, _ = summary[scaffold_key]
        delta = scaffold_mean - cold_mean
        verdict = (
            "positive transfer"
            if delta > 0.01
            else "negative (scaffold cost)" if delta < -0.01
            else "neutral"
        )
        print(f"  {label:38s} {delta:+.3f}  -> {verdict}")
        return delta

    print()
    print("Naive read (no compute control):")
    signed_gap("scaffold - cold", "cold", "scaffold")
    print("Honest read (compute-matched):")
    signed_gap(
        "scaffold_double_target - cold_double",
        "cold_double",
        "scaffold_double_target",
    )
    if args.ablate_content:
        print("Content check (related vs unrelated, both at matched compute):")
        for unrelated in UNRELATED_SCAFFOLDS:
            if unrelated not in summary:
                continue
            signed_gap(
                f"scaffold_double_target - {unrelated}",
                unrelated,
                "scaffold_double_target",
            )


if __name__ == "__main__":
    main()
