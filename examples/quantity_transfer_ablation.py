"""Small transfer-ablation example using optional learner components.

The example compares a cold target run against scaffolded quantity curricula
for ``quantity.ordinal_vs_cardinal.v1``. It is intentionally small: the goal is
to demonstrate curriculumkit stage binding, reusable learner components, and
transfer deltas, not to claim benchmark quality.

Run from the repo root:

    .venv/bin/python examples/quantity_transfer_ablation.py --device cpu --seeds 2 --epochs 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import curriculumkit as curriculum  # noqa: E402
from components import DenseSharedTrunk, RoutedMoEStageModel  # noqa: E402
from components.transfer import (  # noqa: E402
    TransferRow,
    summarize_transfer,
    transfer_delta,
)


TARGET = "quantity.ordinal_vs_cardinal.v1"
MODE_SCAFFOLD = "quantity.mode_context_routing.v1"
NEAR_SCAFFOLD = [
    "quantity.subitizing.v1",
    "quantity.estimate_count.v1",
    "quantity.compare_counts.v1",
]


def stages_for(condition: str) -> list[str]:
    if condition == "cold":
        return [TARGET]
    if condition == "near":
        return [*NEAR_SCAFFOLD, TARGET]
    if condition == "mode_broad":
        return [
            *NEAR_SCAFFOLD,
            "quantity.proportion.v1",
            "quantity.magnitude_estimation.v1",
            MODE_SCAFFOLD,
            TARGET,
        ]
    raise ValueError(f"Unknown condition: {condition}")


def build_model(name: str):
    if name == "dense":
        return DenseSharedTrunk(hidden_dim=96)
    if name == "routed_moe":
        return RoutedMoEStageModel(
            hidden_dim=96,
            num_experts=4,
            top_k=2,
            num_shared_experts=1,
            balance_coef=0.01,
        )
    raise ValueError(f"Unknown model: {name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["dense", "routed_moe"], default="routed_moe")
    parser.add_argument("--conditions", nargs="+", default=["cold", "near", "mode_broad"])
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/curriculumkit-quantity-transfer-ablation.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is false")

    rows: list[TransferRow] = []
    router_stats = []
    for condition in args.conditions:
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            model = build_model(args.model)
            results = curriculum.run(
                stages_for(condition),
                model=model,
                max_epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
                seed=seed,
                save_checkpoints=False,
                trace_dir=False,
                checkpoint_dir=Path("/tmp/curriculumkit-quantity-transfer"),
            )
            final = results[-1]
            rows.append(
                TransferRow(
                    condition=condition,
                    seed=seed,
                    score=float(final.evaluation.primary_score),
                    metric=final.evaluation.primary_metric,
                    threshold_met=bool(final.evaluation.threshold_met),
                )
            )
            stats_fn = getattr(model, "aggregate_router_stats", None)
            if callable(stats_fn):
                stats = stats_fn()
                router_stats.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "entropy": stats.entropy,
                        "max_share": stats.max_share,
                        "total_hits": stats.total_hits,
                    }
                )
            print(
                f"{args.model:10s} {condition:10s} seed={seed} "
                f"{final.evaluation.primary_metric}={final.evaluation.primary_score:.3f}"
            )

    summary = summarize_transfer(rows)
    payload = {
        "model": args.model,
        "target": TARGET,
        "summary": summary,
        "deltas_vs_cold": {
            condition: transfer_delta(summary, condition)
            for condition in summary
            if condition != "cold"
        },
        "router_stats": router_stats,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
