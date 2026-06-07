# Learner Components

Curriculumkit is not a model framework, but examples need small learners that
exercise the curriculum layer. The `components` package provides optional
PyTorch baselines for stage-bound curricula.

These components are deliberately outside `core/`. They are reusable example
building blocks, not engine policy.

## Stage-bound models

All stage-bound models expose `bind_stage(node_spec)` and return a
`curriculumkit.StageBinding`. That lets one model object adapt to each node's
input shape and target space while the engine stays model-agnostic.

Available models:

| Component | Purpose |
|-----------|---------|
| `DenseSharedTrunk` | Shared projector/trunk with per-node heads. Useful as a positive or negative transfer baseline. |
| `PrivateStageColumns` | Separate encoder/head per node. Useful as a no-sharing control. |
| `ProgressiveColumns` | Frozen previous node columns with trainable lateral links into compatible later nodes. |
| `RoutedMoEStageModel` | Per-node top-k routers over shared experts, plus router utilization diagnostics. |

Example:

```python
import curriculumkit as curriculum
from components import RoutedMoEStageModel

model = RoutedMoEStageModel(hidden_dim=96, num_experts=4, top_k=2)

results = curriculum.run(
    [
        "quantity.mode_context_routing.v1",
        "quantity.ordinal_vs_cardinal.v1",
    ],
    model=model,
    max_epochs=4,
    save_checkpoints=False,
)
```

## Routers

`TopKRouter` is an OpenMythos-style routed feed-forward block:

- `router(features) + router_bias`
- softmax over experts
- top-k expert selection
- optional always-on shared experts
- small load-balancing loss
- utilization stats

Use `aggregate_router_stats()` on `RoutedMoEStageModel` after a run to inspect
whether routing collapsed:

```python
stats = model.aggregate_router_stats()
print(stats.entropy, stats.max_share, stats.total_hits)
```

`entropy` is normalized to `[0, 1]`. Higher values mean top-k slots were spread
more evenly across experts. `max_share` is the largest expert share.

## Transfer utilities

The `components.transfer` helpers summarize seed sweeps:

```python
from components.transfer import TransferRow, summarize_transfer, transfer_delta

rows = [
    TransferRow(condition="cold", seed=0, score=0.46),
    TransferRow(condition="near", seed=0, score=0.30),
]
summary = summarize_transfer(rows)
print(transfer_delta(summary, "near"))
```

## Example

See `examples/quantity_transfer_ablation.py` for a compact transfer ablation
that compares cold training against scaffolded curricula on
`quantity.ordinal_vs_cardinal.v1`.

```bash
.venv/bin/python examples/quantity_transfer_ablation.py --device cpu --seeds 2 --epochs 2
```

This example is a probe, not a benchmark. Its purpose is to show how curriculum
order, stage binding, and learner architecture can interact.
