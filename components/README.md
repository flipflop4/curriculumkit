# Learner components

This package contains optional PyTorch learner components used by examples and
research probes. They are not part of the curriculum engine.

Use them when you want quick baselines for stage-bound curricula:

- `DenseSharedTrunk`: shared representation baseline.
- `PrivateStageColumns`: no-sharing control for transfer experiments.
- `ProgressiveColumns`: frozen previous columns with lateral links.
- `RoutedMoEStageModel`: top-k routed expert model with utilization stats.
- `TopKRouter`: OpenMythos-style router block with router bias, shared experts,
  load-balancing loss, and expert-hit diagnostics.

The components use `bind_stage(node_spec)` and therefore remain owned by user
code. Curriculumkit still owns only the curriculum layer: node loading,
adapters, stage scheduling, evaluation, trace logging, and state management.
