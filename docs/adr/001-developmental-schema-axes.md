# ADR 001 — Two-axis Developmental Node Organization

## Context

The developmental harness branch extends curriculumkit beyond static
dataset-ordering. The synthesis in
`PLANNING/developmental_curriculum_synthesis.md` defines seven developmental
loops and a parallel knowledge-substrate axis. Without schema support,
developmental node proposals would become informal tags and contributors would
not have to state what capability a node is meant to induce, how it should
transfer, or how regressions should be probed.

## Decision

We organize developmental nodes along two orthogonal axes: `loop`
(developmental pressure) and `knowledge_domain` (content substrate). All other
developmental fields support measurement and transfer claims.

`loop` records which developmental loop the node applies pressure to:
prediction, action, memory, metacognitive control, social modeling, norm
formation, or plasticity.

`knowledge_domain` records the content body the node builds or probes:
byte-level language, symbolic math, visual world knowledge, intuitive physics,
code, audio, procedural knowledge, factual knowledge, or `none`.

The schema also accepts supporting optional fields such as `loop_step`,
`induced_capability`, `near_train`, `far_transfer`, `expected_curve`,
`shortcut_risk`, `regression_probe`, `introspection_required`, and
`node_execution_type`.

## Consequences

- Same content can be reused in different developmental roles.
- Schema validation can enforce developmental discipline in Task 38.
- Existing nodes remain valid because every new field is optional.
- A future third axis, such as embodiment level, would require an ADR
  superseding this one.

## Alternatives Considered

- Single `developmental_role` enum collapsing both axes — rejected, conflates
  content and pressure.
- Free-form tags — rejected, no validation, no enforcement.
