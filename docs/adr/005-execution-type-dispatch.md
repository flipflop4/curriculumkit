# ADR 005: Execution Type Dispatch

## Status

Accepted.

## Context

Developmental curricula need more execution shapes than static supervised
datasets. Interactive environments and multi-agent cohorts will need different
runtime contracts, but existing nodes and adapters should keep working without
API churn.

## Decision

Use one optional node field, `node_execution_type`, to select the execution
path. The allowed values are `dataset`, `generator`, `environment`, and
`cohort`; missing values mean `dataset`.

`dataset` and `generator` keep using the current adapter-backed dataloader path.
`environment` and `cohort` are registered behind sentinel adapters during Wave
0 and raise `NodeExecutionTypeNotImplementedError` before model instantiation
or dataloader construction.

Cohort nodes must declare `requires_model_factory: true`, and the engine rejects
cohort execution unless `model` is a callable supplier. This keeps the Task 35
factory contract visible at the node boundary.

## Consequences

The node schema has a stable dispatch axis before real environment or cohort
execution exists. Experimental nodes fail with an intentional roadmap error
instead of accidentally falling through to dataset training or surfacing a
generic registry failure.

The tradeoff is that Wave 0 still has no environment or cohort runtime. Future
tasks must add concrete executors, trace semantics, metrics, cleanup behaviour,
and docs before these execution types can run.
