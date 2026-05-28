# Architecture Decision Records

| ADR | Status | Summary |
|-----|--------|---------|
| [001: Two-axis Developmental Node Organization](001-developmental-schema-axes.md) | Accepted | Developmental nodes are organized by `loop` and `knowledge_domain`, with supporting fields for transfer, curves, shortcuts, and regressions. |
| [002: Model Introspection Contracts](002-introspection-contracts.md) | Accepted | Runtime-checkable protocols expose confidence, surprise, memory, routing, and expert traces without choosing a model architecture. |
| [003: Persistent Training State](003-persistent-training-state.md) | Accepted | Runs can persist a versioned `TrainingState` sidecar across stages and resumes. |
| [004: Model Supplier Signature](004-model-supplier-signature.md) | Accepted | `curriculumkit.run()` accepts either a model instance or a callable model factory. |
| [005: Execution Type Dispatch](005-execution-type-dispatch.md) | Accepted | `node_execution_type` reserves dataset, generator, environment, and cohort paths, with Wave 0 stubs for environment and cohort. |
| [006: Developmental Trace Events](006-developmental-trace-events.md) | Accepted | Developmental evidence is written as append-only JSONL rows with stable event types. |
| [007: Wave A Base Model Architecture](007-wave-a-model-architecture.md) | Accepted | The Wave A model is a five-component synthesis: BLT byte I/O + recurrent-depth Loop + fine-grained MoE + Mamba-2 stripe + Titans MAG memory. |
