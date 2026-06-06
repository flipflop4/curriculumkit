# ADR 004 — Model Supplier Signature

## Context

Future cohort curricula need a way to create more than one model instance
without changing the public `curriculumkit.run()` API later. The current engine
still trains one model at a time, but accepting a model factory now keeps the
signature open for `environment` and `cohort` execution types.

Resume flows also benefit from factories: callers can pass the constructor and
let the engine instantiate the model before loading the saved checkpoint.

## Decision

`model=` accepts either a model instance or a callable factory. Model instances
keep existing behaviour. Callable factories are invoked lazily at the first stage
that needs a model, and the returned instance is reused for all stages in the
current single-model engine.

The factory contract is intentionally simple: `Callable[[], model]`. It is not
a config object and it does not receive stage metadata in Wave 0.

## Consequences

- Existing `model=my_model` usage is unchanged.
- Future cohort execution can call the same supplier multiple times without a
  public API break.
- Resume can construct a fresh model before loading checkpoint weights.
- Factory failures surface as stage-context errors because instantiation occurs
  at stage start.

## Alternatives Considered

- Config object for model construction — rejected because curriculumkit should
  not own model architecture configuration.
- Eager factory invocation at run setup — rejected because a fully resumed run
  may not need a model at all.
- Changing callback signatures in this task — rejected. Callback state support
  landed with `TrainingState`; cohort-specific callback shapes wait for the
  cohort execution task.
