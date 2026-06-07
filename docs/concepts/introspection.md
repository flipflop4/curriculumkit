# Introspection Contracts

Developmental nodes can require a model to expose narrow introspection
capabilities. These contracts let the curriculum ask for confidence, surprise,
memory access, and routing traces without prescribing the model architecture.

The contracts are Python `Protocol`s. A model satisfies a protocol by providing
the method with the expected name and signature; it does not need to inherit from
a curriculumkit base class.

```python
from curriculumkit.introspection import SupportsConfidence


class ConfidenceWrapper:
    def __init__(self, model):
        self.model = model

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def predict_confidence(self, batch):
        logits = self.model(batch["observation"])
        return logits.softmax(dim=-1).max(dim=-1).values
```

The wrapper above structurally satisfies `SupportsConfidence` because it
implements `predict_confidence(batch)`.

## Capability Names

| Capability | Protocol | Method |
|------------|----------|--------|
| `predict_confidence` | `SupportsConfidence` | `predict_confidence(batch)` |
| `estimate_surprise` | `SupportsSurprise` | `estimate_surprise(observation, context=None)` |
| `read_memory` | `SupportsMemoryRead` | `read_memory(query, k=1)` |
| `write_memory` | `SupportsMemoryWrite` | `write_memory(content, provenance)` |
| `route_trace` | `SupportsRoutingTrace` | `route_trace()` |
| `expert_trace` | `SupportsExpertTrace` | `expert_trace()` |

Use `capabilities(model)` to inspect which contracts a model currently
satisfies:

```python
from curriculumkit.introspection import capabilities

print(capabilities(model))
```

## Stage Requirements

Nodes can declare `introspection_required` in their JSON spec:

```json
{
  "id": "world.containment.violation_of_expectation.v1",
  "introspection_required": ["estimate_surprise"]
}
```

At stage start, the engine compares `introspection_required` with
`capabilities(model)`. If any required capability is missing, the run raises
`MissingCapabilityError` and records the present and missing sets in the trace.
The engine does not silently substitute a default implementation because that
would make developmental traces untrustworthy.

## Metric-specific hooks

Some advanced metrics use narrower hooks without adding them to
`introspection_required`. Examples are `stream_prefix(prefix_observation)` for
early-exit scoring, `self_correction_trace()` for correction-marker scoring,
and `pre_register(commit_observation)` for pre-registration scoring. These are
metric contracts: the evaluator raises `CurriculumConfigError` if a selected
metric needs a hook the model does not provide.

## Boundaries

These contracts do not implement memory, routing, expert spawning, or world
models. They only define the method surface advanced nodes can depend on.
Concrete model architecture remains owned by the model or trainer.
