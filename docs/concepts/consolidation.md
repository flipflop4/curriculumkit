# Consolidation Callbacks

The `curriculumkit.consolidation` namespace ships five callbacks for the
three engine hooks. Each is a real, observable operation — none of them
no-op. They are designed to plug into a developmental curriculum that
revisits past stages, freezes consolidated capabilities, and prunes
unused capacity.

```python
import curriculumkit
from curriculumkit.consolidation import (
    replay_memory,
    sleep_phase,
    freeze_module,
    prune_unused,
    evaluate_routing_entropy,
)

replay = replay_memory(buffer_size=512, p_replay=0.25)
sleep = sleep_phase(epochs=2, lr_scale=0.1)

curriculumkit.run(
    [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
    ],
    model=model,
    on_epoch_end=replay,
    on_stage_complete=sleep,
)
```

## `replay_memory(buffer_size, p_replay)`

`on_epoch_end` callback. On the first call it registers a forward
pre-hook on the model that captures every input tensor flowing through
it. On each subsequent call the captured inputs are flushed: the
current model produces pseudo-label targets (argmax over the output)
and the (observation, target) pairs are reservoir-sampled into a
`_curriculum_replay_buffer` attached to the model.

With probability `p_replay` per epoch the callback samples a mini-batch
from the buffer and runs a real `Adam(lr=1e-4)` step on
`CrossEntropyLoss(student, pseudo_label)`. That step changes parameter
values — tests verify a parameter delta when `p_replay=1.0`.

A `cb.record(observation, target)` method is exposed for custom
trainers that already have ground-truth pairs.

## `sleep_phase(epochs, lr_scale)`

`on_stage_complete` callback. Deep-copies the model as a frozen
teacher, then fine-tunes the student against the teacher's softmax with
`F.kl_div(reduction="batchmean")` for `epochs` epochs at
`1e-3 * lr_scale`. Reads from the same `_curriculum_replay_buffer`
populated by `replay_memory`. Raises `CallbackError` if the buffer is
missing or empty.

## `freeze_module(pattern)`

`on_stage_complete` callback. Sets `requires_grad=False` on every named
parameter whose qualified name matches `re.search(pattern, name)`.
Raises `CallbackError` if zero parameters match. The matched names are
stored on `model._curriculum_frozen_params`.

```python
freeze_perception = freeze_module(r"backbone\..*")
```

## `prune_unused(amount, module_types)`

`on_stage_complete` callback. For each module of the given types (default
`nn.Linear`, `nn.Conv2d`) applies `torch.nn.utils.prune.l1_unstructured`
then `prune.remove` so the zeros are permanently baked into `weight`.
Tests verify the zero fraction afterwards.

## `evaluate_routing_entropy()`

`on_stage_complete` callback. Introspects the model for modules either
exposing a `routing_logits` attribute or whose class name contains
`MoE`/`Router`. Computes the mean Shannon entropy of the softmax over
those logits and stores it on `model._curriculum_routing_entropy`.
Raises `CallbackError` if no routing-bearing module is found — the
curriculum layer does not silently absorb missing model structure.

## See also

- [Callback contract](callback.md)
- [Capability nodes](nodes.md)
- [Engine](engine.md)
