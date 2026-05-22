# Curriculum Phases

The `phase` field on a capability node places it on a coarse
developmental ladder borrowed from the planning doc
(`PLANNING/curriculum_kit_enhancements.md`). The engine treats `phase`
as advisory metadata today; the value exists so contributors can
compose phase-coherent progressions and so future scheduling features
can act on it.

## The six phases

| Phase | Theme | Example nodes |
|-------|-------|----------------|
| 1 | Perceptual foundations | `vision.handwriting.mnist`, `audio.classification.speechcommands.v2` |
| 2 | Cross-modal alignment | `multimodal.caption.flickr30k.v1`, `multimodal.av_sync.ucf101.v1` |
| 3 | Action and agency | `agent.gym.cartpole.v1`, `tooluse.calculator.v1`, `tooluse.shell.v1`, `tooluse.http.v1` |
| 4 | Symbolic abstraction | `cognitive.arithmetic.basic`, `cognitive.logic.boolean`, `text.classification.imdb` |
| 5 | Memory and persistence | `memory.nback.v1`, `memory.delayed_recall.v1` |
| 6 | Adaptive expansion | `structural.novelty.cifar10_holdout.v1`, `meta.fewshot.omniglot.v1` |

## Example phased run

```python
import curriculumkit

stages = [
    # Phase 1
    "vision.handwriting.mnist",
    "vision.handwriting.fashion",
    # Phase 4 (synthetic, no downloads)
    "cognitive.arithmetic.basic",
    # Phase 5
    "memory.nback.v1",
    # Phase 6 — spiral revisitation of phase 1
    curriculumkit.spiral(
        "vision.handwriting.mnist",
        "memory.nback.v1",
        period=1,
        revisits=1,
    ),
]
curriculumkit.run(stages, model=my_model)
```

## Spirals and interleaving

A linear list of stages is the default. Two structured primitives
extend it:

- `curriculumkit.interleave(*stages, cycles=N)` — cycles through the
  arguments N times. Useful as a structural-stress sequence that biases
  toward forgetting-resistance.
- `curriculumkit.spiral(*stages, period=P, revisits=R)` — emits the
  group, then repeats it R times. Useful for consolidation cycles.

Both flatten to the same linear sequence the engine consumes, so
`mix`/`run`/checkpointing/trace work unchanged.

## See also

- [Progression](progression.md)
- [Capability nodes](nodes.md)
- [Consolidation callbacks](consolidation.md)
