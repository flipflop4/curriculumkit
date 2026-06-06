```python
import curriculum

def my_callback(model, stage, metrics):
    if stage == "vision.handwriting.fashion":
        model.add_expert_head()
        model.prune(threshold=0.01)
    return model

curriculum.run(
    [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
        "vision.classification.cifar10",
        curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")
    ],
    model=my_model,
    train_ratio=0.8,
    progression_threshold=0.92,
    max_epochs=50,
    on_stage_complete=my_callback
)
```

[![CI](https://github.com/flipflop4/curriculumkit/actions/workflows/ci.yml/badge.svg)](https://github.com/flipflop4/curriculumkit/actions/workflows/ci.yml)
[![Docs](https://github.com/flipflop4/curriculumkit/actions/workflows/docs.yml/badge.svg)](https://flipflop4.github.io/curriculumkit/)

Curriculumkit is a curriculum layer for AI training: it defines standardized learning interfaces and progression across capability nodes, not a framework, dataset repository, or benchmark suite.

- [Getting Started](docs/getting-started.md)
- [Node Registry](docs/nodes/index.md)
- [Contributing](CONTRIBUTING.md)
- [Agent Orientation](AGENTS.md)

## Local proof of concept

Run a no-download, multi-node proof across symbolic reasoning, working memory,
and sandboxed tool use:

```bash
.venv/bin/python examples/local_multimodal_poc.py --device cpu
```

For the heavier Wave A byte-world-model research path, start with
`PLANNING/wave_a_phase2_plan_review.md` and `TASKS/48-phase2-training-run.md`.
