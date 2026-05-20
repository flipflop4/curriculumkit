```python
import curriculumkit as curriculum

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
    auto_advance=True,
    on_stage_complete=my_callback
)
```

curriculumkit is a curriculum layer for AI training. It standardizes learning-unit interfaces, progression, evaluation, callbacks, and dataset adaptation; it is not a model framework, dataset repository, or benchmark site.

!!! tip "Quick Start"
    Start with the [MNIST to Fashion-MNIST walkthrough](getting-started.md).

The [Node Registry](nodes/index.md) lists available capability nodes generated from JSON specs.
