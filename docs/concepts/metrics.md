# Metrics

Every node declares a primary evaluation metric and a threshold. The metric
name resolves through `core.evaluation.METRIC_REGISTRY`. The threshold is the
score the node must reach on the validation split for a stage to complete.

```json
"evaluation": {
  "metric": "accuracy",
  "threshold": 0.92
}
```

Metrics may accept keyword arguments via `evaluation.metric_kwargs`:

```json
"evaluation": {
  "metric": "top_k_accuracy",
  "metric_kwargs": {"k": 5},
  "threshold": 0.95
}
```

Kwargs that the metric callable does not accept are silently dropped, and a
metric whose required parameters are omitted falls back to its declared
defaults. An unknown metric name raises `CurriculumConfigError`.

## Classification and regression branching

The evaluator argmaxes multi-dimensional model outputs before passing them to
the metric — that is correct for classification, but wrong for regression.
Metrics in `REGRESSION_METRICS` (`mse`, `mae`) receive raw float predictions
instead.

```python
from core.evaluation import REGRESSION_METRICS

REGRESSION_METRICS  # frozenset({"mse", "mae"})
```

## Built-in metrics

### Classification

| Key | Returns | Kwargs |
|-----|---------|--------|
| `accuracy` | Fraction of exact matches between predicted and target class indices. | — |
| `top_k_accuracy` | Fraction of samples where the target appears in the top-k predictions. Predictions may be scalar class indices (reduces to `accuracy`) or already-ranked lists of indices. | `k` (default `5`) |
| `f1_macro` | Unweighted mean of per-class F1 scores. | — |
| `f1_micro` | F1 computed from globally aggregated TP/FP/FN. | — |
| `precision_macro` | Unweighted mean of per-class precision. | — |
| `recall_macro` | Unweighted mean of per-class recall. | — |
| `auroc` | Binary AUROC when predictions are scalar scores; one-vs-rest macro AUROC when predictions are per-class score vectors. Computed via the Mann-Whitney U statistic with mid-rank tie correction. | — |

### Regression

| Key | Returns | Kwargs |
|-----|---------|--------|
| `mse` | Mean squared error between float predictions and float targets. | — |
| `mae` | Mean absolute error between float predictions and float targets. | — |

### Segmentation (preview)

| Key | Returns | Kwargs |
|-----|---------|--------|
| `iou` | Binary intersection-over-union over flat 0/1 sequences (a flattened mask or per-sample binary labels). Returns `1.0` when both masks are entirely empty. | — |

`iou` is a placeholder for full segmentation support. A later revision will
accept per-class masks and report mean IoU.

## Registering a custom metric

User code can extend the registry via `register_metric`:

```python
import curriculumkit as curriculum

def balanced_accuracy(predictions, targets) -> float:
    ...

curriculum.register_metric("balanced_accuracy", balanced_accuracy)
```

A metric callable is `Callable(predictions, targets, **kwargs) -> float`.
`predictions` and `targets` are Python lists by the time they reach the
metric — the evaluator has already moved tensors to CPU and called
`.tolist()`. Returning a non-finite value or anything outside the expected
range will be reflected verbatim in `EvaluationResult.primary_score`.

## See also

- [Progression and thresholds](progression.md)
- [Capability nodes](nodes.md)
