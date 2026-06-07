from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from time import perf_counter
from typing import Callable

from core.exceptions import CurriculumConfigError
from core.stage_binding import (
    StageBinding,
    binding_module,
    forward_bound,
    prepare_bound_batch,
    predict_bound,
)


REGRESSION_METRICS = frozenset({"mse", "mae"})
"""Metrics that consume raw model outputs without an argmax over class logits."""


@dataclass
class EvaluationResult:
    node_id: str
    node_version: str
    split: str
    primary_metric: str
    primary_score: float
    threshold: float
    threshold_met: bool
    competencies: dict[str, float]
    raw_predictions: list | None
    num_samples: int
    evaluation_seconds: float


# ---------------------------------------------------------------------------
# Metric implementations
# ---------------------------------------------------------------------------


def _compute_accuracy(predictions, targets) -> float:
    if len(targets) == 0:
        return 0.0
    correct = sum(int(pred == target) for pred, target in zip(predictions, targets))
    return correct / len(targets)


def _compute_top_k_accuracy(predictions, targets, k: int = 5) -> float:
    """Top-k accuracy.

    ``predictions`` must be a sequence of either:
      - class indices (treated as the model's top-1 guess), or
      - sequences of class indices already ranked best-first (length >= k).

    A prediction is "correct" if the target appears in the top ``k`` entries.
    When predictions are scalar class indices, this reduces to ``accuracy``.
    """
    if len(targets) == 0:
        return 0.0
    correct = 0
    for pred, target in zip(predictions, targets):
        if isinstance(pred, (list, tuple)):
            top = list(pred)[:k]
            if target in top:
                correct += 1
        else:
            if k >= 1 and pred == target:
                correct += 1
    return correct / len(targets)


def _confusion_counts(predictions, targets) -> tuple[dict, set]:
    """Per-class true-positive / false-positive / false-negative counts."""
    classes = set()
    tp: dict = {}
    fp: dict = {}
    fn: dict = {}
    for pred, target in zip(predictions, targets):
        classes.add(pred)
        classes.add(target)
        if pred == target:
            tp[target] = tp.get(target, 0) + 1
        else:
            fp[pred] = fp.get(pred, 0) + 1
            fn[target] = fn.get(target, 0) + 1
    return {"tp": tp, "fp": fp, "fn": fn}, classes


def _precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def _compute_precision_macro(predictions, targets) -> float:
    if len(targets) == 0:
        return 0.0
    counts, classes = _confusion_counts(predictions, targets)
    if not classes:
        return 0.0
    total = 0.0
    for cls in classes:
        p, _, _ = _precision_recall_f1(
            counts["tp"].get(cls, 0),
            counts["fp"].get(cls, 0),
            counts["fn"].get(cls, 0),
        )
        total += p
    return total / len(classes)


def _compute_recall_macro(predictions, targets) -> float:
    if len(targets) == 0:
        return 0.0
    counts, classes = _confusion_counts(predictions, targets)
    if not classes:
        return 0.0
    total = 0.0
    for cls in classes:
        _, r, _ = _precision_recall_f1(
            counts["tp"].get(cls, 0),
            counts["fp"].get(cls, 0),
            counts["fn"].get(cls, 0),
        )
        total += r
    return total / len(classes)


def _compute_f1_macro(predictions, targets) -> float:
    if len(targets) == 0:
        return 0.0
    counts, classes = _confusion_counts(predictions, targets)
    if not classes:
        return 0.0
    total = 0.0
    for cls in classes:
        _, _, f1 = _precision_recall_f1(
            counts["tp"].get(cls, 0),
            counts["fp"].get(cls, 0),
            counts["fn"].get(cls, 0),
        )
        total += f1
    return total / len(classes)


def _compute_f1_micro(predictions, targets) -> float:
    if len(targets) == 0:
        return 0.0
    counts, _ = _confusion_counts(predictions, targets)
    tp = sum(counts["tp"].values())
    fp = sum(counts["fp"].values())
    fn = sum(counts["fn"].values())
    _, _, f1 = _precision_recall_f1(tp, fp, fn)
    return f1


def _compute_mse(predictions, targets) -> float:
    if len(targets) == 0:
        return 0.0
    total = 0.0
    n = 0
    for pred, target in zip(predictions, targets):
        diff = float(pred) - float(target)
        total += diff * diff
        n += 1
    return total / n


def _compute_mae(predictions, targets) -> float:
    if len(targets) == 0:
        return 0.0
    total = 0.0
    n = 0
    for pred, target in zip(predictions, targets):
        total += abs(float(pred) - float(target))
        n += 1
    return total / n


def _binary_auroc(scores: list, targets: list) -> float:
    """Area under the ROC curve for a binary problem.

    ``scores`` are real-valued (higher = more likely positive class).
    ``targets`` are 0/1. Implemented as the Mann-Whitney U statistic
    with mid-rank correction for ties.
    """
    pos = [s for s, t in zip(scores, targets) if t == 1]
    neg = [s for s, t in zip(scores, targets) if t == 0]
    if not pos or not neg:
        return 0.0

    # Assign ranks (average ranks for ties) to all combined scores.
    combined = sorted(
        [(float(s), 1) for s in pos] + [(float(s), 0) for s in neg],
        key=lambda x: x[0],
    )
    ranks: list[float] = [0.0] * len(combined)
    i = 0
    while i < len(combined):
        j = i
        while j + 1 < len(combined) and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # ranks are 1-indexed
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1

    rank_sum_pos = sum(r for r, (_, lbl) in zip(ranks, combined) if lbl == 1)
    n_pos = len(pos)
    n_neg = len(neg)
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def _compute_auroc(predictions, targets) -> float:
    """AUROC. Binary when scores are scalars; one-vs-rest macro when
    scores are per-class score vectors.

    For binary inputs ``predictions`` is a sequence of floats and
    ``targets`` is a sequence of 0/1 labels.

    For multi-class inputs ``predictions`` is a sequence of equal-length
    score vectors and ``targets`` is a sequence of class indices. AUROC
    is computed one-vs-rest per class and averaged (macro).
    """
    if len(targets) == 0:
        return 0.0

    first = predictions[0]
    if isinstance(first, (list, tuple)):
        num_classes = len(first)
        classes_present = set(int(t) for t in targets)
        per_class: list[float] = []
        for cls in range(num_classes):
            cls_targets = [1 if int(t) == cls else 0 for t in targets]
            if cls not in classes_present or all(v == 1 for v in cls_targets):
                # AUROC undefined when only one class is present; skip.
                continue
            cls_scores = [float(p[cls]) for p in predictions]
            per_class.append(_binary_auroc(cls_scores, cls_targets))
        if not per_class:
            return 0.0
        return sum(per_class) / len(per_class)

    # Binary scalar path.
    return _binary_auroc([float(p) for p in predictions], [int(t) for t in targets])


def _compute_caption_token_overlap(predictions, targets) -> float:
    """Length-normalised greedy unigram overlap between token id sequences.

    ``predictions`` and ``targets`` are sequences of token-id sequences
    (lists of ints, or 1-D tensors that ``_to_list`` has already
    flattened to lists). For each prediction/target pair the metric:

    1. Strips zero-valued padding from both sides.
    2. Counts how many target tokens are matched by a predicted token,
       consuming each predicted token at most once (greedy left-to-right).
    3. Divides by the target length.

    The corpus-level score is the mean of per-pair scores. Empty
    target sequences contribute ``1.0`` if the prediction is also empty
    and ``0.0`` otherwise. This is a deliberately simple stand-in for
    BLEU: it captures word-overlap intent without the brevity penalty
    and n-gram bookkeeping.
    """
    if len(targets) == 0:
        return 0.0
    scores: list[float] = []
    for pred_seq, target_seq in zip(predictions, targets):
        pred_tokens = _strip_padding(pred_seq)
        target_tokens = _strip_padding(target_seq)
        if not target_tokens:
            scores.append(1.0 if not pred_tokens else 0.0)
            continue
        available = list(pred_tokens)
        matched = 0
        for token in target_tokens:
            if token in available:
                available.remove(token)
                matched += 1
        scores.append(matched / len(target_tokens))
    return sum(scores) / len(scores)


def _strip_padding(seq) -> list[int]:
    """Coerce ``seq`` to a flat list of ints and drop trailing zeros."""
    if hasattr(seq, "tolist"):
        seq = seq.tolist()
    if isinstance(seq, (int, float)):
        seq = [seq]
    if not isinstance(seq, (list, tuple)):
        return []
    tokens = [int(value) for value in seq if value is not None]
    while tokens and tokens[-1] == 0:
        tokens.pop()
    return tokens


def _compute_iou(predictions, targets) -> float:
    """Binary intersection-over-union.

    Expects ``predictions`` and ``targets`` to be flat sequences of 0/1
    values (e.g. a flattened binary mask, or per-sample binary labels).
    Returns ``intersection / union``. If the union is empty (both masks
    all-zero), returns 1.0 by convention (perfect agreement on the
    background).

    This is a placeholder for full segmentation support. A future
    revision will accept per-class masks and report mean IoU.
    """
    if len(targets) == 0:
        return 0.0
    intersection = 0
    union = 0
    for pred, target in zip(predictions, targets):
        p = 1 if int(pred) != 0 else 0
        t = 1 if int(target) != 0 else 0
        if p == 1 and t == 1:
            intersection += 1
        if p == 1 or t == 1:
            union += 1
    if union == 0:
        return 1.0
    return intersection / union


def _compute_tool_use_reward(predictions, targets) -> float:
    """Mean per-sample reward for tool-use nodes.

    Tool-use adapters score predictions by *executing* them against a
    live tool (sandboxed shell, loopback HTTP fixture, etc.) and
    returning a numeric reward in ``[0, 1]``. Predictions that arrive
    here are either:

      * already-scored floats / tensors of rewards, or
      * action indices alongside ground-truth targets — in which case
        the reward is ``1.0`` on exact match and ``0.0`` otherwise.

    The metric falls back to the index-match form when predictions look
    like discrete actions so the engine can score classification-framed
    tool-use stages without a custom evaluator. Adapters that perform
    live execution should pre-score their predictions and pass the
    rewards as ``predictions``; the metric will average them.
    """
    if len(predictions) == 0:
        return 0.0

    rewards: list[float] = []
    for pred, target in zip(predictions, targets):
        if isinstance(pred, bool):
            rewards.append(1.0 if pred else 0.0)
            continue
        if isinstance(pred, (int,)):
            rewards.append(1.0 if int(pred) == int(target) else 0.0)
            continue
        if isinstance(pred, float):
            rewards.append(float(pred))
            continue
        # Tensors and other numeric containers: best-effort coerce.
        try:
            value = float(pred)
        except (TypeError, ValueError):
            rewards.append(0.0)
            continue
        if value == 0.0 or value == 1.0:
            rewards.append(value)
        else:
            rewards.append(value)
    return sum(rewards) / len(rewards)


def _compute_accuracy_in_valid_set(predictions, targets, metadata=None) -> float:
    """Accuracy under a per-sample valid-prediction set.

    Each sample's metadata entry must contain ``valid_set`` — a list of
    integer class indices that count as correct for that sample. Useful for
    budget-aware nodes where the tolerance for near-miss predictions is set
    by the budget channel.

    If no per-sample metadata is supplied, falls back to exact-match
    accuracy so the metric stays well-defined in tests that bypass the
    Evaluator.
    """
    if not predictions:
        return 0.0
    if not metadata:
        return _compute_accuracy(predictions, targets)
    n = min(len(predictions), len(metadata))
    if n == 0:
        return 0.0
    hits = 0
    for i in range(n):
        entry = metadata[i] if isinstance(metadata[i], dict) else {}
        valid = entry.get("valid_set")
        if not valid:
            valid = [int(targets[i])]
        if int(predictions[i]) in {int(v) for v in valid}:
            hits += 1
    return hits / n


def _compute_consistency_under_pairing(predictions, targets, metadata=None) -> float:
    """Pair-grouped score: ``consistency_rate × accuracy_rate``.

    Each sample's metadata entry must include ``pair_id``. Predictions are
    grouped by pair_id; only pairs with exactly two members contribute. The
    final score is the fraction of pairs whose two predictions agree
    multiplied by the per-sample accuracy across the same set of samples.

    The product penalises both inconsistent predictions (consistency_rate
    < 1) and degenerate constant predictions (accuracy_rate ≪ 1).

    Falls back to plain accuracy if metadata is missing or no pairs are
    well-formed, so tests that bypass the Evaluator stay sensible.
    """
    if not predictions:
        return 0.0
    if not metadata:
        return _compute_accuracy(predictions, targets)
    n = min(len(predictions), len(targets), len(metadata))
    if n == 0:
        return 0.0

    pairs: dict[int, list[tuple[int, int]]] = {}
    for i in range(n):
        entry = metadata[i] if isinstance(metadata[i], dict) else {}
        pair_id = entry.get("pair_id")
        if pair_id is None:
            continue
        pairs.setdefault(int(pair_id), []).append(
            (int(predictions[i]), int(targets[i]))
        )

    valid_pairs = [items for items in pairs.values() if len(items) == 2]
    if not valid_pairs:
        return _compute_accuracy(predictions, targets)

    consistent = 0
    correct = 0
    for items in valid_pairs:
        p0, t0 = items[0]
        p1, t1 = items[1]
        if p0 == p1:
            consistent += 1
        if p0 == t0:
            correct += 1
        if p1 == t1:
            correct += 1
    total_samples = 2 * len(valid_pairs)
    consistency_rate = consistent / len(valid_pairs)
    accuracy_rate = correct / total_samples
    return consistency_rate * accuracy_rate


def _compute_graceful_degradation_score(
    predictions, targets, metadata=None
) -> float:
    """Score that penalises only per-budget accuracy that falls below a
    declared ``expected_floor``.

    Per-sample metadata must contain ``budget`` (an integer identifying the
    budget bucket) and ``expected_floor`` (the minimum acceptable accuracy
    for that budget). Predictions are grouped by ``budget``; for each group
    the score contribution is ``1 - max(0, expected_floor - accuracy)``.
    The final score averages those contributions across observed budgets.

    Falls back to exact-match accuracy when metadata is missing or the
    required fields are absent, so tests that bypass the Evaluator stay
    well-defined.
    """
    if not predictions:
        return 0.0
    if not metadata:
        return _compute_accuracy(predictions, targets)
    n = min(len(predictions), len(targets), len(metadata))
    if n == 0:
        return 0.0

    groups: dict[int, list[tuple[int, int, float]]] = {}
    for i in range(n):
        entry = metadata[i] if isinstance(metadata[i], dict) else {}
        if "budget" not in entry or "expected_floor" not in entry:
            continue
        budget = int(entry["budget"])
        floor = float(entry["expected_floor"])
        groups.setdefault(budget, []).append(
            (int(predictions[i]), int(targets[i]), floor)
        )

    if not groups:
        return _compute_accuracy(predictions, targets)

    per_budget_scores: list[float] = []
    for items in groups.values():
        correct = sum(1 for p, t, _ in items if p == t)
        acc = correct / len(items)
        floor = items[0][2]
        gap = max(0.0, floor - acc)
        per_budget_scores.append(1.0 - gap)
    return sum(per_budget_scores) / len(per_budget_scores)


def _compute_budgeted_qa_score(
    predictions,
    targets,
    raw_outputs=None,
    metadata=None,
) -> float:
    """Correctness weighted by answer confidence from raw model outputs.

    The raw-output path is deliberately optional so ordinary metrics keep
    their old contract. When logits are present, the per-sample score is
    ``correct * (1 - entropy / max_entropy)``. This gives budgeted QA a
    real metric path that can see more than argmax class IDs without adding
    a generation loop to the default trainer.
    """
    if not predictions:
        return 0.0
    if not raw_outputs:
        return _compute_accuracy(predictions, targets)

    scores: list[float] = []
    n = min(len(predictions), len(targets), len(raw_outputs))
    for i in range(n):
        correct = int(int(predictions[i]) == int(targets[i]))
        if not correct:
            scores.append(0.0)
            continue
        logits = _coerce_float_vector(raw_outputs[i])
        if len(logits) < 2:
            scores.append(1.0)
            continue
        probs = _softmax(logits)
        entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs)
        max_entropy = math.log(len(probs))
        confidence_efficiency = 1.0 - min(1.0, entropy / max_entropy)
        scores.append(confidence_efficiency)
    return sum(scores) / len(scores) if scores else 0.0


def _compute_budget_request_score(
    predictions,
    targets,
    confidences=None,
    metadata=None,
) -> float:
    """Score answer correctness and model-emitted budget request quality.

    The model's separate confidence channel is converted into a budget
    request: low confidence requests more budget, high confidence requests
    less. Metadata supplies the required budget bucket for each sample.
    """
    if not predictions:
        return 0.0
    if not confidences or not metadata:
        return _compute_accuracy(predictions, targets)

    n = min(len(predictions), len(targets), len(confidences), len(metadata))
    if n == 0:
        return 0.0
    scores: list[float] = []
    for i in range(n):
        entry = metadata[i] if isinstance(metadata[i], dict) else {}
        required = int(entry.get("required_budget", 0))
        num_budgets = int(entry.get("num_budget_options", max(required + 1, 1)))
        denom = max(1, num_budgets - 1)
        confidence = max(0.0, min(1.0, float(confidences[i])))
        requested = int(round((1.0 - confidence) * denom))
        budget_score = 1.0 - min(1.0, abs(requested - required) / denom)
        correct = int(int(predictions[i]) == int(targets[i]))
        scores.append(correct * budget_score)
    return sum(scores) / len(scores)


def _compute_early_exit_score(
    predictions,
    targets,
    metadata=None,
    exit_steps=None,
) -> float:
    """Reward correct predictions that stop near the earliest useful step."""
    if not predictions:
        return 0.0
    if not exit_steps or not metadata:
        return _compute_accuracy(predictions, targets)

    n = min(len(predictions), len(targets), len(exit_steps), len(metadata))
    scores: list[float] = []
    for i in range(n):
        correct = int(int(predictions[i]) == int(targets[i]))
        if not correct:
            scores.append(0.0)
            continue
        entry = metadata[i] if isinstance(metadata[i], dict) else {}
        earliest = int(entry.get("earliest_step", 1))
        max_steps = int(entry.get("max_steps", max(earliest, int(exit_steps[i]))))
        late = max(0, int(exit_steps[i]) - earliest)
        span = max(1, max_steps - earliest)
        scores.append(1.0 - min(1.0, late / span))
    return sum(scores) / len(scores) if scores else 0.0


def _compute_self_correction_score(
    predictions,
    targets,
    metadata=None,
    self_corrections=None,
) -> float:
    """Reward correct answers accompanied by per-sample correction markers."""
    if not predictions:
        return 0.0
    if not self_corrections:
        return _compute_accuracy(predictions, targets)

    correction_by_sample: dict[str, list[dict]] = {}
    for event in self_corrections:
        if not isinstance(event, dict):
            continue
        sample_id = event.get("sample_id")
        if sample_id is not None:
            correction_by_sample.setdefault(str(sample_id), []).append(event)

    n = min(len(predictions), len(targets), len(metadata or predictions))
    scores: list[float] = []
    for i in range(n):
        correct = int(int(predictions[i]) == int(targets[i]))
        if not correct:
            scores.append(0.0)
            continue
        entry = metadata[i] if metadata and isinstance(metadata[i], dict) else {}
        sample_id = str(entry.get("sample_id", entry.get("index", i)))
        events = correction_by_sample.get(sample_id, [])
        marker_ok = any(
            bool(event.get("corrected", True))
            and (
                event.get("to_prediction") is None
                or int(event.get("to_prediction")) == int(targets[i])
            )
            for event in events
        )
        scores.append(1.0 if marker_ok else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def _compute_pre_registration_score(
    predictions,
    targets,
    commitments=None,
) -> float:
    """Reward final correctness only when the early commitment matches."""
    if not predictions:
        return 0.0
    if not commitments:
        return _compute_accuracy(predictions, targets)

    n = min(len(predictions), len(targets), len(commitments))
    hits = 0
    for i in range(n):
        if int(predictions[i]) == int(targets[i]) and int(commitments[i]) == int(targets[i]):
            hits += 1
    return hits / n if n else 0.0


def _coerce_float_vector(value) -> list[float]:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, list):
        if value and isinstance(value[0], list):
            return [float(v) for v in value[0]]
        return [float(v) for v in value]
    if isinstance(value, tuple):
        return [float(v) for v in value]
    return []


def _softmax(logits: list[float]) -> list[float]:
    max_logit = max(logits)
    exps = [math.exp(v - max_logit) for v in logits]
    total = sum(exps)
    if total <= 0:
        return [1.0 / len(logits)] * len(logits)
    return [v / total for v in exps]


METRIC_REGISTRY: dict[str, Callable] = {
    "accuracy": _compute_accuracy,
    "top_k_accuracy": _compute_top_k_accuracy,
    "f1_macro": _compute_f1_macro,
    "f1_micro": _compute_f1_micro,
    "precision_macro": _compute_precision_macro,
    "recall_macro": _compute_recall_macro,
    "mse": _compute_mse,
    "mae": _compute_mae,
    "auroc": _compute_auroc,
    "iou": _compute_iou,
    "caption_token_overlap": _compute_caption_token_overlap,
    "tool_use_reward": _compute_tool_use_reward,
    "accuracy_in_valid_set": _compute_accuracy_in_valid_set,
    "consistency_under_pairing": _compute_consistency_under_pairing,
    "graceful_degradation_score": _compute_graceful_degradation_score,
    "budgeted_qa_score": _compute_budgeted_qa_score,
    "budget_request_score": _compute_budget_request_score,
    "early_exit_score": _compute_early_exit_score,
    "self_correction_score": _compute_self_correction_score,
    "pre_registration_score": _compute_pre_registration_score,
}


def register_metric(name: str, fn: Callable):
    """Allow SDK contributors to register custom metrics."""
    METRIC_REGISTRY[name] = fn


def _filter_kwargs(fn: Callable, kwargs: dict) -> dict:
    """Drop kwargs the metric callable does not accept.

    A metric that needs kwargs but gets none falls back to its declared
    defaults — we never re-raise here, we just pass through what the
    signature accepts.
    """
    if not kwargs:
        return {}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    # If the function takes **kwargs, pass everything through.
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


class Evaluator:
    def __init__(self, node_spec: dict, binding: StageBinding | None = None):
        self.node_spec = node_spec
        self.binding = binding

    def evaluate(
        self,
        model,
        dataloader,
        split: str = "val",
        store_predictions: bool = False,
    ) -> EvaluationResult:
        import torch

        evaluation_cfg = self.node_spec["evaluation"]
        metric = evaluation_cfg["metric"]
        metric_kwargs = evaluation_cfg.get("metric_kwargs", {}) or {}
        metric_fn = METRIC_REGISTRY.get(metric)
        if metric_fn is None:
            raise CurriculumConfigError(f"Unknown metric '{metric}'")

        is_regression = metric in REGRESSION_METRICS
        needs_streaming = metric == "early_exit_score"
        needs_pre_registration = metric == "pre_registration_score"

        started = perf_counter()
        eval_module = binding_module(model, self.binding)
        if eval_module is not model and hasattr(model, "eval"):
            model.eval()
        if hasattr(eval_module, "eval"):
            eval_module.eval()
        predictions: list = []
        targets: list = []
        metadatas: list = []
        raw_outputs: list = []
        confidences: list = []
        self_corrections: list = []
        commitments: list = []
        exit_steps: list = []

        with torch.no_grad():
            for batch in dataloader:
                try:
                    model_device = next(eval_module.parameters()).device
                except (AttributeError, StopIteration):
                    model_device = None
                prepared_batch = prepare_bound_batch(self.binding, batch, model_device)
                observation = prepared_batch["observation"]

                if needs_streaming:
                    batch_predictions, batch_exit_steps, output = _streaming_batch(
                        model,
                        observation,
                    )
                    exit_steps.extend(batch_exit_steps)
                else:
                    if needs_pre_registration:
                        commitments.extend(
                            _to_list(_pre_register_batch(model, observation))
                        )
                    output = forward_bound(model, self.binding, prepared_batch)
                    if is_regression:
                        batch_predictions = output
                    else:
                        batch_predictions = predict_bound(
                            model,
                            self.binding,
                            prepared_batch,
                            output,
                        )

                raw_outputs.extend(_to_list(output))
                if metric == "budget_request_score":
                    confidences.extend(_confidence_batch(model, observation))
                if metric == "self_correction_score" and hasattr(model, "self_correction_trace"):
                    self_corrections.extend(list(model.self_correction_trace()))

                predictions.extend(_to_list(batch_predictions))
                targets.extend(_to_list(prepared_batch["target"]))
                # ``metadata`` is collated as a list of per-sample dicts (see
                # adapters.synthetic_adapter._collate_samples). Adapters that
                # don't supply metadata simply skip this — empty per-sample
                # dicts arrive here and the metric receives an empty list,
                # which metadata-aware metrics know to treat as a no-op.
                batch_metadata = batch.get("metadata") if isinstance(batch, dict) else None
                if batch_metadata is not None:
                    metadatas.extend(_metadata_to_list(batch_metadata))

        # ``metadata`` is always offered; ``_filter_kwargs`` drops it for
        # metrics whose signature does not accept the kwarg, so existing
        # metrics keep their old contract.
        call_kwargs = dict(metric_kwargs)
        call_kwargs["metadata"] = metadatas
        call_kwargs["raw_outputs"] = raw_outputs
        call_kwargs["confidences"] = confidences
        call_kwargs["self_corrections"] = self_corrections
        call_kwargs["commitments"] = commitments
        call_kwargs["exit_steps"] = exit_steps
        filtered_kwargs = _filter_kwargs(metric_fn, call_kwargs)
        score = float(metric_fn(predictions, targets, **filtered_kwargs))
        threshold = float(evaluation_cfg["threshold"])
        return EvaluationResult(
            node_id=self.node_spec["id"],
            node_version=self.node_spec["version"],
            split=split,
            primary_metric=metric,
            primary_score=score,
            threshold=threshold,
            threshold_met=score >= threshold,
            competencies={},
            raw_predictions=predictions if store_predictions else None,
            num_samples=len(targets),
            evaluation_seconds=perf_counter() - started,
        )


def _to_list(value) -> list:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return value
    return [value]


def _metadata_to_list(value) -> list[dict]:
    if isinstance(value, list):
        return value
    if not isinstance(value, dict):
        return []
    lengths = [
        len(v)
        for v in value.values()
        if hasattr(v, "__len__") and not isinstance(v, (str, bytes))
    ]
    if not lengths:
        return [dict(value)]
    n = min(lengths)
    rows: list[dict] = []
    for i in range(n):
        row = {}
        for key, item in value.items():
            if hasattr(item, "detach"):
                item = item.detach().cpu()
            if hasattr(item, "tolist"):
                item = item.tolist()
            if isinstance(item, list) and len(item) > i:
                row[key] = item[i]
            else:
                row[key] = item
        rows.append(row)
    return rows


def _confidence_batch(model, observation) -> list:
    if not hasattr(model, "predict_confidence"):
        raise CurriculumConfigError(
            "Metric 'budget_request_score' requires model.predict_confidence(observation)."
        )
    return _to_list(model.predict_confidence(observation))


def _pre_register_batch(model, observation):
    if not hasattr(model, "pre_register"):
        raise CurriculumConfigError(
            "Metric 'pre_registration_score' requires model.pre_register(commit_observation)."
        )
    commit_observation = observation[:, 0] if hasattr(observation, "ndim") and observation.ndim >= 3 else observation
    return _predictions_from_output(model.pre_register(commit_observation))


def _streaming_batch(model, observation) -> tuple:
    if not hasattr(model, "stream_prefix"):
        raise CurriculumConfigError(
            "Metric 'early_exit_score' requires model.stream_prefix(prefix_observation)."
        )
    if not hasattr(observation, "ndim") or observation.ndim < 3:
        raise CurriculumConfigError(
            "Metric 'early_exit_score' expects observation shape [batch, steps, ...]."
        )

    batch_size = int(observation.shape[0])
    max_steps = int(observation.shape[1])
    selected = [None] * batch_size
    exit_steps = [max_steps] * batch_size
    last_output = None
    last_predictions = None
    for step in range(1, max_steps + 1):
        output, stop_flags = _unpack_stream_output(model.stream_prefix(observation[:, :step]))
        last_output = output
        last_predictions = _to_list(_predictions_from_output(output))
        stops = _to_list(stop_flags)
        for i in range(batch_size):
            should_stop = bool(stops[i]) if i < len(stops) else step == max_steps
            if selected[i] is None and (should_stop or step == max_steps):
                selected[i] = last_predictions[i]
                exit_steps[i] = step

    if any(item is None for item in selected):
        assert last_predictions is not None
        for i, item in enumerate(selected):
            if item is None:
                selected[i] = last_predictions[i]
                exit_steps[i] = max_steps
    return selected, exit_steps, last_output


def _unpack_stream_output(value):
    if isinstance(value, tuple) and len(value) == 2:
        return value
    if isinstance(value, dict):
        output = value.get("output", value.get("logits", value.get("prediction")))
        stop = value.get("stop", value.get("stop_flags"))
        if output is None or stop is None:
            raise CurriculumConfigError(
                "stream_prefix must return (output, stop_flags) or a dict with output/logits and stop."
            )
        return output, stop
    raise CurriculumConfigError(
        "stream_prefix must return (output, stop_flags) or a compatible dict."
    )


def _predictions_from_output(output):
    if hasattr(output, "ndim") and output.ndim > 1:
        return output.argmax(dim=1)
    return output
