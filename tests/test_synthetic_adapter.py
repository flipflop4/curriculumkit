"""Tests for the synthetic cognitive / memory / meta adapters.

These tests must not download any datasets. The few-shot adapter wraps
the Omniglot torchvision dataset; we monkeypatch
``adapters.torchvision_adapter.DATASET_REGISTRY`` to substitute a tiny
synthetic dataset that mirrors the Omniglot return contract
(``(image_tensor, label_int)``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import Dataset

import curriculumkit
from adapters.registry import get_adapter
from adapters.synthetic_adapter import (
    BooleanLogicAdapter,
    CompareCountsAdapter,
    CopycatAnalogyAdapter,
    DelayedRecallAdapter,
    EstimateCountAdapter,
    FewShotEpisodeAdapter,
    InductionRuleAdapter,
    NBackAdapter,
    NextEventPredictionAdapter,
    PeriodicityDetectionAdapter,
    SyntheticArithmeticAdapter,
)


ROOT = Path(__file__).resolve().parents[1]


def _load_node(modality: str, filename: str) -> dict:
    path = ROOT / "nodes" / modality / filename
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# Stand-in dataset for the few-shot adapter. Must look enough like
# torchvision.Omniglot that the wrapped TorchvisionAdapter doesn't try to
# download anything and produces sane (image, label) pairs.
# ---------------------------------------------------------------------------


class FakeOmniglotDataset(Dataset):
    def __init__(self, *args, **kwargs):
        # Accept and ignore torchvision's full constructor signature
        # (root, background, transform, target_transform, download, ...).
        self.transform = kwargs.get("transform")
        background = kwargs.get("background", True)
        # 8 classes, 4 samples each, regardless of split — enough to
        # support 5-way 1-shot with q_query=1 episodes.
        rng = torch.Generator().manual_seed(0 if background else 1)
        self.images: list[torch.Tensor] = []
        self.labels: list[int] = []
        for cls in range(8):
            for sample_idx in range(4):
                # Per-class signature plus low-amplitude noise so the
                # wrapped adapter's float32 / normalisation path stays
                # exercised.
                img = (
                    torch.full((1, 28, 28), cls / 10.0)
                    + 0.01 * torch.randn(1, 28, 28, generator=rng)
                ).to(torch.float32).clamp(0.0, 1.0)
                self.images.append(img)
                self.labels.append(cls)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image = self.images[index]
        if self.transform is not None:
            try:
                image = self.transform(image)
            except TypeError:
                pass
        return image, self.labels[index]


@pytest.fixture()
def mock_omniglot():
    with patch.dict(
        "adapters.torchvision_adapter.DATASET_REGISTRY",
        {"torchvision.omniglot": FakeOmniglotDataset},
    ):
        yield


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def _build_adapter(cls, node_filename_modality: tuple[str, str], **overrides):
    modality, filename = node_filename_modality
    node = _load_node(modality, filename)
    node.update(overrides)
    return cls(node, seed=123)


NEW_NODE_CASES = [
    (CompareCountsAdapter, ("quantity", "compare_counts.v1.json")),
    (EstimateCountAdapter, ("quantity", "estimate_count.v1.json")),
    (PeriodicityDetectionAdapter, ("temporal", "periodicity_detection.v1.json")),
    (NextEventPredictionAdapter, ("temporal", "next_event_prediction.v1.json")),
    (CopycatAnalogyAdapter, ("analogy", "copycat.v1.json")),
    (InductionRuleAdapter, ("analogy", "induction_rule_from_examples.v1.json")),
]


@pytest.mark.parametrize(
    "cls,locator",
    [
        (SyntheticArithmeticAdapter, ("symbolic", "arithmetic.basic.json")),
        (BooleanLogicAdapter, ("symbolic", "logic.boolean.json")),
        (NBackAdapter, ("memory", "nback.v1.json")),
        (DelayedRecallAdapter, ("memory", "delayed_recall.v1.json")),
        *NEW_NODE_CASES,
    ],
)
def test_reproducibility_same_seed_same_first_sample(cls, locator) -> None:
    adapter_a = _build_adapter(cls, locator)
    adapter_b = _build_adapter(cls, locator)

    sample_a = adapter_a.get_sample("train", 0)
    sample_b = adapter_b.get_sample("train", 0)

    assert torch.equal(sample_a.observation, sample_b.observation)
    if isinstance(sample_a.target, torch.Tensor):
        assert torch.equal(sample_a.target, sample_b.target)
    else:
        assert sample_a.target == sample_b.target


def test_different_seeds_diverge() -> None:
    node = _load_node("symbolic", "arithmetic.basic.json")
    a = SyntheticArithmeticAdapter(node, seed=1)
    b = SyntheticArithmeticAdapter(node, seed=2)
    # Collect first 16 samples; they should not all match for sane PRNGs.
    a_obs = [a.get_sample("train", i).observation for i in range(16)]
    b_obs = [b.get_sample("train", i).observation for i in range(16)]
    assert any(not torch.equal(x, y) for x, y in zip(a_obs, b_obs))


# ---------------------------------------------------------------------------
# Split disjointness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls,locator",
    [
        (SyntheticArithmeticAdapter, ("symbolic", "arithmetic.basic.json")),
        (BooleanLogicAdapter, ("symbolic", "logic.boolean.json")),
        (NBackAdapter, ("memory", "nback.v1.json")),
        (DelayedRecallAdapter, ("memory", "delayed_recall.v1.json")),
        *NEW_NODE_CASES,
    ],
)
def test_split_streams_do_not_overlap(cls, locator) -> None:
    """Same ``index`` across splits should yield distinct samples.

    The PRNG seeds each (seed, split, index) tuple separately, so the
    integer band [0, N) is reused for every split but the actual sample
    content differs. We verify the streams are independent by checking
    that not all aligned samples match.
    """
    adapter = _build_adapter(cls, locator)
    n = 32
    train = [tuple(adapter.get_sample("train", i).observation.flatten().tolist()) for i in range(n)]
    val = [tuple(adapter.get_sample("val", i).observation.flatten().tolist()) for i in range(n)]
    test = [tuple(adapter.get_sample("test", i).observation.flatten().tolist()) for i in range(n)]

    # The streams must not be identical pairwise across all indices.
    assert train != val
    assert val != test
    assert train != test


# ---------------------------------------------------------------------------
# Shape / dataloader contract
# ---------------------------------------------------------------------------


def test_arithmetic_observation_and_target_shapes() -> None:
    adapter = _build_adapter(
        SyntheticArithmeticAdapter,
        ("symbolic", "arithmetic.basic.json"),
    )
    loader = adapter.get_dataloader("train", batch_size=8, shuffle=False)
    batch = next(iter(loader))
    assert batch["observation"].shape == (8, 3)
    assert batch["target"].shape == (8,)
    assert batch["target"].dtype in (torch.int64, torch.int32)


def test_nback_emits_one_hot_sequences() -> None:
    adapter = _build_adapter(NBackAdapter, ("memory", "nback.v1.json"))
    loader = adapter.get_dataloader("train", batch_size=4, shuffle=False)
    batch = next(iter(loader))
    # One-hot rows must sum to 1 along the vocab axis.
    assert batch["observation"].shape == (4, 6, 8)
    assert torch.allclose(batch["observation"].sum(dim=-1), torch.ones(4, 6))


def test_delayed_recall_target_matches_cue_token() -> None:
    adapter = _build_adapter(
        DelayedRecallAdapter, ("memory", "delayed_recall.v1.json")
    )
    sample = adapter.get_sample("train", 0)
    # Cue lives at sequence position 0 within the first cue_vocab entries.
    cue_token_position = sample.observation[0].argmax().item()
    assert int(sample.target) == cue_token_position


def test_boolean_logic_targets_are_zero_or_one() -> None:
    adapter = _build_adapter(BooleanLogicAdapter, ("symbolic", "logic.boolean.json"))
    for i in range(64):
        sample = adapter.get_sample("train", i)
        assert sample.target in (0, 1)


def test_cleanup_is_noop_and_idempotent() -> None:
    for cls, locator in [
        (SyntheticArithmeticAdapter, ("symbolic", "arithmetic.basic.json")),
        (BooleanLogicAdapter, ("symbolic", "logic.boolean.json")),
        (NBackAdapter, ("memory", "nback.v1.json")),
        (DelayedRecallAdapter, ("memory", "delayed_recall.v1.json")),
    ]:
        adapter = _build_adapter(cls, locator)
        assert adapter.cleanup() is None
        # Calling twice must remain safe.
        assert adapter.cleanup() is None


# ---------------------------------------------------------------------------
# Few-shot adapter
# ---------------------------------------------------------------------------


def test_fewshot_episode_shapes_match_node_schema(mock_omniglot) -> None:
    node = _load_node("meta", "fewshot.omniglot.v1.json")
    adapter = FewShotEpisodeAdapter(node, seed=7)
    sample = adapter.get_sample("train", 0)

    expected_length = (
        node["generator"]["n_way"] * node["generator"]["k_shot"] + 1
    ) * 1 * 28 * 28
    assert sample.observation.shape == (expected_length,)
    assert 0 <= int(sample.target) < node["generator"]["n_way"]
    # Episode metadata should expose the chosen real labels.
    assert "episode_labels" in sample.metadata
    assert len(sample.metadata["episode_labels"]) == node["generator"]["n_way"]


def test_fewshot_episode_is_reproducible(mock_omniglot) -> None:
    node = _load_node("meta", "fewshot.omniglot.v1.json")
    a = FewShotEpisodeAdapter(node, seed=7)
    b = FewShotEpisodeAdapter(node, seed=7)
    sa = a.get_sample("train", 0)
    sb = b.get_sample("train", 0)
    assert torch.equal(sa.observation, sb.observation)
    assert sa.target == sb.target


def test_fewshot_does_not_download(mock_omniglot, tmp_path) -> None:
    """Sanity check: the adapter must not write into data_root."""
    node = _load_node("meta", "fewshot.omniglot.v1.json")
    adapter = FewShotEpisodeAdapter(
        node, data_root=str(tmp_path), seed=7
    )
    _ = adapter.get_sample("train", 0)
    # tmp_path should remain empty because the wrapped dataset is faked.
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# End-to-end engine run on a tiny model
# ---------------------------------------------------------------------------


class _TinyMLP(torch.nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.flatten = torch.nn.Flatten()
        self.linear = torch.nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.flatten(x))


def test_engine_runs_one_epoch_on_arithmetic(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    # Shrink the generator sizes to keep this test snappy.
    from core import node_loader as _loader

    real_load_node = _loader.load_node

    def small_load_node(stage_id: str) -> dict:
        node = real_load_node(stage_id)
        if node["id"] == "symbolic.arithmetic.basic":
            node = dict(node)
            node["generator"] = dict(node.get("generator") or {})
            node["generator"]["train_size"] = 32
            node["generator"]["val_size"] = 16
            node["generator"]["test_size"] = 16
        return node

    monkeypatch.setattr("core.engine.load_node", small_load_node)

    model = _TinyMLP(in_features=3, num_classes=28)
    results = curriculumkit.run(
        ["symbolic.arithmetic.basic"],
        model=model,
        max_epochs=1,
        batch_size=8,
        device="cpu",
        save_checkpoints=False,
        trace_dir=False,
    )

    assert len(results) == 1
    assert results[0].node_id == "symbolic.arithmetic.basic"
    assert results[0].epochs_run == 1
    # Loss must be finite and a real gradient step happened (loss recorded).
    history = results[0].metrics_history
    assert history and history[0]["train_loss"] >= 0.0


def test_get_adapter_resolves_all_synthetic_keys() -> None:
    # Registry lookups should succeed for each new key.
    cases = [
        ("synthetic.arithmetic", SyntheticArithmeticAdapter),
        ("synthetic.boolean_logic", BooleanLogicAdapter),
        ("synthetic.nback", NBackAdapter),
        ("synthetic.delayed_recall", DelayedRecallAdapter),
        ("synthetic.fewshot_omniglot", FewShotEpisodeAdapter),
        ("synthetic.compare_counts", CompareCountsAdapter),
        ("synthetic.estimate_count", EstimateCountAdapter),
        ("synthetic.periodicity_detection", PeriodicityDetectionAdapter),
        ("synthetic.next_event_prediction", NextEventPredictionAdapter),
        ("synthetic.copycat_analogy", CopycatAnalogyAdapter),
        ("synthetic.induction_rule", InductionRuleAdapter),
    ]
    for key, expected_cls in cases:
        spec = {"id": "test.node", "version": "0.0.0", "dataset_adapter": key}
        adapter = get_adapter(spec, seed=0)
        assert isinstance(adapter, expected_cls)


# ---------------------------------------------------------------------------
# Per-node behaviour tests for the quantity / temporal / analogy families
# ---------------------------------------------------------------------------


def _sample_targets(adapter, count: int = 1024) -> list[int]:
    return [int(adapter.get_sample("train", i).target) for i in range(count)]


def _max_class_share(targets: list[int]) -> float:
    counts: dict[int, int] = {}
    for t in targets:
        counts[t] = counts.get(t, 0) + 1
    return max(counts.values()) / len(targets)


# ---- quantity.compare_counts ---------------------------------------------


def test_compare_counts_shape_and_targets() -> None:
    adapter = _build_adapter(
        CompareCountsAdapter, ("quantity", "compare_counts.v1.json")
    )
    loader = adapter.get_dataloader("train", batch_size=8, shuffle=False)
    batch = next(iter(loader))
    assert batch["observation"].shape == (8, 2, 16)
    assert batch["target"].shape == (8,)
    assert batch["target"].dtype in (torch.int64, torch.int32)
    targets = _sample_targets(adapter, 256)
    assert all(t in {0, 1, 2} for t in targets)


def test_compare_counts_class_balance() -> None:
    adapter = _build_adapter(
        CompareCountsAdapter, ("quantity", "compare_counts.v1.json")
    )
    targets = _sample_targets(adapter, 1024)
    # All three classes must appear; no class dominates more than 60%.
    assert set(targets) == {0, 1, 2}
    assert _max_class_share(targets) < 0.60


def test_compare_counts_targets_match_counts() -> None:
    # Correctness: for 128 train samples, the target must agree with the
    # left/right sums in metadata.
    adapter = _build_adapter(
        CompareCountsAdapter, ("quantity", "compare_counts.v1.json")
    )
    for i in range(128):
        sample = adapter.get_sample("train", i)
        meta = sample.metadata
        left, right = meta["left_count"], meta["right_count"]
        expected = 0 if left > right else 1 if right > left else 2
        assert int(sample.target) == expected


# ---- quantity.estimate_count ---------------------------------------------


def test_estimate_count_shape_and_targets() -> None:
    adapter = _build_adapter(
        EstimateCountAdapter, ("quantity", "estimate_count.v1.json")
    )
    loader = adapter.get_dataloader("train", batch_size=4, shuffle=False)
    batch = next(iter(loader))
    assert batch["observation"].shape == (4, 16)
    assert batch["target"].shape == (4,)


def test_estimate_count_observation_matches_bucket() -> None:
    adapter = _build_adapter(
        EstimateCountAdapter, ("quantity", "estimate_count.v1.json")
    )
    # The number of 1s in the vector must land inside the bucket range
    # stored in metadata, and the target must equal the bucket index.
    for i in range(128):
        sample = adapter.get_sample("train", i)
        ones = int(sample.observation.sum().item())
        lo, hi = sample.metadata["bucket_range"]
        assert lo <= ones <= hi, (lo, ones, hi)
        assert int(sample.target) == sample.metadata["bucket"]


def test_estimate_count_full_bucket_coverage() -> None:
    adapter = _build_adapter(
        EstimateCountAdapter, ("quantity", "estimate_count.v1.json")
    )
    targets = _sample_targets(adapter, 1024)
    assert set(targets) == {0, 1, 2, 3, 4}
    assert _max_class_share(targets) < 0.60


# ---- temporal.periodicity_detection --------------------------------------


def test_periodicity_detection_shape_and_signal_bound() -> None:
    adapter = _build_adapter(
        PeriodicityDetectionAdapter,
        ("temporal", "periodicity_detection.v1.json"),
    )
    loader = adapter.get_dataloader("train", batch_size=4, shuffle=False)
    batch = next(iter(loader))
    assert batch["observation"].shape == (4, 64)
    # Signal is rescaled into [-1, 1] before being returned.
    assert batch["observation"].abs().max().item() <= 1.0 + 1e-5


def test_periodicity_detection_full_period_coverage() -> None:
    adapter = _build_adapter(
        PeriodicityDetectionAdapter,
        ("temporal", "periodicity_detection.v1.json"),
    )
    targets = _sample_targets(adapter, 1024)
    expected_classes = set(range(5))
    assert set(targets) == expected_classes
    assert _max_class_share(targets) < 0.60


# ---- temporal.next_event_prediction --------------------------------------


def test_next_event_prediction_shape_and_interval_channel() -> None:
    adapter = _build_adapter(
        NextEventPredictionAdapter,
        ("temporal", "next_event_prediction.v1.json"),
    )
    loader = adapter.get_dataloader("train", batch_size=4, shuffle=False)
    batch = next(iter(loader))
    assert batch["observation"].shape == (4, 16, 5)
    # The one-hot block (first vocab_size channels) sums to 1 per row.
    one_hots = batch["observation"][..., :4]
    assert torch.allclose(one_hots.sum(dim=-1), torch.ones(4, 16))
    # The interval channel must take more than one distinct value across
    # the batch — a constant interval channel is a known generator bug.
    intervals = batch["observation"][..., 4]
    assert intervals.std().item() > 1e-3


def test_next_event_prediction_interval_channel_is_non_degenerate() -> None:
    # Across 1024 samples, the interval channel should vary; std > 0.01
    # rules out the failure mode where every interval clamps to 0.
    adapter = _build_adapter(
        NextEventPredictionAdapter,
        ("temporal", "next_event_prediction.v1.json"),
    )
    vals: list[float] = []
    for i in range(256):
        sample = adapter.get_sample("train", i)
        vals.extend(sample.observation[..., 4].flatten().tolist())
    intervals = torch.tensor(vals)
    assert intervals.std().item() > 0.01


def test_next_event_prediction_full_class_coverage() -> None:
    adapter = _build_adapter(
        NextEventPredictionAdapter,
        ("temporal", "next_event_prediction.v1.json"),
    )
    targets = _sample_targets(adapter, 1024)
    assert set(targets) == {0, 1, 2, 3}


# ---- analogy.copycat -----------------------------------------------------


def test_copycat_shape_and_rule_correctness() -> None:
    adapter = _build_adapter(
        CopycatAnalogyAdapter, ("analogy", "copycat.v1.json")
    )
    loader = adapter.get_dataloader("train", batch_size=4, shuffle=False)
    batch = next(iter(loader))
    assert batch["observation"].shape == (4, 3, 16)

    # Each row in the observation is a one-hot over the alphabet.
    rows_sum = batch["observation"].sum(dim=-1)
    assert torch.allclose(rows_sum, torch.ones(4, 3))

    # Correctness: recompute d = rule(c) using metadata and assert it
    # matches the target. This catches off-by-one / modulo bugs in the
    # rule table that pass shape tests but produce mislabelled samples.
    for i in range(64):
        sample = adapter.get_sample("train", i)
        meta = sample.metadata
        N = meta["alphabet_size"]
        k = meta["shift_k"]
        rule_idx = meta["rule_idx"]
        c = meta["c"]
        expected = CopycatAnalogyAdapter._apply_rule(rule_idx, c, N, k)
        assert int(sample.target) == expected


def test_copycat_full_alphabet_coverage() -> None:
    adapter = _build_adapter(
        CopycatAnalogyAdapter, ("analogy", "copycat.v1.json")
    )
    targets = _sample_targets(adapter, 1024)
    # All 16 alphabet positions should appear as a target at least once.
    assert set(targets) == set(range(16))


# ---- analogy.induction_rule_from_examples --------------------------------


def test_induction_rule_shape_and_target_validity() -> None:
    adapter = _build_adapter(
        InductionRuleAdapter,
        ("analogy", "induction_rule_from_examples.v1.json"),
    )
    loader = adapter.get_dataloader("train", batch_size=4, shuffle=False)
    batch = next(iter(loader))
    assert batch["observation"].shape == (4, 8, 12)
    # Each row is a one-hot over the alphabet.
    rows_sum = batch["observation"].sum(dim=-1)
    assert torch.allclose(rows_sum, torch.ones(4, 8))
    targets = _sample_targets(adapter, 256)
    assert all(0 <= t < 6 for t in targets)


def test_induction_rule_full_rule_coverage() -> None:
    adapter = _build_adapter(
        InductionRuleAdapter,
        ("analogy", "induction_rule_from_examples.v1.json"),
    )
    targets = _sample_targets(adapter, 1024)
    # All six rule indices must appear at least once; this catches the
    # generator silently biasing against a rule.
    assert set(targets) == set(range(6))
    assert _max_class_share(targets) < 0.60


def test_induction_rule_examples_satisfy_rule() -> None:
    # For 64 samples, every (x, f(x)) pair in metadata must satisfy the
    # rule indicated by rule_idx. Guards against rule/label mismatch.
    adapter = _build_adapter(
        InductionRuleAdapter,
        ("analogy", "induction_rule_from_examples.v1.json"),
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        meta = sample.metadata
        N = meta["alphabet_size"]
        rule_idx = meta["rule_idx"]
        k = meta.get("shift_k") or 1
        for x, y in meta["examples"]:
            expected_y = InductionRuleAdapter._apply_rule(rule_idx, x, N, k)
            assert y == expected_y


# ---- End-to-end engine smoke for each new node ---------------------------


_ENGINE_SMOKE_NODES = [
    ("quantity.compare_counts.v1", 2 * 16, 3),
    ("quantity.estimate_count.v1", 16, 5),
    ("temporal.periodicity_detection.v1", 64, 5),
    ("temporal.next_event_prediction.v1", 16 * 5, 4),
    ("analogy.copycat.v1", 3 * 16, 16),
    ("analogy.induction_rule_from_examples.v1", 8 * 12, 6),
]


@pytest.mark.parametrize("node_id,in_features,num_classes", _ENGINE_SMOKE_NODES)
def test_engine_runs_one_epoch_on_new_node(
    monkeypatch, tmp_path, node_id, in_features, num_classes
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    # Shrink the generator sizes so the smoke test stays snappy.
    from core import node_loader as _loader

    real_load_node = _loader.load_node

    def small_load_node(stage_id: str) -> dict:
        node = real_load_node(stage_id)
        if node["id"] == node_id:
            node = dict(node)
            gen = dict(node.get("generator") or {})
            gen["train_size"] = 64
            gen["val_size"] = 32
            gen["test_size"] = 32
            node["generator"] = gen
        return node

    monkeypatch.setattr("core.engine.load_node", small_load_node)

    model = _TinyMLP(in_features=in_features, num_classes=num_classes)
    results = curriculumkit.run(
        [node_id],
        model=model,
        max_epochs=1,
        batch_size=8,
        device="cpu",
        save_checkpoints=False,
        trace_dir=False,
    )

    assert len(results) == 1
    assert results[0].node_id == node_id
    assert results[0].epochs_run == 1
    history = results[0].metrics_history
    assert history and history[0]["train_loss"] >= 0.0
    assert math.isfinite(history[0]["train_loss"])
