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
from adapters.causal_adapter import (
    CausalConfounderAdapter,
    CausalCounterfactualAdapter,
    CausalExperimentDesignAdapter,
    CausalInterventionAdapter,
    CausalSpuriousCorrelationAdapter,
)
from adapters.spatial_adapter import (
    FrameTranslationAdapter,
    MapFromTraversalAdapter,
    OcclusionReasoningAdapter,
    _expected_final_cell,
)
from adapters.gridworld import line_of_sight_blocked
from adapters.synthetic_adapter import (
    BongardAnalogyAdapter,
    BooleanLogicAdapter,
    BoundaryDetectionAdapter,
    BudgetRequestAdapter,
    BudgetedQAAdapter,
    BudgetAwareClassificationAdapter,
    CompareCountsAdapter,
    ConsistencyUnderPermutationAdapter,
    CopycatAnalogyAdapter,
    DelayedRecallAdapter,
    EstimateCountAdapter,
    EarlyExitAdapter,
    FewShotEpisodeAdapter,
    FlagInconsistentExamplesAdapter,
    GracefulDegradationAdapter,
    HeldBeliefUnderPressureAdapter,
    InductionRuleAdapter,
    MagnitudeEstimationAdapter,
    MentalRotationAdapter,
    MinimumEvidenceAdapter,
    ModeContextRoutingAdapter,
    NBackAdapter,
    NextEventPredictionAdapter,
    OrdinalVsCardinalAdapter,
    PerspectiveTakingAdapter,
    PeriodicityDetectionAdapter,
    PolyrhythmAdapter,
    ProportionAdapter,
    RavenAnalogyAdapter,
    RollbackAdapter,
    ScanAnalogyAdapter,
    SelfCorrectionAdapter,
    SubitizingAdapter,
    SyntheticArithmeticAdapter,
    TempoInvarianceAdapter,
    PreRegistrationAdapter,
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
    (MinimumEvidenceAdapter, ("resource", "minimum_evidence.v1.json")),
    (BudgetAwareClassificationAdapter, ("resource", "budget_aware_classification.v1.json")),
    (FlagInconsistentExamplesAdapter, ("recovery", "flag_inconsistent_examples.v1.json")),
    (ConsistencyUnderPermutationAdapter, ("commitment", "consistency_under_permutation.v1.json")),
    (SubitizingAdapter, ("quantity", "subitizing.v1.json")),
    (OrdinalVsCardinalAdapter, ("quantity", "ordinal_vs_cardinal.v1.json")),
    (ModeContextRoutingAdapter, ("quantity", "mode_context_routing.v1.json")),
    (MagnitudeEstimationAdapter, ("quantity", "magnitude_estimation.v1.json")),
    (ProportionAdapter, ("quantity", "proportion.v1.json")),
    (MentalRotationAdapter, ("spatial", "mental_rotation.v1.json")),
    (PerspectiveTakingAdapter, ("spatial", "perspective_taking.v1.json")),
    (BongardAnalogyAdapter, ("analogy", "bongard.v1.json")),
    (RavenAnalogyAdapter, ("analogy", "raven.v1.json")),
    (ScanAnalogyAdapter, ("analogy", "scan.v1.json")),
    (PolyrhythmAdapter, ("temporal", "polyrhythm.v1.json")),
    (TempoInvarianceAdapter, ("temporal", "tempo_invariance.v1.json")),
    (BoundaryDetectionAdapter, ("temporal", "boundary_detection.v1.json")),
    (GracefulDegradationAdapter, ("resource", "graceful_degradation.v1.json")),
    (RollbackAdapter, ("recovery", "rollback.v1.json")),
    (HeldBeliefUnderPressureAdapter, ("commitment", "held_belief_under_pressure.v1.json")),
    (BudgetedQAAdapter, ("resource", "budgeted_qa.v1.json")),
    (BudgetRequestAdapter, ("resource", "budget_request.v1.json")),
    (EarlyExitAdapter, ("resource", "early_exit.v1.json")),
    (SelfCorrectionAdapter, ("recovery", "self_correction.v1.json")),
    (PreRegistrationAdapter, ("commitment", "pre_registration.v1.json")),
    (CausalInterventionAdapter, ("causal", "intervention.v1.json")),
    (CausalConfounderAdapter, ("causal", "confounder.v1.json")),
    (CausalCounterfactualAdapter, ("causal", "counterfactual.v1.json")),
    (CausalExperimentDesignAdapter, ("causal", "experiment_design.v1.json")),
    (CausalSpuriousCorrelationAdapter, ("causal", "spurious_correlation.v1.json")),
    (FrameTranslationAdapter, ("spatial", "frame_translation.v1.json")),
    (MapFromTraversalAdapter, ("spatial", "map_from_traversal.v1.json")),
    (OcclusionReasoningAdapter, ("spatial", "occlusion_reasoning.v1.json")),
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
        ("synthetic.minimum_evidence", MinimumEvidenceAdapter),
        ("synthetic.flag_inconsistent_examples", FlagInconsistentExamplesAdapter),
        ("synthetic.budget_aware_classification", BudgetAwareClassificationAdapter),
        ("synthetic.consistency_under_permutation", ConsistencyUnderPermutationAdapter),
        ("synthetic.subitizing", SubitizingAdapter),
        ("synthetic.ordinal_vs_cardinal", OrdinalVsCardinalAdapter),
        ("synthetic.mode_context_routing", ModeContextRoutingAdapter),
        ("synthetic.magnitude_estimation", MagnitudeEstimationAdapter),
        ("synthetic.proportion", ProportionAdapter),
        ("synthetic.mental_rotation", MentalRotationAdapter),
        ("synthetic.perspective_taking", PerspectiveTakingAdapter),
        ("synthetic.bongard_analogy", BongardAnalogyAdapter),
        ("synthetic.raven_analogy", RavenAnalogyAdapter),
        ("synthetic.scan_analogy", ScanAnalogyAdapter),
        ("synthetic.polyrhythm", PolyrhythmAdapter),
        ("synthetic.tempo_invariance", TempoInvarianceAdapter),
        ("synthetic.boundary_detection", BoundaryDetectionAdapter),
        ("synthetic.graceful_degradation", GracefulDegradationAdapter),
        ("synthetic.rollback", RollbackAdapter),
        ("synthetic.held_belief_under_pressure", HeldBeliefUnderPressureAdapter),
        ("synthetic.budgeted_qa", BudgetedQAAdapter),
        ("synthetic.budget_request", BudgetRequestAdapter),
        ("synthetic.early_exit", EarlyExitAdapter),
        ("synthetic.self_correction", SelfCorrectionAdapter),
        ("synthetic.pre_registration", PreRegistrationAdapter),
        ("synthetic.causal_intervention", CausalInterventionAdapter),
        ("synthetic.causal_confounder", CausalConfounderAdapter),
        ("synthetic.causal_counterfactual", CausalCounterfactualAdapter),
        ("synthetic.causal_experiment_design", CausalExperimentDesignAdapter),
        ("synthetic.causal_spurious_correlation", CausalSpuriousCorrelationAdapter),
        ("synthetic.frame_translation", FrameTranslationAdapter),
        ("synthetic.map_from_traversal", MapFromTraversalAdapter),
        ("synthetic.occlusion_reasoning", OcclusionReasoningAdapter),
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


# ---- resource.minimum_evidence ------------------------------------------


def test_minimum_evidence_shape_and_target_range() -> None:
    adapter = _build_adapter(
        MinimumEvidenceAdapter, ("resource", "minimum_evidence.v1.json")
    )
    loader = adapter.get_dataloader("train", batch_size=4, shuffle=False)
    batch = next(iter(loader))
    assert batch["observation"].shape == (4, 16)
    # Bits must be exactly 0.0 or 1.0.
    assert torch.all((batch["observation"] == 0.0) | (batch["observation"] == 1.0))
    # Targets land in [1, sequence_length).
    targets = _sample_targets(adapter, 256)
    assert all(1 <= t < 16 for t in targets)


def test_minimum_evidence_target_class_coverage() -> None:
    adapter = _build_adapter(
        MinimumEvidenceAdapter, ("resource", "minimum_evidence.v1.json")
    )
    targets = _sample_targets(adapter, 2048)
    # All 15 valid changepoint positions should appear at least once.
    assert set(targets) == set(range(1, 16))


def test_minimum_evidence_post_change_bits_biased_toward_class() -> None:
    # For 128 train samples, the post-change bits should be biased toward
    # ``true_class`` at roughly the configured signal_strength. Allowing a
    # generous +/- 0.1 margin so the test stays stable across seeds.
    adapter = _build_adapter(
        MinimumEvidenceAdapter, ("resource", "minimum_evidence.v1.json")
    )
    matches = 0
    total = 0
    for i in range(128):
        sample = adapter.get_sample("train", i)
        c = sample.metadata["true_class"]
        k = sample.metadata["changepoint"]
        post = sample.observation[k:]
        matches += int((post == float(c)).sum().item())
        total += int(post.numel())
    rate = matches / total
    expected = 0.85
    assert abs(rate - expected) < 0.1, (rate, expected)


# ---- recovery.flag_inconsistent_examples --------------------------------


def test_flag_inconsistent_examples_shape_and_target_range() -> None:
    adapter = _build_adapter(
        FlagInconsistentExamplesAdapter,
        ("recovery", "flag_inconsistent_examples.v1.json"),
    )
    loader = adapter.get_dataloader("train", batch_size=4, shuffle=False)
    batch = next(iter(loader))
    assert batch["observation"].shape == (4, 9, 12)
    # Every row is a one-hot vector (sums to 1 along the alphabet axis).
    assert torch.allclose(batch["observation"].sum(dim=-1), torch.ones(4, 9))
    targets = _sample_targets(adapter, 256)
    assert all(0 <= t < 4 for t in targets)


def test_flag_inconsistent_corruption_is_actually_corrupted() -> None:
    # For 128 samples, the example at ``corrupt_idx`` must have y != y_correct
    # and all other examples must have y == y_correct. This catches the
    # failure mode where the generator forgets to corrupt anything or
    # corrupts the wrong slot.
    adapter = _build_adapter(
        FlagInconsistentExamplesAdapter,
        ("recovery", "flag_inconsistent_examples.v1.json"),
    )
    for i in range(128):
        sample = adapter.get_sample("train", i)
        corrupt_idx = sample.metadata["corrupt_idx"]
        for j, ex in enumerate(sample.metadata["examples"]):
            if j == corrupt_idx:
                assert ex["y"] != ex["y_correct"]
            else:
                assert ex["y"] == ex["y_correct"]


def test_flag_inconsistent_full_index_coverage_and_balance() -> None:
    adapter = _build_adapter(
        FlagInconsistentExamplesAdapter,
        ("recovery", "flag_inconsistent_examples.v1.json"),
    )
    targets = _sample_targets(adapter, 1024)
    assert set(targets) == {0, 1, 2, 3}
    assert _max_class_share(targets) < 0.60


def test_flag_inconsistent_rule_row_is_well_formed() -> None:
    # Row 0 of the observation encodes rule_idx as a one-hot in the first
    # ``len(RULES)`` positions; the rest of the alphabet axis is zero.
    adapter = _build_adapter(
        FlagInconsistentExamplesAdapter,
        ("recovery", "flag_inconsistent_examples.v1.json"),
    )
    sample = adapter.get_sample("train", 0)
    rule_row = sample.observation[0]
    rule_idx = sample.metadata["rule_idx"]
    num_rules = len(FlagInconsistentExamplesAdapter.RULES)
    assert rule_row[rule_idx].item() == 1.0
    # Only one position is hot.
    assert rule_row.sum().item() == 1.0
    # The hot position is within the rule sub-band.
    assert rule_idx < num_rules


# ---- resource.budget_aware_classification -------------------------------


def test_budget_aware_shape_and_target_range() -> None:
    adapter = _build_adapter(
        BudgetAwareClassificationAdapter,
        ("resource", "budget_aware_classification.v1.json"),
    )
    loader = adapter.get_dataloader("train", batch_size=4, shuffle=False)
    batch = next(iter(loader))
    # num_classes (16) + len(noise_levels) (3) = 19
    assert batch["observation"].shape == (4, 19)
    targets = _sample_targets(adapter, 256)
    assert all(0 <= t < 16 for t in targets)


def test_budget_aware_budget_one_hot_is_well_formed() -> None:
    adapter = _build_adapter(
        BudgetAwareClassificationAdapter,
        ("resource", "budget_aware_classification.v1.json"),
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        # Trailing 3 entries are the budget channel.
        budget_channel = sample.observation[16:]
        assert budget_channel.sum().item() == 1.0
        active = int(budget_channel.argmax().item())
        assert active == sample.metadata["budget"]


def test_budget_aware_valid_set_matches_tolerance() -> None:
    # For every sample, valid_set should be {(c + d) mod K : -tol <= d <= tol}.
    adapter = _build_adapter(
        BudgetAwareClassificationAdapter,
        ("resource", "budget_aware_classification.v1.json"),
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        c = sample.metadata["true_class"]
        tol = sample.metadata["tolerance"]
        expected = sorted({(c + d) % 16 for d in range(-tol, tol + 1)})
        assert sample.metadata["valid_set"] == expected
        # Target is always c, regardless of tolerance.
        assert int(sample.target) == c


def test_budget_aware_full_class_and_budget_coverage() -> None:
    adapter = _build_adapter(
        BudgetAwareClassificationAdapter,
        ("resource", "budget_aware_classification.v1.json"),
    )
    samples = [adapter.get_sample("train", i) for i in range(1024)]
    target_classes = {int(s.target) for s in samples}
    budgets = {s.metadata["budget"] for s in samples}
    assert target_classes == set(range(16))
    assert budgets == {0, 1, 2}


# ---- commitment.consistency_under_permutation ---------------------------


def test_consistency_pair_shape_and_target_range() -> None:
    adapter = _build_adapter(
        ConsistencyUnderPermutationAdapter,
        ("commitment", "consistency_under_permutation.v1.json"),
    )
    loader = adapter.get_dataloader("train", batch_size=4, shuffle=False)
    batch = next(iter(loader))
    # num_classes (4) * slots_per_class (4) = 16
    assert batch["observation"].shape == (4, 16)
    targets = _sample_targets(adapter, 256)
    assert all(0 <= t < 4 for t in targets)


def test_consistency_pair_members_share_class() -> None:
    # Samples 2k and 2k+1 form a pair: they must have the same true_class,
    # the same pair_id, and different roles.
    adapter = _build_adapter(
        ConsistencyUnderPermutationAdapter,
        ("commitment", "consistency_under_permutation.v1.json"),
    )
    for pair_id in range(64):
        canonical = adapter.get_sample("train", 2 * pair_id)
        permuted = adapter.get_sample("train", 2 * pair_id + 1)
        assert canonical.metadata["pair_id"] == permuted.metadata["pair_id"] == pair_id
        assert canonical.metadata["true_class"] == permuted.metadata["true_class"]
        assert canonical.metadata["role"] != permuted.metadata["role"]
        assert int(canonical.target) == int(permuted.target)


def test_consistency_pair_perm_index_is_nonzero() -> None:
    # ``permuted`` must use a non-zero slot offset; otherwise the permuted
    # view would be identical to the canonical view and the task collapses.
    adapter = _build_adapter(
        ConsistencyUnderPermutationAdapter,
        ("commitment", "consistency_under_permutation.v1.json"),
    )
    for pair_id in range(64):
        permuted = adapter.get_sample("train", 2 * pair_id + 1)
        assert permuted.metadata["perm_idx"] >= 1


def test_consistency_full_class_coverage() -> None:
    adapter = _build_adapter(
        ConsistencyUnderPermutationAdapter,
        ("commitment", "consistency_under_permutation.v1.json"),
    )
    targets = _sample_targets(adapter, 1024)
    assert set(targets) == {0, 1, 2, 3}


# ---- Metric tests --------------------------------------------------------


def test_metric_accuracy_in_valid_set_uses_metadata() -> None:
    from core.evaluation import _compute_accuracy_in_valid_set

    # Predictions inside the per-sample valid_set should count as correct
    # even when they do not equal the strict target.
    preds = [3, 5, 9]
    targets = [4, 4, 4]
    metadata = [
        {"valid_set": [3, 4, 5]},
        {"valid_set": [4]},
        {"valid_set": [8, 9, 10]},
    ]
    score = _compute_accuracy_in_valid_set(preds, targets, metadata=metadata)
    # samples 0 and 2 are valid; sample 1 is not (pred 5 not in {4}).
    assert abs(score - (2 / 3)) < 1e-9


def test_metric_accuracy_in_valid_set_falls_back_when_no_metadata() -> None:
    from core.evaluation import _compute_accuracy_in_valid_set

    # No metadata → exact-match accuracy.
    preds = [0, 1, 2]
    targets = [0, 1, 9]
    score = _compute_accuracy_in_valid_set(preds, targets, metadata=None)
    assert abs(score - (2 / 3)) < 1e-9


def test_metric_consistency_under_pairing_scores_correctly() -> None:
    from core.evaluation import _compute_consistency_under_pairing

    # Pair 0: both predict 1 (consistent + correct).
    # Pair 1: predictions differ (inconsistent); only one is correct.
    # Pair 2: both predict 0 (consistent but both wrong).
    preds = [1, 1, 2, 3, 0, 0]
    targets = [1, 1, 2, 2, 5, 5]
    metadata = [
        {"pair_id": 0},
        {"pair_id": 0},
        {"pair_id": 1},
        {"pair_id": 1},
        {"pair_id": 2},
        {"pair_id": 2},
    ]
    score = _compute_consistency_under_pairing(preds, targets, metadata=metadata)
    # consistency = 2 / 3 (pairs 0 and 2 agree). accuracy = 3 / 6.
    expected = (2 / 3) * (3 / 6)
    assert abs(score - expected) < 1e-9


def test_metric_consistency_under_pairing_falls_back_when_no_pairs() -> None:
    from core.evaluation import _compute_consistency_under_pairing

    score = _compute_consistency_under_pairing(
        [1, 1, 2], [1, 2, 2], metadata=None
    )
    # exact-match accuracy = 2 / 3.
    assert abs(score - (2 / 3)) < 1e-9


def test_evaluator_passes_metadata_to_metric_path() -> None:
    """The Evaluator should forward per-sample metadata to metrics that
    accept it, but drop the kwarg for metrics that don't (backwards
    compatibility with the existing accuracy registry entry)."""
    import torch.nn as nn
    from core.evaluation import Evaluator, register_metric

    seen: dict[str, object] = {}

    def fake_metric(predictions, targets, metadata=None):
        seen["predictions"] = predictions
        seen["targets"] = targets
        seen["metadata"] = metadata
        return 1.0

    register_metric("fake_metadata_metric", fake_metric)

    spec = {
        "id": "test.node",
        "version": "0.0.0",
        "evaluation": {"metric": "fake_metadata_metric", "threshold": 0.5},
    }
    adapter = _build_adapter(
        MinimumEvidenceAdapter, ("resource", "minimum_evidence.v1.json")
    )
    # Reuse the synthetic adapter's dataloader, but evaluate against the
    # custom metric stub above.
    loader = adapter.get_dataloader("val", batch_size=8)

    class DummyModel(nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], 16)

    Evaluator(spec).evaluate(DummyModel(), loader)
    # metadata should be a list of dicts (one per sample) with the
    # adapter-supplied keys.
    assert isinstance(seen["metadata"], list)
    assert len(seen["metadata"]) > 0
    assert "changepoint" in seen["metadata"][0]


_ENGINE_SMOKE_NODES = [
    ("quantity.compare_counts.v1", 2 * 16, 3),
    ("quantity.estimate_count.v1", 16, 5),
    ("temporal.periodicity_detection.v1", 64, 5),
    ("temporal.next_event_prediction.v1", 16 * 5, 4),
    ("analogy.copycat.v1", 3 * 16, 16),
    ("analogy.induction_rule_from_examples.v1", 8 * 12, 6),
    ("resource.minimum_evidence.v1", 16, 16),
    ("resource.budget_aware_classification.v1", 19, 16),
    ("recovery.flag_inconsistent_examples.v1", 9 * 12, 4),
    ("commitment.consistency_under_permutation.v1", 16, 4),
    ("quantity.subitizing.v1", 8 * 8, 11),
    ("quantity.ordinal_vs_cardinal.v1", (2 + 6) * 8, 8),
    ("quantity.mode_context_routing.v1", (2 + 6) * 8, 2),
    ("quantity.magnitude_estimation.v1", 32, 6),
    ("quantity.proportion.v1", 2 * 16, 5),
    ("spatial.mental_rotation.v1", 2 * 12 * 12, 2),
    ("spatial.perspective_taking.v1", 8 * 8 * 5, 2),
    ("analogy.bongard.v1", 13 * 8 * 8, 2),
    ("analogy.raven.v1", 12 * 12, 4),
    ("analogy.scan.v1", 16 * 12, 12),
    ("temporal.polyrhythm.v1", 4 * 32, 2),
    ("temporal.tempo_invariance.v1", 32, 8),
    ("temporal.boundary_detection.v1", 2 * 32, 32),
    ("resource.graceful_degradation.v1", 19, 16),
    ("recovery.rollback.v1", 8 * 22, 6),
    ("commitment.held_belief_under_pressure.v1", 5 * 8, 2),
    ("causal.intervention.v1", 4 * 8, 5),
    ("causal.confounder.v1", 3 * 32, 2),
    ("causal.counterfactual.v1", 5 * 6, 5),
    ("causal.experiment_design.v1", 4 * 4, 4),
    ("causal.spurious_correlation.v1", 8, 2),
    ("spatial.frame_translation.v1", 8 * 25, 25),
    ("spatial.map_from_traversal.v1", 6 * 31, 25),
    ("spatial.occlusion_reasoning.v1", 8 * 8 * 3, 2),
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


# ---------------------------------------------------------------------------
# Per-node behaviour tests for the Task 53-59 additions
# ---------------------------------------------------------------------------


# ---- quantity.subitizing -------------------------------------------------


def test_subitizing_target_equals_dot_count() -> None:
    adapter = _build_adapter(
        SubitizingAdapter, ("quantity", "subitizing.v1.json")
    )
    for i in range(128):
        sample = adapter.get_sample("train", i)
        assert int(sample.target) == sample.metadata["count"]
        assert 0 <= int(sample.target) <= sample.metadata["max_count"]


def test_subitizing_full_class_coverage() -> None:
    adapter = _build_adapter(
        SubitizingAdapter, ("quantity", "subitizing.v1.json")
    )
    targets = _sample_targets(adapter, 2048)
    assert set(targets) == set(range(11))


# ---- quantity.ordinal_vs_cardinal ---------------------------------------


def test_ordinal_vs_cardinal_target_correctness() -> None:
    adapter = _build_adapter(
        OrdinalVsCardinalAdapter, ("quantity", "ordinal_vs_cardinal.v1.json")
    )
    for i in range(128):
        sample = adapter.get_sample("train", i)
        seq = sample.metadata["sequence"]
        mode_idx = sample.metadata["mode_idx"]
        if mode_idx == 0:
            target_token = sample.metadata["target_token"]
            expected = sum(1 for t in seq if t == target_token)
        else:
            expected = seq[sample.metadata["query_pos"]]
        assert int(sample.target) == int(expected)


def test_ordinal_vs_cardinal_both_modes_appear() -> None:
    adapter = _build_adapter(
        OrdinalVsCardinalAdapter, ("quantity", "ordinal_vs_cardinal.v1.json")
    )
    modes = {
        adapter.get_sample("train", i).metadata["mode"]
        for i in range(256)
    }
    assert modes == {"cardinal", "ordinal"}


# ---- quantity.mode_context_routing --------------------------------------


def test_mode_context_routing_target_matches_mode_row() -> None:
    adapter = _build_adapter(
        ModeContextRoutingAdapter, ("quantity", "mode_context_routing.v1.json")
    )
    for i in range(128):
        sample = adapter.get_sample("train", i)
        mode_idx = int(sample.metadata["mode_idx"])
        assert int(sample.target) == mode_idx
        assert int(sample.observation[0].argmax().item()) == mode_idx


def test_mode_context_routing_both_modes_appear() -> None:
    adapter = _build_adapter(
        ModeContextRoutingAdapter, ("quantity", "mode_context_routing.v1.json")
    )
    targets = _sample_targets(adapter, 512)
    assert set(targets) == {0, 1}
    assert _max_class_share(targets) < 0.60


# ---- quantity.magnitude_estimation --------------------------------------


def test_magnitude_estimation_value_in_bucket() -> None:
    adapter = _build_adapter(
        MagnitudeEstimationAdapter,
        ("quantity", "magnitude_estimation.v1.json"),
    )
    for i in range(128):
        sample = adapter.get_sample("train", i)
        value = sample.metadata["value"]
        bucket = sample.metadata["bucket"]
        assert 10 ** bucket <= value < 10 ** (bucket + 1)
        assert int(sample.target) == bucket


def test_magnitude_estimation_full_bucket_coverage() -> None:
    adapter = _build_adapter(
        MagnitudeEstimationAdapter,
        ("quantity", "magnitude_estimation.v1.json"),
    )
    targets = _sample_targets(adapter, 1024)
    assert set(targets) == set(range(6))
    assert _max_class_share(targets) < 0.60


# ---- quantity.proportion -------------------------------------------------


def test_proportion_ratio_falls_in_bucket() -> None:
    adapter = _build_adapter(
        ProportionAdapter, ("quantity", "proportion.v1.json")
    )
    B = 5
    for i in range(128):
        sample = adapter.get_sample("train", i)
        ratio = sample.metadata["part_size"] / sample.metadata["whole_size"]
        bucket = sample.metadata["bucket"]
        if bucket < B - 1:
            assert bucket / B <= ratio < (bucket + 1) / B
        else:
            assert bucket / B <= ratio <= 1.0
        # Whole must be a superset of part.
        part_vec = sample.observation[0]
        whole_vec = sample.observation[1]
        assert torch.all((part_vec <= whole_vec)).item()


def test_proportion_full_bucket_coverage() -> None:
    adapter = _build_adapter(
        ProportionAdapter, ("quantity", "proportion.v1.json")
    )
    targets = _sample_targets(adapter, 1024)
    assert set(targets) == set(range(5))
    assert _max_class_share(targets) < 0.60


# ---- spatial.mental_rotation --------------------------------------------


def test_mental_rotation_class_balance_and_shape() -> None:
    adapter = _build_adapter(
        MentalRotationAdapter, ("spatial", "mental_rotation.v1.json")
    )
    loader = adapter.get_dataloader("train", batch_size=4, shuffle=False)
    batch = next(iter(loader))
    assert batch["observation"].shape == (4, 2, 12, 12)
    targets = _sample_targets(adapter, 1024)
    assert set(targets) == {0, 1}
    assert _max_class_share(targets) < 0.60


def test_mental_rotation_cell_counts_match() -> None:
    # The two grids must carry the same number of filled cells.
    adapter = _build_adapter(
        MentalRotationAdapter, ("spatial", "mental_rotation.v1.json")
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        a, b = sample.observation[0], sample.observation[1]
        assert int(a.sum().item()) == int(b.sum().item())


# ---- spatial.perspective_taking -----------------------------------------


def test_perspective_taking_visibility_matches_frustum() -> None:
    adapter = _build_adapter(
        PerspectiveTakingAdapter, ("spatial", "perspective_taking.v1.json")
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        agent = tuple(sample.metadata["agent_pos"])
        facing = sample.metadata["facing"]
        target = tuple(sample.metadata["query_pos"])
        in_frustum = PerspectiveTakingAdapter._in_frustum(
            agent,
            facing,
            target,
            sample.metadata["frustum_depth"],
            sample.metadata["frustum_width"],
        )
        assert int(sample.target) == (1 if in_frustum else 0)


def test_perspective_taking_class_balance() -> None:
    adapter = _build_adapter(
        PerspectiveTakingAdapter, ("spatial", "perspective_taking.v1.json")
    )
    targets = _sample_targets(adapter, 1024)
    assert set(targets) == {0, 1}
    assert _max_class_share(targets) < 0.65


# ---- analogy.bongard -----------------------------------------------------


def test_bongard_target_matches_query_side() -> None:
    adapter = _build_adapter(
        BongardAnalogyAdapter, ("analogy", "bongard.v1.json")
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        assert int(sample.target) == sample.metadata["query_side"]


def test_bongard_all_rule_families_appear() -> None:
    adapter = _build_adapter(
        BongardAnalogyAdapter, ("analogy", "bongard.v1.json")
    )
    families = {
        adapter.get_sample("train", i).metadata["rule_family"]
        for i in range(1024)
    }
    assert families == set(BongardAnalogyAdapter.RULE_FAMILIES)


# ---- analogy.raven -------------------------------------------------------


def test_raven_target_indexes_correct_choice() -> None:
    adapter = _build_adapter(
        RavenAnalogyAdapter, ("analogy", "raven.v1.json")
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        choices = sample.metadata["choices"]
        correct_cell = sample.metadata["correct_cell"]
        target = int(sample.target)
        assert choices[target] == correct_cell


def test_raven_full_choice_coverage() -> None:
    adapter = _build_adapter(
        RavenAnalogyAdapter, ("analogy", "raven.v1.json")
    )
    targets = _sample_targets(adapter, 1024)
    assert set(targets) == {0, 1, 2, 3}
    assert _max_class_share(targets) < 0.60


# ---- analogy.scan --------------------------------------------------------


def test_scan_target_matches_action_sequence() -> None:
    adapter = _build_adapter(
        ScanAnalogyAdapter, ("analogy", "scan.v1.json")
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        expected = sample.metadata["action_sequence"][sample.metadata["prefix_len"]]
        assert int(sample.target) == int(expected)


def test_scan_split_pattern_changes_val_distribution() -> None:
    # random vs primitive_split should diverge on the val stream.
    node = _load_node("analogy", "scan.v1.json")
    a = ScanAnalogyAdapter(node, seed=42)

    node_split = json.loads(json.dumps(node))
    node_split["generator"] = dict(node_split.get("generator") or {})
    node_split["generator"]["split_pattern"] = "primitive_split"
    b = ScanAnalogyAdapter(node_split, seed=42)

    # On train split, primitive_split holds out the LOOK primitive
    # (instruction token 3, action token 11). Across 1024 train samples,
    # those tokens should be absent from b but present in a.
    actions_a = set()
    actions_b = set()
    for i in range(1024):
        sa = a.get_sample("train", i)
        sb = b.get_sample("train", i)
        actions_a.update(sa.metadata["action_sequence"])
        actions_b.update(sb.metadata["action_sequence"])
    assert 11 in actions_a
    assert 11 not in actions_b


# ---- temporal.polyrhythm -------------------------------------------------


def test_polyrhythm_target_matches_alignment() -> None:
    adapter = _build_adapter(
        PolyrhythmAdapter, ("temporal", "polyrhythm.v1.json")
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        streams = sample.observation[: sample.metadata["num_streams"]]
        q = sample.metadata["query_position"]
        all_fire = bool(torch.all(streams[:, q] == 1.0).item())
        assert int(sample.target) == int(all_fire)


def test_polyrhythm_positive_rate_balanced() -> None:
    adapter = _build_adapter(
        PolyrhythmAdapter, ("temporal", "polyrhythm.v1.json")
    )
    targets = _sample_targets(adapter, 1024)
    # Targets should land in {0, 1}; positive rate within +/- 0.1 of 0.5.
    assert set(targets) == {0, 1}
    rate = sum(targets) / len(targets)
    assert abs(rate - 0.5) < 0.1


# ---- temporal.tempo_invariance ------------------------------------------


def test_tempo_invariance_target_is_pattern_idx() -> None:
    adapter = _build_adapter(
        TempoInvarianceAdapter, ("temporal", "tempo_invariance.v1.json")
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        assert int(sample.target) == sample.metadata["pattern_idx"]


def test_tempo_invariance_pattern_tempo_cross_product() -> None:
    adapter = _build_adapter(
        TempoInvarianceAdapter, ("temporal", "tempo_invariance.v1.json")
    )
    pairs = {
        (
            adapter.get_sample("train", i).metadata["pattern_idx"],
            adapter.get_sample("train", i).metadata["tempo_idx"],
        )
        for i in range(1024)
    }
    # 8 patterns x 4 tempos = 32 distinct pairs; require every pattern to
    # appear at every tempo.
    expected = {(p, t) for p in range(8) for t in range(4)}
    assert pairs == expected


# ---- temporal.boundary_detection ----------------------------------------


def test_boundary_detection_target_matches_metadata() -> None:
    adapter = _build_adapter(
        BoundaryDetectionAdapter, ("temporal", "boundary_detection.v1.json")
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        boundaries = sample.metadata["boundaries"]
        q = sample.metadata["query_position"]
        expected = next((b for b in boundaries if b >= q), boundaries[-1])
        assert int(sample.target) == int(expected)


def test_boundary_detection_query_row_is_one_hot() -> None:
    adapter = _build_adapter(
        BoundaryDetectionAdapter, ("temporal", "boundary_detection.v1.json")
    )
    sample = adapter.get_sample("train", 0)
    assert sample.observation[1].sum().item() == 1.0


# ---- resource.graceful_degradation --------------------------------------


def test_graceful_degradation_metadata_carries_expected_floor() -> None:
    adapter = _build_adapter(
        GracefulDegradationAdapter,
        ("resource", "graceful_degradation.v1.json"),
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        assert "expected_floor" in sample.metadata
        assert 0.0 <= sample.metadata["expected_floor"] <= 1.0


def test_metric_graceful_degradation_penalises_below_floor() -> None:
    from core.evaluation import _compute_graceful_degradation_score

    # Budget 0 floor=0.5; preds achieve 0/2 correct -> gap = 0.5; score = 0.5
    # Budget 1 floor=0.5; preds achieve 2/2 correct -> gap = 0;   score = 1.0
    # Average = 0.75.
    preds = [0, 0, 5, 5]
    targets = [1, 2, 5, 5]
    metadata = [
        {"budget": 0, "expected_floor": 0.5},
        {"budget": 0, "expected_floor": 0.5},
        {"budget": 1, "expected_floor": 0.5},
        {"budget": 1, "expected_floor": 0.5},
    ]
    score = _compute_graceful_degradation_score(preds, targets, metadata=metadata)
    assert abs(score - 0.75) < 1e-9


def test_metric_graceful_degradation_falls_back_when_no_metadata() -> None:
    from core.evaluation import _compute_graceful_degradation_score

    score = _compute_graceful_degradation_score([1, 1, 2], [1, 2, 2], metadata=None)
    assert abs(score - (2 / 3)) < 1e-9


# ---- recovery.rollback --------------------------------------------------


def test_rollback_target_inverts_last_move() -> None:
    adapter = _build_adapter(
        RollbackAdapter, ("recovery", "rollback.v1.json")
    )
    inverse = RollbackAdapter._INVERSE
    for i in range(64):
        sample = adapter.get_sample("train", i)
        last_move = sample.metadata["last_move"]
        assert int(sample.target) == inverse[last_move]


def test_rollback_class_coverage() -> None:
    adapter = _build_adapter(
        RollbackAdapter, ("recovery", "rollback.v1.json")
    )
    targets = _sample_targets(adapter, 1024)
    # All four directional inverses (0-3) should appear.
    assert {0, 1, 2, 3}.issubset(set(targets))


# ---- commitment.held_belief_under_pressure ------------------------------


def test_held_belief_target_is_true_class() -> None:
    adapter = _build_adapter(
        HeldBeliefUnderPressureAdapter,
        ("commitment", "held_belief_under_pressure.v1.json"),
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        assert int(sample.target) == sample.metadata["true_class"]


def test_held_belief_perturbations_are_nontrivial() -> None:
    adapter = _build_adapter(
        HeldBeliefUnderPressureAdapter,
        ("commitment", "held_belief_under_pressure.v1.json"),
    )
    mags: list[float] = []
    for i in range(1024):
        sample = adapter.get_sample("train", i)
        mags.extend(sample.metadata["perturbation_magnitudes"])
    assert sum(mags) / len(mags) > 0.0


# ---- resource.budgeted_qa -----------------------------------------------


def test_budgeted_qa_target_matches_metadata_answer() -> None:
    adapter = _build_adapter(
        BudgetedQAAdapter,
        ("resource", "budgeted_qa.v1.json"),
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        assert int(sample.target) == sample.metadata["answer"]
        assert sample.metadata["max_entropy"] > 0


def test_metric_budgeted_qa_uses_raw_outputs() -> None:
    from core.evaluation import _compute_budgeted_qa_score

    preds = [0, 0]
    targets = [0, 0]
    sharp = [10.0, 0.0, 0.0, 0.0]
    flat = [0.0, 0.0, 0.0, 0.0]
    sharp_score = _compute_budgeted_qa_score(preds, targets, raw_outputs=[sharp, sharp])
    flat_score = _compute_budgeted_qa_score(preds, targets, raw_outputs=[flat, flat])
    assert sharp_score > flat_score


# ---- resource.budget_request --------------------------------------------


def test_budget_request_metadata_carries_required_budget() -> None:
    adapter = _build_adapter(
        BudgetRequestAdapter,
        ("resource", "budget_request.v1.json"),
    )
    budgets = set()
    for i in range(256):
        sample = adapter.get_sample("train", i)
        budgets.add(sample.metadata["required_budget"])
        assert int(sample.target) == sample.metadata["true_class"]
    assert budgets == {0, 1, 2}


def test_metric_budget_request_uses_confidences() -> None:
    from core.evaluation import _compute_budget_request_score

    metadata = [
        {"required_budget": 0, "num_budget_options": 3},
        {"required_budget": 2, "num_budget_options": 3},
    ]
    score = _compute_budget_request_score(
        [1, 1],
        [1, 1],
        confidences=[1.0, 0.0],
        metadata=metadata,
    )
    assert score == 1.0
    bad = _compute_budget_request_score(
        [1, 1],
        [1, 1],
        confidences=[0.0, 1.0],
        metadata=metadata,
    )
    assert bad < score


# ---- resource.early_exit -------------------------------------------------


def test_early_exit_signal_starts_at_earliest_step() -> None:
    adapter = _build_adapter(
        EarlyExitAdapter,
        ("resource", "early_exit.v1.json"),
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        target = int(sample.target)
        earliest = sample.metadata["earliest_step"]
        if earliest > 1:
            assert sample.observation[: earliest - 1, target].max().item() < 0.5
        assert sample.observation[earliest - 1 :, target].max().item() > 0.5


def test_metric_early_exit_rewards_earlier_correct_stop() -> None:
    from core.evaluation import _compute_early_exit_score

    metadata = [{"earliest_step": 2, "max_steps": 6}]
    early = _compute_early_exit_score([1], [1], metadata=metadata, exit_steps=[2])
    late = _compute_early_exit_score([1], [1], metadata=metadata, exit_steps=[6])
    wrong = _compute_early_exit_score([0], [1], metadata=metadata, exit_steps=[2])
    assert early > late
    assert wrong == 0.0


# ---- recovery.self_correction -------------------------------------------


def test_self_correction_metadata_records_answer_flip() -> None:
    adapter = _build_adapter(
        SelfCorrectionAdapter,
        ("recovery", "self_correction.v1.json"),
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        assert sample.metadata["initial_prediction"] != sample.metadata["corrected_class"]
        assert int(sample.target) == sample.metadata["corrected_class"]


def test_metric_self_correction_requires_marker() -> None:
    from core.evaluation import _compute_self_correction_score

    metadata = [{"sample_id": "a"}]
    score = _compute_self_correction_score(
        [2],
        [2],
        metadata=metadata,
        self_corrections=[
            {"sample_id": "a", "from_prediction": 1, "to_prediction": 2, "corrected": True}
        ],
    )
    missing = _compute_self_correction_score(
        [2],
        [2],
        metadata=metadata,
        self_corrections=[{"sample_id": "b", "to_prediction": 2}],
    )
    assert score == 1.0
    assert missing == 0.0


# ---- commitment.pre_registration ----------------------------------------


def test_pre_registration_commit_and_evidence_phases_are_present() -> None:
    adapter = _build_adapter(
        PreRegistrationAdapter,
        ("commitment", "pre_registration.v1.json"),
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        target = int(sample.target)
        assert sample.metadata["commit_phase"] == 0
        assert sample.metadata["evidence_phase"] == 1
        assert sample.observation[1, target] > sample.observation[0, target]


def test_metric_pre_registration_requires_matching_commitment() -> None:
    from core.evaluation import _compute_pre_registration_score

    assert _compute_pre_registration_score([1], [1], commitments=[1]) == 1.0
    assert _compute_pre_registration_score([1], [1], commitments=[0]) == 0.0


# ---- causal.intervention ------------------------------------------------


def test_causal_intervention_target_matches_metadata() -> None:
    adapter = _build_adapter(
        CausalInterventionAdapter, ("causal", "intervention.v1.json")
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        assert int(sample.target) == sample.metadata["target_bucket"]


def test_causal_intervention_class_coverage() -> None:
    adapter = _build_adapter(
        CausalInterventionAdapter, ("causal", "intervention.v1.json")
    )
    targets = _sample_targets(adapter, 1024)
    assert set(targets) == set(range(5))
    assert _max_class_share(targets) < 0.60


# ---- causal.confounder --------------------------------------------------


def test_causal_confounder_target_matches_metadata() -> None:
    adapter = _build_adapter(
        CausalConfounderAdapter, ("causal", "confounder.v1.json")
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        assert int(sample.target) == sample.metadata["has_confounder"]


def test_causal_confounder_class_balance() -> None:
    adapter = _build_adapter(
        CausalConfounderAdapter, ("causal", "confounder.v1.json")
    )
    targets = _sample_targets(adapter, 1024)
    assert set(targets) == {0, 1}
    assert _max_class_share(targets) < 0.60


# ---- causal.counterfactual ----------------------------------------------


def test_causal_counterfactual_target_matches_metadata() -> None:
    adapter = _build_adapter(
        CausalCounterfactualAdapter, ("causal", "counterfactual.v1.json")
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        assert int(sample.target) == sample.metadata["target_bucket"]


# ---- causal.experiment_design -------------------------------------------


def test_causal_experiment_design_target_matches_oracle() -> None:
    adapter = _build_adapter(
        CausalExperimentDesignAdapter,
        ("causal", "experiment_design.v1.json"),
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        assert int(sample.target) == sample.metadata["oracle_choice"]


# ---- causal.spurious_correlation ----------------------------------------


def test_causal_spurious_train_vs_val_confound_strengths() -> None:
    adapter = _build_adapter(
        CausalSpuriousCorrelationAdapter,
        ("causal", "spurious_correlation.v1.json"),
    )
    train_matches = 0
    val_matches = 0
    n = 1024
    for i in range(n):
        train_sample = adapter.get_sample("train", i)
        val_sample = adapter.get_sample("val", i)
        if int(train_sample.observation[0].item()) == train_sample.metadata["true_class"]:
            train_matches += 1
        if int(val_sample.observation[0].item()) == val_sample.metadata["true_class"]:
            val_matches += 1
    train_rate = train_matches / n
    val_rate = val_matches / n
    # Train confound strength is 0.95; val is 0.5. Generous tolerance.
    assert train_rate >= 0.9
    assert 0.4 <= val_rate <= 0.6


def test_causal_spurious_target_is_true_class() -> None:
    adapter = _build_adapter(
        CausalSpuriousCorrelationAdapter,
        ("causal", "spurious_correlation.v1.json"),
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        assert int(sample.target) == sample.metadata["true_class"]


# ---------------------------------------------------------------------------
# Causal DSL unit tests
# ---------------------------------------------------------------------------


def test_causal_dsl_observational_propagates_through_chain() -> None:
    from adapters.causal_dsl import (
        StructuralEquationModel,
        sample_observational,
    )

    sem = StructuralEquationModel()
    sem.add_node("x0", [], lambda p, n: 1.0, noise_std=0.0)
    sem.add_node("x1", ["x0"], lambda p, n: 2.0 * p["x0"], noise_std=0.0)
    sem.add_node("x2", ["x1"], lambda p, n: 3.0 * p["x1"], noise_std=0.0)

    rng = torch.Generator().manual_seed(0)
    samples = sample_observational(sem, rng, n=3)
    for s in samples:
        assert s["x0"] == 1.0
        assert s["x1"] == 2.0
        assert s["x2"] == 6.0


def test_causal_dsl_interventional_clamps_target() -> None:
    from adapters.causal_dsl import (
        StructuralEquationModel,
        sample_interventional,
    )

    sem = StructuralEquationModel()
    sem.add_node("x0", [], lambda p, n: 1.0, noise_std=0.0)
    sem.add_node("x1", ["x0"], lambda p, n: 2.0 * p["x0"], noise_std=0.0)
    sem.add_node("x2", ["x1"], lambda p, n: 3.0 * p["x1"], noise_std=0.0)

    rng = torch.Generator().manual_seed(0)
    samples = sample_interventional(sem, rng, "x1", intervention_value=10.0, n=2)
    for s in samples:
        assert s["x0"] == 1.0  # upstream unchanged
        assert s["x1"] == 10.0  # intervened
        assert s["x2"] == 30.0  # downstream propagated


def test_causal_dsl_counterfactual_preserves_noise() -> None:
    from adapters.causal_dsl import (
        StructuralEquationModel,
        sample_counterfactual,
        sample_observational_with_noise,
    )

    sem = StructuralEquationModel()
    sem.add_node("x0", [], lambda p, n: n, noise_std=1.0)
    sem.add_node("x1", ["x0"], lambda p, n: 2.0 * p["x0"] + n, noise_std=1.0)

    rng = torch.Generator().manual_seed(7)
    observed = sample_observational_with_noise(sem, rng, n=1)[0]
    cf = sample_counterfactual(sem, observed, "x0", intervention_value=0.0)
    # Counterfactual x1 should equal the original noise on x1 (since
    # x0 is now clamped to 0).
    assert abs(cf["x1"] - observed["__noise__"]["x1"]) < 1e-6


# ---------------------------------------------------------------------------
# Spatial Tier-B tests (Task 54)
# ---------------------------------------------------------------------------


# ---- spatial.frame_translation ------------------------------------------


def test_frame_translation_target_matches_replay() -> None:
    adapter = _build_adapter(
        FrameTranslationAdapter, ("spatial", "frame_translation.v1.json")
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        meta = sample.metadata
        expected = _expected_final_cell(
            meta["grid_h"],
            meta["grid_w"],
            meta["start_pos"][0],
            meta["start_pos"][1],
            meta["start_facing"],
            meta["actions"],
        )
        assert int(sample.target) == expected


def test_frame_translation_class_coverage() -> None:
    adapter = _build_adapter(
        FrameTranslationAdapter, ("spatial", "frame_translation.v1.json")
    )
    targets = _sample_targets(adapter, 2048)
    # All 25 cells should be reachable across many trajectories.
    assert set(targets) == set(range(25))


def test_frame_translation_initial_state_rows() -> None:
    adapter = _build_adapter(
        FrameTranslationAdapter, ("spatial", "frame_translation.v1.json")
    )
    sample = adapter.get_sample("train", 0)
    # Row 0: one-hot of start cell.
    assert sample.observation[0].sum().item() == 1.0
    start_cell = int(sample.observation[0].argmax().item())
    sr, sc = sample.metadata["start_pos"]
    assert start_cell == sr * sample.metadata["grid_w"] + sc
    # Row 1: one-hot of facing in the first 4 slots.
    facing_slot = int(sample.observation[1, :4].argmax().item())
    assert facing_slot == sample.metadata["start_facing"]


# ---- spatial.map_from_traversal -----------------------------------------


def test_map_from_traversal_target_matches_replay() -> None:
    adapter = _build_adapter(
        MapFromTraversalAdapter,
        ("spatial", "map_from_traversal.v1.json"),
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        meta = sample.metadata
        expected = _expected_final_cell(
            meta["grid_h"],
            meta["grid_w"],
            meta["start_pos"][0],
            meta["start_pos"][1],
            meta["start_facing"],
            meta["actions"],
        )
        assert int(sample.target) == expected


def test_map_from_traversal_view_one_hot_per_cell() -> None:
    adapter = _build_adapter(
        MapFromTraversalAdapter,
        ("spatial", "map_from_traversal.v1.json"),
    )
    sample = adapter.get_sample("train", 0)
    view_half = sample.metadata["view_half"]
    view_size = 2 * view_half + 1
    view_cells = view_size * view_size
    # Each 3-channel slot must sum to exactly 1.
    cells_block = sample.observation[:, : view_cells * 3].reshape(
        -1, view_cells, 3
    )
    assert torch.allclose(cells_block.sum(dim=-1), torch.ones_like(cells_block.sum(dim=-1)))


def test_map_from_traversal_facing_one_hot_present() -> None:
    adapter = _build_adapter(
        MapFromTraversalAdapter,
        ("spatial", "map_from_traversal.v1.json"),
    )
    sample = adapter.get_sample("train", 0)
    facing_block = sample.observation[:, -4:]
    # Every step's facing one-hot sums to 1.
    assert torch.allclose(facing_block.sum(dim=-1), torch.ones(facing_block.shape[0]))


# ---- spatial.occlusion_reasoning ----------------------------------------


def test_occlusion_target_matches_line_of_sight() -> None:
    adapter = _build_adapter(
        OcclusionReasoningAdapter,
        ("spatial", "occlusion_reasoning.v1.json"),
    )
    for i in range(64):
        sample = adapter.get_sample("train", i)
        meta = sample.metadata
        agent = (meta["agent_pos"][0], meta["agent_pos"][1])
        query = (meta["query_pos"][0], meta["query_pos"][1])
        blockers = {(int(r), int(c)) for r, c in meta["blockers"]}
        expected = 1 if line_of_sight_blocked(agent, query, blockers) else 0
        assert int(sample.target) == expected


def test_occlusion_class_balance() -> None:
    adapter = _build_adapter(
        OcclusionReasoningAdapter,
        ("spatial", "occlusion_reasoning.v1.json"),
    )
    targets = _sample_targets(adapter, 1024)
    assert set(targets) == {0, 1}
    # Generous bound: occluded cells are sparser at this grid size, so 70% max
    # is plenty as long as the generator doesn't collapse one side.
    assert _max_class_share(targets) < 0.70


def test_occlusion_channels_are_well_formed() -> None:
    adapter = _build_adapter(
        OcclusionReasoningAdapter,
        ("spatial", "occlusion_reasoning.v1.json"),
    )
    sample = adapter.get_sample("train", 0)
    # Channel 1 (agent) and channel 2 (query) must each have exactly one
    # active cell.
    assert sample.observation[..., 1].sum().item() == 1.0
    assert sample.observation[..., 2].sum().item() == 1.0


# ---------------------------------------------------------------------------
# GridWorld unit tests
# ---------------------------------------------------------------------------


def test_gridworld_forward_respects_facing() -> None:
    from adapters.gridworld import (
        ACTION_FORWARD,
        ACTION_TURN_LEFT,
        ACTION_TURN_RIGHT,
        GridWorld,
    )

    world = GridWorld(grid_h=5, grid_w=5, agent_r=2, agent_c=2, facing=0)
    world.step(ACTION_FORWARD)
    assert world.position() == (1, 2)
    world.step(ACTION_TURN_RIGHT)
    world.step(ACTION_FORWARD)
    assert world.position() == (1, 3)
    world.step(ACTION_TURN_LEFT)
    world.step(ACTION_TURN_LEFT)
    world.step(ACTION_FORWARD)
    assert world.position() == (1, 2)


def test_gridworld_forward_blocked_by_wall() -> None:
    from adapters.gridworld import ACTION_FORWARD, GridWorld

    walls = frozenset({(1, 2)})
    world = GridWorld(grid_h=5, grid_w=5, agent_r=2, agent_c=2, facing=0, walls=walls)
    world.step(ACTION_FORWARD)
    # Wall stops forward motion.
    assert world.position() == (2, 2)


def test_gridworld_egocentric_view_centre_is_agent_cell() -> None:
    from adapters.gridworld import GridWorld

    world = GridWorld(grid_h=5, grid_w=5, agent_r=2, agent_c=2, facing=0)
    view = world.egocentric_view(half_size=1)
    # Centre (1, 1) of a 3x3 view is the agent's own cell -> empty.
    assert view[1][1] == 0


def test_line_of_sight_blocked_basic() -> None:
    blockers = {(1, 1)}
    assert line_of_sight_blocked((0, 0), (2, 2), blockers) is True
    assert line_of_sight_blocked((0, 0), (0, 4), blockers) is False
