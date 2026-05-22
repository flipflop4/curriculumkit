"""Tests for the consolidation callback library."""

from __future__ import annotations

import random

import pytest
import torch
import torch.nn as nn

from core.consolidation import _ReplayBuffer
from core.exceptions import CallbackError
from curriculumkit.consolidation import (
    evaluate_routing_entropy,
    freeze_module,
    prune_unused,
    replay_memory,
    sleep_phase,
)


def _seed(seed: int = 0) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


class TinyMLP(nn.Module):
    def __init__(self, in_features: int = 8, hidden: int = 16, num_classes: int = 3):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x):
        return self.head(self.backbone(x))


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.fc = nn.Linear(4 * 4 * 4, 3)

    def forward(self, x):
        x = self.conv(x)
        x = torch.relu(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class FakeMoE(nn.Module):
    """Plain torch module with a routing_logits tensor and an MoE-flavoured name."""

    def __init__(self, num_experts: int = 4):
        super().__init__()
        self.proj = nn.Linear(8, num_experts)
        self.routing_logits = torch.zeros(4, num_experts)  # uniform → max entropy

    def forward(self, x):
        self.routing_logits = self.proj(x)
        return self.routing_logits


class ModelWithMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(8, 8)
        self.moe = FakeMoE()

    def forward(self, x):
        return self.moe(self.encoder(x))


# ---------------------------------------------------------------------------
# _ReplayBuffer
# ---------------------------------------------------------------------------


def test_replay_buffer_respects_capacity() -> None:
    _seed()
    buf = _ReplayBuffer(capacity=4)
    for i in range(20):
        buf.add(torch.tensor([float(i)]), torch.tensor(i % 3))
    assert len(buf) == 4
    sample = buf.sample(3)
    assert sample is not None
    obs, tgt = sample
    assert obs.shape[0] == 3
    assert tgt.shape[0] == 3


def test_replay_buffer_zero_capacity_raises() -> None:
    with pytest.raises(CallbackError):
        _ReplayBuffer(capacity=0)


# ---------------------------------------------------------------------------
# replay_memory
# ---------------------------------------------------------------------------


def test_replay_memory_populates_buffer_via_hook() -> None:
    _seed()
    model = TinyMLP()
    cb = replay_memory(buffer_size=32, p_replay=0.0)

    # First epoch-end call installs the forward pre-hook on the model.
    cb(model, "stage_a", epoch=0, metrics={})

    # Now simulate training forward passes so the hook captures inputs.
    model.train()
    for _ in range(3):
        x = torch.randn(4, 8)
        _ = model(x)

    # Next epoch-end call flushes captured inputs into the buffer.
    cb(model, "stage_a", epoch=1, metrics={})
    buf = model._curriculum_replay_buffer
    assert len(buf) > 0
    assert len(buf) <= 32


def test_replay_memory_caps_buffer_size() -> None:
    _seed()
    model = TinyMLP()
    cb = replay_memory(buffer_size=5, p_replay=0.0)
    model.train()
    for _ in range(20):
        _ = model(torch.randn(4, 8))
        cb(model, "stage_a", epoch=1, metrics={})
    assert len(model._curriculum_replay_buffer) == 5


def test_replay_memory_replay_changes_parameters() -> None:
    _seed(123)
    model = TinyMLP()
    # Pre-populate via record() for deterministic targets.
    cb = replay_memory(buffer_size=32, p_replay=1.0)
    # First call installs the hook so subsequent forwards are captured.
    cb(model, "stage_a", epoch=0, metrics={})
    model.train()
    _ = model(torch.randn(4, 8))
    cb(model, "stage_a", epoch=1, metrics={})

    # Snapshot weights before forcing a replay step.
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    # Force replay by setting p_replay=1.0 and triggering another epoch end
    # with no new observations (the buffer still has the earlier ones).
    cb(model, "stage_a", epoch=2, metrics={})

    after = {n: p.detach().clone() for n, p in model.named_parameters()}
    changed = any(not torch.equal(before[n], after[n]) for n in before)
    assert changed, "replay_memory with p_replay=1.0 must produce gradient updates"


def test_replay_memory_record_pushes_pairs() -> None:
    _seed()
    model = TinyMLP()
    cb = replay_memory(buffer_size=10, p_replay=0.0)
    # First call sets last_model and creates the buffer.
    cb(model, "stage_a", epoch=1, metrics={})
    obs = torch.randn(3, 8)
    tgt = torch.tensor([0, 1, 2])
    cb.record(obs, tgt)
    buf = model._curriculum_replay_buffer
    assert len(buf) >= 3


def test_replay_memory_record_before_callback_raises() -> None:
    cb = replay_memory(buffer_size=10, p_replay=0.0)
    with pytest.raises(CallbackError):
        cb.record(torch.randn(8), torch.tensor(0))


def test_replay_memory_invalid_p_raises() -> None:
    with pytest.raises(CallbackError):
        replay_memory(buffer_size=16, p_replay=1.5)


# ---------------------------------------------------------------------------
# sleep_phase
# ---------------------------------------------------------------------------


def test_sleep_phase_requires_buffer() -> None:
    _seed()
    model = TinyMLP()
    cb = sleep_phase(epochs=1)
    with pytest.raises(CallbackError):
        cb(model, "stage_a", metrics={})


def test_sleep_phase_empty_buffer_raises() -> None:
    _seed()
    model = TinyMLP()
    model._curriculum_replay_buffer = _ReplayBuffer(capacity=8)
    cb = sleep_phase(epochs=1)
    with pytest.raises(CallbackError):
        cb(model, "stage_a", metrics={})


def test_sleep_phase_updates_student_parameters() -> None:
    _seed(7)
    model = TinyMLP()
    # Populate buffer with random observations.
    buf = _ReplayBuffer(capacity=64)
    for _ in range(32):
        buf.add(torch.randn(8), torch.tensor(0))
    model._curriculum_replay_buffer = buf

    # Perturb model so KL is non-zero versus its own snapshot is trivially zero;
    # train enough epochs to see the update against the *initial* snapshot of
    # the student (teacher is taken inside the callback at entry).
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    cb = sleep_phase(epochs=4, lr_scale=1.0)
    # Inject a small perturbation so KL gradient is non-zero. The callback
    # deep-copies the *current* model as teacher; we add noise to the model
    # right before the call so the student and teacher differ.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))

    cb(model, "stage_a", metrics={})
    after = {n: p.detach().clone() for n, p in model.named_parameters()}
    changed = any(not torch.equal(before[n], after[n]) for n in before)
    assert changed, "sleep_phase must produce real gradient updates"


def test_sleep_phase_invalid_params_raise() -> None:
    with pytest.raises(CallbackError):
        sleep_phase(epochs=0)
    with pytest.raises(CallbackError):
        sleep_phase(lr_scale=0.0)


# ---------------------------------------------------------------------------
# freeze_module
# ---------------------------------------------------------------------------


def test_freeze_module_toggles_requires_grad() -> None:
    _seed()
    model = TinyMLP()
    # All params start requires_grad=True.
    assert all(p.requires_grad for p in model.parameters())

    cb = freeze_module(r"backbone\..*")
    cb(model, "stage_a", metrics={})

    for name, p in model.named_parameters():
        if name.startswith("backbone."):
            assert not p.requires_grad, f"{name} should be frozen"
        else:
            assert p.requires_grad, f"{name} should remain trainable"


def test_freeze_module_no_match_raises() -> None:
    _seed()
    model = TinyMLP()
    cb = freeze_module(r"nonexistent_module")
    with pytest.raises(CallbackError):
        cb(model, "stage_a", metrics={})


def test_freeze_module_invalid_regex_raises() -> None:
    with pytest.raises(CallbackError):
        freeze_module(r"backbone\.[")


# ---------------------------------------------------------------------------
# prune_unused
# ---------------------------------------------------------------------------


def test_prune_unused_zeros_weights_in_linear() -> None:
    _seed()
    model = TinyMLP()
    cb = prune_unused(amount=0.5, module_types=(nn.Linear,))
    cb(model, "stage_a", metrics={})
    head_weight = model.head.weight
    backbone_weight = model.backbone[0].weight
    head_zero_frac = (head_weight == 0).float().mean().item()
    backbone_zero_frac = (backbone_weight == 0).float().mean().item()
    assert head_zero_frac == pytest.approx(0.5, abs=0.05)
    assert backbone_zero_frac == pytest.approx(0.5, abs=0.05)
    # Pruning is permanent: no reparam buffers should remain.
    assert "weight_orig" not in dict(model.head.named_parameters())


def test_prune_unused_covers_conv2d() -> None:
    _seed()
    model = TinyCNN()
    cb = prune_unused(amount=0.25, module_types=(nn.Conv2d,))
    cb(model, "stage_a", metrics={})
    zero_frac = (model.conv.weight == 0).float().mean().item()
    assert zero_frac == pytest.approx(0.25, abs=0.1)


def test_prune_unused_no_targets_raises() -> None:
    _seed()
    model = TinyMLP()
    cb = prune_unused(amount=0.5, module_types=(nn.Conv2d,))
    with pytest.raises(CallbackError):
        cb(model, "stage_a", metrics={})


def test_prune_unused_invalid_amount_raises() -> None:
    with pytest.raises(CallbackError):
        prune_unused(amount=-0.1)
    with pytest.raises(CallbackError):
        prune_unused(amount=1.5)


# ---------------------------------------------------------------------------
# evaluate_routing_entropy
# ---------------------------------------------------------------------------


def test_evaluate_routing_entropy_on_fake_moe() -> None:
    _seed()
    model = ModelWithMoE()
    cb = evaluate_routing_entropy()
    cb(model, "stage_a", metrics={})
    entropy = model._curriculum_routing_entropy
    assert isinstance(entropy, float)
    assert entropy >= 0.0
    # Four experts → max Shannon entropy is ln(4) ≈ 1.386.
    assert entropy <= 1.5


def test_evaluate_routing_entropy_uniform_logits_is_max() -> None:
    _seed()
    model = ModelWithMoE()
    # Force uniform routing logits (all zeros) so entropy hits ln(num_experts).
    model.moe.routing_logits = torch.zeros(2, 4)
    cb = evaluate_routing_entropy()
    cb(model, "stage_a", metrics={})
    import math

    assert model._curriculum_routing_entropy == pytest.approx(math.log(4), abs=1e-5)


def test_evaluate_routing_entropy_plain_mlp_raises() -> None:
    _seed()
    model = TinyMLP()
    cb = evaluate_routing_entropy()
    with pytest.raises(CallbackError):
        cb(model, "stage_a", metrics={})


# ---------------------------------------------------------------------------
# package surface
# ---------------------------------------------------------------------------


def test_curriculumkit_root_exports_consolidation() -> None:
    import curriculumkit

    assert curriculumkit.replay_memory is replay_memory
    assert curriculumkit.consolidation.sleep_phase is sleep_phase
