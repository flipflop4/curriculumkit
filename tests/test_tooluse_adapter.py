"""Tests for the tool-use adapters: calculator, sandboxed shell, HTTP."""
from __future__ import annotations

import json
import urllib.request

import pytest
import torch

from adapters.registry import ADAPTER_REGISTRY
from adapters.tooluse_adapter import (
    CalculatorToolAdapter,
    HttpApiToolAdapter,
    ShellSandboxToolAdapter,
    _ShellSandbox,
    _SHELL_TEMPLATES,
    SHELL_NUM_ACTIONS,
    HTTP_NUM_ACTIONS,
    _HTTP_ACTIONS,
)
from core.evaluation import METRIC_REGISTRY


# ---------------------------------------------------------------------------
# Registry / metric
# ---------------------------------------------------------------------------


def test_calculator_registered() -> None:
    assert ADAPTER_REGISTRY["tool.calculator"] is CalculatorToolAdapter
    assert ADAPTER_REGISTRY["tool.shell"] is ShellSandboxToolAdapter
    assert ADAPTER_REGISTRY["tool.http"] is HttpApiToolAdapter


def test_tool_use_reward_metric_registered() -> None:
    assert "tool_use_reward" in METRIC_REGISTRY
    fn = METRIC_REGISTRY["tool_use_reward"]
    # Floats are treated as pre-scored rewards and averaged.
    assert fn([1.0, 0.0, 0.5], [0, 0, 0]) == pytest.approx(0.5)
    # Integer predictions are scored as exact-match against targets.
    assert fn([1, 2, 3], [1, 2, 9]) == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# Calculator
# ---------------------------------------------------------------------------


def _calc_node_spec() -> dict:
    return {
        "id": "tooluse.calculator.v1",
        "version": "1.0.0",
        "modality": "tooluse",
        "dataset_adapter": "tool.calculator",
        "transforms": [],
        "input_schema": {"shape": [16], "dtype": "int64", "range": [0, 64]},
        "target_schema": {"classes": 100},
        "task": "tool_use",
        "evaluation": {"metric": "accuracy", "threshold": 0.6},
        "prerequisites": [],
        "difficulty": 0.3,
        "dataset_license": "Apache-2.0 (curriculumkit procedural generator)",
        "dataset_source": "urn:curriculumkit:tooluse:calculator",
        "generator": {"samples": 32},
        "train_ratio": 0.8,
    }


def test_calculator_sample_shape_and_target_range() -> None:
    adapter = CalculatorToolAdapter(_calc_node_spec(), seed=7)
    sample = adapter.get_sample("train", 0)
    assert sample.observation.shape == (CalculatorToolAdapter.OBS_LEN,)
    assert sample.observation.dtype == torch.long
    assert 0 <= int(sample.target) < CalculatorToolAdapter.NUM_CLASSES


def test_calculator_oracle_scores_one() -> None:
    """An oracle that always returns the target answer must get accuracy 1.0."""
    adapter = CalculatorToolAdapter(_calc_node_spec(), seed=11)
    loader = adapter.get_dataloader("val", batch_size=8, shuffle=False)
    correct = 0
    total = 0
    for batch in loader:
        targets = batch["target"]
        # "Oracle" predictions are the targets themselves.
        preds = targets
        correct += int((preds == targets).sum().item())
        total += int(targets.shape[0])
    assert correct == total > 0


# ---------------------------------------------------------------------------
# Shell sandbox
# ---------------------------------------------------------------------------


def test_shell_sandbox_allowed_command_succeeds() -> None:
    sandbox = _ShellSandbox()
    # Find the "touch_a" template index.
    touch_a_index = next(
        i for i, (name, _) in enumerate(_SHELL_TEMPLATES) if name == "touch_a"
    )
    reward, info = sandbox.run_action(touch_a_index)
    assert reward == sandbox.SUCCESS_REWARD
    assert info["success"] is True


def test_shell_sandbox_out_of_range_action_penalised() -> None:
    sandbox = _ShellSandbox()
    reward, info = sandbox.run_action(SHELL_NUM_ACTIONS + 5)
    assert reward == sandbox.PENALTY_REWARD
    assert info["error"] == "out_of_range"


def test_shell_sandbox_timeout_path_penalises(monkeypatch) -> None:
    sandbox = _ShellSandbox(timeout_seconds=0.5)
    import subprocess

    def _raise(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=0.5)

    monkeypatch.setattr(subprocess, "run", _raise)
    reward, info = sandbox.run_action(0)
    assert reward == sandbox.PENALTY_REWARD
    assert info["timed_out"] is True


def test_shell_adapter_sample_target_in_action_range() -> None:
    node = _calc_node_spec()
    node["id"] = "tooluse.shell.v1"
    node["dataset_adapter"] = "tool.shell"
    node["input_schema"] = {"shape": [32], "dtype": "int64", "range": [0, 64]}
    node["target_schema"] = {"classes": SHELL_NUM_ACTIONS}
    adapter = ShellSandboxToolAdapter(node, seed=3)
    sample = adapter.get_sample("train", 0)
    assert 0 <= int(sample.target) < SHELL_NUM_ACTIONS


# ---------------------------------------------------------------------------
# HTTP fixture server
# ---------------------------------------------------------------------------


def _http_node_spec() -> dict:
    spec = _calc_node_spec()
    spec["id"] = "tooluse.http.v1"
    spec["dataset_adapter"] = "tool.http"
    spec["input_schema"] = {"shape": [32], "dtype": "int64", "range": [0, 64]}
    spec["target_schema"] = {"classes": HTTP_NUM_ACTIONS}
    spec["generator"]["samples"] = 16
    return spec


def test_http_server_boots_and_responds() -> None:
    adapter = HttpApiToolAdapter(_http_node_spec(), seed=1)
    try:
        url = f"{adapter.base_url}/echo?text=ping"
        with urllib.request.urlopen(url, timeout=1.0) as response:
            body = json.loads(response.read().decode("utf-8"))
        assert body == {"echo": "ping"}
    finally:
        adapter.cleanup()


def test_http_oracle_gets_full_reward() -> None:
    """An oracle that selects the action index = target gets reward 1.0."""
    adapter = HttpApiToolAdapter(_http_node_spec(), seed=2)
    try:
        for action_index in range(HTTP_NUM_ACTIONS):
            reward, info = adapter.scorer.run_action(action_index)
            assert reward == adapter.scorer.SUCCESS_REWARD, info
    finally:
        adapter.cleanup()


def test_http_cleanup_removes_server_from_registry() -> None:
    adapter = HttpApiToolAdapter(_http_node_spec(), seed=3)
    assert adapter in HttpApiToolAdapter._active_servers
    adapter.cleanup()
    assert adapter not in HttpApiToolAdapter._active_servers


def test_http_action_table_matches_num_actions() -> None:
    assert HTTP_NUM_ACTIONS == len(_HTTP_ACTIONS)
