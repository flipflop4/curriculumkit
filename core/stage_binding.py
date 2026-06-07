from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol, runtime_checkable


@dataclass
class StageBinding:
    """Optional per-stage model interface for heterogeneous curricula.

    A model can return a binding from ``bind_stage(node_spec)`` when a node's
    observation or target shape needs stage-specific preprocessing, heads, or
    losses. Every field is optional; omitted fields fall back to the same
    behaviour the default trainer/evaluator already use.
    """

    module: Any | None = None
    prepare_batch: Callable[[dict, Any], dict] | None = None
    forward: Callable[[Any, dict], Any] | None = None
    loss_fn: Callable[[Any, Any, dict], Any] | None = None
    predict: Callable[[Any, dict], Any] | None = None
    optimizer_parameters: Iterable | Callable[[], Iterable] | None = None


@runtime_checkable
class SupportsStageBinding(Protocol):
    """Model can bind itself to a node before training/evaluation."""

    def bind_stage(self, node_spec: dict) -> StageBinding:
        ...


def resolve_stage_binding(model, node_spec: dict) -> StageBinding | None:
    binder = getattr(model, "bind_stage", None)
    if binder is None:
        return None
    binding = binder(node_spec)
    if binding is None:
        return None
    if not isinstance(binding, StageBinding):
        raise TypeError("bind_stage(node_spec) must return StageBinding or None.")
    return binding


def binding_module(model, binding: StageBinding | None):
    if binding is not None and binding.module is not None:
        return binding.module
    return model


def binding_parameters(model, binding: StageBinding | None):
    if binding is not None and binding.optimizer_parameters is not None:
        params = binding.optimizer_parameters
        return params() if callable(params) else params
    module = binding_module(model, binding)
    return module.parameters()


def prepare_bound_batch(binding: StageBinding | None, batch: dict, device) -> dict:
    if binding is not None and binding.prepare_batch is not None:
        return binding.prepare_batch(batch, device)
    return {
        key: _move_to_device(value, device)
        for key, value in batch.items()
    }


def forward_bound(model, binding: StageBinding | None, batch: dict):
    if binding is not None and binding.forward is not None:
        return binding.forward(model, batch)
    module = binding_module(model, binding)
    return module(batch["observation"])


def predict_bound(model, binding: StageBinding | None, batch: dict, output):
    if binding is not None and binding.predict is not None:
        return binding.predict(output, batch)
    if hasattr(output, "ndim") and output.ndim > 1:
        return output.argmax(dim=1)
    return output


def loss_bound(model, binding: StageBinding | None, output, target, batch: dict, criterion):
    if binding is not None and binding.loss_fn is not None:
        return binding.loss_fn(output, target, batch)
    return criterion(output, target)


def _move_to_device(value, device):
    if device is None:
        return value
    if hasattr(value, "to"):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value
