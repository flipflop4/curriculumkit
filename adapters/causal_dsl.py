"""Lightweight DSL for sampling from small Structural Equation Models.

The DSL is intentionally minimal: it supports observational, interventional,
and counterfactual sampling on directed acyclic graphs of named nodes whose
values are real-valued and whose structural equations are arbitrary
callables.

Used by the causal-reasoning adapters in
:mod:`adapters.causal_adapter`. Keeping the DSL in its own module makes it
straightforward to unit-test in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch


@dataclass
class StructuralEquationModel:
    """A SEM is an ordered list of (node, parents, equation) triples.

    Equations take ``(parent_values, noise)`` where ``parent_values`` is a
    dict mapping parent name to its drawn value and ``noise`` is a scalar
    drawn from a per-node noise distribution.

    Nodes must be declared in topological order: every parent referenced by
    a node's equation must already exist earlier in the list.
    """

    nodes: list[str] = field(default_factory=list)
    parents: dict[str, list[str]] = field(default_factory=dict)
    equations: dict[str, Callable[[dict[str, float], float], float]] = field(default_factory=dict)
    noise_std: dict[str, float] = field(default_factory=dict)

    def add_node(
        self,
        name: str,
        parents: list[str],
        equation: Callable[[dict[str, float], float], float],
        noise_std: float = 1.0,
    ) -> None:
        if name in self.nodes:
            raise ValueError(f"node {name!r} already declared")
        for parent in parents:
            if parent not in self.nodes:
                raise ValueError(
                    f"parent {parent!r} of {name!r} not declared before; "
                    "nodes must be added in topological order"
                )
        self.nodes.append(name)
        self.parents[name] = list(parents)
        self.equations[name] = equation
        self.noise_std[name] = float(noise_std)

    def _draw_noise(self, rng: torch.Generator) -> dict[str, float]:
        return {
            node: float(torch.randn(1, generator=rng).item() * self.noise_std[node])
            for node in self.nodes
        }

    def _propagate(
        self,
        noise: dict[str, float],
        intervention: dict[str, float] | None = None,
    ) -> dict[str, float]:
        values: dict[str, float] = {}
        intervention = intervention or {}
        for node in self.nodes:
            if node in intervention:
                values[node] = float(intervention[node])
                continue
            parent_vals = {p: values[p] for p in self.parents[node]}
            values[node] = float(self.equations[node](parent_vals, noise[node]))
        return values


def sample_observational(
    sem: StructuralEquationModel, rng: torch.Generator, n: int
) -> list[dict[str, float]]:
    """Draw ``n`` observational samples from ``sem``."""
    samples: list[dict[str, float]] = []
    for _ in range(int(n)):
        noise = sem._draw_noise(rng)
        samples.append(sem._propagate(noise))
    return samples


def sample_interventional(
    sem: StructuralEquationModel,
    rng: torch.Generator,
    target_node: str,
    intervention_value: float,
    n: int,
) -> list[dict[str, float]]:
    """Draw ``n`` samples under ``do(target_node = intervention_value)``."""
    if target_node not in sem.nodes:
        raise ValueError(f"unknown node {target_node!r}")
    samples: list[dict[str, float]] = []
    for _ in range(int(n)):
        noise = sem._draw_noise(rng)
        samples.append(
            sem._propagate(noise, intervention={target_node: float(intervention_value)})
        )
    return samples


def sample_counterfactual(
    sem: StructuralEquationModel,
    observed_sample: dict[str, float],
    target_node: str,
    intervention_value: float,
    rng: torch.Generator | None = None,
) -> dict[str, float]:
    """Re-run ``sem`` with the same exogenous noise as ``observed_sample``
    but with ``target_node`` clamped to ``intervention_value``.

    The noise associated with ``observed_sample`` must be carried via the
    ``__noise__`` key. If it is missing (rare — only for purely deterministic
    SEMs), this function falls back to a single interventional draw.
    """
    noise = observed_sample.get("__noise__")
    if noise is None:
        if rng is None:
            raise ValueError(
                "sample_counterfactual needs either observed_sample['__noise__'] "
                "or a fresh rng to fall back to"
            )
        return sample_interventional(
            sem, rng, target_node, intervention_value, n=1
        )[0]
    return sem._propagate(dict(noise), intervention={target_node: float(intervention_value)})


def sample_observational_with_noise(
    sem: StructuralEquationModel, rng: torch.Generator, n: int
) -> list[dict[str, float]]:
    """Like :func:`sample_observational` but each sample carries its noise
    draw under ``__noise__`` so counterfactuals can re-roll with the same
    exogenous values.
    """
    samples: list[dict[str, float]] = []
    for _ in range(int(n)):
        noise = sem._draw_noise(rng)
        values = sem._propagate(noise)
        values["__noise__"] = noise
        samples.append(values)
    return samples


__all__ = [
    "StructuralEquationModel",
    "sample_observational",
    "sample_observational_with_noise",
    "sample_interventional",
    "sample_counterfactual",
]
