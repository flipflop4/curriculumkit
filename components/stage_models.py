from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

import curriculumkit as curriculum
from components.routers import RouterStats, TopKRouter


def module_key(text: str) -> str:
    return text.replace(".", "__").replace("-", "_")


def _flat_prepare(batch: dict, device) -> dict:
    observation = batch["observation"].to(device).float()
    return {
        "observation": observation.reshape(observation.shape[0], -1),
        "target": batch["target"].to(device).long(),
        "metadata": batch.get("metadata"),
    }


def _binding(model, forward_fn: Callable) -> curriculum.StageBinding:
    return curriculum.StageBinding(
        module=model,
        prepare_batch=_flat_prepare,
        forward=forward_fn,
        optimizer_parameters=model.parameters,
    )


class DenseSharedTrunk(nn.Module):
    """Stage-bound model with shared trunk and per-node heads."""

    def __init__(self, hidden_dim: int = 96):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.projectors = nn.ModuleDict()
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.heads = nn.ModuleDict()

    def bind_stage(self, node_spec: dict) -> curriculum.StageBinding:
        node_key = module_key(node_spec["id"])
        input_dim = math.prod(node_spec["input_schema"]["shape"])
        input_key = f"dim_{input_dim}"
        num_classes = int(node_spec["target_schema"]["classes"])
        if input_key not in self.projectors:
            self.projectors[input_key] = nn.Sequential(
                nn.Linear(input_dim, self.hidden_dim),
                nn.ReLU(),
            )
        if node_key not in self.heads:
            self.heads[node_key] = nn.Linear(self.hidden_dim, num_classes)

        def forward(model, batch: dict):
            features = model.projectors[input_key](batch["observation"])
            return model.heads[node_key](model.shared(features))

        return _binding(self, forward)


class PrivateStageColumns(nn.Module):
    """Per-node encoder/head baseline with no representational sharing."""

    def __init__(self, hidden_dim: int = 96):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoders = nn.ModuleDict()
        self.heads = nn.ModuleDict()

    def bind_stage(self, node_spec: dict) -> curriculum.StageBinding:
        node_key = module_key(node_spec["id"])
        input_dim = math.prod(node_spec["input_schema"]["shape"])
        num_classes = int(node_spec["target_schema"]["classes"])
        if node_key not in self.encoders:
            self.encoders[node_key] = nn.Sequential(
                nn.Linear(input_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
            )
        if node_key not in self.heads:
            self.heads[node_key] = nn.Linear(self.hidden_dim, num_classes)

        def forward(model, batch: dict):
            return model.heads[node_key](model.encoders[node_key](batch["observation"]))

        return _binding(self, forward)


class ProgressiveColumns(nn.Module):
    """Frozen previous columns with trainable lateral links to current stage."""

    def __init__(self, hidden_dim: int = 96):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoders = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        self.laterals = nn.ModuleDict()
        self.input_dims: dict[str, int] = {}
        self.seen_nodes: list[str] = []

    def bind_stage(self, node_spec: dict) -> curriculum.StageBinding:
        node_key = module_key(node_spec["id"])
        input_dim = math.prod(node_spec["input_schema"]["shape"])
        num_classes = int(node_spec["target_schema"]["classes"])
        self._freeze_existing_columns(except_node=node_key)
        if node_key not in self.encoders:
            self.encoders[node_key] = nn.Sequential(
                nn.Linear(input_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
            )
            self.heads[node_key] = nn.Linear(self.hidden_dim, num_classes)
            self.input_dims[node_key] = input_dim
            self.seen_nodes.append(node_key)

        compatible_priors = [
            prior
            for prior in self.seen_nodes
            if prior != node_key and self.input_dims.get(prior) == input_dim
        ]
        for prior in compatible_priors:
            lateral_key = f"{node_key}__from__{prior}"
            if lateral_key not in self.laterals:
                self.laterals[lateral_key] = nn.Linear(
                    self.hidden_dim,
                    self.hidden_dim,
                    bias=False,
                )

        def forward(model, batch: dict):
            features = model.encoders[node_key](batch["observation"])
            for prior in compatible_priors:
                with torch.no_grad():
                    prior_features = model.encoders[prior](batch["observation"])
                lateral_key = f"{node_key}__from__{prior}"
                features = features + model.laterals[lateral_key](prior_features)
            return model.heads[node_key](features)

        return _binding(self, forward)

    def _freeze_existing_columns(self, except_node: str) -> None:
        for name, module in self.encoders.items():
            for param in module.parameters():
                param.requires_grad = name == except_node
        for name, module in self.heads.items():
            for param in module.parameters():
                param.requires_grad = name == except_node
        for module in self.laterals.values():
            for param in module.parameters():
                param.requires_grad = False


class RoutedMoEStageModel(nn.Module):
    """Stage-bound model using per-node top-k routers over shared experts."""

    def __init__(
        self,
        hidden_dim: int = 96,
        num_experts: int = 4,
        top_k: int = 2,
        num_shared_experts: int = 1,
        balance_coef: float = 0.01,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.projectors = nn.ModuleDict()
        self.routers = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        self.router_kwargs = {
            "hidden_dim": hidden_dim,
            "num_experts": num_experts,
            "top_k": top_k,
            "num_shared_experts": num_shared_experts,
            "balance_coef": balance_coef,
        }

    def bind_stage(self, node_spec: dict) -> curriculum.StageBinding:
        node_key = module_key(node_spec["id"])
        input_dim = math.prod(node_spec["input_schema"]["shape"])
        input_key = f"dim_{input_dim}"
        num_classes = int(node_spec["target_schema"]["classes"])
        if input_key not in self.projectors:
            self.projectors[input_key] = nn.Sequential(
                nn.Linear(input_dim, self.hidden_dim),
                nn.ReLU(),
            )
        if node_key not in self.routers:
            self.routers[node_key] = TopKRouter(**self.router_kwargs)
        if node_key not in self.heads:
            self.heads[node_key] = nn.Linear(self.hidden_dim, num_classes)

        def forward(model, batch: dict):
            features = model.projectors[input_key](batch["observation"])
            features = model.routers[node_key](features)
            return model.heads[node_key](features)

        def loss_fn(output, target, batch: dict):
            return F.cross_entropy(output, target) + self.routers[node_key].balance_loss()

        binding = _binding(self, forward)
        binding.loss_fn = loss_fn
        return binding

    def router_stats(self) -> dict[str, RouterStats]:
        return {name: router.stats() for name, router in self.routers.items()}

    def aggregate_router_stats(self) -> RouterStats:
        stats = list(self.router_stats().values())
        active = [item for item in stats if item.total_hits > 0]
        if not active:
            return RouterStats(entropy=0.0, max_share=0.0, shares=[], total_hits=0)
        total = sum(item.total_hits for item in active)
        entropy = sum(item.entropy * item.total_hits for item in active) / total
        max_share = max(item.max_share for item in active)
        return RouterStats(
            entropy=entropy,
            max_share=max_share,
            shares=[],
            total_hits=total,
        )
