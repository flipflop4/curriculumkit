from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

from torch.utils.data._utils.collate import default_collate

from core.exceptions import CurriculumConfigError
from core.node_loader import load_node, split_version_pin


@dataclass
class MixNode:
    """A synthetic curriculum node created by mixing two or more source nodes."""

    source_ids: list[str]
    source_specs: list[dict]
    mix_id: str
    input_schema: dict
    target_schema: dict
    sampling_weights: list[float]
    threshold: str | float = "min"

    def to_node_spec(self) -> dict:
        threshold = _resolve_threshold(self.source_specs, self.threshold)
        spec = {
            "id": self.mix_id,
            "version": "1.0.0",
            "modality": self.source_specs[0]["modality"],
            "dataset_adapter": "mix",
            "transforms": [],
            "input_schema": self.input_schema,
            "target_schema": self.target_schema,
            "task": self.source_specs[0]["task"],
            "evaluation": {
                "metric": self.source_specs[0]["evaluation"]["metric"],
                "threshold": threshold,
            },
            "prerequisites": self.source_ids,
            "difficulty": max(float(s["difficulty"]) for s in self.source_specs),
            "dataset_license": "Mixed source licenses",
            "dataset_source": "runtime mix",
            "requires_competencies": [],
            "grants_competencies": [],
            "generator": None,
        }
        shared_category = _shared_value(self.source_specs, "category")
        if shared_category is not None:
            spec["category"] = shared_category
        shared_phase = _shared_value(self.source_specs, "phase")
        if shared_phase is not None:
            spec["phase"] = shared_phase
        shared_pressures = _shared_pressures(self.source_specs)
        if shared_pressures is not None:
            spec["pressures"] = shared_pressures
        return spec


class MixDataset:
    def __init__(self, datasets: list, weights: list[float] | None = None):
        if len(datasets) < 2:
            raise CurriculumConfigError("MixDataset requires at least two datasets.")
        self.datasets = datasets
        self.weights = _normalise_weights(weights, len(datasets))
        self._length = sum(len(dataset) for dataset in self.datasets)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict:
        if index < 0 or index >= self._length:
            raise IndexError(index)

        source_index = random.Random(index).choices(
            range(len(self.datasets)),
            weights=self.weights,
            k=1,
        )[0]
        local_index = index % len(self.datasets[source_index])
        sample = self.datasets[source_index][local_index]
        if hasattr(sample, "as_dict"):
            sample = sample.as_dict()
        sample = dict(sample)
        metadata = dict(sample.get("metadata", {}))
        metadata["source_node_id"] = metadata.get("node_id")
        metadata["source_index"] = source_index
        sample["metadata"] = metadata
        return sample


def collate_mixed_samples(batch: list[dict]) -> dict:
    return {
        key: _collate_values([sample[key] for sample in batch])
        for key in batch[0]
    }


def _collate_values(values: list):
    if all(value is None for value in values):
        return None
    if isinstance(values[0], dict):
        return {
            key: _collate_values([value[key] for value in values])
            for key in values[0]
        }
    return default_collate(values)


def mix(
    *stage_ids: str,
    weights: list[float] | None = None,
    threshold: str | float = "min",
) -> MixNode:
    """
    Create a mix stage from two or more capability node IDs.

    Usage:
        curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")
        curriculum.mix("a", "b", weights=[0.7, 0.3], threshold="mean")

    Raises:
        CurriculumConfigError: if fewer than 2 stages are provided, node specs
        cannot be loaded, or input_schema / target_schema are incompatible.
    """
    if len(stage_ids) < 2:
        raise CurriculumConfigError("curriculum.mix() requires at least two stages.")

    source_specs = [load_node(stage_id) for stage_id in stage_ids]
    _validate_compatible(source_specs)
    source_ids = [split_version_pin(stage_id)[0] for stage_id in stage_ids]
    sampling_weights = _normalise_weights(weights, len(source_specs))
    _resolve_threshold(source_specs, threshold)
    return MixNode(
        source_ids=source_ids,
        source_specs=source_specs,
        mix_id=_make_mix_id(source_ids),
        input_schema=source_specs[0]["input_schema"],
        target_schema=source_specs[0]["target_schema"],
        sampling_weights=sampling_weights,
        threshold=threshold,
    )


def _normalise_weights(weights: list[float] | None, source_count: int) -> list[float]:
    if weights is None:
        return [1 / source_count] * source_count
    if len(weights) != source_count:
        raise CurriculumConfigError("weights must match the number of source nodes.")
    if any(weight < 0 for weight in weights):
        raise CurriculumConfigError("weights must be non-negative.")
    total = sum(weights)
    if total <= 0:
        raise CurriculumConfigError("weights must sum to a positive value.")
    return [float(weight) / total for weight in weights]


def _resolve_threshold(specs: list[dict], threshold: str | float) -> float:
    values = [float(spec["evaluation"]["threshold"]) for spec in specs]
    if isinstance(threshold, (int, float)):
        value = float(threshold)
        if not 0 < value <= 1:
            raise CurriculumConfigError("threshold must be in (0, 1].")
        return value
    if threshold == "min":
        return min(values)
    if threshold == "max":
        return max(values)
    if threshold == "mean":
        return sum(values) / len(values)
    raise CurriculumConfigError("threshold must be 'min', 'max', 'mean', or a float.")


def _make_mix_id(source_ids: list[str]) -> str:
    sorted_ids = sorted(source_ids)
    digest = hashlib.sha256(json.dumps(sorted_ids).encode()).hexdigest()[:8]
    return f"mix.{digest}"


def _shared_value(specs: list[dict], key: str):
    """Return the common value of `key` across all specs, or None if any spec is missing
    the key or specs disagree."""
    if not all(key in spec for spec in specs):
        return None
    first = specs[0][key]
    for spec in specs[1:]:
        if spec[key] != first:
            return None
    return first


def _shared_pressures(specs: list[dict]) -> list[str] | None:
    """Return the shared pressures list if every spec declares it and they all agree
    (compared as sorted sets), else None."""
    if not all("pressures" in spec for spec in specs):
        return None
    first = sorted(specs[0]["pressures"])
    for spec in specs[1:]:
        if sorted(spec["pressures"]) != first:
            return None
    return list(first)


def _validate_compatible(specs: list[dict]) -> None:
    first = specs[0]
    for spec in specs[1:]:
        if spec["modality"] != first["modality"]:
            raise CurriculumConfigError("Cannot mix nodes from different modalities.")
        for key in ["shape", "dtype", "range"]:
            if spec["input_schema"].get(key) != first["input_schema"].get(key):
                raise CurriculumConfigError(f"Mixed nodes have incompatible input_schema.{key}.")
        if spec["target_schema"].get("classes") != first["target_schema"].get("classes"):
            raise CurriculumConfigError("Mixed nodes have incompatible target_schema.classes.")
        if spec["evaluation"]["metric"] != first["evaluation"]["metric"]:
            raise CurriculumConfigError("Mixed nodes have incompatible evaluation metrics.")
