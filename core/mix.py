from __future__ import annotations

import bisect
import hashlib
import json
from dataclasses import dataclass
from itertools import accumulate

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

    def to_node_spec(self) -> dict:
        threshold = min(float(spec["evaluation"]["threshold"]) for spec in self.source_specs)
        return {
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
            "difficulty": max(float(spec["difficulty"]) for spec in self.source_specs),
            "dataset_license": "Mixed source licenses",
            "dataset_source": "runtime mix",
            "requires_competencies": [],
            "grants_competencies": [],
            "generator": None,
        }


class MixDataset:
    def __init__(self, datasets: list, weights: list[float] | None = None):
        if len(datasets) < 2:
            raise CurriculumConfigError("MixDataset requires at least two datasets.")
        self.datasets = datasets
        self.weights = weights or [1 / len(datasets)] * len(datasets)
        if len(self.weights) != len(self.datasets):
            raise CurriculumConfigError("weights must match the number of datasets.")
        self._offsets = list(accumulate(len(dataset) for dataset in self.datasets))
        self._length = self._offsets[-1] if self._offsets else 0

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict:
        if index < 0 or index >= self._length:
            raise IndexError(index)

        source_index = bisect.bisect_right(self._offsets, index)
        local_index = index - (self._offsets[source_index - 1] if source_index > 0 else 0)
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


def mix(*stage_ids: str) -> MixNode:
    """
    Create a mix stage from two or more capability node IDs.

    Usage:
        curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")

    Raises:
        CurriculumConfigError: if fewer than 2 stages are provided, node specs
        cannot be loaded, or input_schema / target_schema are incompatible.
    """
    if len(stage_ids) < 2:
        raise CurriculumConfigError("curriculum.mix() requires at least two stages.")

    source_specs = [load_node(stage_id) for stage_id in stage_ids]
    _validate_compatible(source_specs)
    source_ids = [split_version_pin(stage_id)[0] for stage_id in stage_ids]
    return MixNode(
        source_ids=source_ids,
        source_specs=source_specs,
        mix_id=_make_mix_id(source_ids),
        input_schema=source_specs[0]["input_schema"],
        target_schema=source_specs[0]["target_schema"],
        sampling_weights=[1 / len(source_specs)] * len(source_specs),
    )


def _make_mix_id(source_ids: list[str]) -> str:
    sorted_ids = sorted(source_ids)
    digest = hashlib.sha256(json.dumps(sorted_ids).encode()).hexdigest()[:8]
    return f"mix.{digest}"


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
