from __future__ import annotations

import json
from pathlib import Path

from adapters.registry import ADAPTER_REGISTRY
from sdk.validate_node import validate_node


ROOT = Path(__file__).resolve().parents[1]

OPTIONAL_NODES = [
    ROOT / "nodes" / "text" / "classification.agnews.json",
    ROOT / "nodes" / "text" / "classification.imdb.json",
    ROOT / "nodes" / "audio" / "classification.speechcommands.v2.json",
    ROOT / "nodes" / "agent" / "gym.cartpole.v1.json",
]


def test_optional_modality_nodes_validate_and_have_registered_adapters() -> None:
    for path in OPTIONAL_NODES:
        node = validate_node(path)
        assert node["dataset_adapter"] in ADAPTER_REGISTRY


def test_optional_nodes_cover_post_mvp_modalities() -> None:
    modalities = set()
    for path in OPTIONAL_NODES:
        with path.open("r", encoding="utf-8") as handle:
            modalities.add(json.load(handle)["modality"])

    assert modalities == {"text", "audio", "agent"}
