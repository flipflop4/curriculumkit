from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from core.evaluation import EvaluationResult
from core.stage import StageResult


def _checkpoint_path(run_id: str, stage_id: str) -> Path:
    safe_stage_id = stage_id.replace("/", "_")
    return Path("~/.curriculum/checkpoints").expanduser() / run_id / f"{safe_stage_id}.pt"


def save_checkpoint(model, stage_result: StageResult, run_id: str) -> str:
    import torch

    path = _checkpoint_path(run_id, stage_result.node_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage_result.checkpoint_path = str(path)
    torch.save(
        {"state_dict": model.state_dict(), "stage_result": asdict(stage_result)},
        path,
    )
    return str(path)


def load_checkpoint(checkpoint_path: str) -> tuple[dict, StageResult]:
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    stage_result = dict(checkpoint["stage_result"])
    stage_result["evaluation"] = EvaluationResult(**stage_result["evaluation"])
    return checkpoint["state_dict"], StageResult(**stage_result)
