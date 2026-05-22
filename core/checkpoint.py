from __future__ import annotations

import warnings
from dataclasses import asdict
from pathlib import Path

from core.evaluation import EvaluationResult
from core.stage import StageResult
from sdk.config import resolve_checkpoint_dir


DEFAULT_CHECKPOINT_DIR = "~/.curriculum/checkpoints"


def _resolve_checkpoint_root(checkpoint_dir: str | Path | None) -> Path:
    base = resolve_checkpoint_dir(checkpoint_dir)
    return Path(base).expanduser()


def checkpoint_root(checkpoint_dir: str | Path | None = None) -> Path:
    return _resolve_checkpoint_root(checkpoint_dir)


def _checkpoint_path(
    run_id: str,
    stage_id: str,
    checkpoint_dir: str | Path | None = None,
) -> Path:
    safe_stage_id = stage_id.replace("/", "_")
    return _resolve_checkpoint_root(checkpoint_dir) / run_id / f"{safe_stage_id}.pt"


def save_checkpoint(
    model,
    stage_result: StageResult,
    run_id: str,
    checkpoint_dir: str | Path | None = None,
    save_checkpoints: bool | str = True,
    previous_checkpoint_path: str | None = None,
) -> str | None:
    """Persist a stage checkpoint to disk.

    Parameters:
        model: the model whose ``state_dict`` will be saved.
        stage_result: the completed stage's result. Mutated to set
            ``checkpoint_path``.
        run_id: identifier for the run; checkpoints are grouped under
            ``<checkpoint_root>/<run_id>/``.
        checkpoint_dir: explicit override for the checkpoint root.
            ``None`` falls back to ``~/.curriculum/checkpoints``.
        save_checkpoints: ``True`` (default) writes one checkpoint per
            stage. ``False`` skips the write entirely and leaves
            ``stage_result.checkpoint_path`` as ``None``. ``"last"`` writes
            the current stage's checkpoint and, if
            ``previous_checkpoint_path`` is provided, deletes that prior
            checkpoint so only the most recent one survives.
        previous_checkpoint_path: the checkpoint written for the prior
            stage (or ``None`` for the first stage). Only used when
            ``save_checkpoints == "last"``.

    Returns the path written, or ``None`` when ``save_checkpoints`` is
    ``False``.
    """
    if save_checkpoints is False:
        stage_result.checkpoint_path = None
        return None

    import torch

    path = _checkpoint_path(run_id, stage_result.node_id, checkpoint_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage_result.checkpoint_path = str(path)
    torch.save(
        {"state_dict": model.state_dict(), "stage_result": asdict(stage_result)},
        path,
    )

    if save_checkpoints == "last" and previous_checkpoint_path:
        prev = Path(previous_checkpoint_path)
        if prev != path:
            try:
                prev.unlink(missing_ok=True)
            except Exception as exc:  # pragma: no cover - defensive guardrail
                warnings.warn(
                    f"Failed to delete prior checkpoint {prev}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

    return str(path)


def load_checkpoint(checkpoint_path: str) -> tuple[dict, StageResult]:
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    stage_result = dict(checkpoint["stage_result"])
    stage_result["evaluation"] = EvaluationResult(**stage_result["evaluation"])
    return checkpoint["state_dict"], StageResult(**stage_result)
