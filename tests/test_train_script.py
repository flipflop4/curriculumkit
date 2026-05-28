"""Smoke-test for scripts/train_wave_a.py and scripts/prepare_lewm.py.

Runs the scripts as subprocesses and verifies:
  - Exit code 0.
  - At least one checkpoint file was written.

The smoke-test uses the MICRO scale on CPU (falling back to standard AdamW
when bitsandbytes is not available), so it does not require a GPU.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DATA = ROOT / "tests" / "fixtures" / "data"
PYTHON = sys.executable


def _run(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [PYTHON, *args],
        capture_output=True,
        text=True,
        check=check,
    )


def test_train_wave_a_smoke(tmp_path: pytest.TempPathFactory) -> None:
    out_dir = tmp_path / "smoke_ckpt"
    result = _run(
        str(ROOT / "scripts" / "train_wave_a.py"),
        "--scale", "micro",
        "--data-dir", str(FIXTURES_DATA),
        "--out-dir", str(out_dir),
        "--steps", "10",
        "--micro-batch", "1",
        "--effective-batch-bytes", "16384",
        check=False,
    )
    assert result.returncode == 0, (
        f"train_wave_a.py exited {result.returncode}\n"
        f"stdout: {result.stdout[-2000:]}\n"
        f"stderr: {result.stderr[-2000:]}"
    )
    checkpoints = list(out_dir.glob("ckpt_*.pt"))
    assert checkpoints, f"no checkpoint written to {out_dir}"


def test_prepare_lewm_smoke(tmp_path: pytest.TempPathFactory) -> None:
    out_file = tmp_path / "lewm_frozen.pt"
    result = _run(
        str(ROOT / "scripts" / "prepare_lewm.py"),
        "--visual-data", str(FIXTURES_DATA / "vision"),
        "--out", str(out_file),
        "--steps", "5",
        "--batch-size", "4",
        "--frame-size", "16",
        "--n-frames", "4",
        check=False,
    )
    assert result.returncode == 0, (
        f"prepare_lewm.py exited {result.returncode}\n"
        f"stdout: {result.stdout[-2000:]}\n"
        f"stderr: {result.stderr[-2000:]}"
    )
    assert out_file.exists(), f"lewm_frozen.pt not written to {out_file}"
