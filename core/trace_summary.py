"""Offline summarizer for Wave A developmental traces (Task 44).

Reads a JSONL trace file and produces:

(a) Recurrence-depth curves per checkpoint.
(b) Expert activation frequency heatmap per knowledge domain.
(c) MAG gate-weight distribution over time.

The summarizer runs purely offline — it does not import the model.
matplotlib is an optional dependency: when absent, only the JSON summary
is produced (the absence is noted in the summary).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    _HAS_MPL = True
except Exception:  # pragma: no cover — only hit when matplotlib unavailable
    _HAS_MPL = False


@dataclass
class TraceSummary:
    checkpoints: list[int] = field(default_factory=list)
    recurrence_depth: dict[int, float] = field(default_factory=dict)
    expert_activation_per_domain: dict[str, dict[int, int]] = field(default_factory=dict)
    mag_gate_weights_over_time: list[dict[str, Any]] = field(default_factory=list)
    expert_events: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "checkpoints": list(self.checkpoints),
            "recurrence_depth": {str(k): v for k, v in self.recurrence_depth.items()},
            "expert_activation_per_domain": {
                domain: {str(k): v for k, v in counts.items()}
                for domain, counts in self.expert_activation_per_domain.items()
            },
            "mag_gate_weights_over_time": self.mag_gate_weights_over_time,
            "expert_events": self.expert_events,
            "notes": list(self.notes),
        }


def _load_trace(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Trace file not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize_trace(trace_path: str | Path) -> TraceSummary:
    """Read a trace file and produce a TraceSummary."""

    rows = _load_trace(Path(trace_path))
    summary = TraceSummary()

    # (a) Recurrence depth — from checkpoint_metric events with metric=recurrence_depth.
    depth_per_checkpoint: dict[int, list[float]] = defaultdict(list)
    gate_per_checkpoint: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: {"core": [], "contextual": [], "persistent": []}
    )

    for row in rows:
        event_type = row.get("type")
        if event_type == "checkpoint_metric":
            step = int(row.get("step", 0))
            metric = row.get("metric", "")
            value = float(row.get("value", 0.0))
            if metric == "recurrence_depth":
                depth_per_checkpoint[step].append(value)
            elif metric == "mag_gate_core":
                gate_per_checkpoint[step]["core"].append(value)
            elif metric == "mag_gate_contextual":
                gate_per_checkpoint[step]["contextual"].append(value)
            elif metric == "mag_gate_persistent":
                gate_per_checkpoint[step]["persistent"].append(value)
        elif event_type == "routing_summary":
            domain = row.get("knowledge_domain", "unknown")
            counts = summary.expert_activation_per_domain.setdefault(domain, defaultdict(int))
            for expert_id in row.get("experts_active", []):
                counts[int(expert_id)] += 1
        elif event_type == "expert_event":
            summary.expert_events.append(
                {
                    "step": int(row.get("step", 0)),
                    "kind": row.get("kind"),
                    "expert_ids": list(row.get("expert_ids", [])),
                }
            )

    summary.checkpoints = sorted(
        set(depth_per_checkpoint) | set(gate_per_checkpoint)
    )
    for ckpt in summary.checkpoints:
        if ckpt in depth_per_checkpoint and depth_per_checkpoint[ckpt]:
            values = depth_per_checkpoint[ckpt]
            summary.recurrence_depth[ckpt] = sum(values) / len(values)

    for ckpt in sorted(gate_per_checkpoint):
        weights = gate_per_checkpoint[ckpt]
        if not any(weights[k] for k in weights):
            continue
        summary.mag_gate_weights_over_time.append(
            {
                "checkpoint": ckpt,
                "core": sum(weights["core"]) / max(len(weights["core"]), 1) if weights["core"] else 0.0,
                "contextual": sum(weights["contextual"]) / max(len(weights["contextual"]), 1) if weights["contextual"] else 0.0,
                "persistent": sum(weights["persistent"]) / max(len(weights["persistent"]), 1) if weights["persistent"] else 0.0,
            }
        )

    # Convert defaultdicts to plain dicts.
    summary.expert_activation_per_domain = {
        domain: dict(counts) for domain, counts in summary.expert_activation_per_domain.items()
    }
    if not _HAS_MPL:
        summary.notes.append("matplotlib not available — figures skipped")
    return summary


def _plot_recurrence_depth(summary: TraceSummary, output_dir: Path) -> Path | None:
    if not _HAS_MPL or not summary.recurrence_depth:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    checkpoints = sorted(summary.recurrence_depth)
    values = [summary.recurrence_depth[c] for c in checkpoints]
    ax.plot(checkpoints, values, marker="o")
    ax.set_xlabel("checkpoint")
    ax.set_ylabel("mean recurrence depth (unrolls)")
    ax.set_title("Loop unrolls over training time")
    path = output_dir / "recurrence_depth.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _plot_expert_heatmap(summary: TraceSummary, output_dir: Path) -> Path | None:
    if not _HAS_MPL or not summary.expert_activation_per_domain:
        return None
    domains = sorted(summary.expert_activation_per_domain)
    all_expert_ids = sorted({
        e for counts in summary.expert_activation_per_domain.values() for e in counts
    })
    if not all_expert_ids:
        return None
    matrix = []
    for domain in domains:
        counts = summary.expert_activation_per_domain[domain]
        matrix.append([counts.get(e, 0) for e in all_expert_ids])
    fig, ax = plt.subplots(figsize=(6, max(2, len(domains) * 0.5 + 1)))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(all_expert_ids)))
    ax.set_xticklabels([f"e{e}" for e in all_expert_ids], rotation=45)
    ax.set_yticks(range(len(domains)))
    ax.set_yticklabels(domains)
    ax.set_xlabel("expert")
    ax.set_ylabel("knowledge domain")
    ax.set_title("Expert activation frequency per knowledge domain")
    fig.colorbar(im, ax=ax, label="activation count")
    path = output_dir / "expert_heatmap.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _plot_mag_gate_distribution(summary: TraceSummary, output_dir: Path) -> Path | None:
    if not _HAS_MPL or not summary.mag_gate_weights_over_time:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    timeline = summary.mag_gate_weights_over_time
    checkpoints = [row["checkpoint"] for row in timeline]
    for branch in ("core", "contextual", "persistent"):
        ax.plot(checkpoints, [row[branch] for row in timeline], marker="o", label=branch)
    ax.set_xlabel("checkpoint")
    ax.set_ylabel("MAG gate weight")
    ax.set_title("Memory-as-a-Gate branch weights over training time")
    ax.legend()
    path = output_dir / "mag_gate_distribution.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def render_summary(trace_path: str | Path, output_dir: str | Path) -> dict:
    """Run summarize_trace + write summary.json + write figures to output_dir.

    Returns the summary dict.
    """

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize_trace(trace_path)
    summary_path = out / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary.to_dict(), handle, indent=2, sort_keys=True)

    _plot_recurrence_depth(summary, out)
    _plot_expert_heatmap(summary, out)
    _plot_mag_gate_distribution(summary, out)
    return summary.to_dict()


# ----------------------------------------------------------------------
# Synthetic trace generator — used as a test fixture and as documentation
# of the schema the summarizer reads.
# ----------------------------------------------------------------------


def make_synthetic_trace(path: str | Path, *, num_checkpoints: int = 4, num_experts: int = 8) -> None:
    """Write a small synthetic trace to `path` with all event types the summarizer reads."""

    import datetime

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.UTC).isoformat()
    rows = []

    for ckpt_idx in range(num_checkpoints):
        step = ckpt_idx * 1000
        rows.append({
            "type": "checkpoint_metric",
            "ts": now,
            "run_id": "synthetic",
            "stage": "probe",
            "step": step,
            "metric": "recurrence_depth",
            "value": 2.0 + ckpt_idx * 0.5,
        })
        for branch, value in (
            ("mag_gate_core", 0.5 - 0.05 * ckpt_idx),
            ("mag_gate_contextual", 0.3 + 0.02 * ckpt_idx),
            ("mag_gate_persistent", 0.2 + 0.03 * ckpt_idx),
        ):
            rows.append({
                "type": "checkpoint_metric",
                "ts": now,
                "run_id": "synthetic",
                "stage": "probe",
                "step": step,
                "metric": branch,
                "value": value,
            })
        for domain in ("lang_bytes", "vision_world"):
            active = list(range(ckpt_idx % num_experts, (ckpt_idx + 2) % num_experts + 1))
            if not active:
                active = [0, 1]
            rows.append({
                "type": "routing_summary",
                "ts": now,
                "run_id": "synthetic",
                "stage": "probe",
                "step": step,
                "experts_active": active,
                "weights": [1.0 / len(active)] * len(active),
                "entropy": 0.6,
                "knowledge_domain": domain,
            })
        if ckpt_idx == 1:
            rows.append({
                "type": "expert_event",
                "ts": now,
                "run_id": "synthetic",
                "stage": "probe",
                "step": step,
                "kind": "spawn",
                "expert_ids": [num_experts],
            })

    with p.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
