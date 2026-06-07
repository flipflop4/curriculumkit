from __future__ import annotations

import random
import warnings
from dataclasses import dataclass, field
from os.path import relpath
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from core.callback import (
    call_epoch_callback,
    call_run_complete_callback,
    call_stage_callback_with_state,
    validate_callback,
    validate_epoch_callback,
    validate_run_complete_callback,
)
from core.checkpoint import checkpoint_root, load_checkpoint, save_checkpoint
from core.evaluation import Evaluator
from core.exceptions import (
    CurriculumConfigError,
    CurriculumStageError,
    NodeExecutionTypeNotImplementedError,
)
from core.introspection import (
    MissingCapabilityError,
    SupportsExpertTrace,
    SupportsRoutingTrace,
    capabilities,
)
from core.mix import MixDataset, MixNode, collate_mixed_samples
from core.node_loader import load_node, split_version_pin
from core.scheduler import StageScheduler
from core.stage import StageResult
from core.stage_binding import (
    StageBinding,
    binding_module,
    binding_parameters,
    forward_bound,
    loss_bound,
    prepare_bound_batch,
    resolve_stage_binding,
)
from core.trace import TraceWriter, read_trace, summarise_trace
from core.trace_events import (
    emit_capability_check,
    emit_checkpoint_metric,
    emit_developmental_curve_point,
    emit_expert_event,
    emit_routing_summary,
)
from core.training_state import TrainingState, training_state_dir
from sdk.config import resolve_cache_data_root, resolve_data_root


_VALID_CLEANUP_MODES = {"never", "after_stage", "after_run"}


@dataclass
class RunContext:
    run_id: str
    data_root: str
    cache_data_root: str | None
    checkpoint_dir: str
    error: Exception | None = None
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "data_root": self.data_root,
            "cache_data_root": self.cache_data_root,
            "checkpoint_dir": self.checkpoint_dir,
            "error": self.error,
            **self.extra,
        }


class CurriculumEngine:
    last_run_id: str | None = None

    def run(
        self,
        stages: list[str],
        model,
        train_ratio: float = 0.8,
        progression_threshold: float | list[float | None] | None = None,
        max_epochs: int = 50,
        on_stage_complete=None,
        trainer=None,
        batch_size: int = 32,
        data_root: str | Path | None = None,
        save_checkpoints: bool | str = True,
        checkpoint_dir: str | Path | None = None,
        cleanup_datasets: str = "never",
        cache_data_root: str | Path | None = None,
        on_epoch_end=None,
        on_run_complete=None,
        device=None,
        seed: int | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        optimizer_factory: Callable | None = None,
        loss_fn: Callable | None = None,
        lr_scheduler_factory: Callable | None = None,
        early_stopping_patience: int | None = None,
        early_stopping_delta: float = 0.0,
        trace_dir: str | Path | bool | None = None,
        resume_from: str | Path | None = None,
        strict_prerequisites: bool = False,
        state: TrainingState | None = None,
    ) -> list[StageResult]:
        if max_epochs < 1:
            raise CurriculumConfigError("max_epochs must be at least 1")
        if save_checkpoints not in (True, False, "last"):
            raise CurriculumConfigError("save_checkpoints must be True, False, or 'last'")
        if cleanup_datasets not in _VALID_CLEANUP_MODES:
            raise CurriculumConfigError(
                "cleanup_datasets must be one of 'never', 'after_stage', or 'after_run'"
            )
        if early_stopping_patience is not None and early_stopping_patience < 1:
            raise CurriculumConfigError("early_stopping_patience must be at least 1")
        validate_callback(on_stage_complete)
        validate_epoch_callback(on_epoch_end)
        validate_run_complete_callback(on_run_complete)
        if seed is not None:
            _seed_everything(seed)

        data_root_str = resolve_data_root(data_root)
        cache_data_root_str = resolve_cache_data_root(cache_data_root)
        scheduler_items = list(StageScheduler(stages))
        thresholds = _normalise_thresholds(progression_threshold, len(scheduler_items))
        root = checkpoint_root(checkpoint_dir)
        resume_state = _resolve_resume(resume_from, root, scheduler_items)
        run_id = (
            resume_state["run_id"]
            if resume_state
            else state.run_id if state is not None else str(uuid4())
        )
        if state is not None and resume_state and state.run_id != run_id:
            raise CurriculumConfigError(
                "state.run_id must match resume_from when both are provided."
            )
        training_state = (
            state
            if state is not None
            else resume_state.get("state") if resume_state else TrainingState(run_id=run_id)
        )
        if training_state is None:
            training_state = TrainingState(run_id=run_id)
        model_or_factory = model
        working_model = None
        checkpoint_loaded = False

        def ensure_model():
            nonlocal working_model, checkpoint_loaded
            if working_model is None:
                working_model = _instantiate_model(model_or_factory)
            if (
                resume_state
                and resume_state["checkpoint_path"]
                and not checkpoint_loaded
            ):
                state_dict, _ = load_checkpoint(str(resume_state["checkpoint_path"]))
                working_model.load_state_dict(state_dict)
                checkpoint_loaded = True
            return working_model

        self.last_run_id = run_id
        start_index = resume_state["completed_count"] if resume_state else 0
        previous_checkpoint_path = resume_state["checkpoint_path"] if resume_state else None

        trace_path = _trace_path(root, run_id, trace_dir)
        trace = (
            None
            if trace_path is None
            else TraceWriter(trace_path, append=bool(resume_state), run_id=run_id)
        )
        if trace is not None:
            config = {
                "stages": [_stage_id(stage) for stage in scheduler_items],
                "train_ratio": train_ratio,
                "progression_threshold": progression_threshold,
                "max_epochs": max_epochs,
                "batch_size": batch_size,
                "data_root": data_root_str,
                "checkpoint_dir": str(root),
                "cleanup_datasets": cleanup_datasets,
                "cache_data_root": cache_data_root_str,
                "device": str(device) if device is not None else None,
                "seed": seed,
                "strict_prerequisites": strict_prerequisites,
                "state_dir": str(training_state_dir(root, run_id)),
            }
            if resume_state:
                trace.write("run_resumed", run_id=run_id, completed_count=start_index)
            else:
                trace.start_run(run_id, config)

        results: list[StageResult] = []
        run_adapters: list[Any] = []
        run_error: Exception | None = None
        stage_count = len(scheduler_items)
        print(f"[curriculumkit] Starting run — {stage_count} stage(s)")
        print(f"[curriculumkit] run_id: {run_id}")

        try:
            for stage_index, stage_ref in enumerate(scheduler_items[start_index:], start=start_index + 1):
                node = stage_ref.to_node_spec() if isinstance(stage_ref, MixNode) else load_node(stage_ref)
                node["train_ratio"] = train_ratio
                node_id = _stage_id(stage_ref)
                _check_prerequisites(node, node_id, scheduler_items[: stage_index - 1], strict_prerequisites)
                threshold = thresholds[stage_index - 1]
                if threshold is None:
                    threshold = float(node["evaluation"]["threshold"])

                print(f"\nStage {stage_index}/{stage_count} — {node_id}")
                stage_result: StageResult | None = None
                stage_adapters: list[Any] = []

                try:
                    _check_execution_type(node, node_id, model_or_factory)
                    model = ensure_model()
                    _check_introspection_requirements(node, node_id, model, trace)
                    binding = resolve_stage_binding(model, node)
                    train_loader, val_loader, stage_adapters = self._build_stage_dataloaders(
                        stage_ref,
                        node,
                        batch_size=batch_size,
                        data_root=data_root_str,
                        cache_data_root=cache_data_root_str,
                        seed=seed,
                        num_workers=num_workers,
                        pin_memory=pin_memory,
                        persistent_workers=persistent_workers,
                        prefetch_factor=prefetch_factor,
                        tracked_adapters=stage_adapters,
                    )
                    run_adapters.extend(stage_adapters)
                    stage_trainer = trainer if trainer is not None else _DefaultTrainer(
                        model,
                        binding=binding,
                        lr=lr,
                        weight_decay=weight_decay,
                        optimizer_factory=optimizer_factory,
                        loss_fn=loss_fn,
                        lr_scheduler_factory=lr_scheduler_factory,
                        device=device,
                    )
                    metrics_history: list[dict] = []
                    width = len(str(max_epochs))
                    node_for_eval = dict(node)
                    node_for_eval["evaluation"] = dict(node["evaluation"])
                    node_for_eval["evaluation"]["threshold"] = threshold
                    evaluator = Evaluator(node_for_eval, binding=binding)
                    if trace is not None:
                        trace.start_stage(stage_index, node_id, node["version"])
                    best_score: float | None = None
                    stale_epochs = 0

                    for epoch in range(1, max_epochs + 1):
                        train_loss = float(stage_trainer(model, train_loader, epoch))
                        if trace is not None:
                            _attach_trace_context(model, trace, node_id, epoch)
                        eval_result = evaluator.evaluate(model, val_loader)
                        epoch_metrics = {
                            "epoch": epoch,
                            "train_loss": train_loss,
                            "val_metric": eval_result.primary_score,
                        }
                        metrics_history.append(epoch_metrics)
                        if trace is not None:
                            trace.epoch(
                                node_id,
                                epoch,
                                train_loss,
                                eval_result.primary_metric,
                                eval_result.primary_score,
                                eval_result.threshold_met,
                            )
                            emit_checkpoint_metric(
                                trace,
                                stage=node_id,
                                step=epoch,
                                metric=eval_result.primary_metric,
                                value=eval_result.primary_score,
                            )
                            _emit_developmental_curve_point(
                                trace,
                                node,
                                node_id,
                                epoch,
                                eval_result.primary_metric,
                                eval_result.primary_score,
                            )
                            _emit_introspection_trace_events(
                                trace,
                                model,
                                node_id,
                                epoch,
                            )

                        line = (
                            f"  Epoch {epoch:{width}d}/{max_epochs} | "
                            f"loss: {train_loss:.4f} | "
                            f"val_{eval_result.primary_metric}: {eval_result.primary_score:.4f}"
                        )
                        if eval_result.threshold_met:
                            line += f"  threshold met ({threshold:.2f})"
                        print(line)

                        if on_epoch_end is not None:
                            next_model = call_epoch_callback(
                                on_epoch_end,
                                model,
                                node_id,
                                epoch,
                                epoch_metrics,
                            )
                            if next_model is not model:
                                model = next_model
                                binding = resolve_stage_binding(model, node)
                                evaluator = Evaluator(node_for_eval, binding=binding)
                                if trainer is None:
                                    stage_trainer = _DefaultTrainer(
                                        model,
                                        binding=binding,
                                        lr=lr,
                                        weight_decay=weight_decay,
                                        optimizer_factory=optimizer_factory,
                                        loss_fn=loss_fn,
                                        lr_scheduler_factory=lr_scheduler_factory,
                                        device=device,
                                    )

                        early_stop = False
                        if early_stopping_patience is not None:
                            if best_score is None or eval_result.primary_score > best_score + early_stopping_delta:
                                best_score = eval_result.primary_score
                                stale_epochs = 0
                            else:
                                stale_epochs += 1
                                early_stop = stale_epochs >= early_stopping_patience

                        if eval_result.threshold_met or early_stop or epoch == max_epochs:
                            stage_result = StageResult(
                                node_id=node_id,
                                node_version=node["version"],
                                epochs_run=epoch,
                                threshold_met=eval_result.threshold_met,
                                metrics_history=metrics_history,
                                evaluation=eval_result,
                                checkpoint_path=None,
                            )
                            written = save_checkpoint(
                                model,
                                stage_result,
                                run_id,
                                checkpoint_dir=root,
                                save_checkpoints=save_checkpoints,
                                previous_checkpoint_path=previous_checkpoint_path,
                            )
                            if written is not None:
                                previous_checkpoint_path = written
                            if trace is not None:
                                trace.end_stage(
                                    node_id,
                                    eval_result.threshold_met,
                                    epoch,
                                    eval_result.evaluation_seconds,
                                )
                            print(f"  Completed in {epoch} epochs.")
                            break

                    if on_stage_complete is not None and stage_result is not None:
                        if trace is not None:
                            model._curriculum_trace_writer = trace
                            model._curriculum_trace_step = stage_result.epochs_run
                        model, training_state = call_stage_callback_with_state(
                            on_stage_complete,
                            model,
                            training_state,
                            node_id,
                            stage_result.evaluation,
                        )
                        if training_state.run_id != run_id:
                            raise CurriculumConfigError(
                                "Callback returned state with run_id that does not "
                                "match the active run."
                            )
                        working_model = model
                    if stage_result is not None:
                        _update_training_state(
                            training_state,
                            stage_result,
                            model,
                            root,
                            run_id,
                        )
                        results.append(stage_result)
                except (CurriculumConfigError, MissingCapabilityError):
                    raise
                except Exception as exc:
                    if stage_result is not None:
                        written = save_checkpoint(
                            model,
                            stage_result,
                            run_id,
                            checkpoint_dir=root,
                            save_checkpoints=save_checkpoints,
                            previous_checkpoint_path=previous_checkpoint_path,
                        )
                        if written is not None:
                            previous_checkpoint_path = written
                    epoch = len(stage_result.metrics_history) if stage_result is not None else 0
                    raise CurriculumStageError(node_id, epoch, str(exc)) from exc
                finally:
                    if cleanup_datasets == "after_run":
                        for adapter in stage_adapters:
                            if adapter not in run_adapters:
                                run_adapters.append(adapter)
                    if cleanup_datasets == "after_stage":
                        for adapter in stage_adapters:
                            _safe_cleanup(adapter)
        except Exception as exc:
            run_error = exc
            raise
        finally:
            if cleanup_datasets == "after_run":
                for adapter in reversed(run_adapters):
                    _safe_cleanup(adapter)
            if trace is not None:
                trace.end_run(run_error is None, None if run_error is None else str(run_error))
                trace.close()
            training_state.save(training_state_dir(root, run_id))
            if on_run_complete is not None:
                context = RunContext(
                    run_id=run_id,
                    data_root=data_root_str,
                    cache_data_root=cache_data_root_str,
                    checkpoint_dir=str(root),
                    error=run_error,
                    extra={"trace_path": str(trace_path) if trace_path else None},
                )
                try:
                    call_run_complete_callback(on_run_complete, results, context.as_dict())
                except Exception as cb_exc:
                    if run_error is None:
                        raise
                    warnings.warn(
                        f"on_run_complete raised during failure path: {cb_exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )

        return results

    def _get_adapter(self, node_spec: dict, **kwargs):
        from adapters.registry import get_adapter

        return get_adapter(node_spec, **kwargs)

    def _build_stage_dataloaders(
        self,
        stage_ref,
        node: dict,
        batch_size: int,
        data_root: str,
        cache_data_root: str | None = None,
        seed: int | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
        tracked_adapters: list[Any] | None = None,
    ):
        adapter_kwargs: dict[str, Any] = {
            "data_root": data_root,
            "seed": seed,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "persistent_workers": persistent_workers,
            "prefetch_factor": prefetch_factor,
        }
        if cache_data_root is not None:
            adapter_kwargs["cache_data_root"] = cache_data_root

        if not isinstance(stage_ref, MixNode):
            adapter = self._get_adapter(node, **adapter_kwargs)
            if tracked_adapters is not None:
                tracked_adapters.append(adapter)
            return (
                adapter.get_dataloader("train", batch_size=batch_size, shuffle=True),
                adapter.get_dataloader("val", batch_size=batch_size, shuffle=False),
                tracked_adapters if tracked_adapters is not None else [adapter],
            )

        from torch.utils.data import DataLoader

        loader_kwargs = {
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "persistent_workers": persistent_workers if num_workers > 0 else False,
        }
        if prefetch_factor is not None and num_workers > 0:
            loader_kwargs["prefetch_factor"] = prefetch_factor
        train_datasets = []
        val_datasets = []
        adapters: list[Any] = []
        for source_spec in stage_ref.source_specs:
            source_node = dict(source_spec)
            source_node["train_ratio"] = node["train_ratio"]
            adapter = self._get_adapter(source_node, **adapter_kwargs)
            adapters.append(adapter)
            if tracked_adapters is not None:
                tracked_adapters.append(adapter)
            train_datasets.append(adapter.get_dataset("train"))
            val_datasets.append(adapter.get_dataset("val"))

        return (
            DataLoader(
                MixDataset(train_datasets, stage_ref.sampling_weights),
                batch_size=batch_size,
                shuffle=True,
                collate_fn=collate_mixed_samples,
                **loader_kwargs,
            ),
            DataLoader(
                MixDataset(val_datasets, stage_ref.sampling_weights),
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collate_mixed_samples,
                **loader_kwargs,
            ),
            tracked_adapters if tracked_adapters is not None else adapters,
        )


def list_runs(checkpoint_dir=None) -> list[dict]:
    root = checkpoint_root(checkpoint_dir)
    run_root = root / "runs"
    if not run_root.exists():
        return []
    summaries = []
    for trace_path in sorted(run_root.glob("*/trace.jsonl")):
        summary = summarise_trace(trace_path)
        if summary is not None:
            summaries.append(summary)
    return summaries


def _normalise_thresholds(value, stage_count: int) -> list[float | None]:
    if isinstance(value, list):
        if len(value) != stage_count:
            raise CurriculumConfigError("progression_threshold list length must match stages.")
        return value
    return [value] * stage_count


def _instantiate_model(model_or_factory):
    if _looks_like_model_instance(model_or_factory):
        return model_or_factory
    if callable(model_or_factory):
        model = model_or_factory()
        if model is None:
            raise CurriculumConfigError("model factory returned None.")
        return model
    return model_or_factory


def _looks_like_model_instance(value) -> bool:
    return (
        not isinstance(value, type)
        and hasattr(value, "state_dict")
        and hasattr(value, "load_state_dict")
    )


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np
    except ImportError:
        return
    np.random.seed(seed)


def _stage_id(stage_ref) -> str:
    return stage_ref.mix_id if isinstance(stage_ref, MixNode) else split_version_pin(stage_ref)[0]


def _trace_path(root: Path, run_id: str, trace_dir) -> Path | None:
    if trace_dir is False:
        return None
    if trace_dir is None:
        return root / "runs" / run_id / "trace.jsonl"
    return Path(trace_dir).expanduser() / run_id / "trace.jsonl"


def _resolve_resume(resume_from, root: Path, stages: list) -> dict | None:
    if resume_from is None:
        return None
    ref = Path(str(resume_from)).expanduser()
    if ref.is_file():
        run_dir = ref.parent
        checkpoint_path = ref
        run_id = run_dir.name
    elif ref.is_dir():
        run_dir = ref
        checkpoint_path = None
        run_id = run_dir.name
    else:
        run_id = str(resume_from)
        run_dir = root / run_id
        checkpoint_path = None
        if not run_dir.exists():
            run_dir = root / "runs" / run_id
    loaded_state = None
    state_directory = training_state_dir(root, run_id)
    if (state_directory / "state.json").exists():
        loaded_state = TrainingState.load(state_directory)
    trace_path = run_dir / "trace.jsonl"
    if not trace_path.exists() and (root / "runs" / run_id / "trace.jsonl").exists():
        trace_path = root / "runs" / run_id / "trace.jsonl"
    if not trace_path.exists() and loaded_state is None:
        raise CurriculumConfigError(f"Could not find resumed run: {resume_from}")
    rows = read_trace(trace_path) if trace_path.exists() else []
    recorded = (
        loaded_state.completed_stages
        if loaded_state is not None
        else [row["stage_id"] for row in rows if row.get("event") == "stage_start"]
    )
    requested = [_stage_id(stage) for stage in stages]
    if recorded and requested[: len(recorded)] != recorded:
        raise CurriculumConfigError("Stage list does not match resumed run.")
    completed = (
        loaded_state.completed_stages
        if loaded_state is not None
        else [row["stage_id"] for row in rows if row.get("event") == "stage_end"]
    )
    if checkpoint_path is None and completed:
        safe_stage = completed[-1].replace("/", "_")
        candidate = root / run_id / f"{safe_stage}.pt"
        if candidate.exists():
            checkpoint_path = candidate
    return {
        "run_id": run_id,
        "completed_count": len(completed),
        "checkpoint_path": checkpoint_path,
        "state": loaded_state,
    }


def _check_prerequisites(node: dict, node_id: str, prior_stages: list, strict: bool) -> None:
    if node.get("dataset_adapter") == "mix":
        return
    prior_ids = {_stage_id(stage) for stage in prior_stages}
    missing = [item for item in node.get("prerequisites", []) if item not in prior_ids]
    if not missing:
        return
    message = f"[curriculumkit] Stage {node_id} is missing prerequisite(s): {', '.join(missing)}"
    if strict:
        raise CurriculumConfigError(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)


def _check_execution_type(
    node: dict,
    node_id: str,
    model_or_factory,
) -> None:
    execution_type = node.get("node_execution_type", "dataset")
    if execution_type in {"dataset", "generator"}:
        return
    if execution_type not in {"environment", "cohort"}:
        raise CurriculumConfigError(
            f"Stage {node_id} has unknown node_execution_type '{execution_type}'."
        )
    if execution_type == "cohort":
        if node.get("requires_model_factory") is not True:
            raise CurriculumConfigError(
                f"Stage {node_id} uses node_execution_type 'cohort' and must "
                "declare requires_model_factory: true."
            )
        if _looks_like_model_instance(model_or_factory) or not callable(model_or_factory):
            raise CurriculumConfigError(
                f"Stage {node_id} uses node_execution_type 'cohort' and requires "
                "model to be a callable factory."
            )

    adapter_key = node.get("dataset_adapter")
    stub_key = f"_stub.{execution_type}"
    if adapter_key == stub_key or not _adapter_registered(adapter_key):
        raise NodeExecutionTypeNotImplementedError(
            f"Stage {node_id} uses node_execution_type '{execution_type}', but "
            "no concrete execution adapter is registered yet. This is a Wave 0 "
            "stub; see TASKS/36-environment-cohort-execution-types.md for the "
            "environment/cohort roadmap."
        )


def _adapter_registered(adapter_key: str | None) -> bool:
    if adapter_key is None:
        return False
    from adapters.registry import ADAPTER_REGISTRY

    return adapter_key in ADAPTER_REGISTRY


def _check_introspection_requirements(
    node: dict,
    node_id: str,
    model,
    trace: TraceWriter | None,
) -> None:
    required = set(node.get("introspection_required", []))
    present = capabilities(model)
    missing = required - present
    if trace is not None:
        if required:
            trace.write(
                "introspection_capabilities",
                stage_id=node_id,
                required=sorted(required),
                present=sorted(present),
                missing=sorted(missing),
            )
        emit_capability_check(
            trace,
            stage=node_id,
            required=sorted(required),
            present=sorted(present),
            missing=sorted(missing),
        )
    if not required:
        return
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise MissingCapabilityError(
            f"Stage {node_id} requires missing introspection capability: {missing_text}"
        )


def _emit_developmental_curve_point(
    trace: TraceWriter,
    node: dict,
    node_id: str,
    checkpoint: int,
    metric: str,
    value: float,
) -> None:
    expected_curve = node.get("expected_curve") or {}
    expected_shape = expected_curve.get("shape")
    if expected_shape is None:
        return
    emit_developmental_curve_point(
        trace,
        stage=node_id,
        checkpoint=checkpoint,
        metric=metric,
        value=value,
        expected_shape=expected_shape,
    )


def _emit_introspection_trace_events(
    trace: TraceWriter,
    model,
    node_id: str,
    step: int,
) -> None:
    if isinstance(model, SupportsRoutingTrace):
        routing = model.route_trace()
        emit_routing_summary(
            trace,
            stage=node_id,
            step=step,
            experts_active=list(routing.get("experts_active", [])),
            weights=list(routing.get("weights", [])),
            entropy=float(routing.get("entropy", 0.0)),
        )
    if isinstance(model, SupportsExpertTrace):
        expert_trace = model.expert_trace()
        for event in _expert_events_from_trace(expert_trace):
            emit_expert_event(trace, stage=node_id, step=step, **event)


def _expert_events_from_trace(expert_trace: dict) -> list[dict]:
    events = []
    for event in expert_trace.get("events", []):
        kind = event.get("kind")
        expert_ids = event.get("expert_ids", [])
        if kind is not None:
            events.append({"kind": kind, "expert_ids": list(expert_ids)})
    aliases = {
        "spawned_this_step": "spawn",
        "pruned_this_step": "prune",
        "merged_this_step": "merge",
        "frozen_this_step": "freeze",
    }
    for key, kind in aliases.items():
        expert_ids = expert_trace.get(key, [])
        if expert_ids:
            events.append({"kind": kind, "expert_ids": list(expert_ids)})
    return events


def _attach_trace_context(
    model,
    trace: TraceWriter,
    node_id: str,
    step: int,
) -> None:
    model._curriculum_trace_writer = trace
    model._curriculum_trace_stage = node_id
    model._curriculum_trace_step = step


def _update_training_state(
    state: TrainingState,
    stage_result: StageResult,
    model,
    root: Path,
    run_id: str,
) -> None:
    if stage_result.node_id not in state.completed_stages:
        state.completed_stages.append(stage_result.node_id)
    state.stage_metrics[stage_result.node_id] = {
        "epochs_run": stage_result.epochs_run,
        "threshold_met": stage_result.threshold_met,
        "primary_metric": stage_result.evaluation.primary_metric,
        "primary_score": stage_result.evaluation.primary_score,
        "metrics_history": stage_result.metrics_history,
    }
    state.capabilities_at_last_stage = sorted(capabilities(model))
    if stage_result.checkpoint_path is not None:
        state_dir = training_state_dir(root, run_id)
        state.model_path = relpath(stage_result.checkpoint_path, state_dir)


def _safe_cleanup(adapter) -> None:
    cleanup = getattr(adapter, "cleanup", None)
    if cleanup is None:
        return
    try:
        cleanup()
    except Exception as exc:
        warnings.warn(f"Adapter cleanup raised: {exc}", RuntimeWarning, stacklevel=2)


class _DefaultTrainer:
    def __init__(
        self,
        model,
        binding: StageBinding | None = None,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        optimizer_factory: Callable | None = None,
        loss_fn: Callable | None = None,
        lr_scheduler_factory: Callable | None = None,
        device=None,
    ):
        import torch

        self.binding = binding
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.module = binding_module(model, binding)
        if hasattr(self.module, "to"):
            self.module.to(self.device)
        self.optimizer = (
            optimizer_factory(binding_parameters(model, binding))
            if optimizer_factory is not None
            else torch.optim.Adam(
                binding_parameters(model, binding),
                lr=lr,
                weight_decay=weight_decay,
            )
        )
        self.criterion = loss_fn if loss_fn is not None else torch.nn.CrossEntropyLoss()
        self.scheduler = (
            lr_scheduler_factory(self.optimizer)
            if lr_scheduler_factory is not None
            else None
        )

    def __call__(self, model, dataloader, epoch: int) -> float:
        if self.module is not model and hasattr(model, "train"):
            model.train()
        if hasattr(self.module, "train"):
            self.module.train()
        total_loss = 0.0
        for batch in dataloader:
            prepared_batch = prepare_bound_batch(self.binding, batch, self.device)
            targets = prepared_batch["target"]
            self.optimizer.zero_grad()
            output = forward_bound(model, self.binding, prepared_batch)
            loss = loss_bound(
                model,
                self.binding,
                output,
                targets,
                prepared_batch,
                self.criterion,
            )
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        if self.scheduler is not None:
            self.scheduler.step()
        return total_loss / len(dataloader)
