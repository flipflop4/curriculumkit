from __future__ import annotations

from uuid import uuid4

from core.checkpoint import save_checkpoint
from core.exceptions import CurriculumConfigError, CurriculumStageError
from core.node_loader import load_node, split_version_pin
from core.scheduler import StageScheduler
from core.stage import StageResult


class CurriculumEngine:
    def run(
        self,
        stages: list[str],
        model,
        train_ratio: float = 0.8,
        progression_threshold: float | None = None,
        max_epochs: int = 50,
        auto_advance: bool = True,
        on_stage_complete=None,
        trainer=None,
        batch_size: int = 32,
        data_root: str = "~/.curriculum/data",
    ) -> list[StageResult]:
        if max_epochs < 1:
            raise CurriculumConfigError("max_epochs must be at least 1")

        run_id = str(uuid4())
        results: list[StageResult] = []
        scheduler = StageScheduler(stages)
        stage_count = len(stages)
        print(f"[curriculumkit] Starting run — {stage_count} stage(s)")

        for stage_index, stage_ref in enumerate(scheduler, start=1):
            node = load_node(stage_ref)
            node["train_ratio"] = train_ratio
            node_id, _ = split_version_pin(stage_ref)
            threshold = progression_threshold
            if threshold is None:
                threshold = float(node["evaluation"]["threshold"])

            print(f"\nStage {stage_index}/{stage_count} — {node_id}")
            stage_result: StageResult | None = None
            stage_trainer = trainer if trainer is not None else _DefaultTrainer(model)

            try:
                adapter = self._get_adapter(node, data_root=data_root)
                train_loader = adapter.get_dataloader("train", batch_size=batch_size, shuffle=True)
                val_loader = adapter.get_dataloader("val", batch_size=batch_size, shuffle=False)
                metric_name = node["evaluation"]["metric"]
                metrics_history: list[dict] = []
                width = len(str(max_epochs))

                for epoch in range(1, max_epochs + 1):
                    train_loss = float(stage_trainer(model, train_loader, epoch))
                    val_metric = _evaluate(model, val_loader, metric_name)
                    threshold_met = val_metric >= threshold
                    epoch_metrics = {
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "val_metric": val_metric,
                    }
                    metrics_history.append(epoch_metrics)

                    line = (
                        f"  Epoch {epoch:{width}d}/{max_epochs} | "
                        f"loss: {train_loss:.4f} | val_{metric_name}: {val_metric:.4f}"
                    )
                    if threshold_met:
                        line += f"  ✓ threshold met ({threshold:.2f})"
                    print(line)

                    if threshold_met or epoch == max_epochs or not auto_advance:
                        stage_result = StageResult(
                            node_id=node_id,
                            node_version=node["version"],
                            epochs_run=epoch,
                            final_metric=val_metric,
                            threshold_met=threshold_met,
                            metrics_history=metrics_history,
                            checkpoint_path=None,
                        )
                        save_checkpoint(model, stage_result, run_id)
                        print(f"  Completed in {epoch} epochs.")
                        break

                if on_stage_complete is not None and stage_result is not None:
                    callback_metrics = {
                        "primary_score": stage_result.final_metric,
                        "threshold": threshold,
                        "threshold_met": stage_result.threshold_met,
                        "history": stage_result.metrics_history,
                    }
                    callback_result = on_stage_complete(model, node_id, callback_metrics)
                    if isinstance(callback_result, dict):
                        model = callback_result["model"]
                    elif callback_result is not None:
                        model = callback_result

                if stage_result is not None:
                    results.append(stage_result)
            except CurriculumConfigError:
                raise
            except Exception as exc:
                if stage_result is not None:
                    save_checkpoint(model, stage_result, run_id)
                epoch = len(stage_result.metrics_history) if stage_result is not None else 0
                raise CurriculumStageError(node_id, epoch, str(exc)) from exc

        return results

    def _get_adapter(self, node_spec: dict, **kwargs):
        from adapters.registry import get_adapter

        return get_adapter(node_spec, **kwargs)


class _DefaultTrainer:
    """Built-in PyTorch trainer. One instance per stage; optimizer persists across epochs."""

    def __init__(self, model):
        import torch

        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        self.criterion = torch.nn.CrossEntropyLoss()

    def __call__(self, model, dataloader, epoch: int) -> float:
        model.train()
        total_loss = 0.0
        for batch in dataloader:
            obs = batch["observation"]
            targets = batch["target"]
            self.optimizer.zero_grad()
            output = model(obs)
            loss = self.criterion(output, targets)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(dataloader)


def _evaluate(model, dataloader, metric: str) -> float:
    if metric != "accuracy":
        raise CurriculumConfigError(f"Unknown metric '{metric}'")

    import torch

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in dataloader:
            output = model(batch["observation"])
            predictions = output.argmax(dim=1)
            targets = batch["target"]
            correct += (predictions == targets).sum().item()
            total += int(targets.numel())
    return correct / total if total else 0.0
