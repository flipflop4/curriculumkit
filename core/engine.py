from __future__ import annotations

from uuid import uuid4

from core.callback import call_stage_callback, validate_callback
from core.checkpoint import save_checkpoint
from core.evaluation import Evaluator
from core.exceptions import CurriculumConfigError, CurriculumStageError
from core.mix import MixDataset, MixNode, collate_mixed_samples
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
        validate_callback(on_stage_complete)

        run_id = str(uuid4())
        results: list[StageResult] = []
        scheduler = StageScheduler(stages)
        stage_count = len(stages)
        print(f"[curriculumkit] Starting run — {stage_count} stage(s)")

        for stage_index, stage_ref in enumerate(scheduler, start=1):
            node = stage_ref.to_node_spec() if isinstance(stage_ref, MixNode) else load_node(stage_ref)
            node["train_ratio"] = train_ratio
            node_id = stage_ref.mix_id if isinstance(stage_ref, MixNode) else split_version_pin(stage_ref)[0]
            threshold = progression_threshold
            if threshold is None:
                threshold = float(node["evaluation"]["threshold"])

            print(f"\nStage {stage_index}/{stage_count} — {node_id}")
            stage_result: StageResult | None = None
            stage_trainer = trainer if trainer is not None else _DefaultTrainer(model)

            try:
                train_loader, val_loader = self._build_stage_dataloaders(
                    stage_ref,
                    node,
                    batch_size=batch_size,
                    data_root=data_root,
                )
                metrics_history: list[dict] = []
                width = len(str(max_epochs))
                node_for_eval = dict(node)
                node_for_eval["evaluation"] = dict(node["evaluation"])
                node_for_eval["evaluation"]["threshold"] = threshold
                evaluator = Evaluator(node_for_eval)

                for epoch in range(1, max_epochs + 1):
                    train_loss = float(stage_trainer(model, train_loader, epoch))
                    eval_result = evaluator.evaluate(model, val_loader)
                    epoch_metrics = {
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "val_metric": eval_result.primary_score,
                    }
                    metrics_history.append(epoch_metrics)

                    line = (
                        f"  Epoch {epoch:{width}d}/{max_epochs} | "
                        f"loss: {train_loss:.4f} | "
                        f"val_{eval_result.primary_metric}: {eval_result.primary_score:.4f}"
                    )
                    if eval_result.threshold_met:
                        line += f"  ✓ threshold met ({threshold:.2f})"
                    print(line)

                    if eval_result.threshold_met or epoch == max_epochs or not auto_advance:
                        stage_result = StageResult(
                            node_id=node_id,
                            node_version=node["version"],
                            epochs_run=epoch,
                            threshold_met=eval_result.threshold_met,
                            metrics_history=metrics_history,
                            evaluation=eval_result,
                            checkpoint_path=None,
                        )
                        save_checkpoint(model, stage_result, run_id)
                        print(f"  Completed in {epoch} epochs.")
                        break

                if on_stage_complete is not None and stage_result is not None:
                    model = call_stage_callback(
                        on_stage_complete,
                        model,
                        node_id,
                        stage_result.evaluation,
                    )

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

    def _build_stage_dataloaders(self, stage_ref, node: dict, batch_size: int, data_root: str):
        if not isinstance(stage_ref, MixNode):
            adapter = self._get_adapter(node, data_root=data_root)
            return (
                adapter.get_dataloader("train", batch_size=batch_size, shuffle=True),
                adapter.get_dataloader("val", batch_size=batch_size, shuffle=False),
            )

        from torch.utils.data import DataLoader

        train_datasets = []
        val_datasets = []
        for source_spec in stage_ref.source_specs:
            source_node = dict(source_spec)
            source_node["train_ratio"] = node["train_ratio"]
            adapter = self._get_adapter(source_node, data_root=data_root)
            train_datasets.append(adapter.get_dataset("train"))
            val_datasets.append(adapter.get_dataset("val"))

        return (
            DataLoader(
                MixDataset(train_datasets, stage_ref.sampling_weights),
                batch_size=batch_size,
                shuffle=True,
                collate_fn=collate_mixed_samples,
            ),
            DataLoader(
                MixDataset(val_datasets, stage_ref.sampling_weights),
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collate_mixed_samples,
            ),
        )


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
