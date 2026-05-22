from __future__ import annotations

import torch

import curriculumkit as curriculum
from core.node_loader import load_node


def run_node(
    stages: list[str],
    epochs: int = 1,
    batch_size: int = 32,
    save_checkpoints: bool = True,
    device: str | None = None,
    data_root: str | None = None,
    cache_data_root: str | None = None,
) -> tuple[int, list[str]]:
    try:
        first = load_node(stages[0])
        model = _TinyModel(first["input_schema"]["shape"], first["target_schema"].get("classes", 1))
        curriculum.run(
            stages,
            model=model,
            max_epochs=epochs,
            batch_size=batch_size,
            save_checkpoints=save_checkpoints,
            device=device,
            data_root=data_root,
            cache_data_root=cache_data_root,
        )
    except Exception as exc:
        return 1, [f"Run failed: {exc}"]
    return 0, ["Run completed"]


class _TinyModel(torch.nn.Module):
    def __init__(self, input_shape: list[int], classes: int):
        super().__init__()
        features = 1
        for dim in input_shape:
            features *= int(dim)
        self.net = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(features, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, classes),
        )

    def forward(self, x):
        return self.net(x)
