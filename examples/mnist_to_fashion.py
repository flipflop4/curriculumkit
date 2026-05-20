# pip install -e . torch torchvision
# python examples/mnist_to_fashion.py
#
# Trains a small CNN through a two-stage curriculum:
#   1. MNIST handwriting recognition  (threshold: 92% accuracy)
#   2. Fashion-MNIST classification   (threshold: 88% accuracy)
#   3. Mixed stage interleaving both  (threshold: 88% accuracy)
#
# Datasets download automatically on first run (~80MB total).

import torch
import torch.nn as nn
import curriculumkit as curriculum


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def on_stage_complete(model, stage, metrics):
    print(f"\n  >> Stage '{stage}' complete")
    print(f"     accuracy : {metrics['primary_score']:.4f}")
    print(f"     threshold: {metrics['threshold']:.4f}  met={metrics['threshold_met']}")
    return model


if __name__ == "__main__":
    model = SimpleCNN()

    results = curriculum.run(
        [
            "vision.handwriting.mnist",
            "vision.handwriting.fashion",
            curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion"),
        ],
        model=model,
        train_ratio=0.8,
        progression_threshold=None,   # use each node's own threshold
        max_epochs=30,
        on_stage_complete=on_stage_complete,
    )

    print("\n--- Run complete ---")
    for r in results:
        status = "✓" if r.evaluation.threshold_met else "✗"
        print(f"  {status} {r.node_id:45s} accuracy={r.evaluation.primary_score:.4f}  epochs={r.epochs_run}")
