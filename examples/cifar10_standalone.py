# pip install -e . torch torchvision
# python examples/cifar10_standalone.py
#
# Trains a CNN on CIFAR-10 (32x32 RGB, 10 classes).
# Target accuracy: 70% — achievable in 20-30 epochs on CPU.
# Dataset downloads automatically on first run (~170MB).
#
# CIFAR-10 has a different input schema to MNIST/Fashion (3-channel RGB
# vs 1-channel greyscale). To chain CIFAR-10 after those stages in a
# single curriculum.run() call, use the callback to adapt the model
# architecture between stages. See docs/concepts/callback.md.

import sys

import torch
import torch.nn as nn
import curriculumkit as curriculum


sys.stdout.reconfigure(line_buffering=True)


class CIFAR10CNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(next(self.parameters()).device)
        return self.net(x)


class CIFAR10Trainer:
    def __init__(self, model: nn.Module, device: torch.device):
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        self.criterion = nn.CrossEntropyLoss()

    def __call__(self, model: nn.Module, dataloader, epoch: int) -> float:
        model.train()
        total_loss = 0.0

        for batch in dataloader:
            observations = batch["observation"].to(self.device)
            targets = batch["target"].to(self.device)

            self.optimizer.zero_grad()
            output = model(observations)
            loss = self.criterion(output, targets)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / len(dataloader)


def on_stage_complete(model, stage, metrics):
    print(f"\n  >> Stage '{stage}' complete")
    print(f"     accuracy : {metrics['primary_score']:.4f}")
    print(f"     threshold: {metrics['threshold']:.4f}  met={metrics['threshold_met']}")
    return model


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = CIFAR10CNN().to(device)
    trainer = CIFAR10Trainer(model, device)

    results = curriculum.run(
        ["vision.classification.cifar10"],
        model=model,
        train_ratio=0.8,
        progression_threshold=None,
        max_epochs=30,
        batch_size=512,
        trainer=trainer,
        on_stage_complete=on_stage_complete,
    )

    print("\n--- Run complete ---")
    for r in results:
        status = "✓" if r.evaluation.threshold_met else "✗"
        print(f"  {status} {r.node_id:45s} accuracy={r.evaluation.primary_score:.4f}  epochs={r.epochs_run}")
