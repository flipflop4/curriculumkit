"""LeWM (LeWorldModel) — small JEPA-style latent world model.

Wave A uses LeWM as the *frozen* latent encoder against which the development
model's surprise is normalized. See PLANNING/wave_a_architecture.md §Q3.

This implements the LeWM architecture from arxiv:2603.19312. Phase 1 runs at
tiny scale (seconds on CPU); Phase 2 runs the same code at wave_a scale on
rented hardware. There is no architectural swap between phases.

Loss:
    L = ||z_{t+1} - predicted_z_{t+1}||^2 + lambda * SIGReg(z)

SIGReg is the Sketched Isotropic Gaussian Regularizer from LeWM
(arxiv:2603.19312). It pushes latent embeddings toward a zero-mean isotropic
Gaussian: SIGReg(z) = ||mean(z)||^2 + ||Cov(z) - I||^2_F. The "Sketched"
part is a random-projection approximation of the Frobenius norm and is a
Phase 2 optimization; the unsketched O(D^2) form is correct at the small
latent dimensions used here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class LeWMConfig:
    frame_size: int = 16              # H = W = frame_size, grayscale
    latent_dim: int = 32
    encoder_channels: int = 16
    sigreg_lambda: float = 0.01


class LeWM(nn.Module):
    """Encoder + next-latent predictor + SIGReg loss."""

    def __init__(self, cfg: LeWMConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or LeWMConfig()
        c = self.cfg.encoder_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(1, c, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c * 2, self.cfg.latent_dim),
        )
        self.predictor = nn.Linear(self.cfg.latent_dim, self.cfg.latent_dim)
        # Running estimate of the latent variance (the SIGReg normalizer).
        self.register_buffer("latent_variance", torch.tensor(1.0))

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: (B, T, 1, H, W) or (B, 1, H, W)
        if frames.dim() == 5:
            batch, time, channels, height, width = frames.shape
            flat = frames.reshape(batch * time, channels, height, width)
            z = self.encoder(flat)
            return z.reshape(batch, time, -1)
        return self.encoder(frames)

    def predict_next(self, z_t: torch.Tensor) -> torch.Tensor:
        return self.predictor(z_t)

    def sigreg_loss(self, z: torch.Tensor) -> torch.Tensor:
        """Two-term SIGReg: ||mean(z)||^2 + ||Cov(z) - I||^2_F."""
        if z.shape[0] < 2:
            return torch.tensor(0.0, device=z.device)
        mean = z.mean(dim=0)
        mean_penalty = mean.pow(2).mean()
        centered = z - mean.unsqueeze(0)
        cov = centered.T @ centered / max(z.shape[0] - 1, 1)
        iso_penalty = (cov - torch.eye(cov.shape[0], device=z.device)).pow(2).mean()
        return mean_penalty + iso_penalty

    def forward(self, clip: torch.Tensor) -> dict[str, torch.Tensor]:
        # clip: (B, T, 1, H, W). T >= 2.
        z = self.encode(clip)                                 # (B, T, D)
        z_t = z[:, :-1]                                       # (B, T-1, D)
        z_next = z[:, 1:]                                     # (B, T-1, D)
        predicted = self.predict_next(z_t)
        recon_loss = ((predicted - z_next) ** 2).mean()
        sigreg = self.sigreg_loss(z.reshape(-1, z.shape[-1]))
        loss = recon_loss + self.cfg.sigreg_lambda * sigreg
        with torch.no_grad():
            # Mean per-dimension variance — the quantity SIGReg controls
            # toward 1.0. Probe normaliser reads this same scalar.
            flat = z.reshape(-1, z.shape[-1])
            self.latent_variance = flat.var(dim=0).mean().detach().clamp(min=1e-6)
        return {
            "loss": loss,
            "recon_loss": recon_loss,
            "sigreg": sigreg,
            "z": z,
        }

    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()


def train_lewm(
    lewm: LeWM,
    clips: torch.Tensor,
    *,
    steps: int = 200,
    lr: float = 1e-3,
    batch_size: int = 8,
) -> list[float]:
    """Quick training loop for LeWM on a clip tensor.

    clips: (N, T, 1, H, W). Returns the per-step loss history.
    """

    optimizer = torch.optim.Adam(lewm.parameters(), lr=lr)
    n_clips = clips.shape[0]
    history: list[float] = []
    for step in range(steps):
        idx = torch.randint(0, n_clips, (min(batch_size, n_clips),))
        batch = clips[idx]
        out = lewm(batch)
        optimizer.zero_grad()
        out["loss"].backward()
        optimizer.step()
        history.append(float(out["loss"].item()))
    return history
