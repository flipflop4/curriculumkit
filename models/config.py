from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ModelScale(str, Enum):
    """Wave A scale switch — tiny for local dev, wave_a for the rented training run."""

    TINY = "tiny"
    MICRO = "micro"
    WAVE_A = "wave_a"


@dataclass
class WaveAConfig:
    """Topology configuration for the Wave A base model.

    The structural arrangement is fixed across scales; only dimensions change.
    See docs/adr/007-wave-a-model-architecture.md for the architecture record.
    """

    scale: ModelScale = ModelScale.TINY

    # Byte I/O
    vocab_size: int = 260                # 256 bytes + 4 reserved control IDs
    patch_size: int = 4                  # fixed BLT-style patch (entropy patcher deferred)
    max_patches: int = 1024              # patch budget per sequence
    hidden_dim: int = 256                # internal channel width

    # Prelude / Coda byte-local transformers
    prelude_layers: int = 4
    coda_layers: int = 4
    n_heads: int = 4

    # Loop / MoE
    loop_blocks: int = 6
    num_experts: int = 8
    top_k_experts: int = 2
    expert_hidden_dim: int = 512
    train_unrolls: int = 4               # recurrence unrolls during training
    max_unrolls: int = 16                # ACT halting cap at inference
    halting_threshold: float = 0.95      # cumulative halting prob

    # Mamba-2 SSM stripe
    mamba_state_dim: int = 16

    # Titans MAG memory
    memory_dim: int = 128                # query / key channel
    memory_hidden_dim: int = 256         # persistent MLP hidden width
    memory_writes_enabled: bool = False  # set True for the second logged pass

    # Numerical
    dropout: float = 0.0
    layer_norm_eps: float = 1e-5

    @classmethod
    def from_scale(cls, scale: ModelScale | str) -> "WaveAConfig":
        scale_enum = ModelScale(scale) if isinstance(scale, str) else scale
        if scale_enum is ModelScale.TINY:
            return cls(
                scale=ModelScale.TINY,
                hidden_dim=256,
                n_heads=4,
                num_experts=8,
                top_k_experts=2,
                expert_hidden_dim=512,
                train_unrolls=4,
                max_unrolls=16,
                memory_hidden_dim=256,
            )
        if scale_enum is ModelScale.MICRO:
            return cls(
                scale=ModelScale.MICRO,
                hidden_dim=768,
                n_heads=8,
                num_experts=8,
                top_k_experts=2,
                expert_hidden_dim=1536,
                train_unrolls=6,
                max_unrolls=24,
                memory_hidden_dim=768,
            )
        if scale_enum is ModelScale.WAVE_A:
            return cls(
                scale=ModelScale.WAVE_A,
                hidden_dim=1536,
                n_heads=12,
                num_experts=16,
                top_k_experts=2,
                expert_hidden_dim=3072,
                train_unrolls=8,
                max_unrolls=32,
                memory_hidden_dim=2048,
            )
        raise ValueError(f"Unknown scale: {scale}")
