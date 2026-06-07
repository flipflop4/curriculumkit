"""Optional learner components for curriculumkit examples and probes.

These utilities are deliberately outside ``core``. They are small PyTorch
models, routers, and diagnostics that demonstrate how to use curriculumkit's
stage-binding interface without making model architecture part of the engine.
"""

from components.routers import RouterStats, TopKRouter
from components.stage_models import (
    DenseSharedTrunk,
    PrivateStageColumns,
    ProgressiveColumns,
    RoutedMoEStageModel,
)
from components.transfer import TransferRow, summarize_transfer, transfer_delta

__all__ = [
    "DenseSharedTrunk",
    "PrivateStageColumns",
    "ProgressiveColumns",
    "RoutedMoEStageModel",
    "RouterStats",
    "TopKRouter",
    "TransferRow",
    "summarize_transfer",
    "transfer_delta",
]
