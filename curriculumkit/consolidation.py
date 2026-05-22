"""Public entry point for consolidation callbacks.

Re-exports the callable factories from :mod:`core.consolidation` under the
``curriculumkit.consolidation`` namespace.
"""

from core.consolidation import (
    evaluate_routing_entropy,
    freeze_module,
    prune_unused,
    replay_memory,
    sleep_phase,
)

__all__ = [
    "evaluate_routing_entropy",
    "freeze_module",
    "prune_unused",
    "replay_memory",
    "sleep_phase",
]
