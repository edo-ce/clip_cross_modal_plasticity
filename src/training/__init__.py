"""Training utilities for cross-modal plasticity experiments"""

from .unified_training import (
    train_unified_model,
    evaluate_model,
    run_text_contribution_analysis,
    create_optimizer,
    create_scheduler,
    train_epoch
)

__all__ = [
    'train_unified_model',
    'evaluate_model',
    'run_text_contribution_analysis',
    'create_optimizer',
    'create_scheduler',
    'train_epoch'
]
