"""Models for cross-modal plasticity experiments"""

from .lesioning import AttentionLesionHook
from .unified_model import CrossModalIntegrationModel
from .entailment_model import CrossModalEntailmentModel

__all__ = ['AttentionLesionHook', 'CrossModalIntegrationModel', 'CrossModalEntailmentModel']
