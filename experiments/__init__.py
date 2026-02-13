"""
Cross-Modal Plasticity Experiments.

The main experiment is in crossmodal_plasticity_test.py which uses the
unified architecture (CrossModalIntegrationModel) throughout all stages.

Usage:
    python experiments/crossmodal_plasticity_test.py
    python experiments/crossmodal_plasticity_test.py data.dataset=cifar100
    python experiments/crossmodal_plasticity_test.py lesion.percentage=0.5
"""

from .crossmodal_plasticity_test import run_unified_plasticity_experiment

__all__ = ['run_unified_plasticity_experiment']
