"""Analysis tools for cross-modal plasticity experiments"""

from .interpretability import (
    InterpretabilityAnalyzer,
    compare_stages,
    track_recovery_dynamics,
    TextContributionProver,
    run_text_contribution_proof
)
from .head_importance import (
    compute_head_importance_classification,
    compute_head_importance_entailment,
    get_heads_to_lesion
)

__all__ = [
    'InterpretabilityAnalyzer',
    'compare_stages',
    'track_recovery_dynamics',
    'TextContributionProver',
    'run_text_contribution_proof',
    'compute_head_importance_classification',
    'compute_head_importance_entailment',
    'get_heads_to_lesion'
]
