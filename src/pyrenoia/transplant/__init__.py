"""Epoch 4 weight-space pruning, latent+KL healing, and pure-English Gate 1 evaluation."""

from pyrenoia.transplant.eval_english import evaluate_english_gate1, exact_match, token_f1
from pyrenoia.transplant.heal import HealConfig, heal_transplanted_model
from pyrenoia.transplant.prune import (
    compute_layer_and_mlp_importance,
    compute_pca_and_width_importance,
    count_qwen3_params,
    prune_qwen3_model,
    prune_qwen3_width_pca,
)

__all__ = [
    "HealConfig",
    "compute_layer_and_mlp_importance",
    "compute_pca_and_width_importance",
    "count_qwen3_params",
    "evaluate_english_gate1",
    "exact_match",
    "heal_transplanted_model",
    "prune_qwen3_model",
    "prune_qwen3_width_pca",
    "token_f1",
]
