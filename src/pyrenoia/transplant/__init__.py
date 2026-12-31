"""Weight-space pruning, K-FAC spectral compression, latent+KL healing, and evaluation."""

from pyrenoia.transplant.dissociation import (
    CircuitImportance,
    apply_circuit_dial,
    build_asymmetric_mlp_ratios,
    collect_circuit_importance,
    rank_contrastive_circuits,
    restore_dial_weights,
    snapshot_dial_weights,
)
from pyrenoia.transplant.engram import (
    EngramBridge,
    EngramGraftedQwen3,
    GGUFEngramTable,
    InMemoryEngramTable,
    compute_engram_ngram_hashes,
    dequantize_iq4_nl_rows,
    dequantize_q5_0_rows,
)
from pyrenoia.transplant.eval_english import evaluate_english_gate1, exact_match, token_f1
from pyrenoia.transplant.eval_spectral import evaluate_spectral_model
from pyrenoia.transplant.heal import HealConfig, heal_transplanted_model
from pyrenoia.transplant.kfac import KFACFactors, collect_mlp_kfac, compute_kfac_eigendecomp
from pyrenoia.transplant.micro_heal import (
    MicroHealConfig,
    build_packed_reasoning_pool,
    micro_heal_model,
    micro_heal_model_from_cache,
    precompute_teacher_topk,
)
from pyrenoia.transplant.prune import (
    compute_layer_and_mlp_importance,
    compute_pca_and_width_importance,
    count_qwen3_params,
    prune_qwen3_model,
    prune_qwen3_width_pca,
)
from pyrenoia.transplant.spectral_compress import (
    FactorizedLinear,
    apply_kfac_spectral_filter,
    apply_low_rank_compression,
    restore_mlp_weights,
    snapshot_mlp_weights,
)

__all__ = [
    "CircuitImportance",
    "EngramBridge",
    "EngramGraftedQwen3",
    "FactorizedLinear",
    "GGUFEngramTable",
    "HealConfig",
    "InMemoryEngramTable",
    "KFACFactors",
    "MicroHealConfig",
    "apply_circuit_dial",
    "apply_kfac_spectral_filter",
    "apply_low_rank_compression",
    "build_asymmetric_mlp_ratios",
    "build_packed_reasoning_pool",
    "collect_circuit_importance",
    "collect_mlp_kfac",
    "compute_engram_ngram_hashes",
    "compute_kfac_eigendecomp",
    "compute_layer_and_mlp_importance",
    "compute_pca_and_width_importance",
    "count_qwen3_params",
    "dequantize_iq4_nl_rows",
    "dequantize_q5_0_rows",
    "evaluate_english_gate1",
    "evaluate_spectral_model",
    "exact_match",
    "heal_transplanted_model",
    "micro_heal_model",
    "micro_heal_model_from_cache",
    "precompute_teacher_topk",
    "prune_qwen3_model",
    "prune_qwen3_width_pca",
    "rank_contrastive_circuits",
    "restore_dial_weights",
    "restore_mlp_weights",
    "snapshot_dial_weights",
    "snapshot_mlp_weights",
    "token_f1",
]
