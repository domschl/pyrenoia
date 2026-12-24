"""Epoch 3 adaptive curriculum, diagnostic probes, verifier, and Tier A/B/C data engine."""

from pyrenoia.curriculum.axes import (
    COGNITIVE_AXES,
    combine_two_stage_scores,
    compute_adaptive_weights,
    uniform_axis_weights,
)
from pyrenoia.curriculum.generator import (
    SeededLlamaGenerator,
    format_turns_as_text,
    generate_tier_a_axis_texts,
    pack_texts_to_shards,
)
from pyrenoia.curriculum.probes import (
    DiagnosticProbe,
    evaluate_diagnostic_probes,
    generate_diagnostic_probes,
    score_probe_response,
)
from pyrenoia.curriculum.verifier import TextDeduplicator, verify_record

__all__ = [
    "COGNITIVE_AXES",
    "DiagnosticProbe",
    "SeededLlamaGenerator",
    "TextDeduplicator",
    "combine_two_stage_scores",
    "compute_adaptive_weights",
    "evaluate_diagnostic_probes",
    "format_turns_as_text",
    "generate_diagnostic_probes",
    "generate_tier_a_axis_texts",
    "pack_texts_to_shards",
    "score_probe_response",
    "uniform_axis_weights",
    "verify_record",
]
