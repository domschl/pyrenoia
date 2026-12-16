"""Co-designed low-footprint research harness for pyrenoia."""

from pyrenoia.harness.compaction import (
    NOTES_END,
    NOTES_START,
    compact_history_with_agent,
    compact_messages_with_agent,
    estimate_message_tokens,
    extract_notes_block,
    verify_compaction_citations,
)
from pyrenoia.harness.runner import load_any_model, run_harness_rollout
from pyrenoia.harness.sources import LocalRetrieverSource, SourceConnector, SourceRegistry

__all__ = [
    "NOTES_END",
    "NOTES_START",
    "LocalRetrieverSource",
    "SourceConnector",
    "SourceRegistry",
    "compact_history_with_agent",
    "compact_messages_with_agent",
    "estimate_message_tokens",
    "extract_notes_block",
    "load_any_model",
    "run_harness_rollout",
    "verify_compaction_citations",
]
