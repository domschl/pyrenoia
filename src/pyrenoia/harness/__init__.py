"""Co-designed low-footprint research harness for pyrenoia."""

from pyrenoia.harness.compaction import (
    NOTES_END,
    NOTES_START,
    compact_messages_with_agent,
    estimate_message_tokens,
    extract_notes_block,
    verify_compaction_citations,
)
from pyrenoia.harness.runner import is_legacy_checkpoint_path, load_any_model, run_harness_rollout
from pyrenoia.harness.sources import LocalRetrieverSource, SourceConnector, SourceRegistry

__all__ = [
    "NOTES_END",
    "NOTES_START",
    "LocalRetrieverSource",
    "SourceConnector",
    "SourceRegistry",
    "compact_messages_with_agent",
    "estimate_message_tokens",
    "extract_notes_block",
    "is_legacy_checkpoint_path",
    "load_any_model",
    "run_harness_rollout",
    "verify_compaction_citations",
]
