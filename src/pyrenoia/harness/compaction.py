"""Learned <|notes|> working-memory context compaction for pyrenoia's harness."""

from __future__ import annotations

import re
from typing import Any

from pyrenoia.tools.protocol import extract_citations

NOTES_START = "<|notes|>"
NOTES_END = "<|/notes|>"

_NOTES_RE = re.compile(re.escape(NOTES_START) + r"(.*?)" + re.escape(NOTES_END), re.DOTALL)

_COMPACTION_INSTRUCTION = (
    "Distill all verified facts from the retrieved <|result|> passages above into a concise "
    f"{NOTES_START}...{NOTES_END} working-memory block. "
    "Preserve every relevant number, entity, and exact <|cite|>doc_id<|/cite|> tag. "
    "Do not invent facts or doc_ids."
)

_HISTORY_COMPACTION_INSTRUCTION = (
    "Summarize the verified facts, entities, user constraints, and exact <|cite|>doc_id<|/cite|> citations "
    f"from the conversation above into a concise {NOTES_START}...{NOTES_END} working-memory block "
    "for answering follow-up questions. Do not invent facts or doc_ids."
)


def estimate_message_tokens(messages: list[dict[str, str]], tokenizer: Any | None = None) -> int:
    """Estimate token count for a message list (uses tokenizer if available, else ~4 chars/tok)."""
    joined = "\n".join(m.get("content", "") for m in messages)
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(joined, add_special_tokens=False))
        except (TypeError, ValueError, RuntimeError):
            return max(1, len(joined) // 4)
    return max(1, len(joined) // 4)


def extract_notes_block(text: str) -> str:
    """Extract the inner content of <|notes|>...<|/notes|>, or return stripped text."""
    m = _NOTES_RE.search(text)
    if m:
        return m.group(1).strip()
    return text.strip()


def verify_compaction_citations(
    notes_text: str,
    retrieved_doc_ids: set[str],
) -> tuple[list[str], list[str]]:
    """Return (valid_citations, hallucinated_citations) found in a compacted notes block."""
    cites = extract_citations(notes_text)
    valid = [c for c in cites if c in retrieved_doc_ids]
    hallucinated = [c for c in cites if c not in retrieved_doc_ids]
    return valid, hallucinated


def compact_messages_with_agent(
    agent: Any,
    messages: list[dict[str, str]],
    *,
    current_user_index: int = 1,
    max_new_tokens: int = 220,
    temperature: float = 0.0,
) -> tuple[list[dict[str, str]], str]:
    """Compress prior turns and intermediate tool/result turns into a single <|notes|> block.

    Preserves the system message AND the active user question (`messages[current_user_index]`)
    even in multi-turn conversations where prior history sits before the current question.
    """
    compaction_msgs = list(messages) + [{"role": "user", "content": _COMPACTION_INSTRUCTION}]
    gen = agent.generate_turn(
        compaction_msgs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        stop_strings=(NOTES_END,),
    )
    notes_body = extract_notes_block(gen.text)
    notes_block = f"{NOTES_START}\n{notes_body}\n{NOTES_END}"

    system_msg = dict(messages[0])
    safe_idx = min(max(1, current_user_index), len(messages) - 1)
    active_user_msg = dict(messages[safe_idx])
    compacted: list[dict[str, str]] = [
        system_msg,
        active_user_msg,
        {"role": "user", "content": notes_block},
    ]
    return compacted, notes_block


def compact_history_with_agent(
    agent: Any,
    system_prompt: str,
    history: list[dict[str, str]],
    *,
    max_new_tokens: int = 260,
    temperature: float = 0.0,
) -> tuple[list[dict[str, str]], str]:
    """Compact completed session history between user turns into a single alternating user/assistant notes pair."""
    if not history:
        return [], ""
    compaction_msgs = (
        [{"role": "system", "content": system_prompt}]
        + [dict(m) for m in history]
        + [{"role": "user", "content": _HISTORY_COMPACTION_INSTRUCTION}]
    )
    gen = agent.generate_turn(
        compaction_msgs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        stop_strings=(NOTES_END,),
    )
    notes_body = extract_notes_block(gen.text)
    notes_block = f"{NOTES_START}\n{notes_body}\n{NOTES_END}"
    compacted_history = [
        {"role": "user", "content": f"Conversation working memory:\n{notes_block}"},
        {"role": "assistant", "content": "Noted. I will use these verified facts and citations for follow-up questions."},
    ]
    return compacted_history, notes_block
