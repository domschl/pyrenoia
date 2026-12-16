"""Rollout trace container and verifiable answer/reward scoring helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass

_ABSTAIN_PATTERNS = (
    "could not find",
    "cannot find",
    "not found",
    "no information",
    "do not contain",
    "doesn't contain",
    "not mentioned",
    "unable to find",
)


@dataclass
class RolloutTrace:
    question: str
    full_ids: list[int]
    assistant_mask: list[bool]
    rendered_text: str
    final_answer: str
    tool_calls_raw: list[str]
    tool_calls_valid: int
    tool_calls_total: int
    retrieved_doc_ids: set[str]
    cited_doc_ids: list[str]
    thorough_retried: bool = False


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def answer_matches(final_answer: str, expected: str, should_abstain: bool = False) -> bool:
    norm = _normalize_text(final_answer)
    if should_abstain:
        return any(pat in norm for pat in _ABSTAIN_PATTERNS)
    exp_norm = _normalize_text(expected)
    if not exp_norm:
        return False
    return exp_norm in norm


def score_rollout_reward(
    trace: RolloutTrace,
    *,
    expected_answer: str,
    expected_doc_ids: tuple[str, ...] = (),
    should_abstain: bool = False,
    requires_tool: bool = True,
) -> float:
    """Purely programmatic verifiable reward for tool-using rollouts."""
    reward = 0.0

    if trace.tool_calls_total > 0:
        if trace.tool_calls_valid == trace.tool_calls_total:
            reward += 0.2
        else:
            reward -= 0.2
    elif requires_tool:
        reward -= 0.1

    if answer_matches(trace.final_answer, expected_answer, should_abstain=should_abstain):
        reward += 0.5

    if trace.cited_doc_ids:
        hallucinated = [c for c in trace.cited_doc_ids if c not in trace.retrieved_doc_ids]
        if hallucinated:
            reward -= 0.5
        elif expected_doc_ids and any(c in expected_doc_ids for c in trace.cited_doc_ids):
            reward += 0.2
    elif expected_doc_ids and not should_abstain:
        reward -= 0.05

    return reward
