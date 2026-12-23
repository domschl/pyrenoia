"""Deterministic verifier and exact/near-duplicate filter for synthetic training data."""

from __future__ import annotations

import hashlib
import re

from pyrenoia.tools.dsl import safe_dsl
from pyrenoia.tools.protocol import (
    CALL_END,
    CALL_START,
    CITE_END,
    CITE_START,
    RESULT_END,
    RESULT_START,
    THINK_END,
    THINK_START,
    extract_citations,
    extract_tool_calls,
    parse_tool_call,
    validate_tool_call,
)

_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    (THINK_START, THINK_END),
    (CALL_START, CALL_END),
    (RESULT_START, RESULT_END),
    (CITE_START, CITE_END),
    ("<|notes|>", "<|/notes|>"),
)


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def verify_record(
    text: str,
    *,
    retrieved_doc_ids: set[str] | None = None,
    min_chars: int = 20,
    max_chars: int = 16000,
) -> tuple[bool, str]:
    """Verify length, balanced protocol tags, valid tool/DSL syntax, and citation grounding."""
    s = text.strip()
    if len(s) < min_chars:
        return False, "too_short"
    if len(s) > max_chars:
        return False, "too_long"

    for start_tag, end_tag in _TAG_PAIRS:
        if s.count(start_tag) != s.count(end_tag):
            return False, f"unbalanced_tags:{start_tag}"

    calls = extract_tool_calls(s)
    for raw_call in calls:
        try:
            parsed = parse_tool_call(raw_call)
        except (ValueError, SyntaxError):
            return False, f"malformed_call:{raw_call[:40]}"
        ok, err = validate_tool_call(parsed)
        if not ok:
            return False, f"invalid_call:{err}"
        if parsed.name == "calc":
            expr = str(parsed.args.get("expr", ""))
            try:
                safe_dsl(expr)
            except Exception as exc:  # noqa: BLE001
                return False, f"dsl_error:{type(exc).__name__}"

    if retrieved_doc_ids is not None:
        cites = extract_citations(s)
        for doc_id in cites:
            if doc_id not in retrieved_doc_ids:
                return False, f"hallucinated_cite:{doc_id}"

    return True, "ok"


class TextDeduplicator:
    """Fast CPU exact-hash + character n-gram Jaccard near-duplicate filter."""

    def __init__(self, *, ngram: int = 5, jaccard_threshold: float = 0.85, max_shingle_pool: int = 2000) -> None:
        self.ngram = ngram
        self.jaccard_threshold = jaccard_threshold
        self.max_shingle_pool = max_shingle_pool
        self._exact_hashes: set[str] = set()
        self._shingle_pool: list[frozenset[str]] = []

    def _shingles(self, norm: str) -> frozenset[str]:
        if len(norm) <= self.ngram:
            return frozenset([norm])
        step = max(1, len(norm) // 160)
        return frozenset(norm[i : i + self.ngram] for i in range(0, len(norm) - self.ngram + 1, step))

    def is_duplicate(self, text: str) -> bool:
        norm = _normalize_for_dedup(text)
        if not norm:
            return True
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest in self._exact_hashes:
            return True

        sh = self._shingles(norm)
        if self.jaccard_threshold < 1.0:
            for existing in self._shingle_pool:
                inter = len(sh & existing)
                if inter == 0:
                    continue
                union = len(sh) + len(existing) - inter
                if union > 0 and (float(inter) / float(union)) >= self.jaccard_threshold:
                    return True

        self._exact_hashes.add(digest)
        if len(self._shingle_pool) < self.max_shingle_pool:
            self._shingle_pool.append(sh)
        return False

    def filter_unique(self, texts: list[str]) -> list[str]:
        return [t for t in texts if not self.is_duplicate(t)]
