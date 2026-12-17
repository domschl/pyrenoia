"""Phase 002 synthetic trajectory generators for multi-turn refinement & multi-avenue research.

All generators enforce:
- Neutral randomized doc_ids (zero prefix leakage between answerable & unanswerable tasks).
- Exact lockstep with Stage 2 `SearchHit.to_compact_dict()` (including `total_chars`) and
  `_THOROUGH_RETRY_NUDGE` harness semantics.
- Strict exclusion of eval-blacklisted Wikipedia entities.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from pyrenoia.harness.runner import _THOROUGH_RETRY_NUDGE
from pyrenoia.synthetic.retrieval_gen import (
    DISCIPLINES,
    INSTRUMENTS,
    TRAIN_CITIES,
    TRAIN_GIVEN,
    TRAIN_SURNAMES,
)
from pyrenoia.tools.calc import safe_calc
from pyrenoia.tools.protocol import DEFAULT_SYSTEM_PROMPT, format_tool_call

_ABSTAIN_TEMPLATES: tuple[str, ...] = (
    "I could not find this information in the provided documents.",
    "The retrieved documents do not contain the answer to this question.",
    "There is no information in the documents to answer that.",
    "I cannot find that detail in the retrieved passages.",
    "That information is not mentioned in the provided documents.",
)

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
        "from", "had", "has", "have", "he", "her", "his", "how", "i", "in", "into",
        "is", "it", "its", "of", "on", "or", "she", "that", "the", "their", "them",
        "they", "this", "to", "was", "we", "were", "what", "when", "where", "which",
        "who", "why", "with", "you", "your",
    }
)


def _neutral_doc_id(rng: random.Random, used: set[str]) -> str:
    while True:
        style = rng.randrange(3)
        if style == 0:
            did = f"d{rng.randint(1000, 9999)}"
        elif style == 1:
            did = f"w{rng.randint(10000, 999999)}"
        else:
            did = f"p{rng.randint(100, 9999)}"
        if did not in used:
            used.add(did)
            return did


def _extract_keywords(text: str, max_words: int = 6) -> list[str]:
    words = [w.strip("?,.'\"():;") for w in text.split()]
    out = [w for w in words if len(w) > 2 and w.lower() not in _STOPWORDS]
    return out[:max_words]


def _make_search_result_json(docs: list[dict[str, Any]]) -> str:
    payload = []
    for d in docs:
        txt = str(d["text"])
        start = int(d.get("start", 0))
        end = int(d.get("end", start + len(txt)))
        total = int(d.get("total_chars", len(txt)))
        payload.append(
            {
                "doc_id": str(d["doc_id"]),
                "title": str(d["title"]),
                "span": [start, end],
                "text": txt,
                "total_chars": total,
            }
        )
    return json.dumps(payload, ensure_ascii=False)


def _is_blacklisted(text: str, blacklist: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(re.search(rf"\b{re.escape(term)}\b", low) for term in blacklist)


def _load_squad_train(
    hf_cache_dir: Path,
    blacklist: tuple[str, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sq_train = hf_cache_dir / "rajpurkar/squad_v2/squad_v2/train-00000-of-00001.parquet"
    rows = pq.read_table(sq_train, columns=["title", "context", "question", "answers"]).to_pylist()
    ans_rows: list[dict[str, Any]] = []
    unans_rows: list[dict[str, Any]] = []
    for r in rows:
        ctx = str(r["context"]).strip()
        if len(ctx) > 1400:
            continue
        title = str(r["title"]).replace("_", " ").strip()
        q = str(r["question"]).strip()
        if _is_blacklisted(f"{title} {q}", blacklist):
            continue
        if r["answers"]["text"]:
            ans_rows.append({"title": title, "context": ctx, "question": q, "answer": str(r["answers"]["text"][0]).strip()})
        else:
            unans_rows.append({"title": title, "context": ctx, "question": q})
    return ans_rows, unans_rows


def _make_followup_question(title: str, q2: str, rng: random.Random) -> str:
    """Turn a standalone question into a realistic multi-turn follow-up referencing prior context."""
    # Replace literal title mentions with natural bare pronouns or short anaphoric phrases
    pattern = re.compile(re.escape(title), re.IGNORECASE)
    if pattern.search(q2) and rng.random() < 0.85:
        replacement = rng.choice(("it", "it", "he", "they", "that subject", "this topic"))
        modified = pattern.sub(replacement, q2, count=1)
        if modified != q2:
            prefix = rng.choice(("", "", "And ", "Follow-up: ", "Also, "))
            return (prefix + modified).strip()
    # Also try replacing the last word (surname/noun) of multi-word titles
    parts = [p for p in title.split() if len(p) >= 4]
    if len(parts) >= 2:
        last_pat = re.compile(rf"\b{re.escape(parts[-1])}\b", re.IGNORECASE)
        if last_pat.search(q2) and rng.random() < 0.7:
            replacement = rng.choice(("it", "he", "she", "they"))
            modified = last_pat.sub(replacement, q2, count=1)
            if modified != q2:
                return modified.strip()
    prefix = rng.choice(
        (
            "Follow-up on that: ",
            "And regarding that same topic, ",
            "Also, ",
            "Going deeper on this: ",
        )
    )
    q_low = q2[0].lower() + q2[1:] if len(q2) > 1 and q2[1].islower() else q2
    return prefix + q_low


def build_multiturn_refinement_records(
    hf_cache_dir: Path,
    *,
    n_anaphora: int = 700,
    n_disambig: int = 400,
    n_cross_calc: int = 400,
    seed: int = 4001,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    blacklist: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Generate 2-turn refinement trajectories (anaphora, disambiguation/switch, cross-turn calc)."""
    rng = random.Random(seed)
    ans_rows, _ = _load_squad_train(hf_cache_dir, blacklist)
    rng.shuffle(ans_rows)

    distractor_pool = [(r["title"], r["context"]) for r in ans_rows[:2500]]
    out: list[dict[str, Any]] = []

    # 1. Anaphora follow-up on multi-question SQuAD v2 contexts
    by_ctx: dict[str, list[dict[str, Any]]] = {}
    for r in ans_rows:
        by_ctx.setdefault(r["context"], []).append(r)
    multi_ctxs = [items for items in by_ctx.values() if len(items) >= 2]
    rng.shuffle(multi_ctxs)

    for idx, items in enumerate(multi_ctxs[:n_anaphora]):
        r1, r2 = items[0], items[1]
        used: set[str] = set()
        tid = _neutral_doc_id(rng, used)
        title = r1["title"]
        ctx = r1["context"]

        q2_followup = _make_followup_question(title, r2["question"], rng)
        kws = _extract_keywords(f"{title} {r2['question']}", max_words=6)
        query2 = " ".join(kws) or title
        docs2: list[dict[str, Any]] = [{"doc_id": tid, "title": title, "text": ctx, "total_chars": len(ctx)}]
        for j in range(2):
            dt, dc = distractor_pool[(idx * 2 + j) % len(distractor_pool)]
            if dc != ctx:
                docs2.append({"doc_id": _neutral_doc_id(rng, used), "title": dt, "text": dc[:550], "total_chars": len(dc)})
        rng.shuffle(docs2)

        out.append(
            {
                "source": "p2_multiturn_anaphora",
                "turns": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": r1["question"]},
                    {"role": "history_assistant", "content": f"{r1['answer']} <|cite|>{tid}<|/cite|>"},
                    {"role": "user", "content": q2_followup},
                    {
                        "role": "think",
                        "content": f"The follow-up refers to {title} from the previous turn; search for the requested detail.",
                    },
                    {"role": "call", "content": format_tool_call("search", query=query2, k=4)},
                    {"role": "result", "content": _make_search_result_json(docs2)},
                    {"role": "think", "content": f"Passage {tid} directly states the answer: {r2['answer']}."},
                    {"role": "assistant", "content": f"{r2['answer']} <|cite|>{tid}<|/cite|>"},
                ],
            }
        )

    # 2. Disambiguation / scope switch between two distinct entities
    by_title: dict[str, dict[str, Any]] = {}
    for r in ans_rows:
        if r["title"] not in by_title:
            by_title[r["title"]] = r
    distinct = list(by_title.values())
    rng.shuffle(distinct)
    switch_templates = (
        "Actually, I meant {title_b} instead. {q_b}",
        "Not {title_a}—what about {title_b}? {q_b}",
        "Switching topics to {title_b}: {q_b}",
        "Wait, let's check {title_b} instead of {title_a}. {q_b}",
    )

    for idx in range(min(n_disambig, len(distinct) // 2)):
        ra = distinct[2 * idx]
        rb = distinct[2 * idx + 1]
        used = set()
        id_a = _neutral_doc_id(rng, used)
        id_b = _neutral_doc_id(rng, used)
        q2 = rng.choice(switch_templates).format(title_a=ra["title"], title_b=rb["title"], q_b=rb["question"])
        query_b = " ".join(_extract_keywords(f"{rb['title']} {rb['question']}", max_words=6)) or rb["title"]
        docs_b: list[dict[str, Any]] = [
            {"doc_id": id_b, "title": rb["title"], "text": rb["context"], "total_chars": len(rb["context"])}
        ]
        for j in range(2):
            dt, dc = distractor_pool[(idx * 3 + j + 500) % len(distractor_pool)]
            if dc != rb["context"]:
                docs_b.append({"doc_id": _neutral_doc_id(rng, used), "title": dt, "text": dc[:550], "total_chars": len(dc)})
        rng.shuffle(docs_b)

        out.append(
            {
                "source": "p2_multiturn_disambig",
                "turns": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": ra["question"]},
                    {"role": "history_assistant", "content": f"{ra['answer']} <|cite|>{id_a}<|/cite|>"},
                    {"role": "user", "content": q2},
                    {
                        "role": "think",
                        "content": f"The user switched focus to {rb['title']}; search for {rb['title']}.",
                    },
                    {"role": "call", "content": format_tool_call("search", query=query_b, k=4)},
                    {"role": "result", "content": _make_search_result_json(docs_b)},
                    {"role": "think", "content": f"Document {id_b} contains the answer for {rb['title']}."},
                    {"role": "assistant", "content": f"{rb['answer']} <|cite|>{id_b}<|/cite|>"},
                ],
            }
        )

    # 3. Cross-turn symbolic calculation (disjoint fictional entities -> forces search + calc!)
    for idx in range(n_cross_calc):
        used = set()
        id1 = _neutral_doc_id(rng, used)
        id2 = _neutral_doc_id(rng, used)
        name1 = f"{rng.choice(TRAIN_GIVEN)} {rng.choice(TRAIN_SURNAMES)}"
        name2 = f"{rng.choice(TRAIN_GIVEN)} {rng.choice(TRAIN_SURNAMES)}"
        while name2 == name1:
            name2 = f"{rng.choice(TRAIN_GIVEN)} {rng.choice(TRAIN_SURNAMES)}"
        city1 = rng.choice(TRAIN_CITIES)
        city2 = rng.choice(TRAIN_CITIES)
        disc = rng.choice(DISCIPLINES)
        inst = rng.choice(INSTRUMENTS)

        if idx % 2 == 0:
            # Same-entity follow-up calc using prior turn's verified years
            y_born = rng.randint(1720, 1920)
            span = rng.randint(28, 86)
            y_died = y_born + span
            expr = f"{y_died} - {y_born}"
            val = safe_calc(expr)
            q1 = f"In what years was {name1} born and when did they die?"
            a1 = f"{name1} was born in {y_born} and died in {y_died} <|cite|>{id1}<|/cite|>."
            q2 = rng.choice(
                (
                    "Using those two years, subtract the birth year from the death year.",
                    "How many years apart are those two years?",
                    "Compute the difference between their death year and birth year.",
                )
            )
            out.append(
                {
                    "source": "p2_multiturn_cross_calc",
                    "turns": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": q1},
                        {"role": "history_assistant", "content": a1},
                        {"role": "user", "content": q2},
                        {
                            "role": "think",
                            "content": f"Use calc() to compute the exact difference between {y_died} and {y_born} from Turn 1.",
                        },
                        {"role": "call", "content": format_tool_call("calc", expr=expr)},
                        {"role": "result", "content": val},
                        {"role": "think", "content": f"The exact difference is {val} years."},
                        {"role": "assistant", "content": f"{val} years <|cite|>{id1}<|/cite|>"},
                    ],
                }
            )
        else:
            # Cross-entity lookup + calc (Turn 1 gives Entity A metric; Turn 2 searches Entity B and computes)
            m1 = rng.randint(40, 450)
            m2 = rng.randint(40, 450)
            if m2 == m1:
                m2 += 25
            op_kind = idx % 3
            if op_kind == 0:
                expr = f"{m1} + {m2}"
                q2 = f"Now add the mass of the {city2} {inst} to that figure."
            elif op_kind == 1:
                hi, lo = max(m1, m2), min(m1, m2)
                expr = f"abs({m2} - {m1})"
                q2 = f"What is the absolute difference in grams between that and the {city2} {inst}?"
                _ = (hi, lo)
            else:
                small = rng.randint(2, 12)
                m2 = small
                expr = f"{m1} * {m2}"
                q2 = f"Multiply that mass by the number of mirrors in the {city2} {disc} observatory."

            val = safe_calc(expr)
            if op_kind == 2:
                doc2_text = (
                    f"The {city2} {disc} observatory operates {m2} primary mirrors engineered by {name2}."
                )
                doc2_title = f"{city2} {disc.title()} Observatory"
                q2_search = f"{city2} {disc} observatory mirrors"
            else:
                doc2_text = (
                    f"The {city2} {inst} designed by {name2} has a recorded mass of {m2} grams."
                )
                doc2_title = f"{city2} {inst.title()}"
                q2_search = f"{city2} {inst} mass"

            dist_t, dist_c = distractor_pool[idx % len(distractor_pool)]
            docs2 = [
                {"doc_id": id2, "title": doc2_title, "text": doc2_text, "total_chars": len(doc2_text)},
                {"doc_id": _neutral_doc_id(rng, used), "title": dist_t, "text": dist_c[:420], "total_chars": len(dist_c)},
            ]
            rng.shuffle(docs2)

            out.append(
                {
                    "source": "p2_multiturn_cross_calc",
                    "turns": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"What is the mass in grams of the {city1} {inst}?"},
                        {"role": "history_assistant", "content": f"The {city1} {inst} weighs {m1} grams <|cite|>{id1}<|/cite|>."},
                        {"role": "user", "content": q2},
                        {"role": "think", "content": f"First search the documents for {doc2_title}, then calculate."},
                        {"role": "call", "content": format_tool_call("search", query=q2_search, k=4)},
                        {"role": "result", "content": _make_search_result_json(docs2)},
                        {"role": "think", "content": f"Combine {m1} from {id1} with {m2} from {id2} via calc()."},
                        {"role": "call", "content": format_tool_call("calc", expr=expr)},
                        {"role": "result", "content": val},
                        {"role": "think", "content": f"The calculation gives {val}."},
                        {"role": "assistant", "content": f"{val} <|cite|>{id1}<|/cite|> <|cite|>{id2}<|/cite|>"},
                    ],
                }
            )

    rng.shuffle(out)
    return out


def build_multi_avenue_recovery_records(
    hf_cache_dir: Path,
    *,
    n_reformulate: int = 900,
    n_read_more: int = 375,
    n_list_docs: int = 225,
    seed: int = 4002,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    blacklist: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Generate multi-avenue search recovery traces (query reformulation, read() continuation, list_docs())."""
    rng = random.Random(seed)
    ans_rows, _ = _load_squad_train(hf_cache_dir, blacklist)
    rng.shuffle(ans_rows)

    distractor_pool = [(r["title"], r["context"]) for r in ans_rows[-3000:]]
    out: list[dict[str, Any]] = []

    # 1. Query reformulation after weak/unrelated initial search hits (+ 20% thorough-nudge recovery)
    for idx, r in enumerate(ans_rows[:n_reformulate]):
        used: set[str] = set()
        tid = _neutral_doc_id(rng, used)
        title = r["title"]
        ctx = r["context"]
        q = r["question"]
        ans = r["answer"]

        kws = _extract_keywords(q, max_words=6)
        # First query uses a narrower subset; second query adds title/broader terms
        q_first = " ".join(kws[-3:]) if len(kws) >= 4 else " ".join(kws[:2] or [title])
        q_second = " ".join(_extract_keywords(f"{title} {q}", max_words=6)) or title
        if q_second.lower() == q_first.lower():
            q_second = f"{title} {q_first}".strip()

        miss_docs: list[dict[str, Any]] = []
        for j in range(3):
            dt, dc = distractor_pool[(idx * 3 + j) % len(distractor_pool)]
            if dc != ctx:
                miss_docs.append({"doc_id": _neutral_doc_id(rng, used), "title": dt, "text": dc[:480], "total_chars": len(dc)})

        hit_docs: list[dict[str, Any]] = [{"doc_id": tid, "title": title, "text": ctx, "total_chars": len(ctx)}]
        for j in range(2):
            dt, dc = distractor_pool[(idx * 2 + j + 900) % len(distractor_pool)]
            if dc != ctx:
                hit_docs.append({"doc_id": _neutral_doc_id(rng, used), "title": dt, "text": dc[:480], "total_chars": len(dc)})
        rng.shuffle(hit_docs)

        if idx % 5 == 0:
            # Train native response to the Stage 2 --thorough retry nudge
            turns = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": q},
                {"role": "think", "content": "Search the documents for the answer."},
                {"role": "call", "content": format_tool_call("search", query=q_first, k=4)},
                {"role": "result", "content": _make_search_result_json(miss_docs)},
                {"role": "think", "content": "Those passages do not answer the question."},
                {"role": "assistant", "content": rng.choice(_ABSTAIN_TEMPLATES)},
                {"role": "user", "content": _THOROUGH_RETRY_NUDGE},
                {
                    "role": "think",
                    "content": f"Try a broader reformulated query including key entity terms ({q_second}).",
                },
                {"role": "call", "content": format_tool_call("search", query=q_second, k=4)},
                {"role": "result", "content": _make_search_result_json(hit_docs)},
                {"role": "think", "content": f"Document {tid} directly answers the question: {ans}."},
                {"role": "assistant", "content": f"{ans} <|cite|>{tid}<|/cite|>"},
            ]
        else:
            turns = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": q},
                {"role": "think", "content": "Search for passages relevant to the question."},
                {"role": "call", "content": format_tool_call("search", query=q_first, k=4)},
                {"role": "result", "content": _make_search_result_json(miss_docs)},
                {
                    "role": "think",
                    "content": "The first search returned unrelated passages; reformulate the query with broader keywords.",
                },
                {"role": "call", "content": format_tool_call("search", query=q_second, k=4)},
                {"role": "result", "content": _make_search_result_json(hit_docs)},
                {"role": "think", "content": f"Passage {tid} contains the answer: {ans}."},
                {"role": "assistant", "content": f"{ans} <|cite|>{tid}<|/cite|>"},
            ]
        out.append({"source": "p2_multi_avenue_reformulate", "turns": turns})

    # 2. Truncated snippet -> read(doc_id, start=cut) continuation
    read_candidates = []
    for r in ans_rows[n_reformulate : n_reformulate + 4000]:
        ctx = r["context"]
        pos = ctx.lower().find(r["answer"].lower())
        if len(ctx) >= 480 and pos >= 240:
            read_candidates.append((r, pos))
    rng.shuffle(read_candidates)

    for idx, (r, ans_pos) in enumerate(read_candidates[:n_read_more]):
        used = set()
        tid = _neutral_doc_id(rng, used)
        title = r["title"]
        ctx = r["context"]
        q = r["question"]
        ans = r["answer"]

        # Cut snippet strictly before the answer appears
        cut = max(180, min(ans_pos - 20, 320))
        prefix = ctx[:cut].rsplit(" ", 1)[0]
        cut = len(prefix)
        remainder = ctx[cut:]
        query = " ".join(_extract_keywords(f"{title} {q}", max_words=5)) or title

        search_docs = [
            {"doc_id": tid, "title": title, "start": 0, "end": cut, "text": prefix, "total_chars": len(ctx)},
        ]
        dt, dc = distractor_pool[(idx + 1200) % len(distractor_pool)]
        search_docs.append({"doc_id": _neutral_doc_id(rng, used), "title": dt, "text": dc[:420], "total_chars": len(dc)})
        rng.shuffle(search_docs)

        read_res = json.dumps(
            {
                "doc_id": tid,
                "title": title,
                "span": [cut, len(ctx)],
                "total_chars": len(ctx),
                "text": remainder,
            },
            ensure_ascii=False,
        )
        out.append(
            {
                "source": "p2_multi_avenue_read",
                "turns": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": q},
                    {"role": "think", "content": "Search the documents for the answer."},
                    {"role": "call", "content": format_tool_call("search", query=query, k=4)},
                    {"role": "result", "content": _make_search_result_json(search_docs)},
                    {
                        "role": "think",
                        "content": f"Document {tid} ({title}) is relevant, but the snippet ends at {cut} of {len(ctx)} characters; read further.",
                    },
                    {"role": "call", "content": format_tool_call("read", doc_id=tid, start=cut, length=800)},
                    {"role": "result", "content": read_res},
                    {"role": "think", "content": f"The continuation of {tid} directly states: {ans}."},
                    {"role": "assistant", "content": f"{ans} <|cite|>{tid}<|/cite|>"},
                ],
            }
        )

    # 3. Empty search -> list_docs(filter=...) -> read(doc_id)
    list_offset = n_reformulate + 4000
    for idx, r in enumerate(ans_rows[list_offset : list_offset + n_list_docs]):
        used = set()
        tid = _neutral_doc_id(rng, used)
        title = r["title"]
        ctx = r["context"]
        q = r["question"]
        ans = r["answer"]

        kws = _extract_keywords(q, max_words=5)
        q_first = " ".join(kws[:4]) or title
        filt = title.split()[0] if title.split() else ""
        listed = [{"doc_id": tid, "title": title}]
        for j in range(2):
            dt, _ = distractor_pool[(idx * 2 + j + 1600) % len(distractor_pool)]
            listed.append({"doc_id": _neutral_doc_id(rng, used), "title": dt})
        rng.shuffle(listed)

        read_res = json.dumps(
            {
                "doc_id": tid,
                "title": title,
                "span": [0, min(len(ctx), 1000)],
                "total_chars": len(ctx),
                "text": ctx[:1000],
            },
            ensure_ascii=False,
        )
        out.append(
            {
                "source": "p2_multi_avenue_list_read",
                "turns": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": q},
                    {"role": "think", "content": "Search the documents for the answer."},
                    {"role": "call", "content": format_tool_call("search", query=q_first, k=4)},
                    {"role": "result", "content": "[]"},
                    {
                        "role": "think",
                        "content": f"Search returned no hits; list documents matching '{filt}' to locate the relevant article.",
                    },
                    {"role": "call", "content": format_tool_call("list_docs", filter=filt)},
                    {"role": "result", "content": json.dumps(listed, ensure_ascii=False)},
                    {"role": "think", "content": f"Document {tid} ({title}) matches the topic; read it."},
                    {"role": "call", "content": format_tool_call("read", doc_id=tid, start=0, length=1000)},
                    {"role": "result", "content": read_res},
                    {"role": "think", "content": f"Document {tid} states the answer: {ans}."},
                    {"role": "assistant", "content": f"{ans} <|cite|>{tid}<|/cite|>"},
                ],
            }
        )

    rng.shuffle(out)
    return out


def build_multi_avenue_abstain_records(
    hf_cache_dir: Path,
    *,
    n_examples: int = 750,
    seed: int = 4003,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    blacklist: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Generate multi-retry abstention trajectories (2 search phrasings -> still absent -> abstain)."""
    rng = random.Random(seed)
    ans_rows, unans_rows = _load_squad_train(hf_cache_dir, blacklist)
    rng.shuffle(unans_rows)
    distractor_pool = [(r["title"], r["context"]) for r in ans_rows[:2500]]

    out: list[dict[str, Any]] = []
    for idx, r in enumerate(unans_rows[:n_examples]):
        used: set[str] = set()
        title = r["title"]
        ctx = r["context"]
        q = r["question"]

        kws = _extract_keywords(q, max_words=6)
        q1 = " ".join(kws[:4]) or title
        q2 = " ".join(_extract_keywords(f"{title} " + " ".join(kws[2:]), max_words=5)) or f"{title} overview"
        if q2.lower() == q1.lower():
            q2 = f"{title} details"

        docs1 = [{"doc_id": _neutral_doc_id(rng, used), "title": title, "text": ctx, "total_chars": len(ctx)}]
        for j in range(2):
            dt, dc = distractor_pool[(idx * 2 + j) % len(distractor_pool)]
            docs1.append({"doc_id": _neutral_doc_id(rng, used), "title": dt, "text": dc[:480], "total_chars": len(dc)})
        rng.shuffle(docs1)

        docs2 = []
        for j in range(3):
            dt, dc = distractor_pool[(idx * 3 + j + 700) % len(distractor_pool)]
            docs2.append({"doc_id": _neutral_doc_id(rng, used), "title": dt, "text": dc[:480], "total_chars": len(dc)})

        if idx % 4 == 0:
            # Train clean re-abstention after --thorough retry nudge (zero hallucination!)
            turns = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": q},
                {"role": "think", "content": "Search the documents to see if this fact is stated."},
                {"role": "call", "content": format_tool_call("search", query=q1, k=4)},
                {"role": "result", "content": _make_search_result_json(docs1)},
                {"role": "think", "content": "None of the retrieved passages answer the question."},
                {"role": "assistant", "content": rng.choice(_ABSTAIN_TEMPLATES)},
                {"role": "user", "content": _THOROUGH_RETRY_NUDGE},
                {"role": "think", "content": "Try a second search phrasing to double-check before abstaining."},
                {"role": "call", "content": format_tool_call("search", query=q2, k=4)},
                {"role": "result", "content": _make_search_result_json(docs2)},
                {
                    "role": "think",
                    "content": "The second search also returned no supporting evidence; abstain rather than guess.",
                },
                {"role": "assistant", "content": rng.choice(_ABSTAIN_TEMPLATES)},
            ]
        else:
            turns = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": q},
                {"role": "think", "content": "Search the documents for this fact."},
                {"role": "call", "content": format_tool_call("search", query=q1, k=4)},
                {"role": "result", "content": _make_search_result_json(docs1)},
                {
                    "role": "think",
                    "content": "The initial passages do not contain the requested fact; try a second search angle before concluding it is absent.",
                },
                {"role": "call", "content": format_tool_call("search", query=q2, k=4)},
                {"role": "result", "content": _make_search_result_json(docs2)},
                {
                    "role": "think",
                    "content": "Neither search phrasing found supporting evidence; abstain clearly without guessing.",
                },
                {"role": "assistant", "content": rng.choice(_ABSTAIN_TEMPLATES)},
            ]
        out.append({"source": "p2_multi_avenue_abstain", "turns": turns})

    rng.shuffle(out)
    return out
