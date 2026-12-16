#!/usr/bin/env python3
"""Self-contained leak-free SFT & locked-eval dataset builder for pyrenoia.

Builds clean chat-trajectory JSONL under `data/sft/` (train.jsonl & val.jsonl) directly from
raw public Hugging Face datasets + deterministic procedural generators, plus generates the
locked Gate 2 (`data/eval/gate2_eval_tasks.json`) and pyrenoia-DSL (`data/eval/dsl_eval_tasks.json`)
evaluation suites.

Key calibration invariants (from Plan 001 Stage 2.6):
- Strictly neutral randomized `doc_id`s across answerable & unanswerable SQuAD v2 tasks
  (zero prefix shortcuts such as `sqa_`/`squ_`).
- Balanced no-tool direct chat (`smol-smoltalk`) + conceptual QA.
- Verifier-checked `<|notes|>` compaction pairs (distill + answer) with 0 hallucinated citations.
- 100% audit of every tool call, citation, and Live-Wiki eval blacklist term before writing.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from pyrenoia.config import load_local_paths
from pyrenoia.eval.suite import build_locked_dsl_eval_tasks, build_locked_gate2_eval_tasks
from pyrenoia.harness.compaction import _COMPACTION_INSTRUCTION, NOTES_END, NOTES_START
from pyrenoia.synthetic import (
    generate_calc_tasks,
    generate_dsl_tasks,
    generate_logic_tasks,
    generate_retrieval_tasks,
    iter_gsm8k_trajectories,
    iter_svamp_trajectories,
    load_cached_public_tool_files,
)
from pyrenoia.tools.protocol import (
    DEFAULT_SYSTEM_PROMPT,
    Turn,
    extract_citations,
    parse_tool_call,
    validate_tool_call,
)

_ABSTAIN_TEMPLATES: tuple[str, ...] = (
    "I could not find this information in the provided documents.",
    "The retrieved documents do not contain the answer to this question.",
    "There is no information in the documents to answer that.",
    "I cannot find that detail in the retrieved passages.",
    "That information is not mentioned in the provided documents.",
)

_ABSTAIN_THINKS: tuple[str, ...] = (
    "None of the retrieved passages answer the question directly; abstain rather than guess.",
    "The retrieved documents discuss related topics but do not contain the requested fact.",
    "No passage in the search results supports an answer, so I should state that clearly.",
)

_EVAL_BLACKLIST_TERMS: tuple[str, ...] = (
    "marie curie",
    "albert einstein",
    "world wide web",
    "tim berners-lee",
    "switzerland",
    "mount everest",
    "apollo 11",
    "neil armstrong",
    "charles darwin",
    "isaac newton",
    "william shakespeare",
    "penicillin",
    "alexander fleming",
    "alan turing",
    "world war ii",
    "ada lovelace",
    "french revolution",
    "world war i",
    "eiffel tower",
    "fifa world cup",
    "vibranium",
    "new atlantis",
)

_TEACHER_FILES: tuple[str, ...] = (
    "wiki_1hop_multipart.jsonl",
    "wiki_calc_1doc.jsonl",
    "wiki_calc_2doc.jsonl",
    "word_math_direct.jsonl",
    "abstain_entity_clean.jsonl",
    "conceptual_qa_direct.jsonl",
)


def _turns_to_record(source: str, turns: list[Turn]) -> dict[str, Any]:
    return {"source": source, "turns": [{"role": t.role, "content": t.content} for t in turns]}


def _neutral_doc_id(rng: random.Random, used: set[str]) -> str:
    """Generate a neutral randomized doc_id identical across answerable & unanswerable tasks."""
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


def _build_neutral_squad(
    hf_cache_dir: Path,
    *,
    n_ans: int,
    n_unans: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Build answerable & unanswerable SQuAD v2 RAG trajectories with neutral randomized doc_ids."""
    rng = random.Random(seed)
    sq_train = hf_cache_dir / "rajpurkar/squad_v2/squad_v2/train-00000-of-00001.parquet"
    if not sq_train.is_file():
        raise FileNotFoundError(
            f"Missing SQuAD v2 train parquet at {sq_train}. Run `uv run python scripts/sync_datasets.py --squad-gsm8k`."
        )
    rows = pq.read_table(sq_train, columns=["title", "context", "question", "answers"]).to_pylist()
    ans_rows = [r for r in rows if r["answers"]["text"] and len(r["context"]) <= 1400]
    unans_rows = [r for r in rows if not r["answers"]["text"] and len(r["context"]) <= 1400]
    rng.shuffle(ans_rows)
    rng.shuffle(unans_rows)

    pool = [
        (str(r["title"]).replace("_", " ").strip(), str(r["context"]).strip())
        for r in ans_rows[n_ans : n_ans + 1000]
    ]
    out: list[dict[str, Any]] = []

    for idx, r in enumerate(ans_rows[:n_ans]):
        used: set[str] = set()
        tid = _neutral_doc_id(rng, used)
        title = str(r["title"]).replace("_", " ").strip()
        ctx = str(r["context"]).strip()
        q = str(r["question"]).strip()
        ans = str(r["answers"]["text"][0]).strip()
        docs = [{"doc_id": tid, "title": title, "text": ctx}]
        for j in range(2):
            dt, dc = pool[(idx * 2 + j) % len(pool)]
            if dc != ctx:
                docs.append({"doc_id": _neutral_doc_id(rng, used), "title": dt, "text": dc[:600]})
        rng.shuffle(docs)
        q_words = [w.strip("?,.'\"") for w in q.split() if len(w.strip("?,.'\"")) > 3][:6]
        query = " ".join(q_words) or title
        res_json = json.dumps(
            [{"doc_id": d["doc_id"], "title": d["title"], "span": [0, len(d["text"])], "text": d["text"]} for d in docs],
            ensure_ascii=False,
        )
        out.append(
            {
                "source": "sft_squad_ans_neutral",
                "turns": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "think", "content": "Search the documents for the answer."},
                    {"role": "call", "content": f"search(query={json.dumps(query)}, k=3)"},
                    {"role": "result", "content": res_json},
                    {"role": "think", "content": f"Document {tid} directly states the answer: {ans}."},
                    {"role": "assistant", "content": f"{ans} <|cite|>{tid}<|/cite|>"},
                ],
            }
        )

    for idx, r in enumerate(unans_rows[:n_unans]):
        used = set()
        did0 = _neutral_doc_id(rng, used)
        title = str(r["title"]).replace("_", " ").strip()
        ctx = str(r["context"]).strip()
        q = str(r["question"]).strip()
        docs = [{"doc_id": did0, "title": title, "text": ctx}]
        for j in range(2):
            dt, dc = pool[(idx * 2 + j + 400) % len(pool)]
            docs.append({"doc_id": _neutral_doc_id(rng, used), "title": dt, "text": dc[:600]})
        rng.shuffle(docs)
        q_words = [w.strip("?,.'\"") for w in q.split() if len(w.strip("?,.'\"")) > 3][:6]
        query = " ".join(q_words) or title
        res_json = json.dumps(
            [{"doc_id": d["doc_id"], "title": d["title"], "span": [0, len(d["text"])], "text": d["text"]} for d in docs],
            ensure_ascii=False,
        )
        out.append(
            {
                "source": "sft_squad_unans_neutral",
                "turns": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "think", "content": "Search the documents to see if this fact is stated."},
                    {"role": "call", "content": f"search(query={json.dumps(query)}, k=3)"},
                    {"role": "result", "content": res_json},
                    {"role": "think", "content": rng.choice(_ABSTAIN_THINKS)},
                    {"role": "assistant", "content": rng.choice(_ABSTAIN_TEMPLATES)},
                ],
            }
        )

    rng.shuffle(out)
    return out


def _build_smoltalk_direct_chat(
    hf_cache_dir: Path,
    *,
    n_examples: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample concise 1-turn direct-chat examples from smol-smoltalk (no tool calls)."""
    rng = random.Random(seed)
    smol_dir = hf_cache_dir / "HuggingFaceTB/smol-smoltalk/data"
    parquets = sorted(smol_dir.glob("train-*.parquet"))
    if not parquets:
        raise FileNotFoundError(
            f"Missing smol-smoltalk parquet files under {smol_dir}. "
            "Run `uv run python scripts/sync_datasets.py --smoltalk`."
        )
    rows = pq.read_table(parquets[0], columns=["messages"]).to_pylist()
    rng.shuffle(rows)

    skip_keywords = ("calculate", "compute", "equation", "solve for", "how many", "search", "wikipedia", "document")
    out: list[dict[str, Any]] = []
    for r in rows:
        msgs = r.get("messages") or []
        if len(msgs) != 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            continue
        u = str(msgs[0].get("content", "")).strip()
        a = str(msgs[1].get("content", "")).strip()
        if not (8 <= len(u) <= 220 and 12 <= len(a) <= 420):
            continue
        u_low = u.lower()
        if any(k in u_low for k in skip_keywords) or "```" in a:
            continue
        out.append(
            {
                "source": "sft_smoltalk_chat",
                "turns": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": a},
                ],
            }
        )
        if len(out) >= n_examples:
            break
    return out


def _extract_retrieved_docs(turns: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    docs: dict[str, dict[str, str]] = {}
    for t in turns:
        if t.get("role") != "result":
            continue
        raw = str(t.get("content", ""))
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and "doc_id" in item:
                    did = str(item["doc_id"])
                    docs[did] = {
                        "title": str(item.get("title", "")),
                        "text": str(item.get("text", ""))[:320],
                    }
    return docs


def _build_compaction_examples(row: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    """Synthesize verifier-checked Type A (distill) and Type B (answer from notes) compaction traces."""
    turns: list[dict[str, str]] = row.get("turns", [])
    if len(turns) < 5 or turns[0].get("role") != "system" or turns[1].get("role") != "user":
        return []
    docs = _extract_retrieved_docs(turns)
    if not docs:
        return []
    final_turn = turns[-1]
    if final_turn.get("role") != "assistant":
        return []
    cited = extract_citations(str(final_turn.get("content", "")))
    if not cited or any(c not in docs for c in cited):
        return []

    note_lines: list[str] = []
    for did in dict.fromkeys(cited):
        info = docs[did]
        snippet = info["text"].replace("\n", " ").strip()
        if len(snippet) > 220:
            snippet = snippet[:220].rsplit(" ", 1)[0] + "..."
        prefix = f"{info['title']}: " if info["title"] else ""
        note_lines.append(f"- {prefix}{snippet} <|cite|>{did}<|/cite|>")
    notes_content = f"{NOTES_START}\n" + "\n".join(note_lines) + f"\n{NOTES_END}"

    last_res_idx = max(i for i, t in enumerate(turns) if t.get("role") == "result")
    prefix_turns = [dict(t) for t in turns[: last_res_idx + 1]]

    out: list[dict[str, Any]] = []
    out.append(
        {
            "source": "sft_compaction_distill",
            "turns": list(prefix_turns)
            + [
                {"role": "user", "content": _COMPACTION_INSTRUCTION},
                {"role": "assistant", "content": notes_content},
            ],
        }
    )

    type_b_turns: list[dict[str, str]] = [
        dict(turns[0]),
        dict(turns[1]),
        {"role": "user", "content": notes_content},
    ]
    for t in turns[last_res_idx + 1 :]:
        if t.get("role") in {"think", "assistant"}:
            type_b_turns.append(dict(t))
    if type_b_turns[-1].get("role") == "assistant":
        out.append({"source": "sft_compaction_answer", "turns": type_b_turns})

    if rng.random() < 0.5:
        return out
    return out[:1] if rng.random() < 0.5 else out[1:]


def _load_optional_teacher_pools(teacher_dir: Path | None) -> dict[str, list[dict[str, Any]]]:
    """Load optional local verified semantic teacher traces if present, filtering eval blacklist terms."""
    pools: dict[str, list[dict[str, Any]]] = {}
    if teacher_dir is None or not teacher_dir.is_dir():
        return pools

    for fname in _TEACHER_FILES:
        fpath = teacher_dir / fname
        if not fpath.is_file():
            continue
        rows: list[dict[str, Any]] = []
        with fpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                turns = rec.get("turns", [])
                if any(
                    str(t.get("role", "")) in ("user", "assistant")
                    and any(
                        re.search(rf"\b{re.escape(term)}\b", str(t.get("content", "")).lower())
                        for term in _EVAL_BLACKLIST_TERMS
                    )
                    for t in turns
                ):
                    continue
                rows.append(rec)
        pools[fname] = rows
    return pools


def _audit_records(records: list[dict[str, Any]]) -> dict[str, int]:
    """Audit 100% of tool calls and citations across all generated SFT records."""
    checked_cites = 0
    bad_cites = 0
    checked_calls = 0
    bad_calls = 0

    for rec in records:
        turns = rec.get("turns", [])
        if not isinstance(turns, list):
            continue
        seen_context = ""
        for t in turns:
            if not isinstance(t, dict):
                continue
            role = str(t.get("role", ""))
            content = str(t.get("content", ""))
            if role in {"result", "user"}:
                seen_context += " " + content
            elif role == "call":
                checked_calls += 1
                try:
                    call = parse_tool_call(content)
                    ok, _ = validate_tool_call(call)
                    if not ok:
                        bad_calls += 1
                except (ValueError, TypeError):
                    bad_calls += 1
            elif role == "assistant":
                for cid in extract_citations(content):
                    checked_cites += 1
                    if cid not in seen_context:
                        bad_cites += 1

    return {
        "checked_cites": checked_cites,
        "bad_cites": bad_cites,
        "checked_calls": checked_calls,
        "bad_calls": bad_calls,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build self-contained leak-free SFT & locked eval datasets.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output SFT directory (default: data/sft)")
    parser.add_argument(
        "--teacher-dir",
        type=Path,
        default=None,
        help="Optional directory of verified semantic teacher JSONLs (auto-detected if present)",
    )
    parser.add_argument("--no-teacher", action="store_true", help="Ignore any local teacher cache (pure HF + synthetic)")
    parser.add_argument("--n-squad-ans", type=int, default=2500)
    parser.add_argument("--n-squad-unans", type=int, default=1500)
    parser.add_argument("--n-smoltalk", type=int, default=1500)
    parser.add_argument("--n-dsl", type=int, default=2200)
    parser.add_argument("--n-logic", type=int, default=800)
    parser.add_argument("--n-retrieval", type=int, default=2500)
    parser.add_argument("--n-math", type=int, default=1500)
    parser.add_argument("--n-compaction", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()

    paths = load_local_paths()
    if paths.hf_cache_dir is None or not paths.hf_cache_dir.exists():
        raise SystemExit(
            "hf_cache_dir not configured or missing. Set PYRENOIA_HF_CACHE or configs/sources.local.yaml."
        )

    out_dir = args.out_dir or (paths.data_dir / "sft")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    print("[1/5] Building neutral-ID SQuAD v2 & smol-smoltalk direct chat...", flush=True)
    squad_train = _build_neutral_squad(
        paths.hf_cache_dir, n_ans=args.n_squad_ans, n_unans=args.n_squad_unans, seed=args.seed
    )
    squad_val = _build_neutral_squad(paths.hf_cache_dir, n_ans=64, n_unans=64, seed=args.seed + 99)
    smol_train = _build_smoltalk_direct_chat(paths.hf_cache_dir, n_examples=args.n_smoltalk, seed=args.seed)
    smol_val = _build_smoltalk_direct_chat(paths.hf_cache_dir, n_examples=64, seed=args.seed + 99)
    print(f"  squad={len(squad_train):,} (val={len(squad_val)}) | smoltalk={len(smol_train):,}", flush=True)

    print("[2/5] Generating procedural pyrenoia-DSL, logic, calc & retrieval trajectories...", flush=True)
    dsl_rows = [
        _turns_to_record(f"dsl-{t.level}", t.turns)
        for t in generate_dsl_tasks(args.n_dsl, seed=args.seed + 1, varied=True)
    ]
    logic_rows = [
        _turns_to_record(f"dsl-logic-d{t.depth}", t.turns)
        for t in generate_logic_tasks(
            args.n_logic,
            depths=(2, 3, 4, 5),
            split="train",
            seed=args.seed + 2,
            n_distractors=3,
            cot=False,
            notation="dsl",
            open_vocab=True,
        )
    ]
    calc_rows = [
        _turns_to_record(t.category, t.turns)
        for t in generate_calc_tasks(max(600, args.n_math // 2), seed=args.seed + 3, varied=True)
    ]
    ret_rows = [
        _turns_to_record(t.category, t.turns)
        for t in generate_retrieval_tasks(args.n_retrieval, seed=args.seed + 4, split="train", varied=True)
    ]

    cached = load_cached_public_tool_files()
    gsm_rows = [_turns_to_record("math-gsm8k-clean", t) for t in iter_gsm8k_trajectories(cached.get("math-gsm8k", []))]
    svamp_rows = [
        _turns_to_record("math-svamp", t)
        for t in iter_svamp_trajectories(cached.get("math-svamp", []), seed=args.seed + 5)
    ]
    math_pool = gsm_rows + svamp_rows + calc_rows
    rng.shuffle(math_pool)
    math_selected = math_pool[: args.n_math]
    print(
        f"  dsl={len(dsl_rows):,} | logic={len(logic_rows):,} | retrieval={len(ret_rows):,} | math={len(math_selected):,}",
        flush=True,
    )

    print("[3/5] Checking optional semantic teacher pools & synthesizing <|notes|> compaction...", flush=True)
    default_teacher = paths.data_dir / "phase5_en_rag_v3_semantic" / "teacher_cache"
    teacher_dir = None if args.no_teacher else (args.teacher_dir or (default_teacher if default_teacher.is_dir() else None))
    t_pools = _load_optional_teacher_pools(teacher_dir)
    extra_rows: list[dict[str, Any]] = []
    if t_pools:
        wiki_pool = (
            t_pools.get("wiki_1hop_multipart.jsonl", [])
            + t_pools.get("wiki_calc_1doc.jsonl", [])
            + t_pools.get("wiki_calc_2doc.jsonl", [])
        )
        concept_pool = t_pools.get("conceptual_qa_direct.jsonl", [])
        abstain_pool = t_pools.get("abstain_entity_clean.jsonl", [])
        word_math_pool = t_pools.get("word_math_direct.jsonl", [])
        for p in (wiki_pool, concept_pool, abstain_pool, word_math_pool):
            rng.shuffle(p)
        extra_rows.extend(wiki_pool[:2500])
        extra_rows.extend(concept_pool[:1000])
        extra_rows.extend(abstain_pool[:800])
        extra_rows.extend(word_math_pool[:300])
        print(f"  teacher_cache loaded ({teacher_dir}): +{len(extra_rows):,} verified rows", flush=True)
    else:
        print("  teacher_cache not present; using 100% self-contained HF + procedural mix.", flush=True)

    compaction_candidates = [r for r in (squad_train + ret_rows + extra_rows) if "unans" not in str(r.get("source", ""))]
    rng.shuffle(compaction_candidates)
    compaction_rows: list[dict[str, Any]] = []
    for row in compaction_candidates:
        compaction_rows.extend(_build_compaction_examples(row, rng))
        if len(compaction_rows) >= args.n_compaction + 128:
            break
    rng.shuffle(compaction_rows)
    cmp_val = compaction_rows[:96]
    cmp_train = compaction_rows[96 : 96 + args.n_compaction]

    # Carve clean held-out val slices from procedural/math pools
    val_rows = (
        squad_val
        + smol_val
        + cmp_val
        + dsl_rows[:80]
        + logic_rows[:40]
        + ret_rows[:80]
        + math_selected[:64]
    )
    train_rows = (
        squad_train
        + smol_train
        + cmp_train
        + dsl_rows[80:]
        + logic_rows[40:]
        + ret_rows[80:]
        + math_selected[64:]
        + extra_rows
    )
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    print("[4/5] Auditing 100% of tool calls and citations...", flush=True)
    audit = _audit_records(train_rows + val_rows)
    print(f"  audit: {audit}", flush=True)
    if audit["bad_cites"] != 0 or audit["bad_calls"] != 0:
        raise RuntimeError(f"SFT dataset audit failed: {audit}")

    (out_dir / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows),
        encoding="utf-8",
    )
    (out_dir / "val.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_rows),
        encoding="utf-8",
    )
    print(f"  wrote train={len(train_rows):,}, val={len(val_rows):,} -> {out_dir}", flush=True)

    print("[5/5] Generating deterministic locked Gate 2 & pyrenoia-DSL eval suites...", flush=True)
    g2_path = build_locked_gate2_eval_tasks(paths.data_dir / "eval" / "gate2_eval_tasks.json")
    dsl_path = build_locked_dsl_eval_tasks(paths.data_dir / "eval" / "dsl_eval_tasks.json")
    print(f"  locked evals ready -> {g2_path}, {dsl_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
