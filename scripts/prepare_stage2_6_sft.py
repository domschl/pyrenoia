#!/usr/bin/env python3
"""Prepare clean Stage 2.6 SFT dataset with neutral randomized doc_ids and smol-smoltalk chat."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from pyrenoia.config import load_local_paths
from pyrenoia.tools.protocol import DEFAULT_SYSTEM_PROMPT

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
    rng = random.Random(seed)
    sq_train = hf_cache_dir / "rajpurkar/squad_v2/squad_v2/train-00000-of-00001.parquet"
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
            docs.append({"doc_id": _neutral_doc_id(rng, used), "title": dt, "text": dc})
        rng.shuffle(docs)
        res_json = json.dumps(
            [{"doc_id": d["doc_id"], "title": d["title"], "span": [0, len(d["text"])], "text": d["text"]} for d in docs],
            ensure_ascii=False,
        )
        out.append(
            {
                "source": "stage2_6_squad_ans",
                "turns": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "think", "content": f"Search the documents for: {q[:70]}"},
                    {"role": "call", "content": f"search(query={json.dumps(q[:80], ensure_ascii=False)}, k=3)"},
                    {"role": "result", "content": res_json},
                    {"role": "think", "content": f"Passage {tid} contains the answer: {ans}."},
                    {"role": "assistant", "content": f"{ans} <|cite|>{tid}<|/cite|>"},
                ],
            }
        )

    for idx, r in enumerate(unans_rows[:n_unans]):
        used = set()
        tid = _neutral_doc_id(rng, used)
        title = str(r["title"]).replace("_", " ").strip()
        ctx = str(r["context"]).strip()
        q = str(r["question"]).strip()
        docs = [{"doc_id": tid, "title": title, "text": ctx}]
        for j in range(2):
            dt, dc = pool[(idx * 2 + j + 300) % len(pool)]
            docs.append({"doc_id": _neutral_doc_id(rng, used), "title": dt, "text": dc})
        rng.shuffle(docs)
        res_json = json.dumps(
            [{"doc_id": d["doc_id"], "title": d["title"], "span": [0, len(d["text"])], "text": d["text"]} for d in docs],
            ensure_ascii=False,
        )
        out.append(
            {
                "source": "stage2_6_squad_unans",
                "turns": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "think", "content": f"Search the documents for: {q[:70]}"},
                    {"role": "call", "content": f"search(query={json.dumps(q[:80], ensure_ascii=False)}, k=3)"},
                    {"role": "result", "content": res_json},
                    {"role": "think", "content": rng.choice(_ABSTAIN_THINKS)},
                    {"role": "assistant", "content": rng.choice(_ABSTAIN_TEMPLATES)},
                ],
            }
        )

    return out


def _build_smoltalk_direct_chat(
    hf_cache_dir: Path,
    *,
    n_examples: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    smol_dir = hf_cache_dir / "HuggingFaceTB/smol-smoltalk"
    shard = min(smol_dir.rglob("train-*.parquet"))
    rows = pq.read_table(shard, columns=["messages", "source"]).to_pylist()
    rng.shuffle(rows)

    out: list[dict[str, Any]] = []
    # Include concise greetings, creative writing, and general conceptual answers (skip heavy math/code/lookup)
    skip_keywords = ("calculate", "compute", "how many", "what year", "when was", "population", "python", "sql", "```")
    for r in rows:
        msgs = r.get("messages") or []
        if len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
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
                "source": "stage2_6_smoltalk_chat",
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leak-free Stage 2.6 SFT dataset.")
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()

    paths = load_local_paths()
    assert paths.hf_cache_dir is not None
    rng = random.Random(args.seed)

    v3_train = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft" / "train.jsonl"
    sft2_train = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft_stage2" / "train.jsonl"
    sft2_val = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft_stage2" / "val.jsonl"
    out_dir = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft_stage2_6"
    out_dir.mkdir(parents=True, exist_ok=True)

    by_src: dict[str, list[dict[str, Any]]] = {}
    with v3_train.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                by_src.setdefault(str(r.get("source", "")), []).append(r)

    cmp_pool: list[dict[str, Any]] = []
    with sft2_train.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if str(r.get("source", "")).startswith("stage2_compaction"):
                    cmp_pool.append(r)

    dsl_pool = [r for k, v in by_src.items() if k.startswith("dsl-") for r in v]
    wiki_pool = by_src.get("v3_wiki_1hop_multipart", []) + by_src.get("v3_wiki_calc_1doc", []) + by_src.get("v3_wiki_calc_2doc", [])
    gate2_ret_pool = by_src.get("retrieval_1hop", []) + by_src.get("retrieval_2hop", []) + by_src.get("retrieval_calc", [])
    ent_abstain_pool = by_src.get("v3_abstain_entity_clean", []) + by_src.get("abstention", [])
    math_pool = by_src.get("math-gsm8k-clean", []) + by_src.get("v3_word_math_direct", []) + by_src.get("calc_1step", []) + by_src.get("calc_2step", [])
    concept_pool = by_src.get("v3_conceptual_qa_direct", [])

    for p in (dsl_pool, wiki_pool, gate2_ret_pool, ent_abstain_pool, math_pool, concept_pool, cmp_pool):
        rng.shuffle(p)

    squad_train = _build_neutral_squad(paths.hf_cache_dir, n_ans=2500, n_unans=1500, seed=args.seed)
    smol_chat = _build_smoltalk_direct_chat(paths.hf_cache_dir, n_examples=1500, seed=args.seed)

    train_rows = (
        squad_train
        + smol_chat
        + concept_pool[:1000]
        + dsl_pool[:3000]
        + wiki_pool[:2500]
        + gate2_ret_pool[:500]
        + ent_abstain_pool[:1000]
        + math_pool[:1500]
        + cmp_pool[:1500]
    )
    rng.shuffle(train_rows)

    val_rows: list[dict[str, Any]] = []
    with sft2_val.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                val_rows.append(json.loads(line))
    val_rows.extend(_build_neutral_squad(paths.hf_cache_dir, n_ans=64, n_unans=64, seed=args.seed + 99))
    val_rows.extend(_build_smoltalk_direct_chat(paths.hf_cache_dir, n_examples=64, seed=args.seed + 99))
    rng.shuffle(val_rows)

    (out_dir / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows),
        encoding="utf-8",
    )
    (out_dir / "val.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_rows),
        encoding="utf-8",
    )
    print(f"Stage 2.6 SFT train: {len(train_rows)} | val: {len(val_rows)} -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
