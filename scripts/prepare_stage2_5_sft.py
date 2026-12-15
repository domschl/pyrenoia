#!/usr/bin/env python3
"""Prepare Stage 2.5 SFT dataset adding SQuAD v2 unanswerable/answerable + DSL/compaction balance."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from pyrenoia.config import load_local_paths
from pyrenoia.tools.protocol import DEFAULT_SYSTEM_PROMPT


def _build_squad_trajectories(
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

    pool = [(str(r["title"]).replace("_", " ").strip(), str(r["context"]).strip()) for r in ans_rows[n_ans : n_ans + 800]]
    out: list[dict[str, Any]] = []

    for idx, r in enumerate(ans_rows[:n_ans]):
        tid = f"sqa_{idx:04d}"
        title = str(r["title"]).replace("_", " ").strip()
        ctx = str(r["context"]).strip()
        q = str(r["question"]).strip()
        ans = str(r["answers"]["text"][0]).strip()
        docs = [{"doc_id": tid, "title": title, "text": ctx}]
        for j in range(2):
            dt, dc = pool[(idx * 2 + j) % len(pool)]
            docs.append({"doc_id": f"sqd_{idx:04d}_{j}", "title": dt, "text": dc})
        rng.shuffle(docs)
        res_json = json.dumps(
            [{"doc_id": d["doc_id"], "title": d["title"], "span": [0, len(d["text"])], "text": d["text"]} for d in docs],
            ensure_ascii=False,
        )
        out.append(
            {
                "source": "stage2_5_squad_ans",
                "turns": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "think", "content": f"Search the documents for: {q}"},
                    {"role": "call", "content": f"search(query={json.dumps(q[:80], ensure_ascii=False)}, k=3)"},
                    {"role": "result", "content": res_json},
                    {"role": "think", "content": f"Document {tid} directly answers the question."},
                    {"role": "assistant", "content": f"{ans} <|cite|>{tid}<|/cite|>"},
                ],
            }
        )

    for idx, r in enumerate(unans_rows[:n_unans]):
        tid = f"squ_{idx:04d}"
        title = str(r["title"]).replace("_", " ").strip()
        ctx = str(r["context"]).strip()
        q = str(r["question"]).strip()
        docs = [{"doc_id": tid, "title": title, "text": ctx}]
        for j in range(2):
            dt, dc = pool[(idx * 2 + j + 200) % len(pool)]
            docs.append({"doc_id": f"squd_{idx:04d}_{j}", "title": dt, "text": dc})
        rng.shuffle(docs)
        res_json = json.dumps(
            [{"doc_id": d["doc_id"], "title": d["title"], "span": [0, len(d["text"])], "text": d["text"]} for d in docs],
            ensure_ascii=False,
        )
        out.append(
            {
                "source": "stage2_5_squad_unans",
                "turns": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "think", "content": f"Search the documents for: {q}"},
                    {"role": "call", "content": f"search(query={json.dumps(q[:80], ensure_ascii=False)}, k=3)"},
                    {"role": "result", "content": res_json},
                    {"role": "think", "content": "The retrieved documents do not contain the answer to this question."},
                    {"role": "assistant", "content": "I could not find this information in the provided documents."},
                ],
            }
        )

    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Stage 2.5 SFT polish dataset.")
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    paths = load_local_paths()
    assert paths.hf_cache_dir is not None
    rng = random.Random(args.seed)

    sft2_train = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft_stage2" / "train.jsonl"
    sft2_val = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft_stage2" / "val.jsonl"
    out_dir = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft_stage2_5"
    out_dir.mkdir(parents=True, exist_ok=True)

    by_src: dict[str, list[dict[str, Any]]] = {}
    with sft2_train.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                by_src.setdefault(str(r.get("source", "")), []).append(r)

    dsl_pool = [r for k, v in by_src.items() if k.startswith("dsl-") for r in v]
    wiki_pool = by_src.get("v3_wiki_1hop_multipart", []) + by_src.get("v3_wiki_calc_2doc", [])
    chat_pool = by_src.get("v3_conceptual_qa_direct", [])
    cmp_pool = by_src.get("stage2_compaction_distill", []) + by_src.get("stage2_compaction_answer", [])

    for p in (dsl_pool, wiki_pool, chat_pool, cmp_pool):
        rng.shuffle(p)

    squad_train = _build_squad_trajectories(paths.hf_cache_dir, n_ans=2000, n_unans=2000, seed=args.seed)
    train_rows = (
        squad_train
        + dsl_pool[:2000]
        + wiki_pool[:1000]
        + chat_pool[:500]
        + cmp_pool[:500]
    )
    rng.shuffle(train_rows)

    val_rows: list[dict[str, Any]] = []
    with sft2_val.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                val_rows.append(json.loads(line))
    val_rows.extend(_build_squad_trajectories(paths.hf_cache_dir, n_ans=64, n_unans=64, seed=args.seed + 99))
    rng.shuffle(val_rows)

    (out_dir / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows),
        encoding="utf-8",
    )
    (out_dir / "val.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_rows),
        encoding="utf-8",
    )
    print(f"Stage 2.5 SFT train: {len(train_rows)} | val: {len(val_rows)} -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
