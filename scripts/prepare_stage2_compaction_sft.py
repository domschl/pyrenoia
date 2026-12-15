#!/usr/bin/env python3
"""Prepare Stage 2 Calibrated Multi-Turn & <|notes|> Compaction SFT dataset."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from pyrenoia.config import load_local_paths
from pyrenoia.harness.compaction import _COMPACTION_INSTRUCTION, NOTES_END, NOTES_START
from pyrenoia.tools.protocol import extract_citations

_DOC_ID_RE = re.compile(r'"doc_id"\s*:\s*"([^"]+)"')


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


def _build_compaction_examples(
    row: dict[str, Any],
    rng: random.Random,
) -> list[dict[str, Any]]:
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
    # Strictly verify zero hallucinated citations
    if not cited or any(c not in docs for c in cited):
        return []

    # Build a tight, factual <|notes|> working-memory block from retrieved snippets
    note_lines: list[str] = []
    for did in dict.fromkeys(cited):
        info = docs[did]
        snippet = info["text"].replace("\n", " ").strip()
        if len(snippet) > 220:
            snippet = snippet[:220].rsplit(" ", 1)[0] + "..."
        title = info["title"]
        prefix = f"{title}: " if title else ""
        note_lines.append(f"- {prefix}{snippet} <|cite|>{did}<|/cite|>")
    notes_content = f"{NOTES_START}\n" + "\n".join(note_lines) + f"\n{NOTES_END}"

    # Find prefix up to the last search result before final synthesis
    last_res_idx = max(i for i, t in enumerate(turns) if t.get("role") == "result")
    prefix_turns = [dict(t) for t in turns[: last_res_idx + 1]]

    out: list[dict[str, Any]] = []

    # Type A: Model learns to compress raw <|result|> turns into <|notes|>...<|/notes|>
    type_a_turns = list(prefix_turns) + [
        {"role": "user", "content": _COMPACTION_INSTRUCTION},
        {"role": "assistant", "content": notes_content},
    ]
    out.append({"source": "stage2_compaction_distill", "turns": type_a_turns})

    # Type B: Model learns to answer/continue cleanly from a compacted <|notes|> user turn
    type_b_turns: list[dict[str, str]] = [
        dict(turns[0]),
        dict(turns[1]),
        {"role": "user", "content": notes_content},
    ]
    # Keep any post-result think/assistant turns (skipping intermediate search calls)
    for t in turns[last_res_idx + 1 :]:
        if t.get("role") in {"think", "assistant"}:
            type_b_turns.append(dict(t))
    if type_b_turns[-1].get("role") == "assistant":
        out.append({"source": "stage2_compaction_answer", "turns": type_b_turns})

    if rng.random() < 0.5:
        return out
    return out[:1] if rng.random() < 0.5 else out[1:]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Stage 2 calibrated + compaction SFT dataset.")
    parser.add_argument("--base-budget", type=int, default=20000, help="Stratified base v3 SFT examples")
    parser.add_argument("--compaction-budget", type=int, default=4000, help="Target <|notes|> compaction examples")
    parser.add_argument("--val-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    paths = load_local_paths()
    src_train = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft" / "train.jsonl"
    src_val = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft" / "val.jsonl"
    out_dir = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft_stage2"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)

    def _build_split(src_path: Path, base_cap: int, cmp_cap: int) -> list[dict[str, Any]]:
        by_source: dict[str, list[dict[str, Any]]] = {}
        compaction_pool: list[dict[str, Any]] = []
        with src_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                src = str(row.get("source", "unknown"))
                by_source.setdefault(src, []).append(row)
                if src in {
                    "retrieval_2hop",
                    "retrieval_1hop",
                    "retrieval_calc",
                    "v3_wiki_calc_2doc",
                    "v3_wiki_calc_1doc",
                    "v3_wiki_1hop_multipart",
                }:
                    compaction_pool.extend(_build_compaction_examples(row, rng))

        # Proportional stratified sample from v3 SFT
        total_base = sum(len(v) for v in by_source.values())
        selected: list[dict[str, Any]] = []
        for src, items in sorted(by_source.items()):
            rng.shuffle(items)
            quota = max(1, round(base_cap * len(items) / max(total_base, 1)))
            selected.extend(items[:quota])
        rng.shuffle(selected)
        selected = selected[:base_cap]

        rng.shuffle(compaction_pool)
        cmp_selected = compaction_pool[:cmp_cap]

        combined = selected + cmp_selected
        rng.shuffle(combined)
        return combined

    train_rows = _build_split(src_train, args.base_budget, args.compaction_budget)
    val_rows = _build_split(src_val, args.val_size, max(64, args.val_size // 5))

    train_out = out_dir / "train.jsonl"
    val_out = out_dir / "val.jsonl"
    with train_out.open("w", encoding="utf-8") as fh:
        for r in train_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_out.open("w", encoding="utf-8") as fh:
        for r in val_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_cmp_tr = sum(1 for r in train_rows if str(r.get("source", "")).startswith("stage2_compaction"))
    n_cmp_va = sum(1 for r in val_rows if str(r.get("source", "")).startswith("stage2_compaction"))
    print(f"Stage 2 SFT train: {len(train_rows)} examples ({n_cmp_tr} compaction) -> {train_out}")
    print(f"Stage 2 SFT val  : {len(val_rows)} examples ({n_cmp_va} compaction) -> {val_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
