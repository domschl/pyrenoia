#!/usr/bin/env python3
"""Build 7-axis packed Epoch 3 training shards (Tier A + vetted human anchor + optional llama-server)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from pyrenoia.curriculum import (
    COGNITIVE_AXES,
    SeededLlamaGenerator,
    TextDeduplicator,
    format_turns_as_text,
    generate_tier_a_axis_texts,
    pack_texts_to_shards,
)
from pyrenoia.synthetic import (
    iter_drop_trajectories,
    iter_gsm8k_trajectories,
    iter_hotpotqa_trajectories,
    iter_smoltalk_trajectories,
    iter_squad_v2_trajectories,
    iter_svamp_trajectories,
    load_cached_public_tool_files,
)

_DEFAULT_TOPICS = (
    "evaporation", "friction", "solar panels", "bridge trusses", "plant roots",
    "tidal cycles", "battery storage", "sound waves", "thermal insulation", "barometric pressure",
    "photosynthesis", "electric motors", "compass navigation", "water filtration", "lens refraction",
    "gear ratios", "soil erosion", "pendulum motion", "seed dispersal", "river deltas",
    "radio signals", "wind turbines", "cloud formation", "heat conduction", "buoyant force",
    "circuit resistance", "echoes", "lunar phases", "crop rotation", "glacier movement",
)
_DEFAULT_ENTITIES = (
    "Elena", "Marcus", "Nadia", "Tomas", "Linnea", "Devon", "Sora", "Caleb",
    "Maren", "Oskar", "Tessa", "Dorian", "Miriam", "Felix", "Clara", "Victor",
)


def _load_tokenizer(path_or_id: str) -> Any:
    p = Path(path_or_id)
    if p.is_file() and p.suffix == ".json":
        return Tokenizer.from_file(str(p))
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path_or_id, trust_remote_code=False)


def _collect_human_anchor(
    limit_per_axis: int,
    seed: int,
    tokenizer: Any = None,
) -> dict[str, list[str]]:
    """Collect vetted human-curated anchor trajectories mapped onto the 7 cognitive axes."""
    buckets: dict[str, list[str]] = {axis: [] for axis in COGNITIVE_AXES}
    files = load_cached_public_tool_files()
    if not files:
        print("Warning: no cached public datasets found; skipping vetted human anchor.")
        return buckets

    # SQuAD v2 -> extract_1hop (answerable) + epistemic (unanswerable)
    sq_files = files.get("rag-squad-v2") or []
    if sq_files:
        for turns in iter_squad_v2_trajectories(sq_files, limit=limit_per_axis * 3, seed=seed):
            text = format_turns_as_text(turns, tokenizer=tokenizer)
            is_abstain = any(
                m in text.lower()
                for m in ("cannot find", "could not find", "not mentioned", "does not state", "not provided")
            )
            target = "epistemic" if is_abstain else "extract_1hop"
            if len(buckets[target]) < limit_per_axis:
                buckets[target].append(text)
            if len(buckets["extract_1hop"]) >= limit_per_axis and len(buckets["epistemic"]) >= limit_per_axis:
                break

    # HotpotQA / DROP -> multihop (optional if cached)
    hp_files = files.get("rag-hotpotqa") or []
    if hp_files:
        for turns in iter_hotpotqa_trajectories(hp_files, limit=limit_per_axis, seed=seed):
            buckets["multihop"].append(format_turns_as_text(turns, tokenizer=tokenizer))
    drop_files = files.get("rag-drop") or []
    if drop_files and len(buckets["multihop"]) < limit_per_axis:
        rem = limit_per_axis - len(buckets["multihop"])
        for turns in iter_drop_trajectories(drop_files, limit=rem, seed=seed):
            buckets["multihop"].append(format_turns_as_text(turns, tokenizer=tokenizer))

    # GSM8K + SVAMP -> symbolic_dsl
    gsm_files = files.get("math-gsm8k") or []
    if gsm_files:
        half = limit_per_axis // 2
        for turns in iter_gsm8k_trajectories(gsm_files, limit=half):
            buckets["symbolic_dsl"].append(format_turns_as_text(turns, tokenizer=tokenizer))
    svamp_files = files.get("math-svamp") or []
    if svamp_files and len(buckets["symbolic_dsl"]) < limit_per_axis:
        rem = limit_per_axis - len(buckets["symbolic_dsl"])
        for turns in iter_svamp_trajectories(svamp_files, limit=rem, seed=seed):
            buckets["symbolic_dsl"].append(format_turns_as_text(turns, tokenizer=tokenizer))

    # smoltalk -> syntax_semantics
    st_files = files.get("sft-smoltalk") or []
    if st_files:
        for turns in iter_smoltalk_trajectories(st_files, limit=limit_per_axis):
            buckets["syntax_semantics"].append(format_turns_as_text(turns, tokenizer=tokenizer))

    return buckets


def _collect_general_en_texts(n_docs: int, seed: int, *, offset: int = 0) -> list[str]:
    import pyarrow.parquet as pq

    files = load_cached_public_tool_files()
    wiki_files = files.get("wiki-simple") or []
    if not wiki_files or n_docs <= 0:
        return []
    table = pq.read_table(wiki_files[0], columns=["title", "text"])
    titles = table.column("title").to_pylist()
    texts = table.column("text").to_pylist()
    indices = list(range(len(texts)))
    random.Random(seed).shuffle(indices)
    out: list[str] = []
    skipped = 0
    for idx in indices:
        body = str(texts[idx] or "").strip()
        if len(body) < 120:
            continue
        if skipped < offset:
            skipped += 1
            continue
        title = str(titles[idx] or "").strip()
        out.append(f"# {title}\n{body}" if title else body)
        if len(out) >= n_docs:
            break
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer/tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--samples-per-axis", type=int, default=2000)
    parser.add_argument("--human-samples-per-axis", type=int, default=1500)
    parser.add_argument("--no-human-anchor", action="store_true")
    parser.add_argument("--general-en-docs", type=int, default=0, help="Pack N SimpleWiki docs into general_en.")
    parser.add_argument("--general-en-offset", type=int, default=0, help="Skip first N eligible SimpleWiki docs when appending.")
    parser.add_argument("--append", action="store_true", help="Append new train_*.bin shards without overwriting existing shards.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--llama-target", type=str, default=None, help="Optional GGUF path or http:// URL.")
    parser.add_argument("--llama-samples-per-axis", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()

    tokenizer = _load_tokenizer(args.tokenizer)
    dedup = TextDeduplicator()
    rng = random.Random(args.seed)

    human_buckets: dict[str, list[str]] = (
        {axis: [] for axis in COGNITIVE_AXES}
        if args.no_human_anchor or args.human_samples_per_axis <= 0
        else _collect_human_anchor(args.human_samples_per_axis, args.seed, tokenizer=tokenizer)
    )

    llama_gen: SeededLlamaGenerator | None = None
    if args.llama_target and args.llama_samples_per_axis > 0:
        llama_gen = SeededLlamaGenerator(
            args.llama_target,
            concurrency=args.concurrency,
            deduplicator=dedup,
        )

    manifest: dict[str, Any] = {
        "vocab_size": args.vocab_size,
        "tokenizer": args.tokenizer,
        "samples_per_axis": args.samples_per_axis,
        "human_samples_per_axis": 0 if args.no_human_anchor else args.human_samples_per_axis,
        "llama_samples_per_axis": args.llama_samples_per_axis,
        "axes": {},
    }

    try:
        for i, axis in enumerate(COGNITIVE_AXES):
            tier_a = generate_tier_a_axis_texts(
                axis, args.samples_per_axis, seed=args.seed + i * 100, tokenizer=tokenizer
            )
            human = human_buckets.get(axis, [])
            texts = dedup.filter_unique(tier_a + human)

            n_llama = 0
            if llama_gen is not None and args.llama_samples_per_axis > 0:
                seeds = [
                    {
                        "topic": rng.choice(_DEFAULT_TOPICS),
                        "entity": rng.choice(_DEFAULT_ENTITIES),
                    }
                    for _ in range(args.llama_samples_per_axis)
                ]
                llama_texts = llama_gen.generate_batch(axis, seeds)
                n_llama = len(llama_texts)
                texts.extend(llama_texts)

            meta = pack_texts_to_shards(
                texts,
                args.out_root / axis,
                tokenizer,
                vocab_size=args.vocab_size,
                val_fraction=args.val_fraction,
                seed=args.seed + i,
                append=args.append,
            )
            meta["sources"] = {"tier_a": len(tier_a), "human_anchor": len(human), "llama_synth": n_llama}
            manifest["axes"][axis] = meta
            print(
                f"[{axis}] train={meta['tokens_train']:,} tok ({meta['docs_train']} docs) | "
                f"val={meta['tokens_val']:,} tok | src(A={len(tier_a)}, H={len(human)}, L={n_llama})"
            )
        if args.general_en_docs > 0:
            gen_texts = _collect_general_en_texts(
                args.general_en_docs, args.seed + 999, offset=args.general_en_offset
            )
            if gen_texts:
                gen_meta = pack_texts_to_shards(
                    gen_texts,
                    args.out_root / "general_en",
                    tokenizer,
                    vocab_size=args.vocab_size,
                    val_fraction=args.val_fraction,
                    seed=args.seed + 999,
                    append=args.append,
                )
                manifest["axes"]["general_en"] = gen_meta
                print(
                    f"[general_en] train={gen_meta['tokens_train']:,} tok ({gen_meta['docs_train']} docs) | "
                    f"val={gen_meta['tokens_val']:,} tok"
                )
    finally:
        if llama_gen is not None:
            llama_gen.adapter.close()

    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest to {args.out_root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
