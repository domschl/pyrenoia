#!/usr/bin/env python3
"""Build 7-axis packed Epoch 3 training shards (Tier A procedural + optional Tier B/C llama-server)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from pyrenoia.curriculum import (
    COGNITIVE_AXES,
    SeededLlamaGenerator,
    TextDeduplicator,
    generate_tier_a_axis_texts,
    pack_texts_to_shards,
)

_DEFAULT_TOPICS = (
    "evaporation",
    "friction",
    "solar panels",
    "bridge trusses",
    "plant roots",
    "tidal cycles",
    "battery storage",
    "sound waves",
    "thermal insulation",
    "barometric pressure",
)
_DEFAULT_ENTITIES = ("Elena", "Marcus", "Nadia", "Tomas", "Linnea", "Devon", "Sora", "Caleb")


def _load_tokenizer(path_or_id: str) -> Any:
    p = Path(path_or_id)
    if p.is_file() and p.suffix == ".json":
        return Tokenizer.from_file(str(p))
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path_or_id, trust_remote_code=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer/tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--samples-per-axis", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--llama-target", type=str, default=None, help="Optional GGUF path or http:// URL.")
    parser.add_argument("--llama-samples-per-axis", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    tokenizer = _load_tokenizer(args.tokenizer)
    dedup = TextDeduplicator()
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
        "axes": {},
    }

    try:
        for i, axis in enumerate(COGNITIVE_AXES):
            texts = generate_tier_a_axis_texts(axis, args.samples_per_axis, seed=args.seed + i * 100)
            texts = dedup.filter_unique(texts)

            if llama_gen is not None and args.llama_samples_per_axis > 0:
                seeds = [
                    {
                        "topic": _DEFAULT_TOPICS[(i + j) % len(_DEFAULT_TOPICS)],
                        "entity": _DEFAULT_ENTITIES[(i + j) % len(_DEFAULT_ENTITIES)],
                    }
                    for j in range(args.llama_samples_per_axis)
                ]
                texts.extend(llama_gen.generate_batch(axis, seeds))

            meta = pack_texts_to_shards(
                texts,
                args.out_root / axis,
                tokenizer,
                vocab_size=args.vocab_size,
                val_fraction=args.val_fraction,
                seed=args.seed + i,
            )
            manifest["axes"][axis] = meta
            print(
                f"[{axis}] train={meta['tokens_train']:,} tok ({meta['docs_train']} docs) | "
                f"val={meta['tokens_val']:,} tok ({meta['docs_val']} docs)"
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
