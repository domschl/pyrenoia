#!/usr/bin/env python3
"""Pack clean English prose (FineWeb-Edu + SimpleWiki) into uint32 Qwen3 shards for Epoch 4."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from pyrenoia.config import load_local_paths


def _iter_parquet_texts(path: Path, text_col: str = "text", batch_size: int = 2048):
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=[text_col]):
        for val in batch.column(0).to_pylist():
            if isinstance(val, str):
                text = val.strip()
                if len(text) >= 120:
                    yield text


def _write_shard(out_dir: Path, name: str, tokens: list[int]) -> int:
    arr = np.asarray(tokens, dtype=np.uint32)
    out_path = out_dir / f"{name}.bin"
    arr.tofile(out_path)
    return int(arr.shape[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/epoch4_english_qwen"))
    parser.add_argument("--tokenizer", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--train-tokens", type=int, default=150_000_000)
    parser.add_argument("--val-tokens", type=int, default=4_000_000)
    parser.add_argument("--shard-size", type=int, default=50_000_000)
    parser.add_argument("--wiki-fraction", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    local_paths = load_local_paths()
    if local_paths.hf_cache_dir is None or not local_paths.hf_cache_dir.is_dir():
        raise FileNotFoundError(
            "hf_cache_dir not configured or missing. Set PYRENOIA_HF_CACHE or configs/sources.local.yaml."
        )
    hf_root = local_paths.hf_cache_dir

    fineweb_path = hf_root / "HuggingFaceFW/fineweb-edu/sample/10BT/000_00000.parquet"
    simplewiki_path = hf_root / "wikimedia/wikipedia/20231101.simple/train-00000-of-00001.parquet"
    enwiki_path = hf_root / "wikimedia/wikipedia/20231101.en/train-00000-of-00041.parquet"

    sources: list[tuple[str, Path, float]] = []
    if fineweb_path.is_file():
        sources.append(("fineweb_edu", fineweb_path, 1.0 - args.wiki_fraction))
    if simplewiki_path.is_file():
        sources.append(("simple_wiki", simplewiki_path, args.wiki_fraction))
    elif enwiki_path.is_file():
        sources.append(("en_wiki", enwiki_path, args.wiki_fraction))

    if not sources:
        raise FileNotFoundError(f"No English prose parquet sources found under {hf_root}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    eos_id = int(tokenizer.eos_token_id or 151643)

    target_total = args.train_tokens + args.val_tokens
    source_targets: dict[str, int] = {}
    weight_sum = sum(w for _, _, w in sources)
    for name, _p, w in sources:
        source_targets[name] = round(target_total * (w / weight_sum))

    print(f"[shards] Sources: {[(n, str(p), source_targets[n]) for n, p, _ in sources]}", flush=True)

    # Collect tokenized docs into train/val pools with deterministic shuffling
    rng = random.Random(args.seed)
    val_buf: list[int] = []
    train_buf: list[int] = []
    shard_idx = 0
    train_written = 0
    source_counts: dict[str, int] = {n: 0 for n, _, _ in sources}
    source_docs: dict[str, int] = {n: 0 for n, _, _ in sources}

    val_prob = args.val_tokens / max(1, target_total)

    def _flush_train_if_full(force: bool = False) -> None:
        nonlocal shard_idx, train_written, train_buf
        while len(train_buf) >= args.shard_size or (force and train_buf):
            take = min(len(train_buf), args.shard_size)
            chunk = train_buf[:take]
            del train_buf[:take]
            n = _write_shard(args.output_dir, f"train_{shard_idx:04d}", chunk)
            train_written += n
            print(f"[shards] Wrote train_{shard_idx:04d}.bin ({n:,} tokens)", flush=True)
            shard_idx += 1

    # Interleave across sources so shards are already mixed
    iters = [(name, _iter_parquet_texts(path)) for name, path, _ in sources]
    active = list(iters)
    while active and (train_written + len(train_buf) < args.train_tokens or len(val_buf) < args.val_tokens):
        next_active = []
        for name, it in active:
            if source_counts[name] >= source_targets[name]:
                continue
            batch_texts: list[str] = []
            for _ in range(128):
                try:
                    batch_texts.append(next(it))
                except StopIteration:
                    break
            if not batch_texts:
                continue
            encoded = tokenizer(batch_texts, add_special_tokens=False)["input_ids"]
            for ids in encoded:
                if not ids:
                    continue
                doc = [*ids, eos_id]
                source_counts[name] += len(doc)
                source_docs[name] += 1
                if len(val_buf) < args.val_tokens and rng.random() < val_prob * 1.15:
                    val_buf.extend(doc)
                elif train_written + len(train_buf) < args.train_tokens:
                    train_buf.extend(doc)
                if source_counts[name] >= source_targets[name]:
                    break
            _flush_train_if_full(force=False)
            if source_counts[name] < source_targets[name]:
                next_active.append((name, it))
        active = next_active

    # Trim val to exact cap if slightly over, flush remaining train
    val_tokens = val_buf[: args.val_tokens]
    val_written = _write_shard(args.output_dir, "val_0000", val_tokens)
    _flush_train_if_full(force=True)

    meta = {
        "tokenizer": args.tokenizer,
        "dtype": "uint32",
        "eos_id": eos_id,
        "train_tokens": train_written,
        "val_tokens": val_written,
        "train_shards": shard_idx,
        "source_tokens": source_counts,
        "source_docs": source_docs,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[shards] Done: train={train_written:,}, val={val_written:,}, docs={source_docs}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
