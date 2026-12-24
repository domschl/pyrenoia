#!/usr/bin/env python3
"""Pre-compute and cache offline top-k teacher logits (uint32 idx + float16 val) for packed shards."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def _cache_one_shard(
    teacher: torch.nn.Module,
    shard_path: Path,
    *,
    vocab_size: int,
    top_k: int,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> tuple[int, float]:
    idx_path = shard_path.with_name(f"{shard_path.stem}.topk_idx.bin")
    val_path = shard_path.with_name(f"{shard_path.stem}.topk_val.bin")
    if idx_path.is_file() and val_path.is_file():
        return 0, 0.0

    dtype = np.uint16 if vocab_size <= 65535 else np.uint32
    tokens = np.memmap(shard_path, dtype=dtype, mode="r")
    n_tok = int(tokens.shape[0])

    idx_out = np.memmap(idx_path, dtype=np.uint32, mode="w+", shape=(n_tok, top_k))
    val_out = np.memmap(val_path, dtype=np.float16, mode="w+", shape=(n_tok, top_k))

    t0 = time.perf_counter()
    starts = list(range(0, n_tok, seq_len))
    for i in range(0, len(starts), batch_size):
        chunk_starts = starts[i : i + batch_size]
        seqs: list[np.ndarray] = []
        valid_lens: list[int] = []
        max_len = 0
        for st in chunk_starts:
            seg = np.asarray(tokens[st : min(n_tok, st + seq_len)], dtype=np.int64)
            seqs.append(seg)
            valid_lens.append(int(seg.shape[0]))
            max_len = max(max_len, int(seg.shape[0]))

        batch = np.zeros((len(seqs), max_len), dtype=np.int64)
        for b, seg in enumerate(seqs):
            batch[b, : seg.shape[0]] = seg
        inp = torch.from_numpy(batch).to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = teacher(input_ids=inp, use_cache=False)
            logits = out.logits
            top_vals, top_idx = torch.topk(logits, k=top_k, dim=-1)

        top_idx_np = top_idx.to(torch.int64).cpu().numpy().astype(np.uint32)
        top_val_np = top_vals.to(torch.float16).cpu().numpy()

        for b, (st, vlen) in enumerate(zip(chunk_starts, valid_lens, strict=True)):
            idx_out[st : st + vlen] = top_idx_np[b, :vlen]
            val_out[st : st + vlen] = top_val_np[b, :vlen]

    idx_out.flush()
    val_out.flush()
    del idx_out, val_out
    return n_tok, time.perf_counter() - t0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-model", type=str, required=True, help="HF model ID or local BF16 model dir.")
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoModelForCausalLM

    print(f"Loading teacher {args.teacher_model} in BF16 on {device}...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        dtype=torch.bfloat16,
        trust_remote_code=False,
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    shards = sorted(
        p
        for p in args.shard_root.rglob(f"{args.split}_*.bin")
        if ".topk_" not in p.name
    )
    if not shards:
        raise FileNotFoundError(f"No {args.split}_*.bin shards found under {args.shard_root}")

    total_toks = 0
    total_s = 0.0
    for shard in shards:
        rel = shard.relative_to(args.shard_root)
        n_tok, dt = _cache_one_shard(
            teacher,
            shard,
            vocab_size=args.vocab_size,
            top_k=args.top_k,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            device=device,
        )
        if n_tok == 0:
            print(f"[skip] {rel} (already cached)", flush=True)
            continue
        total_toks += n_tok
        total_s += dt
        rate = float(n_tok) / max(1e-6, dt)
        print(f"[cached] {rel}: {n_tok:,} tok in {dt:.1f}s ({rate:,.0f} tok/s)", flush=True)

    print(f"Done caching {total_toks:,} tokens in {total_s:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
