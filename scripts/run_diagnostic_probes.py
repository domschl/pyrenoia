#!/usr/bin/env python3
"""Evaluate a student, HF model, or llama-server on rotatable 7-axis diagnostic probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from pyrenoia.curriculum import (
    compute_adaptive_weights,
    evaluate_diagnostic_probes,
    generate_diagnostic_probes,
)
from pyrenoia.harness import load_any_model
from pyrenoia.model import StudentConfig, StudentModelAdapter, StudentTransformer


def _load_tokenizer(path_or_id: str) -> Any:
    p = Path(path_or_id)
    if p.is_file() and p.suffix == ".json":
        return Tokenizer.from_file(str(p))
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path_or_id, trust_remote_code=False)


def _load_target_adapter(target: str, tokenizer_path: str | None, device: torch.device) -> Any:
    p = Path(target)
    if p.is_file() and p.suffix == ".pt":
        if not tokenizer_path:
            raise ValueError("--tokenizer is required when evaluating a .pt StudentTransformer checkpoint")
        ckpt = torch.load(p, map_location=device, weights_only=False)
        model_cfg = StudentConfig.from_dict(ckpt["model_config"])
        model = StudentTransformer(model_cfg).to(device)
        model.load_state_dict(ckpt["model_state"])
        tok = _load_tokenizer(tokenizer_path)
        return StudentModelAdapter(model, tok, model_name=p.name, device=device)
    adapter, _tok, _meta = load_any_model(target, device=device)
    return adapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=str, required=True, help=".pt checkpoint, HF id, .gguf, or http:// URL.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer path/id for .pt checkpoints.")
    parser.add_argument("--n-per-axis", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--replay-ratio", type=float, default=0.60)
    parser.add_argument("--prev-weights", type=Path, default=None, help="Optional JSON mapping axis -> weight.")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = _load_target_adapter(args.target, args.tokenizer, device)
    probes = generate_diagnostic_probes(n_per_axis=args.n_per_axis, seed=args.seed)

    try:
        report = evaluate_diagnostic_probes(adapter, probes, max_new_tokens=args.max_new_tokens)
    finally:
        if hasattr(adapter, "close"):
            adapter.close()

    prev_weights = (
        json.loads(args.prev_weights.read_text(encoding="utf-8"))
        if args.prev_weights and args.prev_weights.is_file()
        else None
    )
    next_weights = compute_adaptive_weights(
        report["axis_scores"],
        prev_weights=prev_weights,
        replay_ratio=args.replay_ratio,
    )
    report["recommended_weights"] = next_weights

    print(json.dumps({"axis_scores": report["axis_scores"], "mean_score": report["mean_score"], "recommended_weights": next_weights}, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote diagnostic report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
