#!/usr/bin/env python3
"""Evaluate a coregrad checkpoint on the locked Gate 2 Cognitive Core suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pyrenoia.config import load_local_paths
from pyrenoia.eval.gate2 import evaluate_gate2
from pyrenoia.harness import load_any_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Gate 2 tool-use & grounded retrieval evaluation.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint or HF model ID/dir")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional PEFT LoRA adapter directory")
    parser.add_argument("--4bit", dest="load_in_4bit", action="store_true", help="Load HF model in 4-bit NF4")
    parser.add_argument("--eval-tasks", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--no-tools", action="store_true", help="Disable tools for baseline ablation")
    parser.add_argument("--one-shot", action="store_true", help="Append 1-shot format example to system prompt")
    parser.add_argument("--compact-tokens", type=int, default=None, help="Trigger <|notes|> compaction above N tokens")
    parser.add_argument("--limit", type=int, default=None, help="Cap tasks per category for quick check")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    paths = load_local_paths()
    tok_path = args.tokenizer or (paths.data_dir / "tokenizer" / "tokenizer.json")
    eval_path = args.eval_tasks or (paths.data_dir / "phase3" / "eval_tasks.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer, _ = load_any_model(
        args.checkpoint,
        device=device,
        tokenizer_path=tok_path,
        adapter_path=args.adapter,
        load_in_4bit=args.load_in_4bit,
    )

    report = evaluate_gate2(
        model,
        tokenizer,
        eval_path,
        device=device,
        enable_tools=not args.no_tools,
        max_calc_tasks=args.limit,
        max_retrieval_tasks=args.limit,
        one_shot_example=args.one_shot,
        compact_threshold_tokens=args.compact_tokens,
    )
    ckpt_label = Path(args.checkpoint).stem if Path(args.checkpoint).exists() else args.checkpoint.replace("/", "__")
    print(f"Gate 2 Evaluation ({ckpt_label}, tools={'ON' if not args.no_tools else 'OFF'}):")
    print(
        f"  Tool syntax validity       : {report['tool_syntax_validity']*100:5.1f}% "
        f"({report['tool_calls_valid']}/{report['tool_calls_total']})"
    )
    print(
        f"  Calc exact accuracy        : {report['calc_accuracy']*100:5.1f}% "
        f"({report['calc_hits']}/{report['calc_total']})"
    )
    print(
        f"  Grounded retrieval accuracy: {report['grounded_retrieval_accuracy']*100:5.1f}% "
        f"({report['grounded_retrieval_hits']}/{report['grounded_retrieval_total']})"
    )
    print(
        f"  Grounded citation rate     : {report['grounded_citation_rate']*100:5.1f}% "
        f"(hallucinated={report['hallucinated_citations']})"
    )
    print(
        f"  Abstention accuracy        : {report['abstention_accuracy']*100:5.1f}% "
        f"({report['abstention_hits']}/{report['abstention_total']})"
    )

    out_path = args.out or (paths.runs_dir / "eval" / f"gate2_{ckpt_label}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
