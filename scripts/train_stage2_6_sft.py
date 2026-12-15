#!/usr/bin/env python3
"""Train clean Stage 2.6 SFT from base Qwen3-4B-Instruct-2507 + run full 580-task locked eval."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

from pyrenoia.config import load_local_paths
from pyrenoia.eval.gate2 import evaluate_gate2
from pyrenoia.harness import load_any_model
from pyrenoia.hf import HFLoRASFTConfig, train_hf_lora_sft
from pyrenoia.tools import EmbeddingGemma2Embedder, HybridMarkdownIndex

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ood
import sweep_stage1_zeroshot as sweep
import train_stage2_sft as stage2

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2.6 clean SFT + Full Locked Eval.")
    parser.add_argument("--max-steps", type=int, default=1050)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--bm25-only", action="store_true")
    args = parser.parse_args()

    paths = load_local_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sft_dir = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft_stage2_6"
    adapter_dir = paths.runs_dir / "stage2_6_qwen3_4b_sft"

    if not args.skip_train:
        cfg = HFLoRASFTConfig(
            model_id=MODEL_ID,
            train_jsonl=sft_dir / "train.jsonl",
            val_jsonl=sft_dir / "val.jsonl",
            out_dir=adapter_dir,
            load_in_4bit=True,
            lr=args.lr,
            batch_size=1,
            grad_accum=16,
            max_steps=args.max_steps,
            max_examples=None,
            max_val_examples=384,
            max_seq_len=2048,
            seed=2028,
        )
        print(f"=== [Stage 2.6 SFT] Training {MODEL_ID} ({args.max_steps} steps, lr={args.lr}) ===", flush=True)
        train_metrics = train_hf_lora_sft(cfg, device=device)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        train_metrics = json.loads((adapter_dir / "train_metrics.json").read_text(encoding="utf-8"))

    print("\n=== [Stage 2.6] Running Full 580-Task Locked Evaluation Suite ===", flush=True)
    t_eval = time.perf_counter()
    adapter, tokenizer, _ = load_any_model(
        MODEL_ID,
        device=device,
        adapter_path=adapter_dir,
        load_in_4bit=True,
        max_seq_len=4096,
    )
    tok_per_s = sweep._measure_throughput(adapter)

    g2 = evaluate_gate2(
        adapter,
        tokenizer,
        paths.data_dir / "phase3" / "eval_tasks.json",
        device,
        one_shot_example=False,
    )
    dsl_all = json.loads((paths.data_dir / "phase5" / "dsl_eval_tasks.json").read_text(encoding="utf-8"))["tasks"]
    dsl_res = sweep._run_dsl_subset(adapter, tokenizer, dsl_all, device, one_shot=False)
    ood_res = eval_ood.evaluate_ood(
        adapter,
        tokenizer,
        paths.hf_cache_dir,
        device,
        n_squad_ans=50,
        n_squad_unans=50,
        n_gsm8k=50,
        one_shot_example=False,
    )

    index_dir = paths.data_dir / "index" / "simple_wiki_leads"
    embedder = None if args.bm25_only else EmbeddingGemma2Embedder(mrl_dim=256)
    wiki_idx = HybridMarkdownIndex(index_dir, embedder=embedder)
    wiki_res = sweep._run_real_research_subset(
        adapter,
        tokenizer,
        wiki_idx,
        list(sweep.eval_real_research.TASKS),
        device,
        one_shot=False,
    )
    wiki_idx.close()

    compact_res = stage2._run_expanded_compaction_probe(adapter, tokenizer, device)

    report = {
        "model_id": MODEL_ID,
        "adapter_dir": str(adapter_dir),
        "train_metrics": train_metrics,
        "tok_per_s": tok_per_s,
        "eval_elapsed_s": round(time.perf_counter() - t_eval, 1),
        "gate2": {
            "syntax": round(g2["tool_syntax_validity"], 4),
            "calc": round(g2["calc_accuracy"], 4),
            "ret": round(g2["grounded_retrieval_accuracy"], 4),
            "cite": round(g2["grounded_citation_rate"], 4),
            "abstain": round(g2["abstention_accuracy"], 4),
            "halluc_cites": g2["hallucinated_citations"],
        },
        "dsl": dsl_res,
        "ood": ood_res,
        "wiki": wiki_res,
        "compaction_probe": compact_res,
    }
    out_path = paths.runs_dir / "eval" / "stage2_6_qwen3_4b_sft_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 2.6 report -> {out_path}", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
