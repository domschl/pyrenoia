#!/usr/bin/env python3
"""Run Stage 2.5 SFT polish (from Stage 2) -> Stage 3c balanced GRPO -> Full Locked Eval."""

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
from pyrenoia.hf import HFGRPOConfig, HFLoRASFTConfig, train_hf_lora_grpo, train_hf_lora_sft
from pyrenoia.tools import EmbeddingGemma2Embedder, HybridMarkdownIndex

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ood
import sweep_stage1_zeroshot as sweep
import train_stage2_sft as stage2
import train_stage3_grpo as stage3

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2.5 SFT + Stage 3c GRPO + Full Eval.")
    parser.add_argument("--sft-steps", type=int, default=500)
    parser.add_argument("--grpo-steps", type=int, default=120)
    parser.add_argument("--bm25-only", action="store_true")
    args = parser.parse_args()

    paths = load_local_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sft2_dir = paths.runs_dir / "stage2_qwen3_4b_sft"
    sft2_5_dir = paths.runs_dir / "stage2_5_qwen3_4b_sft"
    grpo3c_dir = paths.runs_dir / "stage3c_qwen3_4b_grpo"
    data2_5 = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft_stage2_5"

    # 1. Stage 2.5 SFT polish (continuing from Stage 2 LoRA)
    print(f"=== [Stage 2.5 SFT] {args.sft_steps} steps from {sft2_dir} ===", flush=True)
    sft_cfg = HFLoRASFTConfig(
        model_id=MODEL_ID,
        train_jsonl=data2_5 / "train.jsonl",
        val_jsonl=data2_5 / "val.jsonl",
        out_dir=sft2_5_dir,
        load_in_4bit=True,
        lr=8e-5,
        batch_size=1,
        grad_accum=16,
        max_steps=args.sft_steps,
        max_examples=None,
        max_val_examples=256,
        max_seq_len=2048,
        init_adapter_dir=sft2_dir,
    )
    sft_metrics = train_hf_lora_sft(sft_cfg, device=device)
    print(f"  [Stage 2.5 done] val_loss={sft_metrics['val_loss']} | {sft_metrics['elapsed_s']}s", flush=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Stage 3c GRPO (1:1 SQuAD + Wiki 1-hop + Direct Chat, light sft_beta=0.05)
    all_tasks = stage3._build_grpo_task_pool(paths, seed=3031)
    # Exclude noisy dsl/math GRPO tasks so interleaved SFT replay holds DSL at >=98%
    grpo_tasks = [t for t in all_tasks if t.category in {"abstain", "rag_qa", "direct_chat"}]
    print(
        f"\n=== [Stage 3c GRPO+SFT] {len(grpo_tasks)} tasks, {args.grpo_steps} steps (sft_beta=0.05) ===",
        flush=True,
    )
    grpo_cfg = HFGRPOConfig(
        model_id=MODEL_ID,
        sft_adapter_dir=sft2_5_dir,
        out_dir=grpo3c_dir,
        load_in_4bit=True,
        lr=2e-5,
        kl_beta=0.04,
        group_size=4,
        max_steps=args.grpo_steps,
        sft_replay_jsonl=data2_5 / "train.jsonl",
        sft_beta=0.05,
        sft_every=4,
        seed=3031,
    )
    grpo_metrics = train_hf_lora_grpo(grpo_cfg, grpo_tasks, device=device)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Full 580-task Locked Evaluation Suite
    print("\n=== [Stage 3c] Running Full Locked Evaluation Suites ===", flush=True)
    t_eval = time.perf_counter()
    adapter, tokenizer, _ = load_any_model(
        MODEL_ID,
        device=device,
        adapter_path=grpo3c_dir,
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
        "adapter_dir": str(grpo3c_dir),
        "stage2_5_metrics": sft_metrics,
        "stage3c_grpo_metrics": grpo_metrics,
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
    out_path = paths.runs_dir / "eval" / "stage3c_qwen3_4b_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 3c report -> {out_path}", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
