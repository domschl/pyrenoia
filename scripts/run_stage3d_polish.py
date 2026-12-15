#!/usr/bin/env python3
"""Stage 3d targeted GRPO abstention & chat polish starting from Stage 3c."""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import torch

from pyrenoia.config import load_local_paths
from pyrenoia.eval.gate2 import evaluate_gate2
from pyrenoia.harness import load_any_model
from pyrenoia.hf import HFGRPOConfig, train_hf_lora_grpo
from pyrenoia.tools import EmbeddingGemma2Embedder, HybridMarkdownIndex

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ood
import sweep_stage1_zeroshot as sweep
import train_stage2_sft as stage2
import train_stage3_grpo as stage3

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3d GRPO polish from Stage 3c.")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--kl-beta", type=float, default=0.06)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--bm25-only", action="store_true")
    args = parser.parse_args()

    paths = load_local_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s3c_dir = paths.runs_dir / "stage3c_qwen3_4b_grpo"
    s3d_dir = paths.runs_dir / "stage3d_qwen3_4b_grpo"

    pool = stage3._build_grpo_task_pool(paths, seed=3033)
    abstain_t = [t for t in pool if t.category == "abstain"][:60]
    squad_ans_t = [t for t in pool if t.task_id.startswith("sq_a")][:40]
    wiki_t = [t for t in pool if t.task_id.startswith("wk1h")][:24]
    chat_t = [t for t in pool if t.category == "direct_chat"][:24]

    grpo_tasks = abstain_t + squad_ans_t + wiki_t + chat_t
    random.Random(3033).shuffle(grpo_tasks)

    print(
        f"=== [Stage 3d GRPO] {len(grpo_tasks)} tasks "
        f"(abstain={len(abstain_t)}, sq_ans={len(squad_ans_t)}, wiki={len(wiki_t)}, chat={len(chat_t)}), "
        f"{args.steps} steps, kl_beta={args.kl_beta} ===",
        flush=True,
    )
    grpo_cfg = HFGRPOConfig(
        model_id=MODEL_ID,
        sft_adapter_dir=s3c_dir,
        out_dir=s3d_dir,
        load_in_4bit=True,
        lr=args.lr,
        kl_beta=args.kl_beta,
        group_size=4,
        max_steps=args.steps,
        sft_replay_jsonl=None,
        sft_beta=0.0,
        seed=3033,
    )
    grpo_metrics = train_hf_lora_grpo(grpo_cfg, grpo_tasks, device=device)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n=== [Stage 3d] Running Full Locked Evaluation Suites ===", flush=True)
    t_eval = time.perf_counter()
    adapter, tokenizer, _ = load_any_model(
        MODEL_ID,
        device=device,
        adapter_path=s3d_dir,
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
        "adapter_dir": str(s3d_dir),
        "grpo_metrics": grpo_metrics,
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
    out_path = paths.runs_dir / "eval" / "stage3d_qwen3_4b_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 3d report -> {out_path}", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
