#!/usr/bin/env python3
"""Train QLoRA/LoRA SFT on Qwen/Qwen3-4B-Instruct-2507 and run the full locked 580-task eval suite."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

from pyrenoia.config import load_local_paths
from pyrenoia.eval import (
    evaluate_gate2,
    measure_throughput,
    resolve_dsl_eval_path,
    resolve_gate2_eval_path,
    run_compaction_probe,
    run_dsl_suite,
    run_real_research_suite,
)
from pyrenoia.harness import load_any_model
from pyrenoia.hf import HFLoRASFTConfig, train_hf_lora_sft
from pyrenoia.tools import EmbeddingGemma2Embedder, HybridMarkdownIndex

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_client_robustness
import eval_ood
import eval_real_research

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"


def main() -> int:
    parser = argparse.ArgumentParser(description="Train QLoRA SFT + Full Locked Eval.")
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    parser.add_argument("--sft-dir", type=Path, default=None, help="Directory with train.jsonl & val.jsonl (default: data/sft)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output LoRA adapter directory")
    parser.add_argument("--max-steps", type=int, default=1300)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--bm25-only", action="store_true")
    args = parser.parse_args()

    paths = load_local_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    default_sft = paths.data_dir / "sft"
    if args.sft_dir is not None:
        sft_dir = args.sft_dir
    elif (default_sft / "train.jsonl").is_file():
        sft_dir = default_sft
    else:
        sft_dir = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft_stage2_6"

    adapter_dir = args.out_dir or (paths.runs_dir / "qwen3_4b_sft")

    if not args.skip_train:
        cfg = HFLoRASFTConfig(
            model_id=args.model_id,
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
            seed=args.seed,
        )
        print(f"=== [SFT] Training {args.model_id} ({args.max_steps} steps, lr={args.lr}) ===", flush=True)
        train_metrics = train_hf_lora_sft(cfg, device=device)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        train_metrics = json.loads((adapter_dir / "train_metrics.json").read_text(encoding="utf-8"))

    if args.skip_eval:
        return 0

    print("\n=== [SFT] Running Full 580-Task Locked Evaluation Suite ===", flush=True)
    t_eval = time.perf_counter()
    adapter, tokenizer, _ = load_any_model(
        args.model_id,
        device=device,
        adapter_path=adapter_dir,
        load_in_4bit=True,
        max_seq_len=4096,
    )
    tok_per_s = measure_throughput(adapter)

    g2 = evaluate_gate2(
        adapter,
        tokenizer,
        resolve_gate2_eval_path(paths.data_dir),
        device,
        one_shot_example=False,
    )
    dsl_all = json.loads(resolve_dsl_eval_path(paths.data_dir).read_text(encoding="utf-8"))["tasks"]
    dsl_res = run_dsl_suite(adapter, tokenizer, dsl_all, device, one_shot=False)
    assert paths.hf_cache_dir is not None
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
    wiki_idx = HybridMarkdownIndex(index_dir, embedder=embedder, max_chunks_per_doc=2)
    wiki_res = run_real_research_suite(
        adapter,
        tokenizer,
        wiki_idx,
        list(eval_real_research.TASKS),
        eval_real_research._check_answer_match,
        device,
        one_shot=False,
    )
    rob_res = eval_client_robustness.evaluate_client_robustness(
        adapter,
        tokenizer,
        wiki_idx,
        device,
        max_tool_turns=6,
        compact_threshold_tokens=2600,
        thorough=False,
    )
    rob_res.pop("traces", None)
    wiki_idx.close()

    compact_res = run_compaction_probe(adapter, tokenizer, device)

    report = {
        "model_id": args.model_id,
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
        "client_robustness": rob_res,
        "compaction_probe": compact_res,
    }
    out_path = paths.runs_dir / "eval" / f"{adapter_dir.name}_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved SFT eval report -> {out_path}", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
