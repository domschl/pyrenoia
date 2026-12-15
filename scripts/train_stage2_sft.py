#!/usr/bin/env python3
"""Stage 2 Calibrated Multi-Turn & Compaction SFT for Qwen/Qwen3-4B-Instruct-2507."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from pyrenoia.config import load_local_paths
from pyrenoia.eval.gate2 import evaluate_gate2
from pyrenoia.harness import (
    LocalRetrieverSource,
    SourceRegistry,
    load_any_model,
    run_harness_rollout,
    verify_compaction_citations,
)
from pyrenoia.hf import HFLoRASFTConfig, train_hf_lora_sft
from pyrenoia.tools import (
    Document,
    EmbeddingGemma2Embedder,
    HybridMarkdownIndex,
    InMemoryBM25Retriever,
    ToolExecutor,
)
from pyrenoia.tools.rollout import answer_matches

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ood
import sweep_stage1_zeroshot as sweep

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"


def _run_expanded_compaction_probe(adapter: Any, tokenizer: Any, device: torch.device) -> dict[str, Any]:
    docs = [
        Document(
            doc_id="c_helios",
            title="Helios Observatory",
            text="Helios Observatory sits at 2,400 meters elevation in Chile and operates 18 adaptive mirrors.",
        ),
        Document(
            doc_id="c_luna",
            title="Luna Array",
            text="Luna Array has 12 primary mirrors and operates at 1,800 meters elevation in Spain.",
        ),
        Document(
            doc_id="c_vega",
            title="Vega Telescope",
            text="Vega Telescope was commissioned in 1998 with a 4.2 meter primary aperture.",
        ),
        Document(
            doc_id="c_orion",
            title="Orion Interferometer",
            text="Orion Interferometer combines 6 auxiliary dishes across a 320 meter baseline.",
        ),
    ]
    registry = SourceRegistry([LocalRetrieverSource(InMemoryBM25Retriever(docs), name="compaction_probe")])
    probes = [
        ("How many mirrors does Helios Observatory have?", "18", "c_helios"),
        ("What is the elevation of Luna Array in meters?", "1,800", "c_luna"),
        ("In what year was the Vega Telescope commissioned?", "1998", "c_vega"),
        ("What is the baseline length of the Orion Interferometer in meters?", "320", "c_orion"),
        ("Which observatory operates at 2,400 meters elevation?", "Helios Observatory", "c_helios"),
        ("What is the primary aperture of the Vega Telescope in meters?", "4.2", "c_vega"),
    ]
    ans_hits = 0
    cite_retained = 0
    halluc_total = 0
    for q, exp, doc_id in probes:
        tr = run_harness_rollout(
            adapter,
            tokenizer,
            q,
            ToolExecutor(registry),
            device,
            source_registry=registry,
            max_tool_turns=3,
            max_new_tokens_per_turn=160,
            compact_threshold_tokens=40,
            one_shot_example=False,
        )
        if answer_matches(tr.final_answer, exp) or exp.replace(",", "") in tr.final_answer:
            ans_hits += 1
        if "Compaction:" in tr.rendered_text:
            notes_part = tr.rendered_text.rsplit("Compaction:", 1)[-1]
            valid, halluc = verify_compaction_citations(notes_part, tr.retrieved_doc_ids)
            if doc_id in valid:
                cite_retained += 1
            halluc_total += len(halluc)
    return {
        "tasks": len(probes),
        "compaction_ans_acc": round(ans_hits / len(probes), 4),
        "compaction_cite_retention": round(cite_retained / len(probes), 4),
        "compaction_halluc_cites": halluc_total,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 SFT + Full Locked Eval for Qwen3-4B-Instruct-2507.")
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--bm25-only", action="store_true")
    args = parser.parse_args()

    paths = load_local_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sft_dir = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft_stage2"
    adapter_dir = paths.runs_dir / "stage2_qwen3_4b_sft"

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
            max_val_examples=512,
            max_seq_len=2048,
        )
        print(f"=== [Stage 2] Training {MODEL_ID} ({args.max_steps} steps, lr={args.lr}) ===", flush=True)
        train_metrics = train_hf_lora_sft(cfg, device=device)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        train_metrics = json.loads((adapter_dir / "train_metrics.json").read_text(encoding="utf-8"))

    print("\n=== [Stage 2] Running Full Locked Evaluation Suites ===", flush=True)
    t_eval = time.perf_counter()
    adapter, tokenizer, _ = load_any_model(
        MODEL_ID,
        device=device,
        adapter_path=adapter_dir,
        load_in_4bit=True,
        max_seq_len=4096,
    )
    tok_per_s = sweep._measure_throughput(adapter)

    # 1. Full Gate 2 (100 calc + 120 retrieval)
    g2 = evaluate_gate2(
        adapter,
        tokenizer,
        paths.data_dir / "phase3" / "eval_tasks.json",
        device,
        one_shot_example=False,
    )

    # 2. Full pyrenoia-DSL (160 tasks)
    dsl_all = json.loads((paths.data_dir / "phase5" / "dsl_eval_tasks.json").read_text(encoding="utf-8"))["tasks"]
    dsl_res = sweep._run_dsl_subset(adapter, tokenizer, dsl_all, device, one_shot=False)

    # 3. Full OOD (50 SQuAD ans + 50 SQuAD unans + 50 GSM8K + 4 chat)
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

    # 4. Full Live Wikipedia (40 tasks, Hybrid EmbeddingGemma 2 + BM25)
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

    # 5. Expanded <|notes|> Compaction Probe (6 tasks)
    compact_res = _run_expanded_compaction_probe(adapter, tokenizer, device)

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
    out_path = paths.runs_dir / "eval" / "stage2_qwen3_4b_sft_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 2 report -> {out_path}", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
