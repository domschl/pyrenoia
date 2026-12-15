#!/usr/bin/env python3
"""Stage 1.3 Standardized Fast LoRA Bake-Off across the top 5 Stage 1.2 candidates."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from pyrenoia.config import load_local_paths
from pyrenoia.eval.gate2 import evaluate_gate2
from pyrenoia.harness import load_any_model
from pyrenoia.hf import HFLoRASFTConfig, train_hf_lora_sft
from pyrenoia.tools import EmbeddingGemma2Embedder, HybridMarkdownIndex

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ood
import sweep_stage1_zeroshot as sweep


@dataclass(frozen=True)
class BakeOffCandidate:
    tier: str
    model_id: str
    load_in_4bit: bool


BAKEOFF_CANDIDATES: tuple[BakeOffCandidate, ...] = (
    BakeOffCandidate("Sub-1B Fast", "Qwen/Qwen3.5-0.8B", False),
    BakeOffCandidate("1B-2B Sweet", "Qwen/Qwen3.5-2B", True),
    BakeOffCandidate("1B-2B Sweet", "google/gemma-4-E2B-it", True),
    BakeOffCandidate("3B-4B Upper", "HuggingFaceTB/SmolLM3-3B", True),
    BakeOffCandidate("3B-4B Upper", "ibm-granite/granite-4.2-3b", True),
    BakeOffCandidate("3B-4B Upper", "Qwen/Qwen3-4B-Instruct-2507", True),
    BakeOffCandidate("3B-4B Upper", "Qwen/Qwen3.5-4B", True),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1.3 Standardized Fast LoRA Bake-Off.")
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model IDs")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--max-examples", type=int, default=16000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--limit-gate2", type=int, default=20)
    parser.add_argument("--limit-dsl", type=int, default=32)
    parser.add_argument("--limit-ood", type=int, default=20)
    parser.add_argument("--skip-train", action="store_true", help="Evaluate existing LoRA adapters only")
    parser.add_argument("--bm25-only", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    paths = load_local_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_jsonl = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft" / "train.jsonl"
    val_jsonl = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft" / "val.jsonl"
    gate2_path = paths.data_dir / "phase3" / "eval_tasks.json"
    dsl_all = json.loads((paths.data_dir / "phase5" / "dsl_eval_tasks.json").read_text(encoding="utf-8"))["tasks"]
    dsl_tasks = dsl_all[: args.limit_dsl] if args.limit_dsl else dsl_all

    index_dir = paths.data_dir / "index" / "simple_wiki_leads"
    embedder = None
    if not args.bm25_only and (index_dir / "embeddings.npy").exists():
        embedder = EmbeddingGemma2Embedder(mrl_dim=256)
    wiki_idx = HybridMarkdownIndex(index_dir, embedder=embedder)

    selected = [c for c in BAKEOFF_CANDIDATES if args.models is None or c.model_id in args.models]
    out_path = args.out or (paths.runs_dir / "eval" / "stage1_3_bakeoff_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    if out_path.exists() and args.models is not None:
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        results = [r for r in existing.get("results", []) if r["model_id"] not in set(args.models)]

    for cand in selected:
        slug = cand.model_id.replace("/", "__")
        adapter_dir = paths.runs_dir / "stage1_3_bakeoff" / slug
        print(f"\n=== [Stage 1.3] {cand.model_id} (4bit={cand.load_in_4bit}) ===", flush=True)

        try:
            if not args.skip_train:
                cfg = HFLoRASFTConfig(
                    model_id=cand.model_id,
                    train_jsonl=train_jsonl,
                    val_jsonl=val_jsonl,
                    out_dir=adapter_dir,
                    load_in_4bit=cand.load_in_4bit,
                    lr=args.lr,
                    batch_size=args.batch_size,
                    grad_accum=args.grad_accum,
                    max_steps=args.max_steps,
                    max_examples=args.max_examples,
                )
                train_metrics = train_hf_lora_sft(cfg, device=device)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                train_metrics = json.loads((adapter_dir / "train_metrics.json").read_text(encoding="utf-8"))

            t_eval = time.perf_counter()
            adapter, tokenizer, _ = load_any_model(
                cand.model_id,
                device=device,
                adapter_path=adapter_dir,
                load_in_4bit=cand.load_in_4bit,
                max_seq_len=4096,
            )
            tok_per_s = sweep._measure_throughput(adapter)

            # After LoRA SFT, evaluate directly with DEFAULT_SYSTEM_PROMPT (one_shot=False)
            g2 = evaluate_gate2(
                adapter,
                tokenizer,
                gate2_path,
                device,
                max_calc_tasks=args.limit_gate2,
                max_retrieval_tasks=args.limit_gate2,
                one_shot_example=False,
            )
            dsl_res = sweep._run_dsl_subset(adapter, tokenizer, dsl_tasks, device, one_shot=False)
            ood_res = eval_ood.evaluate_ood(
                adapter,
                tokenizer,
                paths.hf_cache_dir,
                device,
                n_squad_ans=args.limit_ood,
                n_squad_unans=args.limit_ood,
                n_gsm8k=args.limit_ood,
                one_shot_example=False,
            )
            wiki_res = sweep._run_real_research_subset(
                adapter,
                tokenizer,
                wiki_idx,
                list(sweep.eval_real_research.TASKS),
                device,
                one_shot=False,
            )
            compact_res = sweep._run_compaction_probe(adapter, tokenizer, device)

            entry = {
                "tier": cand.tier,
                "model_id": cand.model_id,
                "load_in_4bit": cand.load_in_4bit,
                "train_metrics": train_metrics,
                "tok_per_s": tok_per_s,
                "eval_elapsed_s": round(time.perf_counter() - t_eval, 1),
                "gate2": {
                    "syntax": round(g2["tool_syntax_validity"], 4),
                    "calc": round(g2["calc_accuracy"], 4),
                    "ret": round(g2["grounded_retrieval_accuracy"], 4),
                    "cite": round(g2["grounded_citation_rate"], 4),
                    "abstain": round(g2["abstention_accuracy"], 4),
                },
                "dsl": dsl_res,
                "ood": ood_res,
                "wiki": wiki_res,
                "compaction_probe": compact_res,
            }
            results.append(entry)
            print(
                f"  [Bake-Off] {cand.model_id} | val_loss={train_metrics['val_loss']:.4f} | "
                f"train={train_metrics['elapsed_s']}s | {tok_per_s} t/s | "
                f"G2(syn={entry['gate2']['syntax']*100:.0f}%, ret={entry['gate2']['ret']*100:.0f}%, calc={entry['gate2']['calc']*100:.0f}%) | "
                f"Wiki(1h={wiki_res['wiki_1hop_acc']*100:.0f}%, 2h={wiki_res['wiki_2hop_acc']*100:.0f}%, abst={wiki_res['abstain_acc']*100:.0f}%, chat={wiki_res['direct_chat_acc']*100:.0f}%) | "
                f"OOD(SQ={ood_res['squad_span_em']*100:.0f}%, GSM={ood_res['gsm8k_exact_match']*100:.0f}%)",
                flush=True,
            )

            del adapter
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            print(f"  ERROR on {cand.model_id}: {exc}", flush=True)
            results.append({"tier": cand.tier, "model_id": cand.model_id, "error": str(exc)})

        out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    wiki_idx.close()
    print(f"\nSaved Stage 1.3 bake-off summary -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
