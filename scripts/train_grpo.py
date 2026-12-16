#!/usr/bin/env python3
"""On-policy verifiable GRPO / RLVR trainer for PEFT LoRA adapters inside the live harness."""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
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
from pyrenoia.hf import GRPOTask, HFGRPOConfig, train_hf_lora_grpo
from pyrenoia.tools import EmbeddingGemma2Embedder, HybridMarkdownIndex

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ood
import eval_real_research

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

_CONCEPTUAL_CHAT_PROMPTS: tuple[tuple[str, str], ...] = (
    ("Explain the difference between a stack and a queue in two sentences.", "stack"),
    ("What is a hash table and why is its average lookup O(1)?", "hash"),
    ("Explain how binary search works in one short paragraph.", "binary search"),
    ("What is recursion in computer science?", "recursion"),
    ("Explain the difference between TCP and UDP briefly.", "tcp"),
    ("What is the difference between a process and a thread?", "thread"),
    ("Explain what a compiler does compared to an interpreter.", "compiler"),
    ("What is Big-O notation used for?", "complexity"),
    ("Describe how a linked list differs from an array.", "array"),
    ("What is Newton's first law of motion?", "inertia"),
    ("Explain photosynthesis in two simple sentences.", "light"),
    ("What causes the seasons on Earth?", "tilt"),
)


def _build_grpo_task_pool(paths: Any, sft_train_jsonl: Path, seed: int = 3030) -> list[GRPOTask]:
    rng = random.Random(seed)
    tasks: list[GRPOTask] = []

    # 1. Held-out SQuAD v2 TRAIN split (strictly disjoint from validation OOD!)
    assert paths.hf_cache_dir is not None
    sq_train = paths.hf_cache_dir / "rajpurkar/squad_v2/squad_v2/train-00000-of-00001.parquet"
    rows = pq.read_table(sq_train, columns=["title", "context", "question", "answers"]).to_pylist()
    ans_rows = [r for r in rows if r["answers"]["text"] and len(r["context"]) <= 1400]
    unans_rows = [r for r in rows if not r["answers"]["text"] and len(r["context"]) <= 1400]
    rng.shuffle(ans_rows)
    rng.shuffle(unans_rows)

    pool_ctx = [
        (str(r["title"]).replace("_", " ").strip(), str(r["context"]).strip())
        for r in ans_rows[200:500]
    ]

    def _neutral_id() -> str:
        prefix = rng.choice(("d", "p", "w"))
        return f"{prefix}{rng.randint(1000, 99999)}"

    for idx, r in enumerate(unans_rows[:60]):
        title = str(r["title"]).replace("_", " ").strip()
        ctx = str(r["context"]).strip()
        docs = [{"doc_id": _neutral_id(), "title": title, "text": ctx}]
        for j in range(4):
            dt, dc = pool_ctx[(idx * 4 + j) % len(pool_ctx)]
            docs.append({"doc_id": _neutral_id(), "title": dt, "text": dc})
        rng.shuffle(docs)
        tasks.append(
            GRPOTask(
                task_id=f"sq_unans_{idx}",
                category="abstain",
                question=str(r["question"]).strip(),
                expected_answer="",
                should_abstain=True,
                requires_tool=True,
                documents=tuple(docs),
            )
        )

    for idx, r in enumerate(ans_rows[:60]):
        tid = _neutral_id()
        title = str(r["title"]).replace("_", " ").strip()
        ctx = str(r["context"]).strip()
        docs = [{"doc_id": tid, "title": title, "text": ctx}]
        for j in range(4):
            dt, dc = pool_ctx[(idx * 4 + j + 100) % len(pool_ctx)]
            docs.append({"doc_id": _neutral_id(), "title": dt, "text": dc})
        rng.shuffle(docs)
        tasks.append(
            GRPOTask(
                task_id=f"sq_a{idx:03d}",
                category="rag_qa",
                question=str(r["question"]).strip(),
                expected_answer=str(r["answers"]["text"][0]).strip(),
                should_abstain=False,
                requires_tool=True,
                documents=tuple(docs),
                expected_doc_ids=(tid,),
            )
        )

    # 2. Direct conceptual chat routing tasks (36 slots)
    for rep in range(3):
        for idx, (q, kw) in enumerate(_CONCEPTUAL_CHAT_PROMPTS):
            tasks.append(
                GRPOTask(
                    task_id=f"chat_{rep}_{idx}",
                    category="direct_chat",
                    question=q,
                    expected_answer=kw,
                    requires_tool=False,
                )
            )

    # 3. Clean pyrenoia-DSL / math tasks sampled from SFT train JSONL
    dsl_items: list[GRPOTask] = []
    if sft_train_jsonl.is_file():
        with sft_train_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                src = str(r.get("source", ""))
                turns = r["turns"]
                if (
                    (src.startswith("dsl-") or src in {"calc_1step", "calc_2step", "calc_3step"})
                    and len(dsl_items) < 160
                    and turns[-1]["role"] == "assistant"
                    and turns[1]["role"] == "user"
                ):
                    last_res = next((t["content"] for t in reversed(turns) if t["role"] == "result"), "")
                    res_str = str(last_res).strip()
                    if res_str and not res_str.startswith("{") and len(res_str) <= 32:
                        dsl_items.append(
                            GRPOTask(
                                task_id=f"dsl_{len(dsl_items)}",
                                category="dsl" if src.startswith("dsl-") else "math",
                                question=str(turns[1]["content"]).strip(),
                                expected_answer=res_str,
                                requires_tool=True,
                            )
                        )
                if len(dsl_items) >= 160:
                    break
    rng.shuffle(dsl_items)
    tasks.extend(dsl_items[:40])

    rng.shuffle(tasks)
    return tasks


def main() -> int:
    parser = argparse.ArgumentParser(description="On-Policy GRPO + Full Locked Eval.")
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    parser.add_argument("--sft-adapter", type=Path, default=None, help="Starting SFT LoRA adapter directory")
    parser.add_argument("--sft-replay", type=Path, default=None, help="SFT train.jsonl for replay anchor")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output GRPO adapter directory")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--sft-beta", type=float, default=0.25)
    parser.add_argument("--sft-every", type=int, default=4)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--bm25-only", action="store_true")
    args = parser.parse_args()

    paths = load_local_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sft_dir = args.sft_adapter or (paths.runs_dir / "qwen3_4b_sft")
    grpo_dir = args.out_dir or (paths.runs_dir / "qwen3_4b_grpo")
    default_replay = paths.data_dir / "sft" / "train.jsonl"
    sft_replay = args.sft_replay or (
        default_replay if default_replay.is_file() else paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft_stage2_6" / "train.jsonl"
    )

    if not args.skip_train:
        tasks = _build_grpo_task_pool(paths, sft_replay)
        print(
            f"=== [GRPO+SFT] Built {len(tasks)} balanced tasks; "
            f"training {args.steps} steps (sft_beta={args.sft_beta}, sft_every={args.sft_every}) ===",
            flush=True,
        )
        cfg = HFGRPOConfig(
            model_id=args.model_id,
            sft_adapter_dir=sft_dir,
            out_dir=grpo_dir,
            load_in_4bit=True,
            lr=args.lr,
            kl_beta=args.kl_beta,
            group_size=args.group_size,
            max_steps=args.steps,
            sft_replay_jsonl=sft_replay if args.sft_beta > 0 and sft_replay.is_file() else None,
            sft_beta=args.sft_beta,
            sft_every=args.sft_every,
        )
        grpo_metrics = train_hf_lora_grpo(cfg, tasks, device=device)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        grpo_metrics = json.loads((grpo_dir / "grpo_metrics.json").read_text(encoding="utf-8"))

    if args.skip_eval:
        return 0

    print("\n=== [GRPO] Running Full Locked Evaluation Suites ===", flush=True)
    t_eval = time.perf_counter()
    adapter, tokenizer, _ = load_any_model(
        args.model_id,
        device=device,
        adapter_path=grpo_dir,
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
    wiki_idx = HybridMarkdownIndex(index_dir, embedder=embedder)
    wiki_res = run_real_research_suite(
        adapter,
        tokenizer,
        wiki_idx,
        list(eval_real_research.TASKS),
        eval_real_research._check_answer_match,
        device,
        one_shot=False,
    )
    wiki_idx.close()

    compact_res = run_compaction_probe(adapter, tokenizer, device)

    report = {
        "model_id": args.model_id,
        "adapter_dir": str(grpo_dir),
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
    out_path = paths.runs_dir / "eval" / f"{grpo_dir.name}_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved GRPO report -> {out_path}", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
