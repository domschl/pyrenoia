#!/usr/bin/env python3
"""Stage 1.2 Zero-Shot Suitability Sweep across the 11 Apache-2.0/MIT candidate models."""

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
from pyrenoia.harness import (
    LocalRetrieverSource,
    SourceRegistry,
    load_any_model,
    run_harness_rollout,
    verify_compaction_citations,
)
from pyrenoia.tools import (
    Document,
    EmbeddingGemma2Embedder,
    HybridMarkdownIndex,
    InMemoryBM25Retriever,
    ToolExecutor,
)
from pyrenoia.tools.rollout import answer_matches

# Make sibling scripts importable
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_dsl
import eval_ood
import eval_real_research


@dataclass(frozen=True)
class CandidateSpec:
    tier: str
    model_id: str
    load_in_4bit: bool = False


CANDIDATES: tuple[CandidateSpec, ...] = (
    CandidateSpec("Sub-1B Fast", "HuggingFaceTB/SmolLM2-360M-Instruct", False),
    CandidateSpec("Sub-1B Fast", "Qwen/Qwen3-0.6B", False),
    CandidateSpec("Sub-1B Fast", "Qwen/Qwen3.5-0.8B", False),
    CandidateSpec("1B-2B Sweet", "Qwen/Qwen3-1.7B", False),
    CandidateSpec("1B-2B Sweet", "Qwen/Qwen3.5-2B", False),
    CandidateSpec("1B-2B Sweet", "google/gemma-4-E2B-it", True),
    CandidateSpec("3B-4B Upper", "HuggingFaceTB/SmolLM3-3B", True),
    CandidateSpec("3B-4B Upper", "ibm-granite/granite-4.2-3b", True),
    CandidateSpec("3B-4B Upper", "microsoft/Phi-4-mini-instruct", True),
    CandidateSpec("3B-4B Upper", "Qwen/Qwen3-4B-Instruct-2507", True),
    CandidateSpec("3B-4B Upper", "Qwen/Qwen3.5-4B", True),
)


def _measure_throughput(adapter: Any) -> float:
    prompts = [
        [{"role": "user", "content": "Explain what a binary search tree is in two concise sentences."}],
        [{"role": "user", "content": "List three properties of prime numbers briefly."}],
    ]
    total_toks = 0
    t0 = time.perf_counter()
    for msgs in prompts:
        res = adapter.generate_turn(msgs, max_new_tokens=64, temperature=0.0, stop_strings=())
        total_toks += res.generated_tokens
    dt = max(time.perf_counter() - t0, 1e-6)
    return round(total_toks / dt, 1)


def _run_dsl_subset(
    adapter: Any,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    device: torch.device,
    *,
    one_shot: bool,
) -> dict[str, Any]:
    executor = ToolExecutor(None)
    hits = 0
    tool_valid = 0
    tool_total = 0
    for t in tasks:
        level = str(t["level"])
        max_toks = 220 if level == "logic" else 160
        tr = run_harness_rollout(
            adapter,
            tokenizer,
            str(t["question"]),
            executor,
            device,
            max_tool_turns=2,
            max_new_tokens_per_turn=max_toks,
            temperature=0.0,
            one_shot_example=one_shot,
        )
        hits += int(eval_dsl._dsl_answer_matches(tr.final_answer, str(t["expected_answer"]), level))
        tool_valid += tr.tool_calls_valid
        tool_total += tr.tool_calls_total
    return {
        "overall_accuracy": round(hits / max(len(tasks), 1), 4),
        "hits": hits,
        "total": len(tasks),
        "tool_valid_rate": round(tool_valid / max(tool_total, 1), 4),
    }


def _run_real_research_subset(
    adapter: Any,
    tokenizer: Any,
    idx: HybridMarkdownIndex,
    tasks: list[Any],
    device: torch.device,
    *,
    one_shot: bool,
) -> dict[str, Any]:
    executor = ToolExecutor(idx)
    calls_valid = calls_total = 0
    wiki_1hop_ok = wiki_1hop_tot = 0
    wiki_2hop_ok = wiki_2hop_tot = 0
    wiki_cited_ok = wiki_halluc = 0
    math_ok = math_tot = 0
    abstain_ok = abstain_tot = 0
    chat_ok = chat_tot = 0

    for task in tasks:
        tr = run_harness_rollout(
            adapter,
            tokenizer,
            task.question,
            executor,
            device,
            max_tool_turns=4,
            max_new_tokens_per_turn=160,
            temperature=0.0,
            one_shot_example=one_shot,
        )
        calls_valid += tr.tool_calls_valid
        calls_total += tr.tool_calls_total
        ans_ok = eval_real_research._check_answer_match(task, tr.final_answer)
        valid_cites = [c for c in tr.cited_doc_ids if c in tr.retrieved_doc_ids]
        halluc_cites = [c for c in tr.cited_doc_ids if c not in tr.retrieved_doc_ids]
        wiki_halluc += len(halluc_cites)

        if task.category in {"wiki_1hop", "wiki_multihop_calc"} and valid_cites and not halluc_cites:
            wiki_cited_ok += 1
        if task.category == "wiki_1hop":
            wiki_1hop_tot += 1
            if ans_ok and valid_cites and not halluc_cites:
                wiki_1hop_ok += 1
        elif task.category == "wiki_multihop_calc":
            wiki_2hop_tot += 1
            used_calc = any(c.startswith("calc(") for c in tr.tool_calls_raw)
            if ans_ok and valid_cites and not halluc_cites and used_calc:
                wiki_2hop_ok += 1
        elif task.category == "word_math":
            math_tot += 1
            if ans_ok and any(c.startswith("calc(") for c in tr.tool_calls_raw):
                math_ok += 1
        elif task.category == "abstain":
            abstain_tot += 1
            if ans_ok:
                abstain_ok += 1
        elif task.category == "direct_chat":
            chat_tot += 1
            if not tr.tool_calls_raw and ans_ok:
                chat_ok += 1

    wiki_tot = wiki_1hop_tot + wiki_2hop_tot
    return {
        "tool_syntax_rate": round(calls_valid / max(calls_total, 1), 4),
        "wiki_1hop_acc": round(wiki_1hop_ok / max(wiki_1hop_tot, 1), 4),
        "wiki_2hop_acc": round(wiki_2hop_ok / max(wiki_2hop_tot, 1), 4),
        "wiki_cite_rate": round(wiki_cited_ok / max(wiki_tot, 1), 4),
        "wiki_halluc_cites": wiki_halluc,
        "word_math_acc": round(math_ok / max(math_tot, 1), 4),
        "abstain_acc": round(abstain_ok / max(abstain_tot, 1), 4),
        "direct_chat_acc": round(chat_ok / max(chat_tot, 1), 4),
    }


def _run_compaction_probe(adapter: Any, tokenizer: Any, device: torch.device) -> dict[str, Any]:
    docs = [
        Document(doc_id="p_sol", title="Helios Observatory", text="Helios Observatory sits at 2,400 meters elevation and has 18 mirrors."),
        Document(doc_id="p_lun", title="Luna Array", text="Luna Array has 12 mirrors and operates at 1,800 meters elevation."),
    ]
    registry = SourceRegistry([LocalRetrieverSource(InMemoryBM25Retriever(docs), name="probe")])
    probes = [
        ("How many mirrors does Helios Observatory have?", "18", "p_sol"),
        ("What is the elevation of Luna Array in meters?", "1,800", "p_lun"),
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
            max_new_tokens_per_turn=140,
            compact_threshold_tokens=40,
            one_shot_example=True,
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
        "compaction_ans_acc": round(ans_hits / len(probes), 4),
        "compaction_cite_retention": round(cite_retained / len(probes), 4),
        "compaction_halluc_cites": halluc_total,
    }


def _evaluate_candidate(
    spec: CandidateSpec,
    *,
    paths: Any,
    wiki_idx: HybridMarkdownIndex,
    dsl_tasks: list[dict[str, Any]],
    gate2_limit: int | None,
    ood_limit: int,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    adapter, tokenizer, meta = load_any_model(
        spec.model_id,
        device=device,
        load_in_4bit=spec.load_in_4bit,
        max_seq_len=4096,
    )
    tok_per_s = _measure_throughput(adapter)

    gate2_path = paths.data_dir / "phase3" / "eval_tasks.json"
    g2_zero = evaluate_gate2(
        adapter,
        tokenizer,
        gate2_path,
        device,
        max_calc_tasks=gate2_limit,
        max_retrieval_tasks=gate2_limit,
        one_shot_example=False,
    )
    g2_one = evaluate_gate2(
        adapter,
        tokenizer,
        gate2_path,
        device,
        max_calc_tasks=gate2_limit,
        max_retrieval_tasks=gate2_limit,
        one_shot_example=True,
    )
    dsl_zero = _run_dsl_subset(adapter, tokenizer, dsl_tasks, device, one_shot=False)
    dsl_one = _run_dsl_subset(adapter, tokenizer, dsl_tasks, device, one_shot=True)
    ood_res = eval_ood.evaluate_ood(
        adapter,
        tokenizer,
        paths.hf_cache_dir,
        device,
        n_squad_ans=ood_limit,
        n_squad_unans=ood_limit,
        n_gsm8k=ood_limit,
        one_shot_example=True,
    )
    wiki_res = _run_real_research_subset(
        adapter,
        tokenizer,
        wiki_idx,
        list(eval_real_research.TASKS),
        device,
        one_shot=True,
    )
    compact_res = _run_compaction_probe(adapter, tokenizer, device)

    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.type == "cuda" else 0.0
    elapsed = round(time.perf_counter() - t0, 1)

    result = {
        "tier": spec.tier,
        "model_id": spec.model_id,
        "load_in_4bit": spec.load_in_4bit,
        "params_b": round(meta["params"] / 1e9, 2),
        "tok_per_s": tok_per_s,
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": elapsed,
        "gate2_zero": {
            "syntax": round(g2_zero["tool_syntax_validity"], 4),
            "calc": round(g2_zero["calc_accuracy"], 4),
            "ret": round(g2_zero["grounded_retrieval_accuracy"], 4),
            "cite": round(g2_zero["grounded_citation_rate"], 4),
            "abstain": round(g2_zero["abstention_accuracy"], 4),
        },
        "gate2_one_shot": {
            "syntax": round(g2_one["tool_syntax_validity"], 4),
            "calc": round(g2_one["calc_accuracy"], 4),
            "ret": round(g2_one["grounded_retrieval_accuracy"], 4),
            "cite": round(g2_one["grounded_citation_rate"], 4),
            "abstain": round(g2_one["abstention_accuracy"], 4),
        },
        "dsl_zero": dsl_zero,
        "dsl_one_shot": dsl_one,
        "ood_one_shot": ood_res,
        "wiki_one_shot": wiki_res,
        "compaction_probe": compact_res,
    }

    del adapter
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1.2 Zero-Shot Suitability Sweep.")
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model IDs to run")
    parser.add_argument("--limit-gate2", type=int, default=15)
    parser.add_argument("--limit-dsl", type=int, default=24)
    parser.add_argument("--limit-ood", type=int, default=15)
    parser.add_argument("--bm25-only", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    paths = load_local_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    index_dir = paths.data_dir / "index" / "simple_wiki_leads"
    embedder = None
    if not args.bm25_only and (index_dir / "embeddings.npy").exists():
        embedder = EmbeddingGemma2Embedder(mrl_dim=256)
    wiki_idx = HybridMarkdownIndex(index_dir, embedder=embedder)

    dsl_all = json.loads((paths.data_dir / "phase5" / "dsl_eval_tasks.json").read_text(encoding="utf-8"))["tasks"]
    dsl_tasks = dsl_all[: args.limit_dsl] if args.limit_dsl else dsl_all

    selected = [c for c in CANDIDATES if args.models is None or c.model_id in args.models]
    out_path = args.out or (paths.runs_dir / "eval" / "stage1_2_zeroshot_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    if out_path.exists() and args.models is not None:
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        results = [r for r in existing.get("results", []) if r["model_id"] not in set(args.models)]

    for spec in selected:
        print(f"\n=== [Stage 1.2] {spec.model_id} (4bit={spec.load_in_4bit}) ===", flush=True)
        try:
            res = _evaluate_candidate(
                spec,
                paths=paths,
                wiki_idx=wiki_idx,
                dsl_tasks=dsl_tasks,
                gate2_limit=args.limit_gate2,
                ood_limit=args.limit_ood,
                device=device,
            )
            results.append(res)
            print(
                f"  done in {res['elapsed_s']}s | {res['tok_per_s']} tok/s | VRAM={res['peak_vram_gb']}GB | "
                f"G2_1s(ret={res['gate2_one_shot']['ret']*100:.0f}%, calc={res['gate2_one_shot']['calc']*100:.0f}%) | "
                f"Wiki(1hop={res['wiki_one_shot']['wiki_1hop_acc']*100:.0f}%, 2hop={res['wiki_one_shot']['wiki_2hop_acc']*100:.0f}%, "
                f"abst={res['wiki_one_shot']['abstain_acc']*100:.0f}%, chat={res['wiki_one_shot']['direct_chat_acc']*100:.0f}%) | "
                f"OOD(SQuAD={res['ood_one_shot']['squad_span_em']*100:.0f}%, GSM8K={res['ood_one_shot']['gsm8k_exact_match']*100:.0f}%)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  ERROR on {spec.model_id}: {exc}", flush=True)
            results.append({"tier": spec.tier, "model_id": spec.model_id, "error": str(exc)})

        out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    wiki_idx.close()
    print(f"\nSaved Stage 1.2 summary -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
