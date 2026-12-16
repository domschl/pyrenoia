"""Shared locked evaluation suite helpers for pyrenoia SFT, GRPO, and GGUF verification."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from pyrenoia.harness import (
    LocalRetrieverSource,
    SourceRegistry,
    run_harness_rollout,
    verify_compaction_citations,
)
from pyrenoia.synthetic import (
    generate_calc_tasks,
    generate_dsl_tasks,
    generate_logic_tasks,
    generate_retrieval_tasks,
)
from pyrenoia.tools import (
    Document,
    HybridMarkdownIndex,
    InMemoryBM25Retriever,
    ToolExecutor,
)
from pyrenoia.tools.rollout import answer_matches


def build_locked_gate2_eval_tasks(
    out_path: Path,
    *,
    n_calc: int = 100,
    n_retrieval: int = 120,
    seed: int = 2026,
) -> Path:
    """Generate the deterministic locked 220-task Gate 2 benchmark JSON."""
    calc_eval = generate_calc_tasks(n_calc, seed=seed + 9001)
    ret_eval = generate_retrieval_tasks(n_retrieval, seed=seed + 9002, split="eval")
    payload = {
        "calc_tasks": [
            {
                "task_id": t.task_id,
                "category": t.category,
                "question": t.question,
                "expected_answer": t.expected_answer,
                "requires_tool": t.requires_tool,
            }
            for t in calc_eval
        ],
        "retrieval_tasks": [
            {
                "task_id": t.task_id,
                "category": t.category,
                "question": t.question,
                "expected_answer": t.expected_answer,
                "expected_doc_ids": list(t.expected_doc_ids),
                "should_abstain": t.should_abstain,
                "documents": [asdict(d) for d in t.documents],
            }
            for t in ret_eval
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def build_locked_dsl_eval_tasks(
    out_path: Path,
    *,
    n_per_level: int = 40,
) -> Path:
    """Generate the deterministic locked 160-task pyrenoia-DSL benchmark JSON (40 per level)."""
    eval_tasks: list[dict[str, object]] = []
    eval_logic = generate_logic_tasks(
        n_per_level,
        depths=(2, 4, 5, 6, 8),
        split="eval",
        seed=95001,
        n_distractors=3,
        cot=False,
        notation="dsl",
    )
    for t in eval_logic:
        eval_tasks.append(
            {
                "task_id": t.task_id,
                "level": "logic",
                "category": f"{t.category}_d{t.depth}",
                "question": t.question,
                "expected_answer": t.expected_answer,
            }
        )

    other_pool = generate_dsl_tasks(n_per_level * 8, seed=95002)
    counts = {"bindings": 0, "pipelines": 0, "symbolic": 0}
    for t in other_pool:
        if t.level in counts and counts[t.level] < n_per_level:
            counts[t.level] += 1
            eval_tasks.append(
                {
                    "task_id": t.task_id,
                    "level": t.level,
                    "category": t.level,
                    "question": t.question,
                    "expected_answer": t.expected_answer,
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"tasks": eval_tasks}, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def resolve_gate2_eval_path(data_dir: Path, *, auto_build: bool = True) -> Path:
    """Locate the locked Gate 2 eval JSON (preferring data/eval/, falling back to data/phase3/)."""
    primary = data_dir / "eval" / "gate2_eval_tasks.json"
    if primary.is_file():
        return primary
    legacy = data_dir / "phase3" / "eval_tasks.json"
    if legacy.is_file():
        return legacy
    if auto_build:
        return build_locked_gate2_eval_tasks(primary)
    return primary


def resolve_dsl_eval_path(data_dir: Path, *, auto_build: bool = True) -> Path:
    """Locate the locked pyrenoia-DSL eval JSON (preferring data/eval/, falling back to data/phase5/)."""
    primary = data_dir / "eval" / "dsl_eval_tasks.json"
    if primary.is_file():
        return primary
    legacy = data_dir / "phase5" / "dsl_eval_tasks.json"
    if legacy.is_file():
        return legacy
    if auto_build:
        return build_locked_dsl_eval_tasks(primary)
    return primary


def dsl_answer_matches(final_answer: str, expected: str, level: str) -> bool:
    """Score a pyrenoia-DSL answer with whitespace-normalized algebraic and logic matching."""
    if answer_matches(final_answer, expected):
        return True
    fa_compact = re.sub(r"\s+", "", final_answer.lower())
    ex_compact = re.sub(r"\s+", "", expected.lower())
    if ex_compact and ex_compact in fa_compact:
        return True
    if level == "logic":
        matches = re.findall(r"\b(true|false|unknown)\b", final_answer, re.IGNORECASE)
        if matches and matches[-1].lower() == expected.lower():
            return True
    return False


def measure_throughput(adapter: Any) -> float:
    """Measure steady-state generation throughput in tokens/sec on two short prompts."""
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


def run_dsl_suite(
    adapter: Any,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    device: torch.device,
    *,
    one_shot: bool = False,
) -> dict[str, Any]:
    """Run the locked pyrenoia-DSL benchmark suite and return summary metrics."""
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
        hits += int(dsl_answer_matches(tr.final_answer, str(t["expected_answer"]), level))
        tool_valid += tr.tool_calls_valid
        tool_total += tr.tool_calls_total
    return {
        "overall_accuracy": round(hits / max(len(tasks), 1), 4),
        "hits": hits,
        "total": len(tasks),
        "tool_valid_rate": round(tool_valid / max(tool_total, 1), 4),
    }


def run_real_research_suite(
    adapter: Any,
    tokenizer: Any,
    idx: HybridMarkdownIndex,
    tasks: list[Any],
    check_answer_fn: Callable[[Any, str], bool],
    device: torch.device,
    *,
    one_shot: bool = False,
) -> dict[str, Any]:
    """Run the 40-task Live Wikipedia grounded research suite."""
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
        ans_ok = check_answer_fn(task, tr.final_answer)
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


def run_compaction_probe(
    adapter: Any,
    tokenizer: Any,
    device: torch.device,
    *,
    one_shot: bool = False,
) -> dict[str, Any]:
    """Run the locked 6-task <|notes|> context-compaction answer & citation retention probe."""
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
            one_shot_example=one_shot,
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
