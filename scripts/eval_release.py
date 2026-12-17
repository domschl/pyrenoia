#!/usr/bin/env python3
"""Measure co-resident VRAM/RAM/tok/s and evaluate exported GGUFs on all 580 locked tasks."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import eval_client_robustness
import eval_ood
import eval_real_research

from pyrenoia.config import load_local_paths
from pyrenoia.eval import (
    evaluate_gate2,
    resolve_dsl_eval_path,
    resolve_gate2_eval_path,
    run_compaction_probe,
    run_dsl_suite,
    run_real_research_suite,
)
from pyrenoia.hf import LlamaServerAdapter
from pyrenoia.tools import EmbeddingGemma2Embedder, HybridMarkdownIndex


def _read_proc_rss_mib(pid: int | None) -> float:
    if pid is None:
        return 0.0
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.is_file():
        return 0.0
    for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                return round(int(parts[1]) / 1024.0, 1)
    return 0.0


def _read_gpu_vram_by_pid_mib() -> dict[int, float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return {}
    usage: dict[int, float] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            try:
                usage[int(parts[0])] = float(parts[1])
            except ValueError:
                pass
    return usage


def _measure_throughput(adapter: LlamaServerAdapter) -> dict[str, float]:
    prompts = [
        "Explain the difference between breadth-first search and depth-first search in three concise sentences.",
        "List four properties of a balanced binary search tree and why they matter for lookup latency.",
        "Describe how hybrid BM25 plus dense vector retrieval combines lexical precision with semantic recall.",
    ]
    gen_speeds: list[float] = []
    prompt_speeds: list[float] = []
    total_tokens = 0
    t0 = time.perf_counter()
    for p in prompts:
        res = adapter.generate_turn(
            [
                {"role": "system", "content": "You are a concise, accurate assistant."},
                {"role": "user", "content": p},
            ],
            max_new_tokens=128,
            temperature=0.0,
            stop_strings=(),
        )
        total_tokens += res.generated_tokens
        if adapter.last_timings.get("predicted_per_second"):
            gen_speeds.append(float(adapter.last_timings["predicted_per_second"]))
        if adapter.last_timings.get("prompt_per_second"):
            prompt_speeds.append(float(adapter.last_timings["prompt_per_second"]))
    elapsed = max(1e-6, time.perf_counter() - t0)
    return {
        "decode_tok_per_s": round(sum(gen_speeds) / len(gen_speeds), 1) if gen_speeds else round(total_tokens / elapsed, 1),
        "prefill_tok_per_s": round(sum(prompt_speeds) / len(prompt_speeds), 1) if prompt_speeds else 0.0,
        "wall_tok_per_s": round(total_tokens / elapsed, 1),
    }


def evaluate_gguf_target(
    label: str,
    gguf_path: Path,
    *,
    ctx_size: int = 4096,
    bm25_only: bool = False,
    skip_full_eval: bool = False,
) -> dict[str, Any]:
    paths = load_local_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n================ Release Verify: {label} ({gguf_path.name}) ================", flush=True)
    adapter = LlamaServerAdapter(
        gguf_path,
        max_seq_len=ctx_size,
        n_gpu_layers=99 if device.type == "cuda" else 0,
    )
    wiki_idx: HybridMarkdownIndex | None = None
    try:
        speed = _measure_throughput(adapter)
        print(
            f"[speed] {label}: decode={speed['decode_tok_per_s']} tok/s | "
            f"prefill={speed['prefill_tok_per_s']} tok/s",
            flush=True,
        )

        index_dir = paths.data_dir / "index" / "simple_wiki_leads"
        embedder = None if bm25_only else EmbeddingGemma2Embedder(mrl_dim=256)
        wiki_idx = HybridMarkdownIndex(index_dir, embedder=embedder)
        _ = wiki_idx.search("Albert Einstein relativity", k=3)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        vram_map = _read_gpu_vram_by_pid_mib()
        py_pid = os.getpid()
        srv_pid = adapter.server_pid
        srv_vram = vram_map.get(srv_pid or -1, 0.0)
        py_vram = vram_map.get(py_pid, 0.0)
        total_vram_mib = round(srv_vram + py_vram, 1)
        srv_rss = _read_proc_rss_mib(srv_pid)
        py_rss = _read_proc_rss_mib(py_pid)
        footprint = {
            "gguf_size_gib": round(gguf_path.stat().st_size / (1024**3), 3),
            "ctx_size": ctx_size,
            "llama_server_vram_mib": srv_vram,
            "embedder_python_vram_mib": py_vram,
            "total_coresident_vram_mib": total_vram_mib,
            "total_coresident_vram_gib": round(total_vram_mib / 1024.0, 2),
            "llama_server_rss_mib": srv_rss,
            "embedder_python_rss_mib": py_rss,
            "total_coresident_rss_gib": round((srv_rss + py_rss) / 1024.0, 2),
            "under_6gb_vram_budget": total_vram_mib < 6144.0,
        }
        print(f"[footprint] {label}: {json.dumps(footprint)}", flush=True)

        result: dict[str, Any] = {
            "label": label,
            "gguf_path": str(gguf_path),
            "params": adapter.num_parameters(),
            "speed": speed,
            "footprint": footprint,
        }
        if skip_full_eval:
            return result

        t_eval = time.perf_counter()
        print(f"[eval] Running Live Wiki (40 tasks, 209k KB) on {label}...", flush=True)
        wiki_res = run_real_research_suite(
            adapter,
            None,
            wiki_idx,
            list(eval_real_research.TASKS),
            eval_real_research._check_answer_match,
            device,
            one_shot=False,
        )
        print(f"[eval] Running Client Robustness (24 multi-turn + 60 paraphrase + 16 abstain) on {label}...", flush=True)
        rob_res = eval_client_robustness.evaluate_client_robustness(
            adapter,
            None,
            wiki_idx,
            device,
            max_tool_turns=6,
            compact_threshold_tokens=2600,
            thorough=False,
        )
        rob_res.pop("traces", None)
        wiki_idx.close()
        wiki_idx = None
        if torch.cuda.is_available():
            del embedder
            torch.cuda.empty_cache()

        print(f"[eval] Running Full Gate 2 (220 tasks) on {label}...", flush=True)
        g2 = evaluate_gate2(
            adapter,
            None,
            resolve_gate2_eval_path(paths.data_dir),
            device,
            one_shot_example=False,
        )
        print(f"[eval] Running Full pyrenoia-DSL (160 tasks) on {label}...", flush=True)
        dsl_all = json.loads(resolve_dsl_eval_path(paths.data_dir).read_text(encoding="utf-8"))["tasks"]
        dsl_res = run_dsl_suite(adapter, None, dsl_all, device, one_shot=False)

        print(f"[eval] Running Full OOD (154 tasks: SQuAD v2 + GSM8K + Chat) on {label}...", flush=True)
        assert paths.hf_cache_dir is not None
        ood_res = eval_ood.evaluate_ood(
            adapter,
            None,
            paths.hf_cache_dir,
            device,
            n_squad_ans=50,
            n_squad_unans=50,
            n_gsm8k=50,
            one_shot_example=False,
        )

        print(f"[eval] Running Compaction Probe (6 tasks) on {label}...", flush=True)
        compact_res = run_compaction_probe(adapter, None, device)

        result["eval_elapsed_s"] = round(time.perf_counter() - t_eval, 1)
        result["gate2"] = {
            "syntax": round(g2["tool_syntax_validity"], 4),
            "calc": round(g2["calc_accuracy"], 4),
            "ret": round(g2["grounded_retrieval_accuracy"], 4),
            "cite": round(g2["grounded_citation_rate"], 4),
            "abstain": round(g2["abstention_accuracy"], 4),
            "halluc_cites": g2["hallucinated_citations"],
        }
        result["dsl"] = dsl_res
        result["ood"] = ood_res
        result["wiki"] = wiki_res
        result["client_robustness"] = rob_res
        result["compaction_probe"] = compact_res
        return result
    finally:
        if wiki_idx is not None:
            wiki_idx.close()
        adapter.close()


def main() -> int:
    paths = load_local_paths()
    release_dir = paths.runs_dir / "release_v1_0_0"
    parser = argparse.ArgumentParser(description="Release footprint + 580-task GGUF verification.")
    parser.add_argument(
        "--targets",
        nargs="+",
        default=[
            f"Q6_K={release_dir / 'pyrenoia-qwen3-4b-v1.0.0-q6_k.gguf'}",
            f"Q4_K_M={release_dir / 'pyrenoia-qwen3-4b-v1.0.0-q4_k_m.gguf'}",
        ],
        help="List of LABEL=PATH_TO_GGUF entries",
    )
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--bm25-only", action="store_true")
    parser.add_argument("--skip-full-eval", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=paths.runs_dir / "eval" / "release_report.json",
    )
    args = parser.parse_args()

    results: dict[str, Any] = {}
    for spec in args.targets:
        if "=" in spec:
            label, raw_path = spec.split("=", 1)
        else:
            p = Path(spec)
            label, raw_path = p.stem, spec
        results[label] = evaluate_gguf_target(
            label,
            Path(raw_path),
            ctx_size=args.ctx_size,
            bm25_only=args.bm25_only,
            skip_full_eval=args.skip_full_eval,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved release report -> {args.out}", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
