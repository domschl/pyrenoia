#!/usr/bin/env python3
"""Epoch 5 Gate 5A/5B runner: K-FAC spectral reasoning extraction (zero healing)."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from pyrenoia.config import load_local_paths
from pyrenoia.curriculum.probes import generate_diagnostic_probes
from pyrenoia.train.data import PackedShardDataset
from pyrenoia.transplant import (
    apply_kfac_spectral_filter,
    apply_low_rank_compression,
    collect_mlp_kfac,
    compute_kfac_eigendecomp,
    count_qwen3_params,
    evaluate_spectral_model,
    restore_mlp_weights,
    snapshot_mlp_weights,
)


def _ratio(num: float, den: float) -> float | None:
    if den <= 1e-9:
        return None
    return round(num / den, 4)


def _parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _tokenize_to_seq(tokenizer: Any, text: str, max_len: int) -> torch.Tensor | None:
    ids = tokenizer(text, add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
    if len(ids) < 16:
        return None
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


def _build_calib_batches(
    *,
    tokenizer: Any,
    shard_dir: Path,
    hf_cache_dir: Path | None,
    calib_mode: str,
    calib_batches: int,
    calib_seq_len: int,
    seed: int,
) -> list[torch.Tensor]:
    rng_np = np.random.default_rng(seed)
    rng_py = random.Random(seed)
    train_ds = PackedShardDataset(shard_dir, split="train", vocab_size=151936)

    if calib_mode == "prose_only" or hf_cache_dir is None:
        return [
            train_ds.sample_sequences(1, calib_seq_len, rng_np) for _ in range(calib_batches)
        ]

    # Balanced mix: 40% SQuAD v2 train QA, 30% procedural reasoning/logic, 30% English prose
    n_squad = round(calib_batches * 0.40)
    n_proc = round(calib_batches * 0.30)
    n_prose = max(1, calib_batches - n_squad - n_proc)

    batches: list[torch.Tensor] = []

    # 1. SQuAD v2 train QA passages
    train_parquet = hf_cache_dir / "rajpurkar/squad_v2/squad_v2/train-00000-of-00001.parquet"
    if not train_parquet.is_file():
        raise FileNotFoundError(f"SQuAD v2 train parquet not found: {train_parquet}")
    table = pq.read_table(train_parquet, columns=["context", "question", "answers"])
    squad_rows: list[tuple[str, str, str]] = []
    for ctx, q, ans in zip(
        table["context"].to_pylist(),
        table["question"].to_pylist(),
        table["answers"].to_pylist(),
        strict=True,
    ):
        texts = ans.get("text", []) if isinstance(ans, dict) else []
        if texts:
            squad_rows.append((ctx, q, str(texts[0])))
    rng_py.shuffle(squad_rows)
    for ctx, q, a in squad_rows:
        if len(batches) >= n_squad:
            break
        text = (
            f"Context: {ctx}\n\n"
            f"Question: {q}\n"
            f"Answer concisely using only words from the context:\nAnswer: {a}"
        )
        seq = _tokenize_to_seq(tokenizer, text, calib_seq_len)
        if seq is not None:
            batches.append(seq)

    # 2. Procedural reasoning/logic (disjoint seed=1234 vs eval seed=9999)
    n_per_axis = max(4, (n_proc // 5) + 4)
    probes = generate_diagnostic_probes(n_per_axis=n_per_axis, seed=1234)
    rng_py.shuffle(probes)
    proc_added = 0
    for probe in probes:
        if proc_added >= n_proc:
            break
        if probe.axis not in (
            "syntax_semantics",
            "extract_1hop",
            "multihop",
            "coreference",
            "formal_logic",
        ):
            continue
        cleaned = re.sub(r"<\|[^|]+\|>", "", probe.prompt)
        cleaned = cleaned.replace("Return only the answer.", "").strip()
        text = f"{cleaned}\nAnswer briefly: {probe.expected_answer}"
        seq = _tokenize_to_seq(tokenizer, text, calib_seq_len)
        if seq is not None:
            batches.append(seq)
            proc_added += 1

    # 3. Clean English prose shards
    for _ in range(n_prose):
        batches.append(train_ds.sample_sequences(1, calib_seq_len, rng_np))

    rng_py.shuffle(batches)
    return batches[:calib_batches]


def _print_gate5a_table(baseline: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    print("\n### Gate 5A — In-Place K-FAC Spectral Sweep", flush=True)
    print(
        "| Retention | SQuAD F1 (vs base) | Probes (vs base) | Pert. Logic | CB Fact | CB Math | CF Faith. | val_ce |",
        flush=True,
    )
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |", flush=True)
    print(
        f"| `1.00` (base) | `{baseline['squad_f1']:.4f}` (`100.0%`) | "
        f"`{baseline['probe_mean']:.4f}` (`100.0%`) | `{baseline['perturbed_logic_mean']:.4f}` | "
        f"`{baseline['closed_book_fact_acc']:.4f}` | `{baseline['closed_book_math_acc']:.4f}` | "
        f"`{baseline['counterfactual_acc']:.4f}` | `{baseline['val_ce']:.4f}` |",
        flush=True,
    )
    for r in rows:
        ev = r["eval"]
        sq_ret = r["retention_vs_base"]["squad_f1"]
        pr_ret = r["retention_vs_base"]["probe_mean"]
        sq_pct = f"{100 * sq_ret:.1f}%" if sq_ret is not None else "—"
        pr_pct = f"{100 * pr_ret:.1f}%" if pr_ret is not None else "—"
        print(
            f"| `{r['retention']:.2f}` | `{ev['squad_f1']:.4f}` (`{sq_pct}`) | "
            f"`{ev['probe_mean']:.4f}` (`{pr_pct}`) | `{ev['perturbed_logic_mean']:.4f}` | "
            f"`{ev['closed_book_fact_acc']:.4f}` | `{ev['closed_book_math_acc']:.4f}` | "
            f"`{ev['counterfactual_acc']:.4f}` | `{ev['val_ce']:.4f}` |",
            flush=True,
        )


def _print_gate5b_table(baseline: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    print("\n### Gate 5B — Physical Low-Rank Compression (Zero Healing)", flush=True)
    print(
        "| Method | MLP Ratio | Non-Emb | SQuAD F1 (vs base) | Probes (vs base) | Pert. Logic | CB Fact | CB Math | CF Faith. | val_ce |",
        flush=True,
    )
    print(
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        flush=True,
    )
    print(
        f"| `base` | `1.00×` | `{baseline['non_emb_params'] / 1e6:.1f}M` | "
        f"`{baseline['squad_f1']:.4f}` | `{baseline['probe_mean']:.4f}` | "
        f"`{baseline['perturbed_logic_mean']:.4f}` | `{baseline['closed_book_fact_acc']:.4f}` | "
        f"`{baseline['closed_book_math_acc']:.4f}` | `{baseline['counterfactual_acc']:.4f}` | "
        f"`{baseline['val_ce']:.4f}` |",
        flush=True,
    )
    for r in rows:
        ev = r["eval"]
        rep = r["compression"]
        sq_ret = r["retention_vs_base"]["squad_f1"]
        pr_ret = r["retention_vs_base"]["probe_mean"]
        sq_pct = f"{100 * sq_ret:.1f}%" if sq_ret is not None else "—"
        pr_pct = f"{100 * pr_ret:.1f}%" if pr_ret is not None else "—"
        print(
            f"| `{rep['method']}` | `{rep['actual_mlp_param_ratio']:.2f}×` | "
            f"`{rep['non_emb_params'] / 1e6:.1f}M` | `{ev['squad_f1']:.4f}` (`{sq_pct}`) | "
            f"`{ev['probe_mean']:.4f}` (`{pr_pct}`) | `{ev['perturbed_logic_mean']:.4f}` | "
            f"`{ev['closed_book_fact_acc']:.4f}` | `{ev['closed_book_math_acc']:.4f}` | "
            f"`{ev['counterfactual_acc']:.4f}` | `{ev['val_ce']:.4f}` |",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--shard-dir", type=Path, default=Path("data/epoch4_english_qwen"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/epoch5_spectral_0.6b"))
    parser.add_argument("--calib-mode", choices=["balanced", "prose_only"], default="balanced")
    parser.add_argument("--calib-batches", type=int, default=128)
    parser.add_argument("--calib-seq-len", type=int, default=384)
    parser.add_argument("--rel-damping", type=float, default=1e-3)
    parser.add_argument("--gate", choices=["5a", "5b", "both"], default="both")
    parser.add_argument("--retentions", type=str, default="0.50,0.25,0.15,0.10,0.05")
    parser.add_argument("--svd-ratios", type=str, default="0.50,0.35,0.25")
    parser.add_argument("--squad-tasks", type=int, default=50)
    parser.add_argument("--probes-per-axis", type=int, default=12)
    parser.add_argument("--val-batches", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    local_paths = load_local_paths()
    hf_cache_dir = local_paths.hf_cache_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    args.output_dir.mkdir(parents=True, exist_ok=True)
    retentions = _parse_float_list(args.retentions)
    svd_ratios = _parse_float_list(args.svd_ratios)

    t0 = time.time()
    print(f"=== Epoch 5 Spectral Extractor: {args.model} ({args.calib_mode}) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = Qwen3ForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.eval()

    total_params, non_emb_params = count_qwen3_params(model)
    print(
        f"Loaded {args.model}: total={total_params / 1e6:.1f}M, non_emb={non_emb_params / 1e6:.1f}M",
        flush=True,
    )

    # 1. Baseline evaluation
    print("\n=== [1/4] Baseline Evaluation (Unedited Model) ===", flush=True)
    baseline_eval = evaluate_spectral_model(
        model,
        tokenizer,
        args.shard_dir,
        hf_cache_dir=hf_cache_dir,
        squad_tasks=args.squad_tasks,
        probes_per_axis=args.probes_per_axis,
        val_batches=args.val_batches,
        device=device,
    )
    baseline_eval["total_params"] = total_params
    baseline_eval["non_emb_params"] = non_emb_params
    print(json.dumps(baseline_eval, indent=2), flush=True)

    # 2. K-FAC covariance collection & eigendecomposition
    print(
        f"\n=== [2/4] Collecting K-FAC Factors ({args.calib_batches} batches, {args.calib_mode}) ===",
        flush=True,
    )
    t_kfac = time.time()
    calib_batches = _build_calib_batches(
        tokenizer=tokenizer,
        shard_dir=args.shard_dir,
        hf_cache_dir=hf_cache_dir,
        calib_mode=args.calib_mode,
        calib_batches=args.calib_batches,
        calib_seq_len=args.calib_seq_len,
        seed=args.seed,
    )
    factors = collect_mlp_kfac(model, calib_batches, device)
    eigendecomps = {
        key: compute_kfac_eigendecomp(fac, rel_damping=args.rel_damping, device=device)
        for key, fac in factors.items()
    }
    n_tok = next(iter(factors.values())).n_tokens if factors else 0
    print(
        f"Collected K-FAC ({len(factors)} MLP projections, {n_tok} tokens) in {time.time() - t_kfac:.1f}s",
        flush=True,
    )

    base_weights = snapshot_mlp_weights(model)
    summary: dict[str, Any] = {
        "model": args.model,
        "calib_mode": args.calib_mode,
        "calib_batches": len(calib_batches),
        "calib_tokens": n_tok,
        "rel_damping": args.rel_damping,
        "baseline": baseline_eval,
        "gate5a": [],
        "gate5b": [],
    }

    # 3. Gate 5A: In-place spectral sweep
    if args.gate in ("5a", "both"):
        print("\n=== [3/4] Gate 5A: In-Place K-FAC Spectral Sweep ===", flush=True)
        for rho in retentions:
            filt_info = apply_kfac_spectral_filter(
                model,
                eigendecomps,
                retention=rho,
                base_weights=base_weights,
                device=device,
            )
            ev = evaluate_spectral_model(
                model,
                tokenizer,
                args.shard_dir,
                hf_cache_dir=hf_cache_dir,
                squad_tasks=args.squad_tasks,
                probes_per_axis=args.probes_per_axis,
                val_batches=args.val_batches,
                device=device,
            )
            row = {
                "retention": rho,
                "filter_info": filt_info,
                "eval": ev,
                "retention_vs_base": {
                    "squad_f1": _ratio(ev["squad_f1"], baseline_eval["squad_f1"]),
                    "probe_mean": _ratio(ev["probe_mean"], baseline_eval["probe_mean"]),
                    "perturbed_logic_mean": _ratio(
                        ev["perturbed_logic_mean"], baseline_eval["perturbed_logic_mean"]
                    ),
                    "closed_book_fact_acc": _ratio(
                        ev["closed_book_fact_acc"], baseline_eval["closed_book_fact_acc"]
                    ),
                    "closed_book_math_acc": _ratio(
                        ev["closed_book_math_acc"], baseline_eval["closed_book_math_acc"]
                    ),
                    "counterfactual_acc": _ratio(
                        ev["counterfactual_acc"], baseline_eval["counterfactual_acc"]
                    ),
                },
            }
            summary["gate5a"].append(row)
            print(
                f"  rho={rho:.2f} | SQuAD F1={ev['squad_f1']:.4f} | probes={ev['probe_mean']:.4f} "
                f"| pert={ev['perturbed_logic_mean']:.4f} | CB_fact={ev['closed_book_fact_acc']:.4f} "
                f"| CB_math={ev['closed_book_math_acc']:.4f} | CF={ev['counterfactual_acc']:.4f} "
                f"| val_ce={ev['val_ce']:.4f}",
                flush=True,
            )
        restore_mlp_weights(model, base_weights)
        _print_gate5a_table(baseline_eval, summary["gate5a"])

    # 4. Gate 5B: Physical low-rank compression (K-FAC SVD vs plain SVD)
    if args.gate in ("5b", "both"):
        print("\n=== [4/4] Gate 5B: Physical Low-Rank Compression (Zero Healing) ===", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for ratio in svd_ratios:
            for method in ("plain_svd", "kfac_svd"):
                comp_model = Qwen3ForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(
                    device
                )
                comp_model.eval()
                comp_info = apply_low_rank_compression(
                    comp_model,
                    mlp_param_ratio=ratio,
                    method=method,
                    eigendecomps=eigendecomps if method == "kfac_svd" else None,
                    device=device,
                )
                ev = evaluate_spectral_model(
                    comp_model,
                    tokenizer,
                    args.shard_dir,
                    hf_cache_dir=hf_cache_dir,
                    squad_tasks=args.squad_tasks,
                    probes_per_axis=args.probes_per_axis,
                    val_batches=args.val_batches,
                    device=device,
                )
                row = {
                    "compression": comp_info,
                    "eval": ev,
                    "retention_vs_base": {
                        "squad_f1": _ratio(ev["squad_f1"], baseline_eval["squad_f1"]),
                        "probe_mean": _ratio(ev["probe_mean"], baseline_eval["probe_mean"]),
                        "perturbed_logic_mean": _ratio(
                            ev["perturbed_logic_mean"], baseline_eval["perturbed_logic_mean"]
                        ),
                        "closed_book_fact_acc": _ratio(
                            ev["closed_book_fact_acc"], baseline_eval["closed_book_fact_acc"]
                        ),
                        "closed_book_math_acc": _ratio(
                            ev["closed_book_math_acc"], baseline_eval["closed_book_math_acc"]
                        ),
                        "counterfactual_acc": _ratio(
                            ev["counterfactual_acc"], baseline_eval["counterfactual_acc"]
                        ),
                    },
                }
                summary["gate5b"].append(row)
                print(
                    f"  {method:9s} ratio={ratio:.2f} | non_emb={comp_info['non_emb_params']/1e6:.1f}M "
                    f"| SQuAD F1={ev['squad_f1']:.4f} | probes={ev['probe_mean']:.4f} "
                    f"| pert={ev['perturbed_logic_mean']:.4f} | CB_fact={ev['closed_book_fact_acc']:.4f} "
                    f"| CF={ev['counterfactual_acc']:.4f} | val_ce={ev['val_ce']:.4f}",
                    flush=True,
                )
                del comp_model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        _print_gate5b_table(baseline_eval, summary["gate5b"])

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    summary_path = args.output_dir / "epoch5_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Epoch 5 summary to {summary_path} ({summary['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
