#!/usr/bin/env python3
"""Epoch 8 Gates 8A & 8B runner: contrastive circuit dialing & asymmetric K-FAC SVD."""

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
    apply_circuit_dial,
    apply_low_rank_compression,
    build_asymmetric_mlp_ratios,
    collect_circuit_importance,
    collect_mlp_kfac,
    compute_kfac_eigendecomp,
    count_qwen3_params,
    evaluate_spectral_model,
    rank_contrastive_circuits,
    restore_dial_weights,
    snapshot_dial_weights,
)
from pyrenoia.transplant.eval_spectral import _CLOSED_BOOK_FACTS, _COUNTERFACTUAL_TASKS

# 90 deterministic closed-book factual Q&A items strictly disjoint from _CLOSED_BOOK_FACTS
# and _COUNTERFACTUAL_TASKS in eval_spectral.py.
_MEMORY_CALIB_FACTS: tuple[tuple[str, str], ...] = (
    ("What is the capital of Argentina?", "Buenos Aires"),
    ("What is the capital of Chile?", "Santiago"),
    ("What is the capital of Peru?", "Lima"),
    ("What is the capital of Colombia?", "Bogota"),
    ("What is the capital of Mexico?", "Mexico City"),
    ("What is the capital of Poland?", "Warsaw"),
    ("What is the capital of Greece?", "Athens"),
    ("What is the capital of Portugal?", "Lisbon"),
    ("What is the capital of Sweden?", "Stockholm"),
    ("What is the capital of Norway?", "Oslo"),
    ("What is the capital of Finland?", "Helsinki"),
    ("What is the capital of Denmark?", "Copenhagen"),
    ("What is the capital of Austria?", "Vienna"),
    ("What is the capital of Switzerland?", "Bern"),
    ("What is the capital of Belgium?", "Brussels"),
    ("What is the capital of Netherlands?", "Amsterdam"),
    ("What is the capital of Ireland?", "Dublin"),
    ("What is the capital of Czech Republic?", "Prague"),
    ("What is the capital of Hungary?", "Budapest"),
    ("What is the capital of Romania?", "Bucharest"),
    ("What is the capital of Turkey?", "Ankara"),
    ("What is the capital of Iran?", "Tehran"),
    ("What is the capital of Iraq?", "Baghdad"),
    ("What is the capital of Thailand?", "Bangkok"),
    ("What is the capital of Vietnam?", "Hanoi"),
    ("What is the capital of Indonesia?", "Jakarta"),
    ("What is the capital of Philippines?", "Manila"),
    ("What is the capital of South Korea?", "Seoul"),
    ("What is the capital of Nigeria?", "Abuja"),
    ("What is the capital of Morocco?", "Rabat"),
    ("What is the capital of South Africa?", "Pretoria"),
    ("What is the capital of New Zealand?", "Wellington"),
    ("What is the chemical symbol for copper?", "Cu"),
    ("What is the chemical symbol for tin?", "Sn"),
    ("What is the chemical symbol for zinc?", "Zn"),
    ("What is the chemical symbol for tungsten?", "W"),
    ("What is the chemical symbol for aluminum?", "Al"),
    ("What is the chemical symbol for silicon?", "Si"),
    ("What is the chemical symbol for sulfur?", "S"),
    ("What is the chemical symbol for chlorine?", "Cl"),
    ("What is the chemical symbol for calcium?", "Ca"),
    ("What is the chemical symbol for magnesium?", "Mg"),
    ("What is the chemical symbol for helium?", "He"),
    ("What is the chemical symbol for neon?", "Ne"),
    ("What is the chemical symbol for platinum?", "Pt"),
    ("What is the chemical symbol for nickel?", "Ni"),
    ("What is the chemical symbol for uranium?", "U"),
    ("Who wrote Don Quixote?", "Miguel de Cervantes"),
    ("Who wrote Crime and Punishment?", "Fyodor Dostoevsky"),
    ("Who wrote War and Peace?", "Leo Tolstoy"),
    ("Who wrote The Great Gatsby?", "F. Scott Fitzgerald"),
    ("Who wrote Dracula?", "Bram Stoker"),
    ("Who wrote Frankenstein?", "Mary Shelley"),
    ("Who wrote The Divine Comedy?", "Dante Alighieri"),
    ("Who wrote To Kill a Mockingbird?", "Harper Lee"),
    ("Who wrote Brave New World?", "Aldous Huxley"),
    ("Who wrote The Catcher in the Rye?", "J. D. Salinger"),
    ("Who wrote Hamlet?", "William Shakespeare"),
    ("Who wrote Jane Eyre?", "Charlotte Bronte"),
    ("Who wrote Wuthering Heights?", "Emily Bronte"),
    ("Who composed the Ninth Symphony?", "Ludwig van Beethoven"),
    ("Who composed The Four Seasons?", "Antonio Vivaldi"),
    ("Who composed Swan Lake?", "Pyotr Ilyich Tchaikovsky"),
    ("Who painted Guernica?", "Pablo Picasso"),
    ("Who painted The Scream?", "Edvard Munch"),
    ("Who painted Water Lilies?", "Claude Monet"),
    ("Who invented the printing press in Europe?", "Johannes Gutenberg"),
    ("Who invented the light bulb?", "Thomas Edison"),
    ("Who formulated the laws of motion?", "Isaac Newton"),
    ("Who proposed the theory of evolution by natural selection?", "Charles Darwin"),
    ("Who discovered radium?", "Marie Curie"),
    ("Who discovered the circulation of blood?", "William Harvey"),
    ("In what year did the French Revolution begin?", "1789"),
    ("In what year did World War I begin?", "1914"),
    ("In what year did World War I end?", "1918"),
    ("In what year did the Roman Empire fall in the West?", "476"),
    ("In what year did Christopher Columbus reach the Americas?", "1492"),
    ("In what year did the Russian Revolution occur?", "1917"),
    ("In what year did the American Civil War end?", "1865"),
    ("In what year did India gain independence?", "1947"),
    ("What is the longest river in Africa?", "Nile"),
    ("What is the largest lake in Africa?", "Lake Victoria"),
    ("What is the smallest planet in our solar system?", "Mercury"),
    ("What planet has the most prominent ring system?", "Saturn"),
    ("What is the largest island in the world?", "Greenland"),
    ("What is the deepest ocean trench on Earth?", "Mariana Trench"),
    ("What mountain range separates Europe and Asia?", "Ural Mountains"),
    ("What currency is used in India?", "rupee"),
    ("What currency is used in Mexico?", "peso"),
    ("What currency is used in Switzerland?", "Swiss franc"),
)


def _norm_q(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", s.lower()).strip()


def _verify_disjoint_memory_calib() -> None:
    eval_qs = {_norm_q(q) for q, _ in _CLOSED_BOOK_FACTS}
    eval_qs |= {_norm_q(q) for _, q, _, _ in _COUNTERFACTUAL_TASKS}
    calib_qs = {_norm_q(q) for q, _ in _MEMORY_CALIB_FACTS}
    overlap = eval_qs & calib_qs
    if overlap:
        raise AssertionError(f"Memory calib overlaps eval questions: {sorted(overlap)}")


def _tokenize_to_seq(tokenizer: Any, text: str, max_len: int) -> torch.Tensor | None:
    ids = tokenizer(text, add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
    if len(ids) < 6:
        return None
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


def _build_memory_calib_batches(tokenizer: Any, max_len: int = 128) -> list[torch.Tensor]:
    _verify_disjoint_memory_calib()
    batches: list[torch.Tensor] = []
    for q, a in _MEMORY_CALIB_FACTS:
        text = f"Question: {q}\nAnswer concisely: {a}"
        seq = _tokenize_to_seq(tokenizer, text, max_len)
        if seq is not None:
            batches.append(seq)
    return batches


def _build_reasoning_calib_batches(
    *,
    tokenizer: Any,
    shard_dir: Path,
    hf_cache_dir: Path | None,
    calib_batches: int,
    calib_seq_len: int,
    seed: int,
) -> list[torch.Tensor]:
    rng_np = np.random.default_rng(seed)
    rng_py = random.Random(seed)
    train_ds = PackedShardDataset(shard_dir, split="train", vocab_size=151936)

    if hf_cache_dir is None:
        return [
            train_ds.sample_sequences(1, calib_seq_len, rng_np) for _ in range(calib_batches)
        ]

    n_squad = round(calib_batches * 0.40)
    n_proc = round(calib_batches * 0.30)
    n_prose = max(1, calib_batches - n_squad - n_proc)

    batches: list[torch.Tensor] = []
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

    for _ in range(n_prose):
        batches.append(train_ds.sample_sequences(1, calib_seq_len, rng_np))

    rng_py.shuffle(batches)
    return batches[:calib_batches]


def _ratio(num: float, den: float) -> float | None:
    if den <= 1e-9:
        return None
    return round(num / den, 4)


def _print_anatomy_summary(selection: dict[str, Any]) -> None:
    q = selection["quartiles"]
    ov = selection["overlap_stats"]
    print(
        f"\n### Qwen3-1.7B Contrastive Anatomy (overlap={ov['overlap_count']}, "
        f"raw top-2% MLP Jaccard={ov['raw_top2pct_mlp_jaccard']:.4f}, "
        f"head Jaccard={ov['raw_top2pct_head_jaccard']:.4f})",
        flush=True,
    )
    print("| Circuit | Q1 (0–25%) | Q2 (25–50%) | Q3 (50–75%) | Q4 (75–100%) |", flush=True)
    print("| :--- | :---: | :---: | :---: | :---: |", flush=True)
    for k in ("mem_mlp", "reas_mlp", "reas_heads", "mem_combined", "reas_combined"):
        d = q[k]
        print(
            f"| `{k}` | `{d['Q1']:.1f}%` | `{d['Q2']:.1f}%` | `{d['Q3']:.1f}%` | `{d['Q4']:.1f}%` |",
            flush=True,
        )


def _print_gate8a_table(base_eval: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    print("\n### Gate 8A — Zero-Training Contrastive Circuit Dialing", flush=True)
    print(
        "| Config | `mem_pct` / `mem_scale` | `reas_scale` | SQuAD F1 (vs base) | Probes (vs base) | Pert. Logic | CB Fact | CB Math | CF Faith. | `val_ce` |",
        flush=True,
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |", flush=True)
    print(
        f"| `base` | `—` | `—` | `{base_eval['squad_f1']:.4f}` (`100.0%`) | "
        f"`{base_eval['probe_mean']:.4f}` (`100.0%`) | `{base_eval['perturbed_logic_mean']:.4f}` | "
        f"`{base_eval['closed_book_fact_acc']:.4f}` | `{base_eval['closed_book_math_acc']:.4f}` | "
        f"`{base_eval['counterfactual_acc']:.4f}` | `{base_eval['val_ce']:.4f}` |",
        flush=True,
    )
    for r in rows:
        ev = r["eval"]
        print(
            f"| `{r['name']}` | `{r['pct_mem_mlp']*100:.1f}% / {r['mem_scale']:+.2f}` | "
            f"`{r['reas_scale']:+.2f}` | `{ev['squad_f1']:.4f}` (`{100*(r['ret']['squad_f1'] or 0):.1f}%`) | "
            f"`{ev['probe_mean']:.4f}` (`{100*(r['ret']['probe_mean'] or 0):.1f}%`) | "
            f"`{ev['perturbed_logic_mean']:.4f}` | `{ev['closed_book_fact_acc']:.4f}` | "
            f"`{ev['closed_book_math_acc']:.4f}` | `{ev['counterfactual_acc']:.4f}` | `{ev['val_ce']:.4f}` |",
            flush=True,
        )


def _print_gate8b_table(base_eval: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    print("\n### Gate 8B — Zero-Healing Asymmetric Contrastive K-FAC SVD (~0.50× MLP)", flush=True)
    print(
        "| Arm | Avg MLP | Non-Emb | SQuAD F1 (vs base) | Probes (vs base) | Pert. Logic | CB Fact | CB Math | CF Faith. | `val_ce` |",
        flush=True,
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |", flush=True)
    print(
        f"| `base` | `1.00×` | `{base_eval['non_emb_params']/1e6:.1f}M` | "
        f"`{base_eval['squad_f1']:.4f}` (`100.0%`) | `{base_eval['probe_mean']:.4f}` (`100.0%`) | "
        f"`{base_eval['perturbed_logic_mean']:.4f}` | `{base_eval['closed_book_fact_acc']:.4f}` | "
        f"`{base_eval['closed_book_math_acc']:.4f}` | `{base_eval['counterfactual_acc']:.4f}` | "
        f"`{base_eval['val_ce']:.4f}` |",
        flush=True,
    )
    for r in rows:
        ev = r["eval"]
        rep = r["compression"]
        print(
            f"| `{r['name']}` | `{rep['actual_mlp_param_ratio']:.3f}×` | `{rep['non_emb_params']/1e6:.1f}M` | "
            f"`{ev['squad_f1']:.4f}` (`{100*(r['ret']['squad_f1'] or 0):.1f}%`) | "
            f"`{ev['probe_mean']:.4f}` (`{100*(r['ret']['probe_mean'] or 0):.1f}%`) | "
            f"`{ev['perturbed_logic_mean']:.4f}` | `{ev['closed_book_fact_acc']:.4f}` | "
            f"`{ev['closed_book_math_acc']:.4f}` | `{ev['counterfactual_acc']:.4f}` | `{ev['val_ce']:.4f}` |",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--shard-dir", type=Path, default=Path("data/epoch4_english_qwen"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/epoch8_gates_1.7b"))
    parser.add_argument("--calib-batches", type=int, default=128)
    parser.add_argument("--calib-seq-len", type=int, default=384)
    parser.add_argument("--rel-damping", type=float, default=1e-3)
    parser.add_argument("--lambda-prot", type=float, default=1.0)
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

    t0 = time.time()
    print(f"=== Epoch 8 Gates 8A & 8B: {args.model} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    model = Qwen3ForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.eval()
    total_params, non_emb_params = count_qwen3_params(model)
    num_layers = int(model.config.num_hidden_layers)
    print(
        f"Loaded {args.model}: {num_layers}L, total={total_params/1e6:.1f}M, non_emb={non_emb_params/1e6:.1f}M",
        flush=True,
    )

    # 1. Baseline eval
    print("\n=== [1/4] Baseline Evaluation ===", flush=True)
    base_eval = evaluate_spectral_model(
        model,
        tokenizer,
        args.shard_dir,
        hf_cache_dir=hf_cache_dir,
        squad_tasks=args.squad_tasks,
        probes_per_axis=args.probes_per_axis,
        val_batches=args.val_batches,
        device=device,
    )
    base_eval["total_params"] = total_params
    base_eval["non_emb_params"] = non_emb_params
    print(json.dumps(base_eval, indent=2), flush=True)

    # 2. Contrastive importance collection & Gate 8A sweep
    print("\n=== [2/4] Gate 8A: Contrastive Circuit Mapping & Dialing ===", flush=True)
    mem_batches = _build_memory_calib_batches(tokenizer, max_len=128)
    reas_batches = _build_reasoning_calib_batches(
        tokenizer=tokenizer,
        shard_dir=args.shard_dir,
        hf_cache_dir=hf_cache_dir,
        calib_batches=args.calib_batches,
        calib_seq_len=args.calib_seq_len,
        seed=args.seed,
    )
    print(
        f"Collecting circuit importance: {len(mem_batches)} mem seqs, {len(reas_batches)} reas seqs",
        flush=True,
    )
    t_imp = time.time()
    mem_imp = collect_circuit_importance(model, mem_batches, device=device)
    reas_imp = collect_circuit_importance(model, reas_batches, device=device)
    print(
        f"Importance collected in {time.time() - t_imp:.1f}s "
        f"(mem_toks={mem_imp.n_tokens:,}, reas_toks={reas_imp.n_tokens:,})",
        flush=True,
    )

    sel_25 = rank_contrastive_circuits(
        mem_imp,
        reas_imp,
        pct_mem_mlp=0.025,
        pct_mem_heads=0.0,
        pct_reas_mlp=0.015,
        pct_reas_heads=0.025,
        lambda_prot=args.lambda_prot,
    )
    sel_50 = rank_contrastive_circuits(
        mem_imp,
        reas_imp,
        pct_mem_mlp=0.050,
        pct_mem_heads=0.0,
        pct_reas_mlp=0.015,
        pct_reas_heads=0.025,
        lambda_prot=args.lambda_prot,
    )
    _print_anatomy_summary(sel_25)

    dial_snap = snapshot_dial_weights(model)
    dial_configs = [
        ("mem2.5_reas0", sel_25, 0.025, 1.0, 0.0),
        ("mem5.0_reas0", sel_50, 0.050, 1.0, 0.0),
        ("mem2.5_reas-0.15", sel_25, 0.025, 1.0, -0.15),
        ("mem2.5_reas-0.25", sel_25, 0.025, 1.0, -0.25),
        ("mem0_reas-0.20", sel_25, 0.025, 0.0, -0.20),
    ]
    gate8a_rows: list[dict[str, Any]] = []
    for name, sel, pct_mem, mem_scale, reas_scale in dial_configs:
        print(f"\n--- Gate 8A: {name} ---", flush=True)
        d_info = apply_circuit_dial(
            model, sel, mem_scale=mem_scale, reas_scale=reas_scale, base_snapshot=dial_snap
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
            "name": name,
            "pct_mem_mlp": pct_mem,
            "mem_scale": mem_scale,
            "reas_scale": reas_scale,
            "dial_info": d_info,
            "eval": ev,
            "ret": {
                "squad_f1": _ratio(ev["squad_f1"], base_eval["squad_f1"]),
                "probe_mean": _ratio(ev["probe_mean"], base_eval["probe_mean"]),
            },
        }
        gate8a_rows.append(row)
        print(
            f"  SQuAD F1={ev['squad_f1']:.4f}, Probes={ev['probe_mean']:.4f}, "
            f"Pert={ev['perturbed_logic_mean']:.4f}, CB_Fact={ev['closed_book_fact_acc']:.4f}, "
            f"val_ce={ev['val_ce']:.4f}",
            flush=True,
        )
    restore_dial_weights(model, dial_snap)
    _print_gate8a_table(base_eval, gate8a_rows)

    # Pick best Gate 8A config with mem_scale > 0 (drops CB Fact while keeping val_ce <= base + 0.15)
    mem_cands = [
        r for r in gate8a_rows if r["mem_scale"] > 0 and r["eval"]["val_ce"] <= base_eval["val_ce"] + 0.15
    ]
    if not mem_cands:
        mem_cands = [r for r in gate8a_rows if r["mem_scale"] > 0]
    best_8a = max(
        mem_cands,
        key=lambda r: (
            r["eval"]["squad_f1"] + r["eval"]["probe_mean"] - 0.5 * r["eval"]["closed_book_fact_acc"]
        ),
    )
    print(f"\nSelected Gate 8A winner for Arm 8B-2: {best_8a['name']}", flush=True)

    # 3. Collect K-FAC factors on unedited model using balanced reasoning calib
    print("\n=== [3/4] Collecting K-FAC Factors for Gate 8B ===", flush=True)
    t_kf = time.time()
    factors = collect_mlp_kfac(model, reas_batches, device=device)
    eigs = {
        k: compute_kfac_eigendecomp(v, rel_damping=args.rel_damping, device=device)
        for k, v in factors.items()
    }
    del factors
    print(f"K-FAC eigendecomps ready in {time.time() - t_kf:.1f}s", flush=True)

    # 4. Gate 8B: iso-parameter ~0.50x K-FAC SVD comparison
    print("\n=== [4/4] Gate 8B: Asymmetric Contrastive K-FAC SVD ===", flush=True)
    bookend_ratios = build_asymmetric_mlp_ratios(num_layers, mode="bookend_strip")
    anatomy_ratios = build_asymmetric_mlp_ratios(
        num_layers, mode="anatomy_guided", anatomy=sel_25["layer_anatomy"], target_mean=0.50
    )
    print(f"bookend_strip ratios (mean={sum(bookend_ratios)/len(bookend_ratios):.3f}): {bookend_ratios}", flush=True)
    print(f"anatomy_guided ratios (mean={sum(anatomy_ratios)/len(anatomy_ratios):.3f}): {anatomy_ratios}", flush=True)

    best_sel = sel_50 if best_8a["pct_mem_mlp"] >= 0.05 else sel_25

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    arm_specs: list[tuple[str, list[float] | None, bool]] = [
        ("8B-0_uniform_0.50", None, False),
        ("8B-1_bookend_asym", bookend_ratios, False),
        ("8B-2_dial_plus_bookend", bookend_ratios, True),
        ("8B-3_anatomy_guided", anatomy_ratios, False),
    ]
    gate8b_rows: list[dict[str, Any]] = []
    win_dir = args.output_dir / "winning_core"
    best_score = -1e9
    best_arm_name = ""

    for name, per_layer, apply_dial in arm_specs:
        print(f"\n--- Gate 8B: {name} ---", flush=True)
        m = Qwen3ForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
        m.eval()
        if apply_dial:
            apply_circuit_dial(
                m,
                best_sel,
                mem_scale=best_8a["mem_scale"],
                reas_scale=best_8a["reas_scale"],
            )
        comp_info = apply_low_rank_compression(
            m,
            mlp_param_ratio=0.50,
            per_layer_ratios=per_layer,
            method="kfac_svd",
            eigendecomps=eigs,
            device=device,
        )
        ev = evaluate_spectral_model(
            m,
            tokenizer,
            args.shard_dir,
            hf_cache_dir=hf_cache_dir,
            squad_tasks=args.squad_tasks,
            probes_per_axis=args.probes_per_axis,
            val_batches=args.val_batches,
            device=device,
        )
        row = {
            "name": name,
            "applied_dial": best_8a["name"] if apply_dial else None,
            "compression": comp_info,
            "eval": ev,
            "ret": {
                "squad_f1": _ratio(ev["squad_f1"], base_eval["squad_f1"]),
                "probe_mean": _ratio(ev["probe_mean"], base_eval["probe_mean"]),
            },
        }
        gate8b_rows.append(row)
        print(
            f"  MLP={comp_info['actual_mlp_param_ratio']:.3f}x, Non-Emb={comp_info['non_emb_params']/1e6:.1f}M, "
            f"SQuAD F1={ev['squad_f1']:.4f}, Probes={ev['probe_mean']:.4f}, "
            f"Pert={ev['perturbed_logic_mean']:.4f}, CB_Fact={ev['closed_book_fact_acc']:.4f}, "
            f"CF={ev['counterfactual_acc']:.4f}, val_ce={ev['val_ce']:.4f}",
            flush=True,
        )

        # Save winning core among asymmetric arms (or best overall)
        score = ev["squad_f1"] + ev["probe_mean"] + 0.3 * ev["perturbed_logic_mean"] - 0.1 * ev["val_ce"]
        if ev["closed_book_fact_acc"] <= 0.25 and ev["counterfactual_acc"] >= 0.95 and score > best_score:
            best_score = score
            best_arm_name = name
            win_dir.mkdir(parents=True, exist_ok=True)
            torch.save(m.state_dict(), win_dir / "student_state_dict.pt")
            meta = {
                "arm": name,
                "model": args.model,
                "applied_dial": best_8a["name"] if apply_dial else None,
                "mlp_param_ratio": 0.50,
                "per_layer_mlp_ratios": per_layer,
                "compression": comp_info,
                "eval": ev,
            }
            (win_dir / "compression_meta.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )

        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _print_gate8b_table(base_eval, gate8b_rows)
    print(f"\nWinning Gate 8B arm saved to {win_dir}: {best_arm_name}", flush=True)

    summary = {
        "model": args.model,
        "elapsed_sec": round(time.time() - t0, 1),
        "base_eval": base_eval,
        "anatomy_2_5pct": {
            "overlap_stats": sel_25["overlap_stats"],
            "quartiles": sel_25["quartiles"],
            "layer_anatomy": sel_25["layer_anatomy"],
        },
        "gate8a": gate8a_rows,
        "gate8a_winner": best_8a["name"],
        "bookend_ratios": bookend_ratios,
        "anatomy_ratios": anatomy_ratios,
        "gate8b": gate8b_rows,
        "gate8b_winner": best_arm_name,
    }
    out_path = args.output_dir / "epoch8_gates_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary to {out_path} ({summary['elapsed_sec']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
