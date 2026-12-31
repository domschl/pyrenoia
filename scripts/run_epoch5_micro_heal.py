#!/usr/bin/env python3
"""Epoch 5 Gate 5B-MH: A/B micro-healing (unpruned teacher vs. Gate 5A spectral teacher)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

# Allow running directly as scripts/run_epoch5_micro_heal.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_epoch5_spectral import _build_calib_batches, _ratio

from pyrenoia.config import load_local_paths
from pyrenoia.transplant import (
    MicroHealConfig,
    apply_kfac_spectral_filter,
    apply_low_rank_compression,
    build_asymmetric_mlp_ratios,
    build_packed_reasoning_pool,
    collect_mlp_kfac,
    compute_kfac_eigendecomp,
    count_qwen3_params,
    evaluate_spectral_model,
    micro_heal_model,
    micro_heal_model_from_cache,
    precompute_teacher_topk,
)


def _resolve_per_layer_ratios(raw: str, num_layers: int) -> list[float] | None:
    s = raw.strip()
    if not s:
        return None
    if s == "bookend_strip":
        return build_asymmetric_mlp_ratios(num_layers, mode="bookend_strip")
    p = Path(s)
    data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(s)
    if isinstance(data, dict) and "per_layer_mlp_ratios" in data:
        data = data["per_layer_mlp_ratios"]
    if isinstance(data, list):
        if len(data) != num_layers:
            raise ValueError(f"Expected {num_layers} per-layer ratios, got {len(data)}")
        return [float(x) for x in data]
    raise ValueError(f"Unsupported --per-layer-mlp-ratios value: {raw!r}")


def _print_comparison_table(
    baseline: dict[str, Any],
    arms: list[dict[str, Any]],
) -> None:
    print("\n### Gate 5B-MH — Micro-Healing A/B Comparison (`kfac_svd`)", flush=True)
    print(
        "| Arm | Non-Emb | SQuAD F1 (vs base) | Probes (vs base) | Pert. Logic | CB Fact | CB Math | CF Faith. | val_ce |",
        flush=True,
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |", flush=True)
    print(
        f"| `base` (unpruned) | `{baseline['non_emb_params']/1e6:.1f}M` | "
        f"`{baseline['squad_f1']:.4f}` (`100.0%`) | `{baseline['probe_mean']:.4f}` (`100.0%`) | "
        f"`{baseline['perturbed_logic_mean']:.4f}` | `{baseline['closed_book_fact_acc']:.4f}` | "
        f"`{baseline['closed_book_math_acc']:.4f}` | `{baseline['counterfactual_acc']:.4f}` | "
        f"`{baseline['val_ce']:.4f}` |",
        flush=True,
    )
    for arm in arms:
        ev = arm["eval"]
        sq = arm["retention_vs_base"]["squad_f1"]
        pr = arm["retention_vs_base"]["probe_mean"]
        sq_s = f"{100 * sq:.1f}%" if sq is not None else "—"
        pr_s = f"{100 * pr:.1f}%" if pr is not None else "—"
        print(
            f"| `{arm['name']}` | `{arm['non_emb_params']/1e6:.1f}M` | "
            f"`{ev['squad_f1']:.4f}` (`{sq_s}`) | `{ev['probe_mean']:.4f}` (`{pr_s}`) | "
            f"`{ev['perturbed_logic_mean']:.4f}` | `{ev['closed_book_fact_acc']:.4f}` | "
            f"`{ev['closed_book_math_acc']:.4f}` | `{ev['counterfactual_acc']:.4f}` | "
            f"`{ev['val_ce']:.4f}` |",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--shard-dir", type=Path, default=Path("data/epoch4_english_qwen"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/epoch5_micro_heal_0.6b"))
    parser.add_argument("--mlp-param-ratio", type=float, default=0.50)
    parser.add_argument(
        "--per-layer-mlp-ratios",
        type=str,
        default="",
        help="Optional 'bookend_strip', JSON list, or path to JSON containing per_layer_mlp_ratios.",
    )
    parser.add_argument(
        "--arms",
        type=str,
        default="unpruned_teacher,spectral_teacher",
        help="Comma-separated subset of unpruned_teacher,spectral_teacher.",
    )
    parser.add_argument("--teacher-rho", type=float, default=0.50)
    parser.add_argument("--calib-batches", type=int, default=128)
    parser.add_argument("--calib-seq-len", type=int, default=384)
    parser.add_argument("--rel-damping", type=float, default=1e-3)
    parser.add_argument("--total-steps", type=int, default=500)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--peak-lr", type=float, default=1e-4)
    parser.add_argument("--alpha-kl", type=float, default=0.7)
    parser.add_argument("--lambda-hid", type=float, default=0.2)
    parser.add_argument("--offline-teacher-cache", action="store_true")
    parser.add_argument("--freeze-embeddings", action="store_true")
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
    print(
        f"=== Epoch 5 Gate 5B-MH: {args.model} | ratio={args.mlp_param_ratio:.2f} "
        f"| teacher_rho={args.teacher_rho:.2f} | steps={args.total_steps} ===",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # 1. Load base model, baseline eval, and K-FAC eigendecompositions
    print("\n=== [1/4] Baseline Eval & K-FAC Collection ===", flush=True)
    base_model = Qwen3ForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    base_model.eval()
    num_layers = int(base_model.config.num_hidden_layers)
    per_layer_ratios = _resolve_per_layer_ratios(args.per_layer_mlp_ratios, num_layers)
    if per_layer_ratios is not None:
        print(
            f"Using per-layer MLP ratios (mean={sum(per_layer_ratios)/len(per_layer_ratios):.3f}): "
            f"{per_layer_ratios}",
            flush=True,
        )
    selected_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    valid_arms = {"unpruned_teacher", "spectral_teacher"}
    for a in selected_arms:
        if a not in valid_arms:
            raise ValueError(f"Unknown arm {a!r}; expected subset of {sorted(valid_arms)}")
    total_p, non_emb_p = count_qwen3_params(base_model)
    baseline_eval = evaluate_spectral_model(
        base_model,
        tokenizer,
        args.shard_dir,
        hf_cache_dir=hf_cache_dir,
        squad_tasks=args.squad_tasks,
        probes_per_axis=args.probes_per_axis,
        val_batches=args.val_batches,
        device=device,
    )
    baseline_eval["total_params"] = total_p
    baseline_eval["non_emb_params"] = non_emb_p

    calib_batches = _build_calib_batches(
        tokenizer=tokenizer,
        shard_dir=args.shard_dir,
        hf_cache_dir=hf_cache_dir,
        calib_mode="balanced",
        calib_batches=args.calib_batches,
        calib_seq_len=args.calib_seq_len,
        seed=args.seed,
    )
    factors = collect_mlp_kfac(base_model, calib_batches, device)
    eigendecomps = {
        k: compute_kfac_eigendecomp(v, rel_damping=args.rel_damping, device=device)
        for k, v in factors.items()
    }
    del base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Build shared reasoning-anchored packed pool (50% QA / 25% procedural / 25% prose)
    print("\n=== [2/4] Building Packed Reasoning Micro-Heal Pool ===", flush=True)
    n_seqs = args.total_steps * args.grad_accum_steps + 256
    train_pool = build_packed_reasoning_pool(
        tokenizer=tokenizer,
        shard_dir=args.shard_dir,
        hf_cache_dir=hf_cache_dir,
        seq_len=args.seq_len,
        n_sequences=n_seqs,
        seed=args.seed,
    )
    print(f"Pool ready: {tuple(train_pool.shape)} ({train_pool.numel():,} tokens)", flush=True)

    heal_cfg = MicroHealConfig(
        seq_len=args.seq_len,
        micro_batch_size=1,
        grad_accum_steps=args.grad_accum_steps,
        total_steps=args.total_steps,
        warmup_steps=max(10, args.total_steps // 10),
        cooldown_steps=max(20, args.total_steps // 5),
        peak_lr=args.peak_lr,
        alpha_kl=args.alpha_kl,
        lambda_hid=args.lambda_hid,
        freeze_embeddings=args.freeze_embeddings,
        seed=args.seed,
    )

    n_train_seqs = args.total_steps * args.grad_accum_steps
    arms_out: list[dict[str, Any]] = []
    arm_pairs = [
        (name, name == "spectral_teacher") for name in selected_arms
    ]
    for arm_name, use_spectral_teacher in arm_pairs:
        print(f"\n=== [Arm] {arm_name} (spectral={use_spectral_teacher}) ===", flush=True)
        teacher = Qwen3ForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
        teacher.eval()
        if use_spectral_teacher:
            apply_kfac_spectral_filter(
                teacher, eigendecomps, retention=args.teacher_rho, device=device
            )

        teacher_cache = None
        if args.offline_teacher_cache:
            teacher_cache = precompute_teacher_topk(
                teacher,
                train_pool[:n_train_seqs],
                top_k=heal_cfg.top_k,
                temperature=heal_cfg.temperature,
                device=device,
            )
            del teacher
            if device.type == "cuda":
                torch.cuda.empty_cache()

        student = Qwen3ForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
        comp_info = apply_low_rank_compression(
            student,
            mlp_param_ratio=args.mlp_param_ratio,
            per_layer_ratios=per_layer_ratios,
            method="kfac_svd",
            eigendecomps=eigendecomps,
            device=device,
        )
        print(
            f"Compressed student: non_emb={comp_info['non_emb_params']/1e6:.1f}M "
            f"(mlp_ratio={comp_info['actual_mlp_param_ratio']:.2f}×)",
            flush=True,
        )

        if args.offline_teacher_cache and teacher_cache is not None:
            heal_metrics = micro_heal_model_from_cache(
                student, train_pool[:n_train_seqs], teacher_cache, heal_cfg, device
            )
            del teacher_cache
        else:
            heal_metrics = micro_heal_model(student, teacher, train_pool, heal_cfg, device)
            del teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ev = evaluate_spectral_model(
            student,
            tokenizer,
            args.shard_dir,
            hf_cache_dir=hf_cache_dir,
            squad_tasks=args.squad_tasks,
            probes_per_axis=args.probes_per_axis,
            val_batches=args.val_batches,
            device=device,
        )
        arm_dir = args.output_dir / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        torch.save(student.state_dict(), arm_dir / "student_state_dict.pt")
        (arm_dir / "compression_meta.json").write_text(
            json.dumps(
                {
                    "model": args.model,
                    "mlp_param_ratio": args.mlp_param_ratio,
                    "per_layer_mlp_ratios": per_layer_ratios,
                    "compression": comp_info,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        arm_row = {
            "name": arm_name,
            "use_spectral_teacher": use_spectral_teacher,
            "teacher_rho": args.teacher_rho if use_spectral_teacher else 1.0,
            "non_emb_params": comp_info["non_emb_params"],
            "total_params": comp_info["total_params"],
            "compression": comp_info,
            "heal_metrics": heal_metrics,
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
        arms_out.append(arm_row)
        print(json.dumps(arm_row, indent=2), flush=True)
        del student
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _print_comparison_table(baseline_eval, arms_out)
    summary = {
        "model": args.model,
        "mlp_param_ratio": args.mlp_param_ratio,
        "per_layer_mlp_ratios": per_layer_ratios,
        "teacher_rho": args.teacher_rho,
        "heal_config": heal_cfg.to_dict(),
        "baseline": baseline_eval,
        "arms": arms_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    summary_path = args.output_dir / "epoch5_micro_heal_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved micro-heal summary to {summary_path} ({summary['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
