#!/usr/bin/env python3
"""End-to-end Epoch 4 Gate 1 runner: baseline -> prune -> step-0 eval -> heal -> final eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from pyrenoia.config import load_local_paths
from pyrenoia.train.data import PackedShardDataset
from pyrenoia.transplant import (
    HealConfig,
    compute_layer_and_mlp_importance,
    compute_pca_and_width_importance,
    evaluate_english_gate1,
    heal_transplanted_model,
    prune_qwen3_model,
    prune_qwen3_width_pca,
)


def _ratio(num: float, den: float) -> float | None:
    if den <= 1e-9:
        return None
    return round(num / den, 4)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--shard-dir", type=Path, default=Path("data/epoch4_english_qwen"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/epoch4_gate1"))
    parser.add_argument("--prune-mode", choices=["depth_mlp", "width_pca"], default="depth_mlp")
    parser.add_argument("--target-layers", type=int, default=10)
    parser.add_argument("--target-hidden", type=int, default=512)
    parser.add_argument("--target-q-heads", type=int, default=8)
    parser.add_argument("--target-kv-heads", type=int, default=4)
    parser.add_argument("--target-intermediate", type=int, default=1536)
    parser.add_argument("--hid-loss-mode", choices=["cosine", "gram"], default="cosine")
    parser.add_argument("--calib-batches", type=int, default=64)
    parser.add_argument("--calib-seq-len", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=32)
    parser.add_argument("--total-steps", type=int, default=4500)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--cooldown-steps", type=int, default=900)
    parser.add_argument("--peak-lr", type=float, default=2e-4)
    parser.add_argument("--alpha-kl", type=float, default=0.5)
    parser.add_argument("--lambda-hid", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--squad-tasks", type=int, default=50)
    parser.add_argument("--probes-per-axis", type=int, default=12)
    parser.add_argument("--val-batches", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    local_paths = load_local_paths()
    hf_cache_dir = local_paths.hf_cache_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pruned_dir = out_dir / "pruned_step0"
    heal_dir = out_dir / "healed"

    # 1. Baseline evaluation: unpruned teacher
    print("\n=== [1/5] Baseline Eval: Unpruned Teacher ===", flush=True)
    baseline_eval = evaluate_english_gate1(
        args.teacher_model,
        args.shard_dir,
        hf_cache_dir=hf_cache_dir,
        tokenizer_path=args.teacher_model,
        squad_tasks=args.squad_tasks,
        probes_per_axis=args.probes_per_axis,
        val_batches=args.val_batches,
        val_seq_len=args.seq_len,
        device=device,
    )
    print(json.dumps({k: v for k, v in baseline_eval.items() if k != "continuations"}, indent=2), flush=True)

    # 2. Calibrate & prune
    print("\n=== [2/5] Calibrating & Pruning ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model)
    teacher_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = Qwen3ForCausalLM.from_pretrained(args.teacher_model, torch_dtype=teacher_dtype).to(device)

    train_ds = PackedShardDataset(args.shard_dir, split="train", vocab_size=151936)
    rng = np.random.default_rng(args.seed)
    calib_batches = [
        train_ds.sample_sequences(1, args.calib_seq_len, rng)[:, :-1]
        for _ in range(args.calib_batches)
    ]
    if args.prune_mode == "depth_mlp":
        layer_scores, mlp_scores = compute_layer_and_mlp_importance(model, calib_batches, device)
        pruned_model, prune_report = prune_qwen3_model(
            model,
            target_layers=args.target_layers,
            target_intermediate=args.target_intermediate,
            layer_scores=layer_scores,
            mlp_scores=mlp_scores,
            keep_first_last=True,
        )
    else:
        pca_basis, kv_group_scores, mlp_scores = compute_pca_and_width_importance(
            model, calib_batches, device
        )
        pruned_model, prune_report = prune_qwen3_width_pca(
            model,
            target_hidden=args.target_hidden,
            target_intermediate=args.target_intermediate,
            target_q_heads=args.target_q_heads,
            target_kv_heads=args.target_kv_heads,
            pca_basis=pca_basis,
            kv_group_scores=kv_group_scores,
            mlp_scores=mlp_scores,
        )
    pruned_dir.mkdir(parents=True, exist_ok=True)
    pruned_model.save_pretrained(pruned_dir)
    tokenizer.save_pretrained(pruned_dir)
    (out_dir / "prune_report.json").write_text(json.dumps(prune_report, indent=2), encoding="utf-8")
    print(json.dumps(prune_report, indent=2), flush=True)

    del model, pruned_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Raw pruned step-0 evaluation
    print("\n=== [3/5] Step-0 Eval: Raw Pruned Model ===", flush=True)
    step0_eval = evaluate_english_gate1(
        pruned_dir,
        args.shard_dir,
        hf_cache_dir=hf_cache_dir,
        tokenizer_path=args.teacher_model,
        squad_tasks=args.squad_tasks,
        probes_per_axis=args.probes_per_axis,
        val_batches=args.val_batches,
        val_seq_len=args.seq_len,
        device=device,
    )
    print(json.dumps({k: v for k, v in step0_eval.items() if k != "continuations"}, indent=2), flush=True)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Healing run
    print("\n=== [4/5] Healing with CE + Top-K KL + Latent Cosine ===", flush=True)
    heal_cfg = HealConfig(
        teacher_model=args.teacher_model,
        student_dir=str(pruned_dir),
        shard_dir=str(args.shard_dir),
        output_dir=str(heal_dir),
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        peak_lr=args.peak_lr,
        warmup_steps=args.warmup_steps,
        total_steps=args.total_steps,
        cooldown_steps=args.cooldown_steps,
        alpha_kl=args.alpha_kl,
        lambda_hid=args.lambda_hid,
        hid_loss_mode=args.hid_loss_mode,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    heal_summary = heal_transplanted_model(heal_cfg, device=device)
    print(json.dumps(heal_summary, indent=2), flush=True)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Final healed evaluation
    best_dir = Path(heal_summary["best_dir"])
    eval_target = best_dir if best_dir.is_dir() else Path(heal_summary["latest_dir"])
    print(f"\n=== [5/5] Final Eval: Healed Model ({eval_target}) ===", flush=True)
    healed_eval = evaluate_english_gate1(
        eval_target,
        args.shard_dir,
        hf_cache_dir=hf_cache_dir,
        tokenizer_path=args.teacher_model,
        squad_tasks=args.squad_tasks,
        probes_per_axis=args.probes_per_axis,
        val_batches=args.val_batches,
        val_seq_len=args.seq_len,
        device=device,
    )
    print(json.dumps({k: v for k, v in healed_eval.items() if k != "continuations"}, indent=2), flush=True)

    # Gate 1 pass check
    val_ce_delta = round(healed_eval["val_ce"] - baseline_eval["val_ce"], 5)
    squad_f1_ret = _ratio(healed_eval["squad_f1"], baseline_eval["squad_f1"])
    probe_ret = _ratio(healed_eval["probe_mean"], baseline_eval["probe_mean"])
    gate1_passed = bool(
        (squad_f1_ret is not None and squad_f1_ret >= 0.70)
        and (probe_ret is not None and probe_ret >= 0.70)
        and (val_ce_delta <= 0.45)
    )

    summary: dict[str, Any] = {
        "prune_report": prune_report,
        "heal_summary": heal_summary,
        "baseline_unpruned": baseline_eval,
        "pruned_step0": step0_eval,
        "healed": healed_eval,
        "retention": {
            "val_ce_delta": val_ce_delta,
            "squad_f1_ratio": squad_f1_ret,
            "probe_mean_ratio": probe_ret,
            "gate1_passed": gate1_passed,
        },
    }
    summary_path = out_dir / "gate1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[gate1] Saved summary to {summary_path}", flush=True)
    print(f"[gate1] Retention: {json.dumps(summary['retention'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
