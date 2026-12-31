#!/usr/bin/env python3
"""Epoch 6 Gate 6A: 3-arm frozen pretrained Qwen3.8 Engram graft on Epoch 5 reasoning core."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_epoch5_spectral import _ratio

from pyrenoia.config import load_local_paths
from pyrenoia.curriculum.probes import generate_diagnostic_probes
from pyrenoia.train.data import PackedShardDataset
from pyrenoia.train.wsd import WSDConfig, get_wsd_lr
from pyrenoia.transplant import (
    EngramBridge,
    EngramGraftedQwen3,
    GGUFEngramTable,
    apply_low_rank_compression,
    count_qwen3_params,
    evaluate_spectral_model,
    precompute_teacher_topk,
)
from pyrenoia.transplant.heal import _compute_heal_loss_from_topk
from pyrenoia.transplant.micro_heal import _freeze_student_embeddings, _pack_token_stream


def _build_fluency_pool(
    *,
    tokenizer: Any,
    shard_dir: Path,
    hf_cache_dir: Path | None,
    seq_len: int,
    n_sequences: int,
    seed: int = 42,
) -> torch.Tensor:
    """Build packed ``[N, seq_len]`` pool: 75% English prose, 15% SQuAD QA, 10% procedural."""
    rng_py = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)

    n_squad = round(n_sequences * 0.15) if hf_cache_dir is not None else 0
    n_proc = round(n_sequences * 0.10)
    n_prose = max(1, n_sequences - n_squad - n_proc)

    seqs: list[torch.Tensor] = []

    if n_squad > 0 and hf_cache_dir is not None:
        train_parquet = hf_cache_dir / "rajpurkar/squad_v2/squad_v2/train-00000-of-00001.parquet"
        table = pq.read_table(train_parquet, columns=["context", "question", "answers"])
        qa_texts: list[str] = []
        for ctx, q, ans in zip(
            table["context"].to_pylist(),
            table["question"].to_pylist(),
            table["answers"].to_pylist(),
            strict=True,
        ):
            texts = ans.get("text", []) if isinstance(ans, dict) else []
            if texts:
                qa_texts.append(
                    f"Context: {ctx}\n\n"
                    f"Question: {q}\n"
                    f"Answer concisely using only words from the context:\nAnswer: {texts[0]}"
                )
        rng_py.shuffle(qa_texts)
        seqs.extend(
            _pack_token_stream(
                qa_texts, tokenizer, seq_len=seq_len, max_sequences=n_squad, eos_id=eos_id
            )
        )

    proc_texts: list[str] = []
    probes = generate_diagnostic_probes(n_per_axis=500, seed=1234)
    rng_py.shuffle(probes)
    for probe in probes:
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
        proc_texts.append(f"{cleaned}\nAnswer briefly: {probe.expected_answer}")
    seqs.extend(
        _pack_token_stream(
            proc_texts, tokenizer, seq_len=seq_len, max_sequences=n_proc, eos_id=eos_id
        )
    )

    train_ds = PackedShardDataset(shard_dir, split="train", vocab_size=151936)
    n_prose_fill = max(n_prose, n_sequences - len(seqs))
    prose_arr = train_ds.sample_sequences(n_prose_fill, seq_len, rng_np)
    for i in range(prose_arr.shape[0]):
        seqs.append(prose_arr[i, :seq_len].to(torch.long))

    rng_py.shuffle(seqs)
    return torch.stack(seqs[:n_sequences], dim=0)


def _train_arm(
    *,
    model: Qwen3ForCausalLM,
    bridge: EngramBridge | None,
    train_pool: torch.Tensor,
    teacher_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    train_core: bool,
    train_bridge: bool,
    freeze_embeddings: bool = False,
    total_steps: int,
    grad_accum_steps: int,
    peak_lr: float,
    bridge_lr: float,
    alpha_kl: float,
    lambda_hid: float,
    temperature: float,
    device: torch.device,
    seed: int,
    log_every: int = 100,
) -> dict[str, Any]:
    top_probs_cpu, top_idx_cpu, t_hidden_cpu = teacher_cache

    for p in model.parameters():
        p.requires_grad_(train_core)
    if train_core:
        if freeze_embeddings:
            _freeze_student_embeddings(model)
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.eval()

    param_groups: list[dict[str, Any]] = []
    if train_core:
        decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        nodecay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        param_groups.append({"params": decay, "weight_decay": 0.05, "lr": peak_lr, "base_lr": peak_lr})
        param_groups.append({"params": nodecay, "weight_decay": 0.0, "lr": peak_lr, "base_lr": peak_lr})
    if bridge is not None and train_bridge:
        bridge.train()
        for p in bridge.parameters():
            p.requires_grad_(True)
        b_decay = [p for p in bridge.parameters() if p.ndim >= 2]
        b_nodecay = [p for p in bridge.parameters() if p.ndim < 2]
        param_groups.append({"params": b_decay, "weight_decay": 0.05, "lr": bridge_lr, "base_lr": bridge_lr})
        param_groups.append({"params": b_nodecay, "weight_decay": 0.0, "lr": bridge_lr, "base_lr": bridge_lr})

    trainable_params = [p for pg in param_groups for p in pg["params"]]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(device.type == "cuda"))
    wsd_cfg = WSDConfig(
        total_steps=total_steps,
        warmup_steps=max(20, total_steps // 10),
        cooldown_steps=max(40, total_steps // 5),
        peak_lr=1.0,
        min_lr_ratio=0.05,
    )

    n_pool = int(train_pool.shape[0])
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(n_pool, generator=gen)
    cursor = 0

    def _next_idx() -> torch.Tensor:
        nonlocal order, cursor
        if cursor + 1 > n_pool:
            order = torch.randperm(n_pool, generator=gen)
            cursor = 0
        idx = order[cursor : cursor + 1]
        cursor += 1
        return idx

    use_bf16 = device.type == "cuda"
    t0 = time.time()
    tokens_seen = 0
    first_ce: float | None = None
    last_ce = 0.0
    last_kl = 0.0
    last_hid = 0.0

    for step in range(1, total_steps + 1):
        scale = get_wsd_lr(step, wsd_cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * scale

        optimizer.zero_grad(set_to_none=True)
        s_ce = 0.0
        s_kl = 0.0
        s_hid = 0.0

        for _ in range(grad_accum_steps):
            idx = _next_idx()
            seqs = train_pool[idx].to(device, non_blocking=True)
            x = seqs[:, :-1]
            y = seqs[:, 1:]
            tokens_seen += int(x.numel())

            t_probs = top_probs_cpu[idx].to(device, dtype=torch.float32, non_blocking=True)
            t_idx = top_idx_cpu[idx].to(device, dtype=torch.long, non_blocking=True)
            t_hidden = t_hidden_cpu[idx].to(device, dtype=torch.float32, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(input_ids=x, use_cache=False, output_hidden_states=True)
                loss, ce_v, kl_v, hid_v = _compute_heal_loss_from_topk(
                    out.logits,
                    out.hidden_states[-1],
                    t_probs,
                    t_idx,
                    t_hidden,
                    y,
                    alpha_kl=alpha_kl,
                    lambda_hid=lambda_hid,
                    temperature=temperature,
                    hid_loss_mode="cosine",
                )
            (loss / float(grad_accum_steps)).backward()
            s_ce += ce_v / float(grad_accum_steps)
            s_kl += kl_v / float(grad_accum_steps)
            s_hid += hid_v / float(grad_accum_steps)

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        if first_ce is None:
            first_ce = s_ce
        last_ce, last_kl, last_hid = s_ce, s_kl, s_hid

        if step == 1 or step % log_every == 0 or step == total_steps:
            elapsed = max(1e-6, time.time() - t0)
            g_norm = float(bridge.gamma.detach().float().abs().mean().item()) if bridge is not None else 0.0
            print(
                f"  step {step:4d}/{total_steps} | scale={scale:.2f} | ce={s_ce:.4f} "
                f"| kl={s_kl:.4f} | hid={s_hid:.4f} | |γ|={g_norm:.4f} | {tokens_seen/elapsed:.0f} tok/s",
                flush=True,
            )

    if train_core:
        model.gradient_checkpointing_disable()
    model.eval()
    if bridge is not None:
        bridge.eval()

    elapsed = max(1e-6, time.time() - t0)
    return {
        "steps": total_steps,
        "tokens_seen": tokens_seen,
        "elapsed_sec": round(elapsed, 1),
        "tok_per_s": round(tokens_seen / elapsed, 1),
        "trainable_params": sum(p.numel() for p in trainable_params),
        "first_ce": round(first_ce or 0.0, 5),
        "last_ce": round(last_ce, 5),
        "last_kl": round(last_kl, 5),
        "last_hid": round(last_hid, 5),
        "gamma_mean_abs": round(
            float(bridge.gamma.detach().float().abs().mean().item()) if bridge is not None else 0.0,
            6,
        ),
    }


def _parse_per_layer_ratios(raw: str) -> list[float] | None:
    if not raw.strip():
        return None
    p = Path(raw)
    data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(raw)
    if isinstance(data, dict) and "per_layer_mlp_ratios" in data:
        data = data["per_layer_mlp_ratios"]
    if isinstance(data, list):
        return [float(x) for x in data]
    raise ValueError(f"Expected JSON list or file with per_layer_mlp_ratios, got {type(data)}")


def _load_compressed_core(
    model_name: str,
    checkpoint_path: Path,
    mlp_param_ratio: float,
    dtype: torch.dtype,
    device: torch.device,
    per_layer_ratios: list[float] | None = None,
) -> Qwen3ForCausalLM:
    m = Qwen3ForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    apply_low_rank_compression(
        m,
        mlp_param_ratio=mlp_param_ratio,
        per_layer_ratios=per_layer_ratios,
        method="plain_svd",
        device="cpu",
    )
    sd = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    m.load_state_dict(sd)
    return m.to(device)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/epoch5_micro_heal_0.6b/spectral_teacher/student_state_dict.pt"),
    )
    parser.add_argument("--mlp-param-ratio", type=float, default=0.50)
    parser.add_argument(
        "--per-layer-mlp-ratios",
        type=str,
        default="",
        help="Optional JSON list or path to JSON containing per_layer_mlp_ratios.",
    )
    parser.add_argument("--engram-dir", type=Path, default=None)
    parser.add_argument("--shard-dir", type=Path, default=Path("data/epoch4_english_qwen"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/epoch6_engram_0.6b"))
    parser.add_argument("--insert-layer", type=int, default=1)
    parser.add_argument("--init-bridge", type=Path, default=None)
    parser.add_argument("--warm-start-c", action="store_true")
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--total-steps", type=int, default=1000)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--peak-lr", type=float, default=1e-4)
    parser.add_argument("--bridge-lr", type=float, default=5e-4)
    parser.add_argument("--c-peak-lr", type=float, default=None)
    parser.add_argument("--c-bridge-lr", type=float, default=None)
    parser.add_argument("--alpha-kl", type=float, default=0.7)
    parser.add_argument("--lambda-hid", type=float, default=0.2)
    parser.add_argument("--arms", type=str, default="A,B,C")
    parser.add_argument("--squad-tasks", type=int, default=50)
    parser.add_argument("--probes-per-axis", type=int, default=12)
    parser.add_argument("--val-batches", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    local_paths = load_local_paths()
    hf_cache_dir = local_paths.hf_cache_dir
    if args.engram_dir is None:
        if local_paths.gguf_dir is None:
            raise ValueError("gguf_dir not configured; pass --engram-dir explicitly")
        args.engram_dir = local_paths.gguf_dir / "unsloth/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected_arms = [x.strip().upper() for x in args.arms.split(",") if x.strip()]

    t0 = time.time()
    print(
        f"=== Epoch 6 Gate 6A: {args.model} | ckpt={args.checkpoint} | arms={selected_arms} ===",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # 1. Open frozen CPU-RAM Qwen3.8-Flash-Next Engram table
    print("\n=== [1/4] Mounting Frozen Qwen3.8-Flash-Next Engram Table (CPU mmap) ===", flush=True)
    engram_table = GGUFEngramTable(args.engram_dir, tokenizer)
    print(
        f"Engram ready: rows={engram_table.n_rows:,}, head_dim={engram_table.head_dim}, "
        f"n_heads={engram_table.n_heads}, engram_dim={engram_table.engram_dim}, "
        f"vocab_remap={engram_table.remap_match_count:,}",
        flush=True,
    )

    # 2. Evaluate unpruned base reference + build fluency pool + precompute offline teacher cache
    print("\n=== [2/4] Base Reference & Offline Teacher Top-k Cache ===", flush=True)
    teacher = Qwen3ForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    teacher.eval()
    base_eval = evaluate_spectral_model(
        teacher,
        tokenizer,
        args.shard_dir,
        hf_cache_dir=hf_cache_dir,
        squad_tasks=args.squad_tasks,
        probes_per_axis=args.probes_per_axis,
        val_batches=args.val_batches,
        device=device,
    )
    n_train_seqs = args.total_steps * args.grad_accum_steps
    train_pool = _build_fluency_pool(
        tokenizer=tokenizer,
        shard_dir=args.shard_dir,
        hf_cache_dir=hf_cache_dir,
        seq_len=args.seq_len,
        n_sequences=n_train_seqs,
        seed=args.seed,
    )
    print(f"Fluency pool ready: {tuple(train_pool.shape)} ({train_pool.numel():,} tokens)", flush=True)
    teacher_cache = precompute_teacher_topk(
        teacher, train_pool, top_k=32, temperature=2.0, device=device, batch_size=4
    )
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Step-0 compressed core baseline
    per_layer_ratios = _parse_per_layer_ratios(args.per_layer_mlp_ratios)
    print("\n=== [3/4] Step-0 Compressed Core Eval ===", flush=True)
    step0_model = _load_compressed_core(
        args.model,
        args.checkpoint,
        args.mlp_param_ratio,
        dtype,
        device,
        per_layer_ratios=per_layer_ratios,
    )
    _, non_emb = count_qwen3_params(step0_model)
    step0_eval = evaluate_spectral_model(
        step0_model,
        tokenizer,
        args.shard_dir,
        hf_cache_dir=hf_cache_dir,
        squad_tasks=args.squad_tasks,
        probes_per_axis=args.probes_per_axis,
        val_batches=args.val_batches,
        device=device,
    )
    print(json.dumps(step0_eval, indent=2), flush=True)
    del step0_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Run selected arms
    arm_specs = {
        "A": ("heal_alone", True, False),
        "B": ("frozen_core_engram", False, True),
        "C": ("joint_heal_engram", True, True),
    }
    arm_b_bridge_path: Path | None = None
    arms_out: list[dict[str, Any]] = []
    for arm_key in selected_arms:
        name, train_core, use_engram = arm_specs[arm_key]
        print(f"\n=== [Arm {arm_key}] {name} (train_core={train_core}, engram={use_engram}) ===", flush=True)
        model = _load_compressed_core(
            args.model,
            args.checkpoint,
            args.mlp_param_ratio,
            dtype,
            device,
            per_layer_ratios=per_layer_ratios,
        )
        bridge: EngramBridge | None = None
        grafted: EngramGraftedQwen3 | None = None
        if use_engram:
            bridge = EngramBridge(
                engram_dim=engram_table.engram_dim,
                hidden_size=int(model.config.hidden_size),
                conv_kernel=4,
            )
            init_path = args.init_bridge
            if init_path is None and arm_key == "C" and args.warm_start_c and arm_b_bridge_path is not None:
                init_path = arm_b_bridge_path
            if init_path is not None:
                b_sd = torch.load(init_path, map_location="cpu", weights_only=True)
                bridge.load_state_dict(b_sd)
                init_g = float(bridge.gamma.detach().float().abs().mean().item())
                print(
                    f"  Loaded bridge from {init_path} (init |γ|={init_g:.4f})",
                    flush=True,
                )
            bridge = bridge.to(device=device, dtype=dtype)
            grafted = EngramGraftedQwen3(
                model, engram_table, bridge, insert_layer=args.insert_layer
            )

        arm_peak_lr = (args.c_peak_lr if (arm_key == "C" and args.c_peak_lr is not None) else args.peak_lr)
        arm_bridge_lr = (
            args.c_bridge_lr if (arm_key == "C" and args.c_bridge_lr is not None) else args.bridge_lr
        )
        metrics = _train_arm(
            model=model,
            bridge=bridge,
            train_pool=train_pool,
            teacher_cache=teacher_cache,
            train_core=train_core,
            train_bridge=use_engram,
            freeze_embeddings=args.freeze_embeddings,
            total_steps=args.total_steps,
            grad_accum_steps=args.grad_accum_steps,
            peak_lr=arm_peak_lr,
            bridge_lr=arm_bridge_lr,
            alpha_kl=args.alpha_kl,
            lambda_hid=args.lambda_hid,
            temperature=2.0,
            device=device,
            seed=args.seed,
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
        arm_dir = args.output_dir / f"arm_{arm_key}_{name}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), arm_dir / "core_state_dict.pt")
        if bridge is not None:
            b_path = arm_dir / "bridge_state_dict.pt"
            torch.save(bridge.state_dict(), b_path)
            if arm_key == "B":
                arm_b_bridge_path = b_path

        row = {
            "arm": arm_key,
            "name": name,
            "non_emb_params": non_emb,
            "train_metrics": metrics,
            "eval": ev,
            "retention_vs_base": {
                "squad_f1": _ratio(ev["squad_f1"], base_eval["squad_f1"]),
                "probe_mean": _ratio(ev["probe_mean"], base_eval["probe_mean"]),
                "syntax_semantics": _ratio(
                    ev["probe_axis_means"]["syntax_semantics"],
                    base_eval["probe_axis_means"]["syntax_semantics"],
                ),
            },
        }
        arms_out.append(row)
        print(json.dumps(row, indent=2), flush=True)

        if grafted is not None:
            grafted.remove_hooks()
        del model, bridge, grafted
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n### Gate 6A — 3-Arm Engram Comparison", flush=True)
    print(
        "| Arm | Trainable | `val_ce` | `syntax_sem` | `SQuAD v2` F1 (vs base) | Probes (vs base) | CB Fact | CB Math | CF Faith. |",
        flush=True,
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |", flush=True)
    print(
        f"| `base` (unpruned) | — | `{base_eval['val_ce']:.4f}` | "
        f"`{base_eval['probe_axis_means']['syntax_semantics']:.4f}` | "
        f"`{base_eval['squad_f1']:.4f}` (`100.0%`) | `{base_eval['probe_mean']:.4f}` (`100.0%`) | "
        f"`{base_eval['closed_book_fact_acc']:.4f}` | `{base_eval['closed_book_math_acc']:.4f}` | "
        f"`{base_eval['counterfactual_acc']:.4f}` |",
        flush=True,
    )
    print(
        f"| `step0` (Epoch 5) | — | `{step0_eval['val_ce']:.4f}` | "
        f"`{step0_eval['probe_axis_means']['syntax_semantics']:.4f}` | "
        f"`{step0_eval['squad_f1']:.4f}` (`{100 * (step0_eval['squad_f1']/base_eval['squad_f1']):.1f}%`) | "
        f"`{step0_eval['probe_mean']:.4f}` (`{100 * (step0_eval['probe_mean']/base_eval['probe_mean']):.1f}%`) | "
        f"`{step0_eval['closed_book_fact_acc']:.4f}` | `{step0_eval['closed_book_math_acc']:.4f}` | "
        f"`{step0_eval['counterfactual_acc']:.4f}` |",
        flush=True,
    )
    for r in arms_out:
        ev = r["eval"]
        tm = r["train_metrics"]
        sq = r["retention_vs_base"]["squad_f1"]
        pr = r["retention_vs_base"]["probe_mean"]
        print(
            f"| `{r['arm']}:{r['name']}` | `{tm['trainable_params']/1e6:.1f}M` | "
            f"`{ev['val_ce']:.4f}` | `{ev['probe_axis_means']['syntax_semantics']:.4f}` | "
            f"`{ev['squad_f1']:.4f}` (`{100*(sq or 0):.1f}%`) | "
            f"`{ev['probe_mean']:.4f}` (`{100*(pr or 0):.1f}%`) | "
            f"`{ev['closed_book_fact_acc']:.4f}` | `{ev['closed_book_math_acc']:.4f}` | "
            f"`{ev['counterfactual_acc']:.4f}` |",
            flush=True,
        )

    summary = {
        "model": args.model,
        "checkpoint": str(args.checkpoint),
        "insert_layer": args.insert_layer,
        "total_steps": args.total_steps,
        "base_eval": base_eval,
        "step0_eval": step0_eval,
        "arms": arms_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    summary_path = args.output_dir / "epoch6_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Epoch 6 summary to {summary_path} ({summary['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
