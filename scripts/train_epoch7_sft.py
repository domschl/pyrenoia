#!/usr/bin/env python3
"""Epoch 7 SFT: adapt Epoch 6 Qwen3-1.7B + Qwen4-35B-A3B Engram core to the pyrenoia protocol."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3ForCausalLM

from pyrenoia.config import load_local_paths
from pyrenoia.train.wsd import WSDConfig, get_wsd_lr
from pyrenoia.transplant import (
    EngramBridge,
    EngramGraftedQwen3,
    GGUFEngramTable,
    apply_low_rank_compression,
    count_qwen3_params,
)
from pyrenoia.transplant.micro_heal import _freeze_student_embeddings


def _group_turns_for_chat_template(
    turns: list[dict[str, str]],
) -> list[tuple[str, str, bool]]:
    """Group pyrenoia role turns into ``(chat_role, content, compute_loss)`` messages.

    Matches ``src/pyrenoia/harness/runner.py``:
    - ``think`` -> ``<|think|>...<|/think|>`` merged into the following assistant turn
    - ``call`` -> ``<|call|>...<|/call|>`` (assistant turn, loss ON)
    - ``result`` -> ``<|result|>...<|/result|>`` (user turn, loss OFF)
    - ``history_assistant`` -> ``assistant`` (conditioning only, loss OFF / ``-100``)
    """
    grouped: list[tuple[str, str, bool]] = []
    pending_asst: list[str] = []

    def _flush_asst() -> None:
        if pending_asst:
            grouped.append(("assistant", "".join(pending_asst), True))
            pending_asst.clear()

    for turn in turns:
        role = str(turn.get("role", ""))
        content = str(turn.get("content", ""))
        if role == "think":
            pending_asst.append(f"<|think|>{content}<|/think|>")
        elif role == "call":
            pending_asst.append(f"<|call|>{content}<|/call|>")
            _flush_asst()
        elif role == "assistant":
            pending_asst.append(content)
            _flush_asst()
        elif role == "result":
            _flush_asst()
            grouped.append(("user", f"<|result|>{content}<|/result|>", False))
        elif role == "history_assistant":
            _flush_asst()
            grouped.append(("assistant", content, False))
        elif role in ("system", "user"):
            _flush_asst()
            grouped.append((role, content, False))
        else:
            _flush_asst()
            grouped.append(("user", content, False))
    _flush_asst()
    return grouped


def _encode_sft_example(
    tokenizer: Any,
    turns: list[dict[str, str]],
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Encode multi-turn pyrenoia trajectory using exact ChatML boundaries (no Qwen3 <think> shift).

    Loss is computed ONLY on assistant/think/call body tokens; headers, ``history_assistant``,
    ``system``, ``user``, and ``result`` turns are masked with ``-100``.
    """
    messages = _group_turns_for_chat_template(turns)
    full_ids: list[int] = []
    labels: list[int] = []

    for chat_role, content, compute_loss in messages:
        hdr_ids = tokenizer(f"<|im_start|>{chat_role}\n", add_special_tokens=False)["input_ids"]
        body_ids = tokenizer(f"{content}<|im_end|>\n", add_special_tokens=False)["input_ids"]
        full_ids.extend(hdr_ids)
        labels.extend([-100] * len(hdr_ids))
        full_ids.extend(body_ids)
        if compute_loss:
            labels.extend(body_ids)
        else:
            labels.extend([-100] * len(body_ids))

    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
        labels = labels[:max_seq_len]

    if len(full_ids) < 2 or not any(lab != -100 for lab in labels[1:]):
        return None

    assert len(full_ids) == len(labels)
    assert all(lab == -100 or lab == tok_id for tok_id, lab in zip(full_ids, labels, strict=True))

    return (
        torch.tensor(full_ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def _parse_source_weights(raw: str) -> dict[str, int]:
    weights: dict[str, int] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair:
            continue
        k, v = pair.split("=", 1)
        weights[k.strip()] = max(1, int(v.strip()))
    return weights


def _load_sft_dataset(
    jsonl_path: Path,
    tokenizer: Any,
    max_seq_len: int,
    *,
    limit: int | None = None,
    source_weights: dict[str, int] | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    items: list[tuple[torch.Tensor, torch.Tensor]] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            turns = rec.get("turns", [])
            if not turns:
                continue
            enc = _encode_sft_example(tokenizer, turns, max_seq_len)
            if enc is not None:
                mult = source_weights.get(str(rec.get("source", "")), 1) if source_weights else 1
                for _ in range(max(1, mult)):
                    items.append(enc)
                if limit is not None and len(items) >= limit:
                    break
    return items


@torch.no_grad()
def _eval_sft_loss(
    model: Qwen3ForCausalLM,
    val_items: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    use_bf16 = device.type == "cuda"
    for ids, labs in val_items:
        x = ids[:-1].unsqueeze(0).to(device, non_blocking=True)
        y = labs[1:].unsqueeze(0).to(device, non_blocking=True)
        n_valid = int((y != -100).sum().item())
        if n_valid == 0:
            continue
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids=x, use_cache=False).logits
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
        total_loss += float(loss.item())
        total_toks += n_valid
    return total_loss / max(1, total_toks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument(
        "--core-checkpoint",
        type=Path,
        default=Path("runs/epoch6_engram_1.7b_qwen4/arm_C_joint_heal_engram/core_state_dict.pt"),
    )
    parser.add_argument(
        "--bridge-checkpoint",
        type=Path,
        default=Path("runs/epoch6_engram_1.7b_qwen4/arm_C_joint_heal_engram/bridge_state_dict.pt"),
    )
    parser.add_argument("--mlp-param-ratio", type=float, default=0.50)
    parser.add_argument(
        "--per-layer-mlp-ratios",
        type=str,
        default="",
        help="Optional JSON list or path to JSON containing per_layer_mlp_ratios.",
    )
    parser.add_argument("--engram-gguf-relpath", type=str, default="Qwen4/Qwen4-35B-A3B-Q4_K_M.gguf")
    parser.add_argument("--insert-layer", type=int, default=1)
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/sft/train.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=Path("data/sft/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/epoch7_pyrenoia_1.7b_qwen4"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--source-weights", type=str, default="")
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--peak-lr", type=float, default=5e-5)
    parser.add_argument("--bridge-lr", type=float, default=2e-4)
    parser.add_argument("--no-freeze-embeddings", action="store_true")
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--val-limit", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    local_paths = load_local_paths()
    if local_paths.gguf_dir is None:
        raise ValueError("gguf_dir must be configured in configs/sources.local.yaml")
    engram_path = local_paths.gguf_dir / args.engram_gguf_relpath

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    args.output_dir.mkdir(parents=True, exist_ok=True)
    freeze_emb = not args.no_freeze_embeddings

    t0 = time.time()
    print(f"=== Epoch 7 SFT: {args.model} + {args.engram_gguf_relpath} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)

    source_weights = _parse_source_weights(args.source_weights)
    if source_weights:
        print(f"Using source weights: {source_weights}", flush=True)
    print("Tokenizing SFT train/val sets (history_assistant masked with -100)...", flush=True)
    train_items = _load_sft_dataset(
        args.train_jsonl, tokenizer, args.max_seq_len, source_weights=source_weights
    )
    val_items = _load_sft_dataset(args.val_jsonl, tokenizer, args.max_seq_len, limit=args.val_limit)
    print(f"Loaded {len(train_items)} train / {len(val_items)} val examples", flush=True)
    if train_items:
        _ids0, _labs0 = train_items[0]
        _unmasked0 = tokenizer.decode([t for t in _labs0.tolist() if t != -100], skip_special_tokens=False)
        print(f"Sanity train[0] unmasked labels: {_unmasked0[:260]!r}", flush=True)

    per_layer_ratios: list[float] | None = None
    if args.per_layer_mlp_ratios.strip():
        raw_p = Path(args.per_layer_mlp_ratios)
        parsed = json.loads(raw_p.read_text(encoding="utf-8")) if raw_p.is_file() else json.loads(args.per_layer_mlp_ratios)
        if isinstance(parsed, dict) and "per_layer_mlp_ratios" in parsed:
            parsed = parsed["per_layer_mlp_ratios"]
        per_layer_ratios = [float(x) for x in parsed]

    print("Mounting frozen Qwen4 Engram table & loading Epoch 6 checkpoint...", flush=True)
    engram_table = GGUFEngramTable(engram_path, tokenizer)
    model = Qwen3ForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    apply_low_rank_compression(
        model,
        mlp_param_ratio=args.mlp_param_ratio,
        per_layer_ratios=per_layer_ratios,
        method="plain_svd",
        device="cpu",
    )
    model.load_state_dict(torch.load(args.core_checkpoint, map_location="cpu", weights_only=True))
    model = model.to(device)

    bridge = EngramBridge(
        engram_dim=engram_table.engram_dim,
        hidden_size=int(model.config.hidden_size),
        conv_kernel=4,
    )
    bridge.load_state_dict(torch.load(args.bridge_checkpoint, map_location="cpu", weights_only=True))
    bridge = bridge.to(device=device, dtype=torch.float32)
    grafted = EngramGraftedQwen3(model, engram_table, bridge, insert_layer=args.insert_layer)
    total_p, non_emb_p = count_qwen3_params(model)
    print(f"Core ready: total={total_p/1e6:.1f}M, non_emb={non_emb_p/1e6:.1f}M", flush=True)

    # Initial val loss
    init_val = _eval_sft_loss(model, val_items, device)
    print(f"Initial val_ce: {init_val:.4f}", flush=True)

    # Setup training
    for p in model.parameters():
        p.requires_grad_(True)
    if freeze_emb:
        _freeze_student_embeddings(model)
    for p in bridge.parameters():
        p.requires_grad_(True)

    model.train()
    bridge.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    c_decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    c_nodecay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    b_decay = [p for p in bridge.parameters() if p.ndim >= 2]
    b_nodecay = [p for p in bridge.parameters() if p.ndim < 2]
    param_groups = [
        {"params": c_decay, "weight_decay": 0.05, "lr": args.peak_lr, "base_lr": args.peak_lr},
        {"params": c_nodecay, "weight_decay": 0.0, "lr": args.peak_lr, "base_lr": args.peak_lr},
        {"params": b_decay, "weight_decay": 0.05, "lr": args.bridge_lr, "base_lr": args.bridge_lr},
        {"params": b_nodecay, "weight_decay": 0.0, "lr": args.bridge_lr, "base_lr": args.bridge_lr},
    ]
    trainable = [p for pg in param_groups for p in pg["params"]]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(device.type == "cuda"))

    total_micro = len(train_items) * args.epochs
    total_steps = max(1, total_micro // args.grad_accum_steps)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    wsd_cfg = WSDConfig(
        total_steps=total_steps,
        warmup_steps=max(20, round(total_steps * 0.05)),
        cooldown_steps=max(40, round(total_steps * 0.15)),
        peak_lr=1.0,
        min_lr_ratio=0.05,
    )

    rng = random.Random(args.seed)
    order = list(range(len(train_items)))
    rng.shuffle(order)
    cursor = 0
    best_val = init_val
    tokens_seen = 0
    use_bf16 = device.type == "cuda"
    t_train = time.time()
    last_loss = 0.0

    for step in range(1, total_steps + 1):
        scale = get_wsd_lr(step, wsd_cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * scale

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum_steps):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            ids, labs = train_items[order[cursor]]
            cursor += 1
            x = ids[:-1].unsqueeze(0).to(device, non_blocking=True)
            y = labs[1:].unsqueeze(0).to(device, non_blocking=True)
            tokens_seen += int(x.numel())

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                grafted._on_model_pre_forward(model, (), {"input_ids": x, "use_cache": False})
                h_out = model.model(input_ids=x, use_cache=False).last_hidden_state
                mask = y != -100
                logits_valid = model.lm_head(h_out[mask])
                loss = F.cross_entropy(logits_valid.float(), y[mask])
            (loss / float(args.grad_accum_steps)).backward()
            step_loss += float(loss.detach().item()) / float(args.grad_accum_steps)

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        last_loss = step_loss

        if step == 1 or step % args.log_every == 0 or step == total_steps:
            elapsed = max(1e-6, time.time() - t_train)
            g_norm = float(bridge.gamma.detach().float().abs().mean().item())
            print(
                f"  step {step:4d}/{total_steps} | scale={scale:.2f} | loss={step_loss:.4f} "
                f"| |γ|={g_norm:.4f} | {tokens_seen/elapsed:.0f} tok/s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == total_steps:
            model.gradient_checkpointing_disable()
            val_ce = _eval_sft_loss(model, val_items, device)
            is_best = val_ce < best_val
            if is_best:
                best_val = val_ce
                torch.save(model.state_dict(), args.output_dir / "core_state_dict.pt")
                torch.save(bridge.state_dict(), args.output_dir / "bridge_state_dict.pt")
            print(f"  [eval step {step}] val_ce={val_ce:.4f} (best={best_val:.4f})", flush=True)
            if step < total_steps:
                model.train()
                bridge.train()
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )

    grafted.remove_hooks()
    manifest: dict[str, Any] = {
        "base_model": args.model,
        "mlp_param_ratio": args.mlp_param_ratio,
        "insert_layer": args.insert_layer,
        "conv_kernel": 4,
        "engram_gguf_relpath": args.engram_gguf_relpath,
    }
    if per_layer_ratios is not None:
        manifest["per_layer_mlp_ratios"] = per_layer_ratios
    (args.output_dir / "engram_core.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    summary = {
        "model": args.model,
        "engram_gguf_relpath": args.engram_gguf_relpath,
        "train_examples": len(train_items),
        "val_examples": len(val_items),
        "total_steps": total_steps,
        "tokens_seen": tokens_seen,
        "trainable_params": sum(p.numel() for p in trainable),
        "init_val_ce": round(init_val, 5),
        "best_val_ce": round(best_val, 5),
        "last_train_loss": round(last_loss, 5),
        "gamma_mean_abs": round(float(bridge.gamma.detach().float().abs().mean().item()), 6),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.output_dir / "sft_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nSaved Epoch 7 checkpoint & summary to {args.output_dir} ({summary['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
