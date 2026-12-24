"""End-to-end WSD training loop for Epoch 3 from-scratch student + optional distillation."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from pyrenoia.model import StudentConfig, StudentTransformer
from pyrenoia.train.data import MixedDomainBatcher, load_domain_datasets
from pyrenoia.train.distill import DistillConfig, OnlineLogitDistiller, compute_offline_topk_kl
from pyrenoia.train.wsd import WSDConfig, get_wsd_lr


@dataclass(frozen=True)
class TrainConfig:
    model: StudentConfig = field(default_factory=StudentConfig)
    wsd: WSDConfig = field(default_factory=WSDConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    shard_root: str = "data/shards"
    domain_weights: dict[str, float] = field(default_factory=lambda: {"edu-en": 1.0})
    out_dir: str = "runs/student_smoke"
    tokenizer: str = "data/tokenizer/tokenizer.json"
    seq_len: int = 2048
    micro_batch_size: int = 4
    grad_accum_steps: int = 4
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    seed: int = 42
    compile_model: bool = False
    resume_from: str | None = None
    eval_every: int = 250
    eval_batches: int = 16
    save_every: int = 500
    log_every: int = 10


def _build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.AdamW:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_emb = "tok_emb" in name or "lm_head" in name
        if param.ndim >= 2 and not is_emb and "norm" not in name and "bias" not in name:
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.wsd.peak_lr, betas=cfg.betas, fused=torch.cuda.is_available())


def _save_checkpoint(
    path: Path,
    model: StudentTransformer,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    tokens_seen: int,
    best_val_loss: float,
    cfg: TrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model  # type: ignore[attr-defined]
    torch.save(
        {
            "model_state": raw_model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "step": step,
            "tokens_seen": tokens_seen,
            "best_val_loss": best_val_loss,
            "model_config": cfg.model.to_dict(),
            "wsd_config": cfg.wsd.to_dict(),
            "distill_config": cfg.distill.to_dict(),
            "tokenizer": cfg.tokenizer,
        },
        path,
    )


@torch.no_grad()
def _evaluate(
    model: nn.Module,
    val_batcher: MixedDomainBatcher,
    *,
    batch_size: int,
    seq_len: int,
    eval_batches: int,
    device: torch.device,
    use_bf16: bool,
) -> float:
    model.eval()
    total_loss = 0.0
    for _ in range(eval_batches):
        batch = val_batcher.next_batch(batch_size, seq_len)[:, :seq_len].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            _, loss = model(batch, labels=batch, return_logits=False)
        assert loss is not None
        total_loss += float(loss.item())
    model.train()
    return total_loss / float(max(1, eval_batches))


def train_student(
    cfg: TrainConfig,
    *,
    device: torch.device | None = None,
    teacher: nn.Module | None = None,
) -> dict[str, Any]:
    """Train StudentTransformer on WSD plateau/cooldown with optional online KL distillation."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda"
    torch.manual_seed(cfg.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats(dev)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    model = StudentTransformer(cfg.model).to(dev)
    non_emb_params = model.num_parameters(non_embedding=True)
    total_params = model.num_parameters(non_embedding=False)

    optimizer = _build_optimizer(model, cfg)
    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")

    if cfg.resume_from:
        ckpt = torch.load(cfg.resume_from, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        # On plateau resume continue global step; on cooldown reset step counter to 0 relative to cooldown
        if cfg.wsd.phase == "plateau":
            start_step = int(ckpt.get("step", 0))
        else:
            start_step = 0

    train_model: nn.Module = model
    if cfg.compile_model and dev.type == "cuda":
        try:
            train_model = torch.compile(model)  # type: ignore[assignment]
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] torch.compile failed ({type(exc).__name__}: {exc}); falling back to eager.", flush=True)
            train_model = model

    use_offline_distill = bool(cfg.distill.offline_cache)
    distiller: OnlineLogitDistiller | None = None
    if not use_offline_distill and (cfg.distill.teacher_model or teacher is not None):
        distiller = OnlineLogitDistiller(cfg.distill, device=dev, teacher=teacher)

    train_datasets = load_domain_datasets(
        cfg.shard_root,
        cfg.domain_weights,
        split="train",
        vocab_size=cfg.model.vocab_size,
        load_teacher_topk=use_offline_distill,
        top_k=cfg.distill.top_k,
    )
    train_batcher = MixedDomainBatcher(train_datasets, cfg.domain_weights, seed=cfg.seed)

    val_batcher: MixedDomainBatcher | None = None
    try:
        val_datasets = load_domain_datasets(
            cfg.shard_root,
            cfg.domain_weights,
            split="val",
            vocab_size=cfg.model.vocab_size,
        )
        val_batcher = MixedDomainBatcher(val_datasets, cfg.domain_weights, seed=cfg.seed + 1)
    except FileNotFoundError:
        val_batcher = None

    total_steps = cfg.wsd.cooldown_steps if cfg.wsd.phase == "cooldown" else cfg.wsd.total_steps
    tokens_per_step = cfg.micro_batch_size * cfg.grad_accum_steps * cfg.seq_len
    use_any_distill = use_offline_distill or (distiller is not None)
    alpha = float(cfg.distill.alpha) if use_any_distill else 0.0

    train_model.train()
    last_metrics: dict[str, Any] = {}
    t_start = time.perf_counter()
    step_t0 = t_start

    for local_step in range(start_step, total_steps):
        lr = get_wsd_lr(local_step, cfg.wsd)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        ce_acc = 0.0
        kl_acc = 0.0

        for _ in range(cfg.grad_accum_steps):
            if use_offline_distill:
                raw_batch, topk_idx, topk_val = train_batcher.next_batch_with_logits(
                    cfg.micro_batch_size, cfg.seq_len
                )
                batch = raw_batch[:, : cfg.seq_len].to(dev, non_blocking=True)
                topk_idx = topk_idx.to(dev, non_blocking=True)
                topk_val = topk_val.to(dev, non_blocking=True)
            else:
                batch = train_batcher.next_batch(cfg.micro_batch_size, cfg.seq_len)[:, : cfg.seq_len].to(
                    dev, non_blocking=True
                )
                topk_idx = None
                topk_val = None
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, ce_loss = train_model(
                    batch,
                    labels=batch,
                    return_logits=use_any_distill,
                )
                assert ce_loss is not None
                if use_offline_distill:
                    assert logits is not None and topk_idx is not None and topk_val is not None
                    kl_loss = compute_offline_topk_kl(
                        logits,
                        topk_idx,
                        topk_val,
                        temperature=cfg.distill.temperature,
                        labels=batch,
                    )
                    loss = (1.0 - alpha) * ce_loss + alpha * kl_loss
                elif distiller is not None:
                    assert logits is not None
                    kl_loss = distiller.compute_kl_loss(batch, logits, labels=batch)
                    loss = (1.0 - alpha) * ce_loss + alpha * kl_loss
                else:
                    kl_loss = ce_loss.new_zeros(())
                    loss = ce_loss
                scaled_loss = loss / float(cfg.grad_accum_steps)

            scaled_loss.backward()
            loss_acc += float(loss.item()) / float(cfg.grad_accum_steps)
            ce_acc += float(ce_loss.item()) / float(cfg.grad_accum_steps)
            kl_acc += float(kl_loss.item()) / float(cfg.grad_accum_steps)

        if cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), cfg.grad_clip)
        optimizer.step()

        tokens_seen += tokens_per_step
        done_step = local_step + 1

        should_log = done_step == start_step + 1 or done_step % cfg.log_every == 0 or done_step == total_steps
        should_eval = val_batcher is not None and (done_step % cfg.eval_every == 0 or done_step == total_steps)
        should_save = done_step % cfg.save_every == 0 or done_step == total_steps

        val_loss: float | None = None
        if should_eval and val_batcher is not None:
            val_loss = _evaluate(
                train_model,
                val_batcher,
                batch_size=cfg.micro_batch_size,
                seq_len=cfg.seq_len,
                eval_batches=cfg.eval_batches,
                device=dev,
                use_bf16=use_bf16,
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                _save_checkpoint(
                    out_dir / "best.pt",
                    model,
                    optimizer,
                    step=done_step,
                    tokens_seen=tokens_seen,
                    best_val_loss=best_val_loss,
                    cfg=cfg,
                )

        if should_log or should_eval:
            now = time.perf_counter()
            dt = max(1e-6, now - step_t0)
            elapsed_steps = max(1, done_step - start_step)
            tok_per_s = float(tokens_per_step * (cfg.log_every if done_step % cfg.log_every == 0 else 1)) / dt
            avg_tok_per_s = float(tokens_per_step * elapsed_steps) / max(1e-6, now - t_start)
            peak_vram_gb = (
                float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3) if dev.type == "cuda" else 0.0
            )
            record: dict[str, Any] = {
                "step": done_step,
                "phase": cfg.wsd.phase,
                "tokens_seen": tokens_seen,
                "lr": round(lr, 8),
                "loss": round(loss_acc, 5),
                "ce_loss": round(ce_acc, 5),
                "kl_loss": round(kl_acc, 5),
                "val_loss": round(val_loss, 5) if val_loss is not None else None,
                "tok_per_s": round(tok_per_s, 1),
                "avg_tok_per_s": round(avg_tok_per_s, 1),
                "peak_vram_gb": round(peak_vram_gb, 3),
                "total_params": total_params,
                "non_emb_params": non_emb_params,
            }
            last_metrics = record
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            step_t0 = now

        if should_save:
            _save_checkpoint(
                out_dir / "latest.pt",
                model,
                optimizer,
                step=done_step,
                tokens_seen=tokens_seen,
                best_val_loss=best_val_loss,
                cfg=cfg,
            )
            if done_step % cfg.save_every == 0:
                _save_checkpoint(
                    out_dir / f"ckpt_step_{done_step:06d}.pt",
                    model,
                    optimizer,
                    step=done_step,
                    tokens_seen=tokens_seen,
                    best_val_loss=best_val_loss,
                    cfg=cfg,
                )

    return last_metrics
