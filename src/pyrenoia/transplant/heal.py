"""Online CE + top-k KL + latent hidden-state cosine healing for pruned Qwen3 models."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3ForCausalLM

from pyrenoia.train.data import PackedShardDataset
from pyrenoia.train.wsd import WSDConfig, get_wsd_lr


@dataclass
class HealConfig:
    """Hyperparameters for pure-English healing of a pruned Qwen3 student."""

    teacher_model: str = "Qwen/Qwen3-0.6B"
    student_dir: str = ""
    shard_dir: str = "data/epoch4_english_qwen"
    output_dir: str = "runs/epoch4_gate1_heal"
    seq_len: int = 1024
    micro_batch_size: int = 1
    grad_accum_steps: int = 32
    peak_lr: float = 2e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.05
    max_grad_norm: float = 1.0
    warmup_steps: int = 150
    total_steps: int = 4500
    cooldown_steps: int = 900
    alpha_kl: float = 0.5
    lambda_hid: float = 0.2
    hid_loss_mode: Literal["cosine", "gram"] = "cosine"
    temperature: float = 2.0
    top_k: int = 32
    gradient_checkpointing: bool = True
    eval_every: int = 250
    log_every: int = 25
    val_batches: int = 24
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_heal_loss_from_topk(
    student_logits: torch.Tensor,
    student_hidden: torch.Tensor,
    teacher_top_probs: torch.Tensor,
    teacher_top_idx: torch.Tensor,
    teacher_hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha_kl: float,
    lambda_hid: float,
    temperature: float,
    hid_loss_mode: str = "cosine",
) -> tuple[torch.Tensor, float, float, float]:
    """Compute combined CE + sparse top-k KL (from cached teacher top-k) + hidden alignment loss."""
    vocab_size = student_logits.shape[-1]
    ce_loss = F.cross_entropy(
        student_logits.float().reshape(-1, vocab_size),
        targets.reshape(-1),
    )

    s_vals = torch.gather(student_logits.float(), dim=-1, index=teacher_top_idx)
    s_log_probs = F.log_softmax(s_vals / temperature, dim=-1)
    kl_loss = F.kl_div(s_log_probs, teacher_top_probs, reduction="none").sum(dim=-1).mean() * (
        temperature * temperature
    )

    if hid_loss_mode == "gram":
        s_hat = F.normalize(student_hidden.float(), dim=-1)
        t_hat = F.normalize(teacher_hidden.float(), dim=-1)
        g_s = torch.bmm(s_hat, s_hat.transpose(1, 2))
        g_t = torch.bmm(t_hat, t_hat.transpose(1, 2))
        hid_loss = F.mse_loss(g_s, g_t)
    elif hid_loss_mode == "cosine":
        cos = F.cosine_similarity(student_hidden.float(), teacher_hidden.float(), dim=-1)
        hid_loss = (1.0 - cos).mean()
    else:
        raise ValueError(f"Unknown hid_loss_mode: {hid_loss_mode!r}")

    total = (1.0 - alpha_kl) * ce_loss + alpha_kl * kl_loss + lambda_hid * hid_loss
    return (
        total,
        float(ce_loss.detach().item()),
        float(kl_loss.detach().item()),
        float(hid_loss.detach().item()),
    )


def _compute_heal_loss(
    student_logits: torch.Tensor,
    student_hidden: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha_kl: float,
    lambda_hid: float,
    temperature: float,
    top_k: int,
    hid_loss_mode: str = "cosine",
) -> tuple[torch.Tensor, float, float, float]:
    """Compute combined CE + sparse top-k KL + hidden-state alignment loss."""
    vocab_size = student_logits.shape[-1]
    with torch.no_grad():
        t_vals, t_idx = torch.topk(teacher_logits.float(), k=min(top_k, vocab_size), dim=-1)
        t_probs = F.softmax(t_vals / temperature, dim=-1)
    return _compute_heal_loss_from_topk(
        student_logits,
        student_hidden,
        t_probs,
        t_idx,
        teacher_hidden,
        targets,
        alpha_kl=alpha_kl,
        lambda_hid=lambda_hid,
        temperature=temperature,
        hid_loss_mode=hid_loss_mode,
    )


@torch.no_grad()
def _eval_val_ce(
    model: Qwen3ForCausalLM,
    val_ds: PackedShardDataset,
    *,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    device: torch.device,
    seed: int = 12345,
) -> float:
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    total_loss = 0.0
    use_bf16 = device.type == "cuda"
    for _ in range(n_batches):
        seqs = val_ds.sample_sequences(batch_size, seq_len, rng).to(device, non_blocking=True)
        x = seqs[:, :-1]
        y = seqs[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids=x, use_cache=False).logits
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
        total_loss += float(loss.item())
    if was_training:
        model.train()
    return total_loss / max(1, n_batches)


def _save_checkpoint(model: Qwen3ForCausalLM, tokenizer: Any, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def heal_transplanted_model(
    cfg: HealConfig,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Heal a structurally pruned Qwen3 student using online teacher KL and latent cosine loss."""
    if not cfg.student_dir:
        raise ValueError("HealConfig.student_dir must be set")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    (out_dir / "heal_config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(cfg.teacher_model)
    vocab_size = int(getattr(tokenizer, "vocab_size", 151936))
    shard_vocab = max(vocab_size, 151936)

    train_ds = PackedShardDataset(cfg.shard_dir, split="train", vocab_size=shard_vocab)
    val_ds = PackedShardDataset(cfg.shard_dir, split="val", vocab_size=shard_vocab)

    use_bf16 = device.type == "cuda"
    teacher_dtype = torch.bfloat16 if use_bf16 else torch.float32
    teacher = Qwen3ForCausalLM.from_pretrained(
        cfg.teacher_model,
        torch_dtype=teacher_dtype,
    ).to(device)
    teacher.eval()
    teacher.requires_grad_(False)

    student = Qwen3ForCausalLM.from_pretrained(
        cfg.student_dir,
        torch_dtype=torch.float32,
    ).to(device)
    student.config.use_cache = False
    if cfg.gradient_checkpointing:
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.train()

    decay_params = [p for n, p in student.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in student.named_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.peak_lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    stable_steps = max(0, cfg.total_steps - cfg.cooldown_steps)
    plateau_cfg = WSDConfig(
        phase="plateau",
        peak_lr=cfg.peak_lr,
        min_lr_ratio=cfg.min_lr_ratio,
        warmup_steps=cfg.warmup_steps,
        total_steps=cfg.total_steps,
        cooldown_steps=cfg.cooldown_steps,
    )
    cooldown_cfg = WSDConfig(
        phase="cooldown",
        peak_lr=cfg.peak_lr,
        min_lr_ratio=cfg.min_lr_ratio,
        warmup_steps=cfg.warmup_steps,
        total_steps=cfg.total_steps,
        cooldown_steps=cfg.cooldown_steps,
    )

    tokens_per_step = cfg.micro_batch_size * cfg.grad_accum_steps * cfg.seq_len
    best_val_loss = float("inf")
    t_start = time.monotonic()

    val_loss_0 = _eval_val_ce(
        student,
        val_ds,
        batch_size=cfg.micro_batch_size,
        seq_len=cfg.seq_len,
        n_batches=cfg.val_batches,
        device=device,
    )
    print(f"[heal] step=0 val_ce={val_loss_0:.4f} ppl={math.exp(min(20.0, val_loss_0)):.2f}", flush=True)

    with metrics_path.open("w", encoding="utf-8") as log_f:
        log_f.write(
            json.dumps(
                {
                    "step": 0,
                    "tokens_seen": 0,
                    "val_ce": round(val_loss_0, 5),
                    "val_ppl": round(math.exp(min(20.0, val_loss_0)), 3),
                }
            )
            + "\n"
        )
        log_f.flush()

        for step in range(1, cfg.total_steps + 1):
            if step <= stable_steps:
                lr = get_wsd_lr(step - 1, plateau_cfg)
            else:
                lr = get_wsd_lr(step - stable_steps - 1, cooldown_cfg)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            acc_loss = 0.0
            acc_ce = 0.0
            acc_kl = 0.0
            acc_hid = 0.0

            for _ in range(cfg.grad_accum_steps):
                seqs = train_ds.sample_sequences(cfg.micro_batch_size, cfg.seq_len, rng).to(
                    device, non_blocking=True
                )
                x = seqs[:, :-1]
                y = seqs[:, 1:]

                with torch.no_grad(), torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    t_out = teacher(input_ids=x, output_hidden_states=True, use_cache=False)
                    t_logits = t_out.logits
                    t_hid = t_out.hidden_states[-1].detach()
                    vocab_size = t_logits.shape[-1]
                    t_vals, t_idx = torch.topk(
                        t_logits.float(), k=min(cfg.top_k, vocab_size), dim=-1
                    )
                    t_probs = F.softmax(t_vals / cfg.temperature, dim=-1)
                    del t_out, t_logits

                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    s_out = student(input_ids=x, output_hidden_states=True, use_cache=False)
                    loss, ce_v, kl_v, hid_v = _compute_heal_loss_from_topk(
                        s_out.logits,
                        s_out.hidden_states[-1],
                        t_probs,
                        t_idx,
                        t_hid,
                        y,
                        alpha_kl=cfg.alpha_kl,
                        lambda_hid=cfg.lambda_hid,
                        temperature=cfg.temperature,
                        hid_loss_mode=cfg.hid_loss_mode,
                    )
                    (loss / cfg.grad_accum_steps).backward()
                    loss_val = float(loss.detach().item())
                    del s_out, t_probs, t_idx, t_hid, loss

                acc_loss += loss_val
                acc_ce += ce_v
                acc_kl += kl_v
                acc_hid += hid_v

            grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm))
            optimizer.step()

            if step % cfg.log_every == 0 or step == 1 or step == cfg.total_steps:
                elapsed = max(1e-6, time.monotonic() - t_start)
                tokens_seen = step * tokens_per_step
                tok_s = tokens_seen / elapsed
                inv = 1.0 / cfg.grad_accum_steps
                rec: dict[str, Any] = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "lr": round(lr, 8),
                    "loss": round(acc_loss * inv, 5),
                    "ce": round(acc_ce * inv, 5),
                    "kl": round(acc_kl * inv, 5),
                    "hid": round(acc_hid * inv, 5),
                    "grad_norm": round(grad_norm, 4),
                    "tok_per_s": round(tok_s, 1),
                    "elapsed_s": round(elapsed, 1),
                }
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                print(
                    f"[heal] step={step}/{cfg.total_steps} tok={tokens_seen/1e6:.2f}M "
                    f"loss={rec['loss']:.4f} ce={rec['ce']:.4f} kl={rec['kl']:.4f} "
                    f"hid={rec['hid']:.4f} lr={lr:.2e} {tok_s:.0f} tok/s",
                    flush=True,
                )

            if step % cfg.eval_every == 0 or step == cfg.total_steps:
                val_ce = _eval_val_ce(
                    student,
                    val_ds,
                    batch_size=cfg.micro_batch_size,
                    seq_len=cfg.seq_len,
                    n_batches=cfg.val_batches,
                    device=device,
                )
                val_ppl = math.exp(min(20.0, val_ce))
                eval_rec = {
                    "step": step,
                    "tokens_seen": step * tokens_per_step,
                    "val_ce": round(val_ce, 5),
                    "val_ppl": round(val_ppl, 3),
                }
                log_f.write(json.dumps(eval_rec) + "\n")
                log_f.flush()
                print(f"[heal] EVAL step={step} val_ce={val_ce:.4f} ppl={val_ppl:.2f}", flush=True)

                if val_ce < best_val_loss:
                    best_val_loss = val_ce
                    _save_checkpoint(student, tokenizer, out_dir / "best")

                _save_checkpoint(student, tokenizer, out_dir / "latest")

    elapsed_total = time.monotonic() - t_start
    return {
        "output_dir": str(out_dir),
        "best_dir": str(out_dir / "best"),
        "latest_dir": str(out_dir / "latest"),
        "total_steps": cfg.total_steps,
        "tokens_seen": cfg.total_steps * tokens_per_step,
        "initial_val_ce": round(val_loss_0, 5),
        "best_val_ce": round(best_val_loss, 5),
        "best_val_ppl": round(math.exp(min(20.0, best_val_loss)), 3),
        "elapsed_s": round(elapsed_total, 1),
    }
