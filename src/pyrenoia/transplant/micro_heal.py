"""Short reasoning-anchored micro-healing for Epoch 5 Gate 5B compressed Qwen3 models."""

from __future__ import annotations

import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import Qwen3ForCausalLM

from pyrenoia.curriculum.probes import generate_diagnostic_probes
from pyrenoia.train.data import PackedShardDataset
from pyrenoia.train.wsd import WSDConfig, get_wsd_lr
from pyrenoia.transplant.heal import _compute_heal_loss, _compute_heal_loss_from_topk


@dataclass
class MicroHealConfig:
    """Hyperparameters for short KL + hidden-alignment micro-healing of a compressed core."""

    seq_len: int = 512
    micro_batch_size: int = 1
    grad_accum_steps: int = 16
    total_steps: int = 500
    warmup_steps: int = 50
    cooldown_steps: int = 100
    peak_lr: float = 1e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.05
    max_grad_norm: float = 1.0
    alpha_kl: float = 0.7
    lambda_hid: float = 0.2
    temperature: float = 2.0
    top_k: int = 32
    gradient_checkpointing: bool = True
    freeze_embeddings: bool = False
    log_every: int = 50
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pack_token_stream(
    texts: list[str],
    tokenizer: Any,
    *,
    seq_len: int,
    max_sequences: int,
    eos_id: int,
) -> list[torch.Tensor]:
    seqs: list[torch.Tensor] = []
    buf: list[int] = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not ids:
            continue
        buf.extend(ids)
        buf.append(eos_id)
        while len(buf) >= seq_len:
            seqs.append(torch.tensor(buf[:seq_len], dtype=torch.long))
            buf = buf[seq_len:]
            if len(seqs) >= max_sequences:
                return seqs
    return seqs


def build_packed_reasoning_pool(
    *,
    tokenizer: Any,
    shard_dir: Path,
    hf_cache_dir: Path | None,
    seq_len: int,
    n_sequences: int = 12000,
    seed: int = 42,
) -> torch.Tensor:
    """Build a packed ``[N, seq_len]`` pool: 50% SQuAD QA, 25% procedural logic, 25% prose."""
    rng_py = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)

    n_squad = round(n_sequences * 0.50) if hf_cache_dir is not None else 0
    n_proc = round(n_sequences * 0.25)
    n_prose = max(1, n_sequences - n_squad - n_proc)

    seqs: list[torch.Tensor] = []

    # 1. 50% open-book SQuAD v2 train QA passages
    if n_squad > 0 and hf_cache_dir is not None:
        train_parquet = hf_cache_dir / "rajpurkar/squad_v2/squad_v2/train-00000-of-00001.parquet"
        if not train_parquet.is_file():
            raise FileNotFoundError(f"SQuAD v2 train parquet not found: {train_parquet}")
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
                qa_texts,
                tokenizer,
                seq_len=seq_len,
                max_sequences=n_squad,
                eos_id=eos_id,
            )
        )

    # 2. 25% procedural reasoning & logic probes (disjoint seed=1234 vs eval seed=9999)
    proc_texts: list[str] = []
    probes = generate_diagnostic_probes(n_per_axis=600, seed=1234)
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
            proc_texts,
            tokenizer,
            seq_len=seq_len,
            max_sequences=n_proc,
            eos_id=eos_id,
        )
    )

    # 3. 25% clean English prose (plus any shortfall)
    train_ds = PackedShardDataset(shard_dir, split="train", vocab_size=151936)
    n_prose_fill = max(n_prose, n_sequences - len(seqs))
    prose_arr = train_ds.sample_sequences(n_prose_fill, seq_len, rng_np)
    for i in range(prose_arr.shape[0]):
        seqs.append(prose_arr[i, :seq_len].to(torch.long))

    rng_py.shuffle(seqs)
    return torch.stack(seqs[:n_sequences], dim=0)


def _freeze_student_embeddings(student: Qwen3ForCausalLM) -> None:
    emb_ptrs: set[int] = set()
    emb = student.get_input_embeddings()
    if emb is not None:
        for p in emb.parameters():
            emb_ptrs.add(p.data_ptr())
    lm_head = student.get_output_embeddings()
    if lm_head is not None:
        for p in lm_head.parameters():
            emb_ptrs.add(p.data_ptr())
    for p in student.parameters():
        if p.data_ptr() in emb_ptrs:
            p.requires_grad_(False)


@torch.no_grad()
def precompute_teacher_topk(
    teacher: Qwen3ForCausalLM,
    train_pool: torch.Tensor,
    *,
    top_k: int = 32,
    temperature: float = 2.0,
    device: torch.device | str = "cuda",
    batch_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute frozen teacher top-k probabilities, indices, and final hidden states on CPU."""
    dev = torch.device(device)
    teacher.eval()
    n_seqs, seq_len = int(train_pool.shape[0]), int(train_pool.shape[1])
    t_len = seq_len - 1
    hidden_size = int(teacher.config.hidden_size)
    vocab_size = int(teacher.config.vocab_size)
    k = min(top_k, vocab_size)

    top_probs = torch.empty((n_seqs, t_len, k), dtype=torch.bfloat16)
    top_idx = torch.empty((n_seqs, t_len, k), dtype=torch.int32)
    hiddens = torch.empty((n_seqs, t_len, hidden_size), dtype=torch.bfloat16)

    use_bf16 = dev.type == "cuda"
    t0 = time.time()
    for start in range(0, n_seqs, batch_size):
        end = min(n_seqs, start + batch_size)
        x = train_pool[start:end, :-1].to(dev, non_blocking=True)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = teacher(input_ids=x, use_cache=False, output_hidden_states=True)
            t_vals, t_i = torch.topk(out.logits.float(), k=k, dim=-1)
            t_p = F.softmax(t_vals / temperature, dim=-1)
            h_last = out.hidden_states[-1]
        top_probs[start:end] = t_p.to(dtype=torch.bfloat16).cpu()
        top_idx[start:end] = t_i.to(dtype=torch.int32).cpu()
        hiddens[start:end] = h_last.to(dtype=torch.bfloat16).cpu()

    elapsed = max(1e-6, time.time() - t0)
    print(
        f"  Precomputed teacher cache: {n_seqs} seqs x {t_len} tok in {elapsed:.1f}s "
        f"({(n_seqs * t_len) / elapsed:.0f} tok/s)",
        flush=True,
    )
    return top_probs, top_idx, hiddens


def micro_heal_model(
    student: Qwen3ForCausalLM,
    teacher: Qwen3ForCausalLM,
    train_pool: torch.Tensor,
    cfg: MicroHealConfig,
    device: torch.device | str,
) -> dict[str, Any]:
    """Run short CE + top-k KL + hidden-cosine micro-healing of ``student`` from ``teacher``."""
    dev = torch.device(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student.train()
    for p in student.parameters():
        p.requires_grad_(True)
    if cfg.freeze_embeddings:
        _freeze_student_embeddings(student)
    if cfg.gradient_checkpointing and hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []
    for p in student.parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.peak_lr,
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )
    wsd_cfg = WSDConfig(
        total_steps=cfg.total_steps,
        warmup_steps=cfg.warmup_steps,
        cooldown_steps=cfg.cooldown_steps,
        peak_lr=cfg.peak_lr,
        min_lr_ratio=cfg.min_lr_ratio,
    )

    n_pool = int(train_pool.shape[0])
    gen = torch.Generator().manual_seed(cfg.seed)
    order = torch.randperm(n_pool, generator=gen)
    cursor = 0

    def _next_batch() -> torch.Tensor:
        nonlocal order, cursor
        mb = cfg.micro_batch_size
        if cursor + mb > n_pool:
            order = torch.randperm(n_pool, generator=gen)
            cursor = 0
        idx = order[cursor : cursor + mb]
        cursor += mb
        return train_pool[idx].to(dev, non_blocking=True)

    use_bf16 = dev.type == "cuda"
    t0 = time.time()
    tokens_seen = 0
    first_ce: float | None = None
    last_ce = 0.0
    last_kl = 0.0
    last_hid = 0.0

    for step in range(1, cfg.total_steps + 1):
        lr = get_wsd_lr(step, wsd_cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_kl = 0.0
        step_hid = 0.0

        for _ in range(cfg.grad_accum_steps):
            seqs = _next_batch()
            x = seqs[:, :-1]
            y = seqs[:, 1:]
            tokens_seen += int(x.numel())

            with (
                torch.no_grad(),
                torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16),
            ):
                t_out = teacher(input_ids=x, use_cache=False, output_hidden_states=True)
                t_logits = t_out.logits
                t_hidden = t_out.hidden_states[-1]

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                s_out = student(input_ids=x, use_cache=False, output_hidden_states=True)
                s_logits = s_out.logits
                s_hidden = s_out.hidden_states[-1]
                loss, ce_v, kl_v, hid_v = _compute_heal_loss(
                    s_logits,
                    s_hidden,
                    t_logits,
                    t_hidden,
                    y,
                    alpha_kl=cfg.alpha_kl,
                    lambda_hid=cfg.lambda_hid,
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    hid_loss_mode="cosine",
                )
            (loss / float(cfg.grad_accum_steps)).backward()
            step_ce += ce_v / float(cfg.grad_accum_steps)
            step_kl += kl_v / float(cfg.grad_accum_steps)
            step_hid += hid_v / float(cfg.grad_accum_steps)

        torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm)
        optimizer.step()

        if first_ce is None:
            first_ce = step_ce
        last_ce, last_kl, last_hid = step_ce, step_kl, step_hid

        if step == 1 or step % cfg.log_every == 0 or step == cfg.total_steps:
            elapsed = max(1e-6, time.time() - t0)
            tok_s = tokens_seen / elapsed
            print(
                f"  step {step:4d}/{cfg.total_steps} | lr={lr:.2e} | ce={step_ce:.4f} "
                f"| kl={step_kl:.4f} | hid={step_hid:.4f} | {tok_s:.0f} tok/s",
                flush=True,
            )

    if cfg.gradient_checkpointing and hasattr(student, "gradient_checkpointing_disable"):
        student.gradient_checkpointing_disable()
    student.eval()

    elapsed = max(1e-6, time.time() - t0)
    return {
        "steps": cfg.total_steps,
        "tokens_seen": tokens_seen,
        "elapsed_sec": round(elapsed, 1),
        "tok_per_s": round(tokens_seen / elapsed, 1),
        "first_ce": round(first_ce or 0.0, 5),
        "last_ce": round(last_ce, 5),
        "last_kl": round(last_kl, 5),
        "last_hid": round(last_hid, 5),
    }


def micro_heal_model_from_cache(
    student: Qwen3ForCausalLM,
    train_pool: torch.Tensor,
    teacher_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    cfg: MicroHealConfig,
    device: torch.device | str,
) -> dict[str, Any]:
    """Run micro-healing using a CPU-resident offline teacher top-k cache (0 GB teacher VRAM)."""
    dev = torch.device(device)
    top_probs_cpu, top_idx_cpu, t_hidden_cpu = teacher_cache

    student.train()
    for p in student.parameters():
        p.requires_grad_(True)
    if cfg.freeze_embeddings:
        _freeze_student_embeddings(student)
    if cfg.gradient_checkpointing and hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []
    for p in student.parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.peak_lr,
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )
    wsd_cfg = WSDConfig(
        total_steps=cfg.total_steps,
        warmup_steps=cfg.warmup_steps,
        cooldown_steps=cfg.cooldown_steps,
        peak_lr=cfg.peak_lr,
        min_lr_ratio=cfg.min_lr_ratio,
    )

    n_pool = int(train_pool.shape[0])
    gen = torch.Generator().manual_seed(cfg.seed)
    order = torch.randperm(n_pool, generator=gen)
    cursor = 0

    def _next_idx() -> torch.Tensor:
        nonlocal order, cursor
        mb = cfg.micro_batch_size
        if cursor + mb > n_pool:
            order = torch.randperm(n_pool, generator=gen)
            cursor = 0
        idx = order[cursor : cursor + mb]
        cursor += mb
        return idx

    use_bf16 = dev.type == "cuda"
    t0 = time.time()
    tokens_seen = 0
    first_ce: float | None = None
    last_ce = 0.0
    last_kl = 0.0
    last_hid = 0.0

    for step in range(1, cfg.total_steps + 1):
        lr = get_wsd_lr(step, wsd_cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_kl = 0.0
        step_hid = 0.0

        for _ in range(cfg.grad_accum_steps):
            idx = _next_idx()
            seqs = train_pool[idx].to(dev, non_blocking=True)
            x = seqs[:, :-1]
            y = seqs[:, 1:]
            tokens_seen += int(x.numel())

            t_probs = top_probs_cpu[idx].to(dev, dtype=torch.float32, non_blocking=True)
            t_idx = top_idx_cpu[idx].to(dev, dtype=torch.long, non_blocking=True)
            t_hidden = t_hidden_cpu[idx].to(dev, dtype=torch.float32, non_blocking=True)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                s_out = student(input_ids=x, use_cache=False, output_hidden_states=True)
                loss, ce_v, kl_v, hid_v = _compute_heal_loss_from_topk(
                    s_out.logits,
                    s_out.hidden_states[-1],
                    t_probs,
                    t_idx,
                    t_hidden,
                    y,
                    alpha_kl=cfg.alpha_kl,
                    lambda_hid=cfg.lambda_hid,
                    temperature=cfg.temperature,
                    hid_loss_mode="cosine",
                )
            (loss / float(cfg.grad_accum_steps)).backward()
            step_ce += ce_v / float(cfg.grad_accum_steps)
            step_kl += kl_v / float(cfg.grad_accum_steps)
            step_hid += hid_v / float(cfg.grad_accum_steps)

        torch.nn.utils.clip_grad_norm_(
            [p for p in student.parameters() if p.requires_grad], cfg.max_grad_norm
        )
        optimizer.step()

        if first_ce is None:
            first_ce = step_ce
        last_ce, last_kl, last_hid = step_ce, step_kl, step_hid

        if step == 1 or step % cfg.log_every == 0 or step == cfg.total_steps:
            elapsed = max(1e-6, time.time() - t0)
            tok_s = tokens_seen / elapsed
            print(
                f"  step {step:4d}/{cfg.total_steps} | lr={lr:.2e} | ce={step_ce:.4f} "
                f"| kl={step_kl:.4f} | hid={step_hid:.4f} | {tok_s:.0f} tok/s",
                flush=True,
            )

    if cfg.gradient_checkpointing and hasattr(student, "gradient_checkpointing_disable"):
        student.gradient_checkpointing_disable()
    student.eval()

    elapsed = max(1e-6, time.time() - t0)
    return {
        "steps": cfg.total_steps,
        "tokens_seen": tokens_seen,
        "elapsed_sec": round(elapsed, 1),
        "tok_per_s": round(tokens_seen / elapsed, 1),
        "first_ce": round(first_ce or 0.0, 5),
        "last_ce": round(last_ce, 5),
        "last_kl": round(last_kl, 5),
        "last_hid": round(last_hid, 5),
    }
