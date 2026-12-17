"""Masked chat-template SFT dataset & LoRA trainer for HFModelAdapter (Stage 1.3 & Stage 2)."""

from __future__ import annotations

import gc
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from pyrenoia.hf.adapter import (
    HFModelAdapter,
    apply_text_lora,
    load_hf_model_and_adapter,
    offload_per_layer_embeddings,
    strip_non_text_towers,
)
from pyrenoia.tools.protocol import (
    CALL_END,
    CALL_START,
    RESULT_END,
    RESULT_START,
    THINK_END,
    THINK_START,
)


def turns_to_chat_messages(turns: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Convert pyrenoia trajectory turns into standard system/user/assistant chat messages.

    Matches the exact plain-text marker layout used by ``run_harness_rollout``:
    - ``system`` -> ``{"role": "system", ...}``
    - ``user`` -> ``{"role": "user", ...}``
    - ``history_assistant`` -> ``{"role": "assistant", ..., "trainable": False}`` (conditioning context only; masked to -100)
    - ``think`` + ``call`` -> ``{"role": "assistant", "content": "<|think|>...<|/think|><|call|>...<|/call|>"}``
    - ``result`` -> ``{"role": "user", "content": "<|result|>...<|/result|>"}``
    - ``think`` + ``assistant`` -> ``{"role": "assistant", "content": "<|think|>...<|/think|>\\n..."}``
    """
    messages: list[dict[str, Any]] = []
    pending_think: str | None = None

    for turn in turns:
        role = str(turn["role"])
        content = str(turn["content"])

        if role in {"system", "user"}:
            if pending_think is not None:
                messages.append({"role": "assistant", "content": f"{THINK_START}{pending_think}{THINK_END}"})
                pending_think = None
            messages.append({"role": role, "content": content})
        elif role == "history_assistant":
            if pending_think is not None:
                messages.append({"role": "assistant", "content": f"{THINK_START}{pending_think}{THINK_END}"})
                pending_think = None
            messages.append({"role": "assistant", "content": content, "trainable": False})
        elif role == "think":
            pending_think = content
        elif role == "call":
            prefix = f"{THINK_START}{pending_think}{THINK_END}" if pending_think is not None else ""
            pending_think = None
            messages.append({"role": "assistant", "content": f"{prefix}{CALL_START}{content}{CALL_END}"})
        elif role == "result":
            if pending_think is not None:
                messages.append({"role": "assistant", "content": f"{THINK_START}{pending_think}{THINK_END}"})
                pending_think = None
            messages.append({"role": "user", "content": f"{RESULT_START}{content}{RESULT_END}"})
        elif role == "assistant":
            prefix = f"{THINK_START}{pending_think}{THINK_END}\n" if pending_think is not None else ""
            pending_think = None
            messages.append({"role": "assistant", "content": f"{prefix}{content}"})

    if pending_think is not None:
        messages.append({"role": "assistant", "content": f"{THINK_START}{pending_think}{THINK_END}"})

    return messages


def encode_chat_sft_example(
    adapter: HFModelAdapter,
    turns: list[dict[str, str]],
    *,
    max_seq_len: int = 2048,
) -> tuple[list[int], list[int]]:
    """Tokenize a trajectory using the model's native chat template with -100 masking on non-assistant turns."""
    messages = turns_to_chat_messages(turns)
    render_msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
    full_text = adapter.render_messages(render_msgs, add_generation_prompt=False)

    # Locate each trainable assistant message's exact span in full_text so templates that rewrite
    # earlier turns never drift, while keeping history_assistant (trainable=False) masked to -100.
    spans: list[tuple[int, int]] = []
    eos_tok = getattr(adapter.tokenizer, "eos_token", None) or ""
    cursor = 0
    for msg in messages:
        content = str(msg["content"])
        pos = full_text.find(content, cursor)
        if pos == -1:
            continue
        end = pos + len(content)
        cursor = end
        if msg["role"] == "assistant" and msg.get("trainable", True):
            for stop_tok in (eos_tok, "<turn|>", "<|im_end|>", "<|eot_id|>", "<end_of_turn>"):
                if stop_tok and full_text.startswith(stop_tok, end):
                    end += len(stop_tok)
                    break
            spans.append((pos, end))

    try:
        enc = adapter.tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
        full_ids: list[int] = list(enc["input_ids"])
        offsets: list[tuple[int, int]] = list(enc["offset_mapping"])
        labels: list[int] = [-100] * len(full_ids)
        for cs, ce in spans:
            for ti, (ts, te) in enumerate(offsets):
                if te > cs and ts < ce:
                    labels[ti] = full_ids[ti]
    except TypeError:
        full_ids = adapter.tokenizer.encode(full_text, add_special_tokens=False)
        labels = [-100] * len(full_ids)
        for cs, ce in spans:
            start_pos = len(adapter.tokenizer.encode(full_text[:cs], add_special_tokens=False))
            end_pos = min(len(adapter.tokenizer.encode(full_text[:ce], add_special_tokens=False)), len(full_ids))
            for pos in range(start_pos, end_pos):
                labels[pos] = full_ids[pos]

    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
        labels = labels[:max_seq_len]

    return full_ids, labels


class ChatSFTDataset(Dataset[tuple[list[int], list[int]]]):
    """In-memory tokenized dataset of masked chat-template SFT trajectories."""

    def __init__(
        self,
        jsonl_path: Path,
        adapter: HFModelAdapter,
        *,
        max_examples: int | None = None,
        max_seq_len: int = 2048,
        seed: int = 42,
    ) -> None:
        rows: list[dict[str, Any]] = []
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if max_examples is not None and len(rows) > max_examples:
            rng = random.Random(seed)
            rng.shuffle(rows)
            rows = rows[:max_examples]

        self.items: list[tuple[list[int], list[int]]] = []
        for row in rows:
            ids, labels = encode_chat_sft_example(adapter, row["turns"], max_seq_len=max_seq_len)
            if any(lbl != -100 for lbl in labels):
                self.items.append((ids, labels))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.items[idx]


def _collate_sft_batch(
    batch: list[tuple[list[int], list[int]]],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    max_len = max(len(ids) for ids, _ in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for i, (ids, lbls) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lbls, dtype=torch.long)

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


@dataclass(frozen=True)
class HFLoRASFTConfig:
    model_id: str
    train_jsonl: Path
    val_jsonl: Path
    out_dir: Path
    load_in_4bit: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lr: float = 2e-4
    batch_size: int = 2
    grad_accum: int = 8
    max_steps: int = 1000
    max_examples: int | None = 16000
    max_val_examples: int = 256
    max_seq_len: int = 2048
    seed: int = 42
    init_adapter_dir: Path | None = None


def train_hf_lora_sft(cfg: HFLoRASFTConfig, *, device: torch.device | None = None) -> dict[str, Any]:
    """Train a standardized LoRA adapter on masked chat-template SFT data and save it."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    t0 = time.perf_counter()

    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    adapter = load_hf_model_and_adapter(
        cfg.model_id,
        device=dev,
        load_in_4bit=cfg.load_in_4bit,
        max_seq_len=cfg.max_seq_len,
    )
    freed = strip_non_text_towers(adapter.model)
    if cfg.load_in_4bit and dev.type == "cuda":
        freed += offload_per_layer_embeddings(adapter.model, dev)
    if freed > 0:
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Enable gradient checkpointing & input grads directly without upcasting large-vocab
    # lm_head/embed_tokens to fp32 (saves ~2.5-4 GB VRAM on 250K-vocab models).
    if hasattr(adapter.model, "gradient_checkpointing_enable"):
        adapter.model.gradient_checkpointing_enable()
    if hasattr(adapter.model, "enable_input_require_grads"):
        adapter.model.enable_input_require_grads()

    if cfg.init_adapter_dir is not None:
        from peft import PeftModel

        adapter.model = PeftModel.from_pretrained(adapter.model, str(cfg.init_adapter_dir), is_trainable=True)
    else:
        apply_text_lora(adapter, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout)
    adapter.model.config.use_cache = False

    train_ds = ChatSFTDataset(
        cfg.train_jsonl,
        adapter,
        max_examples=cfg.max_examples,
        max_seq_len=cfg.max_seq_len,
        seed=cfg.seed,
    )
    val_ds = ChatSFTDataset(
        cfg.val_jsonl,
        adapter,
        max_examples=cfg.max_val_examples,
        max_seq_len=cfg.max_seq_len,
        seed=cfg.seed + 1,
    )

    pad_id = int(adapter.tokenizer.pad_token_id or 0)
    trainable_params = [p for p in adapter.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=0.01)

    warmup_steps = max(10, int(0.05 * cfg.max_steps))

    def _lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, cfg.max_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    rng = random.Random(cfg.seed)
    indices = list(range(len(train_ds)))
    cursor = 0
    rng.shuffle(indices)

    def _next_batch() -> dict[str, torch.Tensor]:
        nonlocal cursor
        batch_items = []
        for _ in range(cfg.batch_size):
            if cursor >= len(indices):
                rng.shuffle(indices)
                cursor = 0
            batch_items.append(train_ds[indices[cursor]])
            cursor += 1
        return _collate_sft_batch(batch_items, pad_id)

    adapter.model.train()
    running_loss = 0.0
    log_every = max(50, cfg.max_steps // 10)
    amp_enabled = dev.type == "cuda"

    for step in range(cfg.max_steps):
        scale = _lr_scale(step)
        for pg in optimizer.param_groups:
            pg["lr"] = cfg.lr * scale

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(cfg.grad_accum):
            batch = _next_batch()
            input_ids = batch["input_ids"].to(dev)
            attention_mask = batch["attention_mask"].to(dev)
            labels = batch["labels"].to(dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = adapter.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out.loss / cfg.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        running_loss += step_loss

        if (step + 1) % log_every == 0 or step == cfg.max_steps - 1:
            avg_l = running_loss / (log_every if (step + 1) % log_every == 0 else ((step + 1) % log_every))
            running_loss = 0.0
            print(
                f"  [SFT step {step + 1:4d}/{cfg.max_steps}] loss={avg_l:.4f} lr={cfg.lr * scale:.2e}",
                flush=True,
            )

    # Validation loss (batch size 1 to avoid large-vocab logit OOMs on 12 GB GPUs)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    adapter.model.eval()
    val_losses: list[float] = []
    with torch.no_grad():
        for j in range(len(val_ds)):
            batch = _collate_sft_batch([val_ds[j]], pad_id)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = adapter.model(
                    input_ids=batch["input_ids"].to(dev),
                    attention_mask=batch["attention_mask"].to(dev),
                    labels=batch["labels"].to(dev),
                )
            val_losses.append(float(out.loss.item()))

    val_loss = sum(val_losses) / max(len(val_losses), 1)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    adapter.model.save_pretrained(str(cfg.out_dir))
    adapter.tokenizer.save_pretrained(str(cfg.out_dir))

    peak_vram_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2) if dev.type == "cuda" else 0.0
    elapsed = round(time.perf_counter() - t0, 1)

    metrics = {
        "model_id": cfg.model_id,
        "load_in_4bit": cfg.load_in_4bit,
        "trainable_params": adapter.num_parameters(only_trainable=True),
        "total_params": adapter.num_parameters(only_trainable=False),
        "train_examples": len(train_ds),
        "val_loss": round(val_loss, 4),
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": elapsed,
        "adapter_dir": str(cfg.out_dir),
    }
    (cfg.out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
