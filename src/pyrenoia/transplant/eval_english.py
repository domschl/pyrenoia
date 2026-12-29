"""Pure-English Gate 1 evaluation for Epoch 4 transplanted Qwen3 models."""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3ForCausalLM

from pyrenoia.curriculum.probes import generate_diagnostic_probes
from pyrenoia.train.data import PackedShardDataset

_QUALITATIVE_PROMPTS = (
    "In summary, the water cycle connects evaporation, condensation, and precipitation because",
    "When comparing a democracy with an absolute monarchy, the key difference in how laws are made is that",
    "She picked up the dusty brass key from the table, unlocked the wooden box, and discovered",
)

_PROBE_AXES = ("syntax_semantics", "extract_1hop", "multihop", "coreference")


def _normalize_text(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, ground_truth: str) -> float:
    return 1.0 if _normalize_text(prediction) == _normalize_text(ground_truth) else 0.0


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = _normalize_text(prediction).split()
    gold_tokens = _normalize_text(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def _load_squad_answerable(hf_cache_dir: Path, max_tasks: int, seed: int) -> list[dict[str, Any]]:
    parquet_path = hf_cache_dir / "rajpurkar/squad_v2/squad_v2/validation-00000-of-00001.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"SQuAD v2 validation parquet not found: {parquet_path}")
    table = pq.read_table(parquet_path, columns=["context", "question", "answers"])
    rows: list[dict[str, Any]] = []
    for ctx, q, ans in zip(
        table["context"].to_pylist(),
        table["question"].to_pylist(),
        table["answers"].to_pylist(),
        strict=True,
    ):
        texts = ans.get("text", []) if isinstance(ans, dict) else []
        if texts:
            rows.append({"context": ctx, "question": q, "answers": list(texts)})
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:max_tasks]


@torch.no_grad()
def _greedy_generate(
    model: Qwen3ForCausalLM,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int,
    device: torch.device,
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return text.strip()


def _is_echo(response: str, prompt: str, shingle_n: int = 5, min_words: int = 10) -> bool:
    r_words = _normalize_text(response).split()
    p_words = _normalize_text(prompt).split()
    if len(r_words) < max(shingle_n, min_words) or len(p_words) < shingle_n:
        return False
    p_shingles = {tuple(p_words[i : i + shingle_n]) for i in range(len(p_words) - shingle_n + 1)}
    r_shingles = [tuple(r_words[i : i + shingle_n]) for i in range(len(r_words) - shingle_n + 1)]
    hits = sum(1 for sh in r_shingles if sh in p_shingles)
    return (hits / max(1, len(r_shingles))) > 0.6


def _extract_plain_probe_prompt(prompt: str) -> str:
    """Strip any protocol hints so Gate 1 probes test pure English reading comprehension."""
    cleaned = re.sub(r"<\|[^|]+\|>", "", prompt)
    cleaned = cleaned.replace("Return only the answer.", "").strip()
    return f"{cleaned}\nAnswer briefly:"


def evaluate_english_gate1(
    model_path: str | Path,
    val_shard_dir: str | Path,
    *,
    hf_cache_dir: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    squad_tasks: int = 50,
    probes_per_axis: int = 12,
    val_batches: int = 32,
    val_seq_len: int = 1024,
    seed: int = 9999,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate a Qwen3 model on unseen English val loss, plain SQuAD v2, and English probes."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok_src = str(tokenizer_path or model_path)
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = Qwen3ForCausalLM.from_pretrained(str(model_path), torch_dtype=dtype).to(device)
    model.eval()

    # 1. Unseen English val_loss / PPL
    val_ds = PackedShardDataset(val_shard_dir, split="val", vocab_size=151936)
    rng = np.random.default_rng(seed)
    total_ce = 0.0
    use_bf16 = device.type == "cuda"
    with torch.no_grad():
        for _ in range(val_batches):
            seqs = val_ds.sample_sequences(1, val_seq_len, rng).to(device, non_blocking=True)
            x = seqs[:, :-1]
            y = seqs[:, 1:]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(input_ids=x, use_cache=False).logits
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
            total_ce += float(loss.item())
    val_ce = total_ce / max(1, val_batches)
    val_ppl = math.exp(min(20.0, val_ce))

    # 2. Plain-text SQuAD v2 answerable (no tools)
    squad_em = 0.0
    squad_f1 = 0.0
    squad_n = 0
    if hf_cache_dir is not None:
        tasks = _load_squad_answerable(Path(hf_cache_dir), max_tasks=squad_tasks, seed=seed)
        squad_n = len(tasks)
        for task in tasks:
            prompt = (
                f"Context: {task['context']}\n\n"
                f"Question: {task['question']}\n"
                "Answer concisely using only words from the context:\nAnswer:"
            )
            pred = _greedy_generate(model, tokenizer, prompt, max_new_tokens=32, device=device)
            pred_line = pred.splitlines()[0].strip() if pred else ""
            squad_em += max(exact_match(pred_line, g) for g in task["answers"])
            squad_f1 += max(token_f1(pred_line, g) for g in task["answers"])
        if squad_n > 0:
            squad_em /= squad_n
            squad_f1 /= squad_n

    # 3. Unseen plain-English probes
    probes = generate_diagnostic_probes(n_per_axis=probes_per_axis, seed=seed)
    axis_scores: dict[str, list[float]] = {a: [] for a in _PROBE_AXES}
    for probe in probes:
        if probe.axis not in axis_scores:
            continue
        prompt = _extract_plain_probe_prompt(probe.prompt)
        pred = _greedy_generate(model, tokenizer, prompt, max_new_tokens=48, device=device)
        first_line = pred.splitlines()[0].strip() if pred else ""
        if _is_echo(first_line, prompt):
            score = 0.0
        else:
            norm_pred = _normalize_text(first_line)
            expected = _normalize_text(str(probe.expected_answer))
            if expected and expected in norm_pred:
                score = 1.0
            else:
                score = token_f1(first_line, str(probe.expected_answer))
        axis_scores[probe.axis].append(score)

    probe_axis_means = {
        a: round(sum(vals) / len(vals), 4) if vals else 0.0 for a, vals in axis_scores.items()
    }
    probe_mean = (
        sum(probe_axis_means.values()) / len(probe_axis_means) if probe_axis_means else 0.0
    )

    # 4. Qualitative free-prose continuations
    continuations: list[dict[str, str]] = []
    for prompt in _QUALITATIVE_PROMPTS:
        gen = _greedy_generate(model, tokenizer, prompt, max_new_tokens=48, device=device)
        continuations.append({"prompt": prompt, "completion": gen})

    return {
        "model_path": str(model_path),
        "val_ce": round(val_ce, 5),
        "val_ppl": round(val_ppl, 3),
        "squad_n": squad_n,
        "squad_em": round(squad_em, 4),
        "squad_f1": round(squad_f1, 4),
        "probe_axis_means": probe_axis_means,
        "probe_mean": round(probe_mean, 4),
        "continuations": continuations,
    }
