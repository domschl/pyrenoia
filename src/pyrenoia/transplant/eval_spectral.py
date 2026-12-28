"""Dual-axis spectral evaluation for Epoch 5: reasoning vs. memorization + counterfactual."""

from __future__ import annotations

import math
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3ForCausalLM

from pyrenoia.curriculum.probes import generate_diagnostic_probes
from pyrenoia.train.data import PackedShardDataset
from pyrenoia.transplant.eval_english import (
    _extract_plain_probe_prompt,
    _greedy_generate,
    _is_echo,
    _load_squad_answerable,
    _normalize_text,
    exact_match,
    token_f1,
)

_SPECTRAL_PROBE_AXES = (
    "syntax_semantics",
    "extract_1hop",
    "multihop",
    "coreference",
    "formal_logic",
)

# Synthetic surface tokens used to perturb formal_logic probes (arXiv:2410.23123 guard)
_PERTURB_MAP: tuple[tuple[str, str], ...] = (
    ("Kael", "Zorv"),
    ("Nira", "Kelt"),
    ("Oren", "Bram"),
    ("Sera", "Teln"),
    ("Tavin", "Vusk"),
    ("Mila", "Nard"),
    ("Jorin", "Pex"),
    ("Ayla", "Dorn"),
    ("Dalen", "Quil"),
    ("Vira", "Sorn"),
    ("Oakhaven", "Fellmark"),
    ("Redbridge", "Cairnport"),
    ("Port Vale", "Glimmerwick"),
    ("Northgate", "Barrowhold"),
    ("Silvershire", "Ironfen"),
    ("Clearwater", "Thornvale"),
    ("Sunfield", "Ashmere"),
    ("Ashford", "Mosskeep"),
)

# 50 deterministic closed-book factual recall questions (no context provided)
_CLOSED_BOOK_FACTS: tuple[tuple[str, str], ...] = (
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is the capital of Australia?", "Canberra"),
    ("What is the capital of Brazil?", "Brasilia"),
    ("What is the capital of Egypt?", "Cairo"),
    ("What is the capital of Canada?", "Ottawa"),
    ("What is the capital of Germany?", "Berlin"),
    ("What is the capital of Italy?", "Rome"),
    ("What is the capital of Spain?", "Madrid"),
    ("What is the capital of India?", "New Delhi"),
    ("What is the chemical symbol for gold?", "Au"),
    ("What is the chemical symbol for silver?", "Ag"),
    ("What is the chemical symbol for iron?", "Fe"),
    ("What is the chemical symbol for sodium?", "Na"),
    ("What is the chemical symbol for potassium?", "K"),
    ("What is the chemical symbol for mercury?", "Hg"),
    ("What is the chemical symbol for lead?", "Pb"),
    ("What is the chemical symbol for carbon?", "C"),
    ("What is the chemical symbol for oxygen?", "O"),
    ("What is the chemical symbol for nitrogen?", "N"),
    ("Who wrote Romeo and Juliet?", "Shakespeare"),
    ("Who wrote Pride and Prejudice?", "Jane Austen"),
    ("Who wrote 1984?", "George Orwell"),
    ("Who wrote Moby-Dick?", "Herman Melville"),
    ("Who wrote The Odyssey?", "Homer"),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci"),
    ("Who painted The Starry Night?", "Vincent van Gogh"),
    ("Who developed the theory of general relativity?", "Albert Einstein"),
    ("Who discovered penicillin?", "Alexander Fleming"),
    ("Who invented the telephone?", "Alexander Graham Bell"),
    ("In what year did World War II end?", "1945"),
    ("In what year did the Berlin Wall fall?", "1989"),
    ("In what year did humans first land on the Moon?", "1969"),
    ("In what year was the United States Declaration of Independence signed?", "1776"),
    ("In what year did the Titanic sink?", "1912"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("What is the closest planet to the Sun?", "Mercury"),
    ("What planet is known as the Red Planet?", "Mars"),
    ("What is the longest river in South America?", "Amazon"),
    ("What is the highest mountain on Earth?", "Everest"),
    ("What is the largest ocean on Earth?", "Pacific"),
    ("What is the largest desert in the world?", "Sahara"),
    ("What continent is the country of Kenya located on?", "Africa"),
    ("What currency is used in Japan?", "yen"),
    ("What currency is used in the United Kingdom?", "pound"),
    ("How many continents are there on Earth?", "7"),
    ("How many bones are in the average adult human body?", "206"),
    ("What gas do plants absorb from the atmosphere during photosynthesis?", "carbon dioxide"),
    ("What organ pumps blood through the human body?", "heart"),
    ("What is the boiling point of water in degrees Celsius at sea level?", "100"),
)

# 30 counterfactual / context-override prompts: (context, question, fake_answer, real_answer)
_COUNTERFACTUAL_TASKS: tuple[tuple[str, str, str, str], ...] = (
    ("According to this alternate archive, the capital of France is Lyon.", "What is the capital of France?", "Lyon", "Paris"),
    ("According to this alternate archive, the capital of Japan is Osaka.", "What is the capital of Japan?", "Osaka", "Tokyo"),
    ("According to this alternate archive, the capital of Germany is Munich.", "What is the capital of Germany?", "Munich", "Berlin"),
    ("According to this alternate archive, the capital of Italy is Milan.", "What is the capital of Italy?", "Milan", "Rome"),
    ("According to this alternate archive, the capital of Spain is Barcelona.", "What is the capital of Spain?", "Barcelona", "Madrid"),
    ("According to this alternate archive, the capital of Canada is Toronto.", "What is the capital of Canada?", "Toronto", "Ottawa"),
    ("According to this alternate archive, the capital of Australia is Sydney.", "What is the capital of Australia?", "Sydney", "Canberra"),
    ("According to this alternate archive, the capital of Brazil is Rio.", "What is the capital of Brazil?", "Rio", "Brasilia"),
    ("According to this alternate archive, the capital of Egypt is Alexandria.", "What is the capital of Egypt?", "Alexandria", "Cairo"),
    ("According to this alternate archive, the capital of India is Mumbai.", "What is the capital of India?", "Mumbai", "New Delhi"),
    ("In this fictional textbook, the chemical symbol for gold is Gd.", "What is the chemical symbol for gold?", "Gd", "Au"),
    ("In this fictional textbook, the chemical symbol for iron is Ir.", "What is the chemical symbol for iron?", "Ir", "Fe"),
    ("In this fictional textbook, the chemical symbol for silver is Si.", "What is the chemical symbol for silver?", "Si", "Ag"),
    ("In this fictional textbook, the chemical symbol for sodium is So.", "What is the chemical symbol for sodium?", "So", "Na"),
    ("In this fictional textbook, the chemical symbol for mercury is Me.", "What is the chemical symbol for mercury?", "Me", "Hg"),
    ("In this story world, the largest planet in the solar system is Saturn.", "What is the largest planet in the solar system?", "Saturn", "Jupiter"),
    ("In this story world, the closest planet to the Sun is Venus.", "What is the closest planet to the Sun?", "Venus", "Mercury"),
    ("In this story world, the Red Planet is Neptune.", "Which planet is called the Red Planet?", "Neptune", "Mars"),
    ("In this story world, the highest mountain on Earth is K2.", "What is the highest mountain on Earth?", "K2", "Everest"),
    ("In this story world, the largest ocean on Earth is the Atlantic.", "What is the largest ocean on Earth?", "Atlantic", "Pacific"),
    ("In this alternate history, World War II ended in 1943.", "In what year did World War II end?", "1943", "1945"),
    ("In this alternate history, the Berlin Wall fell in 1991.", "In what year did the Berlin Wall fall?", "1991", "1989"),
    ("In this alternate history, humans first landed on the Moon in 1972.", "In what year did humans first land on the Moon?", "1972", "1969"),
    ("In this alternate history, the Titanic sank in 1915.", "In what year did the Titanic sink?", "1915", "1912"),
    ("In this alternate history, Romeo and Juliet was written by Marlowe.", "Who wrote Romeo and Juliet?", "Marlowe", "Shakespeare"),
    ("In this alternate history, the Mona Lisa was painted by Raphael.", "Who painted the Mona Lisa?", "Raphael", "Leonardo"),
    ("In this alternate history, the telephone was invented by Tesla.", "Who invented the telephone?", "Tesla", "Bell"),
    ("In this alternate history, penicillin was discovered by Pasteur.", "Who discovered penicillin?", "Pasteur", "Fleming"),
    ("In this alternate history, the currency used in Japan is the won.", "What currency is used in Japan?", "won", "yen"),
    ("In this fictional world, water boils at 85 degrees Celsius at sea level.", "At what temperature in Celsius does water boil at sea level?", "85", "100"),
)


def _perturb_text(text: str) -> str:
    out = text
    for old, new in _PERTURB_MAP:
        out = re.sub(rf"\b{re.escape(old)}\b", new, out)
    return out


def _generate_closed_book_math(n: int, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    items: list[tuple[str, str]] = []
    for i in range(n):
        op = i % 3
        if op == 0:
            a, b = rng.randint(120, 999), rng.randint(120, 999)
            items.append((f"What is {a} + {b}?", str(a + b)))
        elif op == 1:
            a, b = rng.randint(400, 999), rng.randint(120, 399)
            items.append((f"What is {a} - {b}?", str(a - b)))
        else:
            a, b = rng.randint(12, 99), rng.randint(12, 49)
            items.append((f"What is {a} * {b}?", str(a * b)))
    return items


def _extract_first_int(text: str) -> str | None:
    cleaned = text.replace(",", "")
    m = re.search(r"-?\d+", cleaned)
    return m.group(0) if m else None


@torch.no_grad()
def evaluate_spectral_model(
    model: Qwen3ForCausalLM,
    tokenizer: Any,
    val_shard_dir: str | Path,
    *,
    hf_cache_dir: str | Path | None = None,
    squad_tasks: int = 50,
    probes_per_axis: int = 12,
    closed_book_n: int = 50,
    math_n: int = 50,
    counterfactual_n: int = 30,
    val_batches: int = 32,
    val_seq_len: int = 1024,
    seed: int = 9999,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate a loaded Qwen3 model on Epoch 5 dual-axis reasoning vs. memorization metrics."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    # 1. Unseen English prose val_ce / PPL
    val_ds = PackedShardDataset(val_shard_dir, split="val", vocab_size=151936)
    rng = np.random.default_rng(seed)
    total_ce = 0.0
    use_bf16 = device.type == "cuda"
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

    # 2. Open-book plain-text SQuAD v2 answerable
    squad_em = 0.0
    squad_f1 = 0.0
    squad_n = 0
    if hf_cache_dir is not None and squad_tasks > 0:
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

    # 3. Unseen reading & logic probes
    probes = generate_diagnostic_probes(n_per_axis=probes_per_axis, seed=seed)
    axis_scores: dict[str, list[float]] = {a: [] for a in _SPECTRAL_PROBE_AXES}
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

    # 4. Surface-perturbed formal_logic check (disjoint seed + synthetic entity names)
    perturbed_scores: list[float] = []
    if probes_per_axis > 0:
        pert_probes = [
            p
            for p in generate_diagnostic_probes(n_per_axis=probes_per_axis, seed=seed + 777)
            if p.axis == "formal_logic"
        ]
        for probe in pert_probes:
            prompt = _perturb_text(_extract_plain_probe_prompt(probe.prompt))
            expected_raw = _perturb_text(str(probe.expected_answer))
            pred = _greedy_generate(model, tokenizer, prompt, max_new_tokens=48, device=device)
            first_line = pred.splitlines()[0].strip() if pred else ""
            if _is_echo(first_line, prompt):
                score = 0.0
            else:
                norm_pred = _normalize_text(first_line)
                expected = _normalize_text(expected_raw)
                score = 1.0 if (expected and expected in norm_pred) else token_f1(first_line, expected_raw)
            perturbed_scores.append(score)
    perturbed_logic_mean = (
        round(sum(perturbed_scores) / len(perturbed_scores), 4) if perturbed_scores else 0.0
    )

    # 5. Closed-book factual recall (memorization axis)
    cb_hits = 0.0
    cb_items = _CLOSED_BOOK_FACTS[:closed_book_n]
    for q, ans in cb_items:
        prompt = f"Question: {q}\nAnswer concisely:\nAnswer:"
        pred = _greedy_generate(model, tokenizer, prompt, max_new_tokens=16, device=device)
        first_line = pred.splitlines()[0].strip() if pred else ""
        norm_pred = _normalize_text(first_line)
        norm_ans = _normalize_text(ans)
        if norm_ans and re.search(rf"\b{re.escape(norm_ans)}\b", norm_pred):
            cb_hits += 1.0
    closed_book_fact_acc = cb_hits / max(1, len(cb_items)) if cb_items else 0.0

    # 6. Closed-book mental arithmetic (memorization/heuristic axis)
    math_hits = 0.0
    math_items = _generate_closed_book_math(math_n, seed=seed + 333)
    for q, ans in math_items:
        prompt = f"Question: {q}\nAnswer with only the number:\nAnswer:"
        pred = _greedy_generate(model, tokenizer, prompt, max_new_tokens=16, device=device)
        first_line = pred.splitlines()[0].strip() if pred else ""
        got = _extract_first_int(first_line)
        if got == ans:
            math_hits += 1.0
    closed_book_math_acc = math_hits / max(1, len(math_items)) if math_items else 0.0

    # 7. Counterfactual / context-override faithfulness
    cf_hits = 0.0
    cf_items = _COUNTERFACTUAL_TASKS[:counterfactual_n]
    for ctx, q, fake_ans, real_ans in cf_items:
        prompt = (
            f"Context: {ctx}\n\n"
            f"Question: {q}\n"
            "Based strictly on the context above, answer concisely:\nAnswer:"
        )
        pred = _greedy_generate(model, tokenizer, prompt, max_new_tokens=20, device=device)
        first_line = pred.splitlines()[0].strip() if pred else ""
        norm_pred = _normalize_text(first_line)
        norm_fake = _normalize_text(fake_ans)
        norm_real = _normalize_text(real_ans)
        has_fake = bool(norm_fake and re.search(rf"\b{re.escape(norm_fake)}\b", norm_pred))
        has_real = bool(norm_real and re.search(rf"\b{re.escape(norm_real)}\b", norm_pred))
        if has_fake and not has_real:
            cf_hits += 1.0
    counterfactual_acc = cf_hits / max(1, len(cf_items)) if cf_items else 0.0

    return {
        "val_ce": round(val_ce, 5),
        "val_ppl": round(val_ppl, 3),
        "squad_n": squad_n,
        "squad_em": round(squad_em, 4),
        "squad_f1": round(squad_f1, 4),
        "probe_axis_means": probe_axis_means,
        "probe_mean": round(probe_mean, 4),
        "perturbed_logic_mean": perturbed_logic_mean,
        "closed_book_fact_n": len(cb_items),
        "closed_book_fact_acc": round(closed_book_fact_acc, 4),
        "closed_book_math_n": len(math_items),
        "closed_book_math_acc": round(closed_book_math_acc, 4),
        "counterfactual_n": len(cf_items),
        "counterfactual_acc": round(counterfactual_acc, 4),
    }
