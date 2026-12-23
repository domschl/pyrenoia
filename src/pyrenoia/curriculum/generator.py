"""Tier A procedural + Tier B/C seeded llama-server data engine and binary shard packer."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from pyrenoia.curriculum.axes import COGNITIVE_AXES
from pyrenoia.curriculum.verifier import TextDeduplicator, verify_record
from pyrenoia.hf.llama_server import LlamaServerAdapter
from pyrenoia.synthetic.calc_gen import generate_calc_tasks
from pyrenoia.synthetic.dsl_gen import generate_dsl_tasks
from pyrenoia.synthetic.logic_gen import generate_logic_tasks
from pyrenoia.synthetic.retrieval_gen import generate_retrieval_tasks
from pyrenoia.tools.protocol import (
    CALL_END,
    CALL_START,
    EOS_TOKEN,
    RESULT_END,
    RESULT_START,
    THINK_END,
    THINK_START,
    Turn,
    format_turn,
)

_COREF_NAMES = ("Elena", "Marcus", "Nadia", "Tomas", "Linnea", "Devon", "Sora", "Caleb", "Maren", "Oskar")
_COREF_PLACES = ("Harbor Office", "North Depot", "West Lab", "River Library", "Glass Annex", "Hill Station")
_COREF_OBJECTS = ("sample box", "blueprint tube", "field ledger", "calibration kit", "brass compass", "signal relay")
_SYN_TOPICS = (
    ("evaporation", "liquid water turns into vapor when warmed"),
    ("friction", "surfaces rubbing together slow moving objects and generate heat"),
    ("insulation", "trapped air slows the transfer of heat between spaces"),
    ("erosion", "wind and flowing water gradually wear away soil and rock"),
    ("condensation", "cooled water vapor forms tiny droplets on cold surfaces"),
    ("buoyancy", "objects lighter than the fluid they displace float upward"),
)

_AXIS_PROMPTS: dict[str, str] = {
    "syntax_semantics": (
        "Write a clear, factual short paragraph (3-5 sentences) explaining '{topic}' "
        "in everyday language with cause and effect, followed by one comprehension Q&A pair."
    ),
    "extract_1hop": (
        "Write a concise 4-sentence passage about '{topic}' containing two concrete numbers or dates, "
        "then write one exact 1-hop question and its faithful short answer."
    ),
    "multihop": (
        "Write two short facts linking '{topic}' and '{entity}' through a shared attribute, "
        "then write one multi-hop question that requires combining both facts and its step-by-step answer."
    ),
    "coreference": (
        "Write a 4-sentence narrative about '{entity}' moving an object related to '{topic}' "
        "using pronouns (he/she/they/it), then ask where the object ends up and answer clearly."
    ),
    "formal_logic": (
        "Write a self-contained syllogism or conditional reasoning puzzle themed around '{topic}' "
        "with a clear premise list, a question, a brief logical deduction, and the exact conclusion."
    ),
    "symbolic_dsl": (
        "Write a practical multi-step quantitative word problem involving '{topic}' and '{entity}', "
        "then solve it using a concise symbolic formula and exact numeric result."
    ),
    "epistemic": (
        "Write a short factual note about '{topic}', then pose one related question whose answer is NOT "
        "present in the note, and show a disciplined abstention explaining what information is missing."
    ),
}


def _turns_to_messages(turns: list[Turn]) -> list[dict[str, str]]:
    """Group protocol Turns into canonical chat messages matching run_harness_rollout()."""
    messages: list[dict[str, str]] = []
    pending_assistant: list[str] = []

    def _flush_assistant() -> None:
        if pending_assistant:
            messages.append({"role": "assistant", "content": "".join(pending_assistant)})
            pending_assistant.clear()

    for turn in turns:
        role = turn.role
        if role == "think":
            pending_assistant.append(f"{THINK_START}{turn.content}{THINK_END}")
        elif role == "call":
            pending_assistant.append(f"{CALL_START}{turn.content}{CALL_END}")
            _flush_assistant()
        elif role == "assistant":
            pending_assistant.append(turn.content)
            _flush_assistant()
        elif role == "result":
            _flush_assistant()
            messages.append({"role": "user", "content": f"{RESULT_START}{turn.content}{RESULT_END}"})
        else:
            _flush_assistant()
            messages.append({"role": role, "content": turn.content})

    _flush_assistant()
    return messages


def format_turns_as_text(turns: list[Turn], tokenizer: Any = None) -> str:
    """Render protocol Turns matching run_harness_rollout() + StudentModelAdapter.render_messages().

    When `tokenizer` exposes a `chat_template`, renders via `apply_chat_template(..., add_generation_prompt=False)`
    for exact lockstep with Qwen/HF teacher tokenizers. Otherwise uses pyrenoia's plain protocol markers.
    """
    messages = _turns_to_messages(turns)
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        )
    return "\n".join(format_turn(Turn(role=m["role"], content=m["content"])) for m in messages)


def _gen_coreference_texts(count: int, rng: random.Random, tokenizer: Any = None) -> list[str]:
    out: list[str] = []
    for _ in range(count):
        a, b = rng.sample(_COREF_NAMES, 2)
        p1, p2, p3 = rng.sample(_COREF_PLACES, 3)
        obj = rng.choice(_COREF_OBJECTS)
        turns = [
            Turn(
                role="user",
                content=(
                    f"{a} placed the {obj} inside the {p1}. Later that morning, {b} inspected it there "
                    f"and moved it to the {p2}. Before leaving, {a} picked it up from the {p2} and stored it "
                    f"in the {p3}. Where is the {obj} at the end of the day?"
                ),
            ),
            Turn(role="think", content=f"Track {obj}: {p1} -> {p2} ({b}) -> {p3} ({a})."),
            Turn(role="assistant", content=f"The {obj} is in the {p3}."),
        ]
        out.append(format_turns_as_text(turns, tokenizer=tokenizer))
    return out


def _gen_syntax_semantics_texts(count: int, rng: random.Random, tokenizer: Any = None) -> list[str]:
    out: list[str] = []
    for _ in range(count):
        topic, explanation = rng.choice(_SYN_TOPICS)
        name = rng.choice(_COREF_NAMES)
        place = rng.choice(_COREF_PLACES)
        turns = [
            Turn(
                role="user",
                content=(
                    f"Passage: At the {place}, {name} demonstrated {topic}. "
                    f"In simple terms, {explanation}. Because of this effect, engineers plan around {topic} "
                    f"when designing reliable equipment.\n"
                    f"Why does {name} observe {topic} at the {place}?"
                ),
            ),
            Turn(role="assistant", content=f"{topic.capitalize()} occurs because {explanation}."),
        ]
        out.append(format_turns_as_text(turns, tokenizer=tokenizer))
    return out


def generate_tier_a_axis_texts(
    axis: str,
    count: int,
    *,
    seed: int = 42,
    tokenizer: Any = None,
) -> list[str]:
    """Generate verified CPU procedural training texts for any of the 7 cognitive axes."""
    if axis not in COGNITIVE_AXES:
        raise ValueError(f"Unknown cognitive axis {axis!r}; expected one of {COGNITIVE_AXES}")
    rng = random.Random(seed)

    if axis == "formal_logic":
        tasks = generate_logic_tasks(count, depths=(2, 3, 4), split="train", seed=seed, cot=True, open_vocab=True)
        return [format_turns_as_text(t.turns, tokenizer=tokenizer) for t in tasks]

    if axis == "symbolic_dsl":
        n_dsl = count // 2
        n_calc = count - n_dsl
        dsl_tasks = generate_dsl_tasks(n_dsl, seed=seed, varied=True)
        calc_tasks = generate_calc_tasks(n_calc, seed=seed + 1, varied=True)
        out = [format_turns_as_text(t.turns, tokenizer=tokenizer) for t in dsl_tasks]
        out.extend(format_turns_as_text(t.turns, tokenizer=tokenizer) for t in calc_tasks)
        return out

    if axis in {"extract_1hop", "multihop", "epistemic"}:
        # generate_retrieval_tasks produces balanced 1-hop, 2-hop, retrieval+calc, and abstention
        ret_tasks = generate_retrieval_tasks(count * 4, seed=seed, split="train", varied=True)
        if axis == "extract_1hop":
            selected = [t for t in ret_tasks if t.category == "retrieval_1hop"]
        elif axis == "multihop":
            selected = [t for t in ret_tasks if t.category in {"retrieval_2hop", "retrieval_calc"}]
        else:
            selected = [t for t in ret_tasks if t.should_abstain]
        return [format_turns_as_text(t.turns, tokenizer=tokenizer) for t in selected[:count]]

    if axis == "coreference":
        return _gen_coreference_texts(count, rng, tokenizer=tokenizer)

    return _gen_syntax_semantics_texts(count, rng, tokenizer=tokenizer)


class SeededLlamaGenerator:
    """Concurrent seeded synthetic data generator backed by llama-server (-np N)."""

    def __init__(
        self,
        adapter_or_target: LlamaServerAdapter | str | Path,
        *,
        concurrency: int = 4,
        deduplicator: TextDeduplicator | None = None,
    ) -> None:
        self.concurrency = max(1, int(concurrency))
        if isinstance(adapter_or_target, LlamaServerAdapter):
            self.adapter = adapter_or_target
        else:
            self.adapter = LlamaServerAdapter(
                adapter_or_target,
                extra_server_args=("-np", str(self.concurrency)),
            )
        self.deduplicator = deduplicator or TextDeduplicator()

    def _build_prompt(self, axis: str, seed: dict[str, str]) -> str:
        template = _AXIS_PROMPTS.get(axis, _AXIS_PROMPTS["syntax_semantics"])
        topic = seed.get("topic", "everyday physics")
        entity = seed.get("entity", "Elena")
        return template.format(topic=topic, entity=entity)

    def _run_one(
        self,
        axis: str,
        seed: dict[str, str],
        temperature: float,
        max_new_tokens: int,
    ) -> str | None:
        messages = [
            {"role": "system", "content": "You generate clean, concise, strictly factual training examples."},
            {"role": "user", "content": self._build_prompt(axis, seed)},
        ]
        res = self.adapter.generate_turn(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop_strings=(),
        )
        ok, _reason = verify_record(res.text)
        if not ok:
            return None
        return res.text.strip()

    def generate_batch(
        self,
        axis: str,
        seeds: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
    ) -> list[str]:
        if axis not in COGNITIVE_AXES:
            raise ValueError(f"Unknown cognitive axis {axis!r}")
        raw_results: list[str] = []
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futs = [
                pool.submit(self._run_one, axis, s, temperature, max_new_tokens)
                for s in seeds
            ]
            for fut in as_completed(futs):
                text = fut.result()
                if text is not None:
                    raw_results.append(text)
        return self.deduplicator.filter_unique(raw_results)


def _encode_text_ids(tokenizer: Any, text: str) -> list[int]:
    enc = tokenizer.encode(text)
    if hasattr(enc, "ids"):
        return list(enc.ids)
    return list(enc)


def _write_split_shards(
    token_ids: list[int],
    out_dir: Path,
    split: str,
    *,
    dtype: type[np.unsignedinteger[Any]],
    max_tokens_per_shard: int,
) -> int:
    if not token_ids:
        return 0
    arr = np.asarray(token_ids, dtype=dtype)
    for shard_idx, start in enumerate(range(0, len(arr), max_tokens_per_shard)):
        chunk = arr[start : start + max_tokens_per_shard]
        path = out_dir / f"{split}_{shard_idx:04d}.bin"
        chunk.tofile(path)
    return int(arr.shape[0])


def pack_texts_to_shards(
    texts: Iterable[str],
    out_dir: str | Path,
    tokenizer: Any,
    *,
    vocab_size: int,
    val_fraction: float = 0.05,
    max_tokens_per_shard: int = 4_000_000,
    eos_token_id: int | None = None,
    seed: int = 42,
) -> dict[str, int]:
    """Encode documents into raw headerless train_*.bin / val_*.bin shards for PackedShardDataset."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    dtype: type[np.unsignedinteger[Any]] = np.uint16 if vocab_size <= 65535 else np.uint32

    if eos_token_id is None:
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            eos_id: int | None = int(tok_eos)
        elif hasattr(tokenizer, "token_to_id"):
            cid = tokenizer.token_to_id(EOS_TOKEN)
            eos_id = int(cid) if cid is not None else None
        else:
            eos_id = None
    else:
        eos_id = int(eos_token_id)

    docs = [t for t in texts if t and t.strip()]
    rng = random.Random(seed)
    rng.shuffle(docs)

    n_val = max(1, int(len(docs) * val_fraction)) if len(docs) >= 2 else 0
    val_docs = docs[:n_val]
    train_docs = docs[n_val:]

    train_ids: list[int] = []
    for doc in train_docs:
        ids = _encode_text_ids(tokenizer, doc)
        if not ids:
            continue
        train_ids.extend(ids)
        if eos_id is not None:
            train_ids.append(eos_id)

    val_ids: list[int] = []
    for doc in val_docs:
        ids = _encode_text_ids(tokenizer, doc)
        if not ids:
            continue
        val_ids.extend(ids)
        if eos_id is not None:
            val_ids.append(eos_id)

    train_toks = _write_split_shards(
        train_ids, target_dir, "train", dtype=dtype, max_tokens_per_shard=max_tokens_per_shard
    )
    val_toks = _write_split_shards(
        val_ids, target_dir, "val", dtype=dtype, max_tokens_per_shard=max_tokens_per_shard
    )
    meta = {
        "docs_train": len(train_docs),
        "docs_val": len(val_docs),
        "tokens_train": train_toks,
        "tokens_val": val_toks,
        "vocab_size": vocab_size,
        "dtype": "uint16" if dtype is np.uint16 else "uint32",
    }
    (target_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
