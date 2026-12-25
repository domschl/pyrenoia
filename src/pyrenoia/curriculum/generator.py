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

_COREF_NAMES = (
    "Elena", "Marcus", "Nadia", "Tomas", "Linnea", "Devon", "Sora", "Caleb",
    "Maren", "Oskar", "Tessa", "Dorian", "Miriam", "Felix", "Clara", "Victor",
    "Astrid", "Julian", "Priya", "Hector", "Sylvia", "Rowan", "Freya", "Gideon",
)
_COREF_PLACES = (
    "Harbor Office", "North Depot", "West Lab", "River Library", "Glass Annex", "Hill Station",
    "East Foundry", "Oak Greenhouse", "South Hangar", "Pier Warehouse", "Stone Archive", "Solar Terrace",
    "Map Room", "Tool Shed", "Bridge Tower", "Dockyard Gate", "Pine Cabin", "Atrium Desk",
)
_COREF_OBJECTS = (
    "sample box", "blueprint tube", "field ledger", "calibration kit", "brass compass", "signal relay",
    "pressure gauge", "seed canister", "copper coil", "survey satchel", "lens case", "sensor pack",
    "battery brick", "radio unit", "water flask", "glass prism", "chart folder", "cable reel",
)
_SYN_TOPICS = (
    ("evaporation", "liquid water turns into vapor when warmed"),
    ("friction", "surfaces rubbing together slow moving objects and generate heat"),
    ("insulation", "trapped air slows the transfer of heat between spaces"),
    ("erosion", "wind and flowing water gradually wear away soil and rock"),
    ("condensation", "cooled water vapor forms tiny droplets on cold surfaces"),
    ("buoyancy", "objects lighter than the fluid they displace float upward"),
    ("refraction", "light bends when it passes from one transparent medium into another"),
    ("conduction", "heat flows through solid materials from warmer regions to cooler ones"),
    ("convection", "warm fluid rises while cooler fluid sinks, transferring heat"),
    ("germination", "seeds sprout when they receive enough moisture, warmth, and oxygen"),
    ("corrosion", "exposed metal reacts chemically with oxygen and moisture over time"),
    ("diffusion", "particles spread out from high concentration toward low concentration"),
    ("inertia", "moving objects keep moving unless an outside force changes their motion"),
    ("compression", "squeezing a material reduces its volume and raises internal pressure"),
    ("resonance", "periodic pushes at an object's natural frequency amplify its vibration"),
    ("filtration", "porous media trap solid particles while letting liquid or gas pass"),
    ("oxidation", "substances lose electrons when they react with oxygen or similar agents"),
    ("reflection", "waves bounce back off smooth boundaries at a matching angle"),
    ("absorption", "materials take in incoming wave energy and often turn it into heat"),
    ("capillary action", "liquid climbs narrow tubes because adhesive forces pull it upward"),
    ("expansion", "most materials grow slightly larger when their temperature increases"),
    ("static charge", "rubbing certain insulators transfers electrons and creates attraction"),
    ("deposition", "slowed water or wind drops sediment it can no longer carry"),
    ("thermal lag", "dense materials heat up and cool down more slowly than light ones"),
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
        style = rng.randint(0, 3)
        if style == 0:
            user_txt = (
                f"{a} placed the {obj} inside the {p1}. Later that morning, {b} inspected it there "
                f"and moved it to the {p2}. Before leaving, {a} picked it up from the {p2} and stored it "
                f"in the {p3}. Where is the {obj} at the end of the day?"
            )
            think_txt = f"Track {obj}: {p1} -> {p2} ({b}) -> {p3} ({a})."
        elif style == 1:
            user_txt = (
                f"At noon, the {obj} was resting in the {p1}. {b} carried it over to the {p2} for testing, "
                f"then asked {a} to take it away. {a} brought it straight to the {p3} and locked the door. "
                f"Which location currently holds the {obj}?"
            )
            think_txt = f"Follow movements of {obj}: started {p1}, moved to {p2}, ended {p3}."
        elif style == 2:
            user_txt = (
                f"After collecting the {obj} from the {p1}, {a} handed it to {b}. "
                f"{b} temporarily set it down in the {p2} before finally delivering it to the {p3}. "
                f"Where did the {obj} end up?"
            )
            think_txt = f"{a} -> {b} moved {obj}: {p1} -> {p2} -> {p3}."
        else:
            user_txt = (
                f"Note: {a} left a {obj} in the {p1}. Someone moved it to the {p2} at 14:00, "
                f"and {b} later transferred it from there to the {p3} because it was needed upstairs. "
                f"If you need the {obj} now, where should you look?"
            )
            think_txt = f"Latest location of {obj} is {p3} after {p1} -> {p2}."
        turns = [
            Turn(role="user", content=user_txt),
            Turn(role="think", content=think_txt),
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
        style = rng.randint(0, 2)
        if style == 0:
            user_txt = (
                f"Passage: At the {place}, {name} demonstrated {topic}. "
                f"In simple terms, {explanation}. Because of this effect, engineers plan around {topic} "
                f"when designing reliable equipment.\n"
                f"Why does {name} observe {topic} at the {place}?"
            )
            ans_txt = f"{topic.capitalize()} occurs because {explanation}."
        elif style == 1:
            user_txt = (
                f"During a field review at the {place}, {name} explained that {explanation}. "
                f"Which physical principle was {name} describing, and what causes it?"
            )
            ans_txt = f"{name} was describing {topic}: {explanation}."
        else:
            user_txt = (
                f"In plain words, summarize what happens during {topic} based on this note: "
                f"\"At the {place}, {topic} is observed whenever {explanation}.\""
            )
            ans_txt = f"During {topic}, {explanation}."
        turns = [
            Turn(role="user", content=user_txt),
            Turn(role="assistant", content=ans_txt),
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
    start_idx: int = 0,
) -> int:
    if not token_ids:
        return 0
    arr = np.asarray(token_ids, dtype=dtype)
    for offset, start in enumerate(range(0, len(arr), max_tokens_per_shard)):
        chunk = arr[start : start + max_tokens_per_shard]
        path = out_dir / f"{split}_{start_idx + offset:04d}.bin"
        chunk.tofile(path)
    return int(arr.shape[0])


def _next_shard_index(out_dir: Path, split: str) -> int:
    existing = [
        p
        for p in out_dir.glob(f"{split}_*.bin")
        if ".topk_" not in p.name
    ]
    max_idx = -1
    prefix = f"{split}_"
    for p in existing:
        stem = p.stem
        if stem.startswith(prefix):
            tail = stem[len(prefix) :]
            if tail.isdigit():
                max_idx = max(max_idx, int(tail))
    return max_idx + 1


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
    append: bool = False,
) -> dict[str, int]:
    """Encode documents into raw headerless train_*.bin / val_*.bin shards for PackedShardDataset.

    When `append=True`, preserves all existing shards (and companion `.topk_*.bin` caches) and
    writes all new documents to the next `train_XXXX.bin` index.
    """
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

    if append:
        val_docs: list[str] = []
        train_docs = docs
        train_start_idx = _next_shard_index(target_dir, "train")
    else:
        n_val = max(1, int(len(docs) * val_fraction)) if len(docs) >= 2 else 0
        val_docs = docs[:n_val]
        train_docs = docs[n_val:]
        train_start_idx = 0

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
        train_ids,
        target_dir,
        "train",
        dtype=dtype,
        max_tokens_per_shard=max_tokens_per_shard,
        start_idx=train_start_idx,
    )
    val_toks = _write_split_shards(
        val_ids,
        target_dir,
        "val",
        dtype=dtype,
        max_tokens_per_shard=max_tokens_per_shard,
        start_idx=0,
    )
    meta_path = target_dir / "meta.json"
    prev_meta: dict[str, Any] = {}
    if append and meta_path.is_file():
        prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    meta = {
        "docs_train": int(prev_meta.get("docs_train", 0)) + len(train_docs),
        "docs_val": int(prev_meta.get("docs_val", 0)) + len(val_docs),
        "tokens_train": int(prev_meta.get("tokens_train", 0)) + train_toks,
        "tokens_val": int(prev_meta.get("tokens_val", 0)) + val_toks,
        "vocab_size": vocab_size,
        "dtype": "uint16" if dtype is np.uint16 else "uint32",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
