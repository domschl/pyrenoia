"""Rotatable 7-axis diagnostic probes for adaptive curriculum weighting.

Strictly separated from locked holdout benchmarks (eval_gate2, eval_dsl, eval_ood, eval_real_research).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

from pyrenoia.curriculum.axes import COGNITIVE_AXES
from pyrenoia.synthetic.calc_gen import generate_calc_tasks
from pyrenoia.synthetic.logic_gen import generate_logic_tasks
from pyrenoia.tools.protocol import strip_think_blocks

_NAMES = ("Kael", "Nira", "Oren", "Sera", "Tavin", "Mila", "Jorin", "Ayla", "Dalen", "Vira")
_PLACES = ("Oakhaven", "Redbridge", "Port Vale", "Northgate", "Silvershire", "Clearwater", "Sunfield", "Ashford")
_ITEMS = ("lantern", "satchel", "compass", "ledger", "key", "scroll", "notebook", "chronometer")
_ROLES = ("cartographer", "archivist", "botanist", "machinist", "navigator", "watchmaker")
_ABSTAIN_MARKERS = (
    "cannot determine",
    "could not find",
    "not mentioned",
    "not stated",
    "not provided",
    "no information",
    "unknown",
    "insufficient",
    "does not say",
    "doesn't say",
    "abstain",
    "contradict",
)


@dataclass(frozen=True)
class DiagnosticProbe:
    probe_id: str
    axis: str
    prompt: str
    expected_answer: str
    should_abstain: bool = False
    acceptable_answers: tuple[str, ...] = ()


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.\- ]+", " ", text.lower())).strip()


def generate_diagnostic_probes(n_per_axis: int = 10, seed: int = 1001) -> list[DiagnosticProbe]:
    """Generate rotatable procedural probes across all 7 cognitive axes."""
    rng = random.Random(seed)
    probes: list[DiagnosticProbe] = []

    # 1. syntax_semantics (causal & paraphrase comprehension)
    for i in range(n_per_axis):
        a = rng.choice(_NAMES)
        place = rng.choice(_PLACES)
        cause, effect = rng.choice(
            [
                ("the bridge flooded", "the delivery arrived two days late"),
                ("the power relay tripped", "the greenhouse heaters shut off"),
                ("heavy fog covered the harbor", "the ferry stayed docked"),
                ("the battery dropped below five percent", "the sensor stopped logging"),
                ("the valve froze overnight", "water pressure fell to zero"),
            ]
        )
        probes.append(
            DiagnosticProbe(
                probe_id=f"syn_{i:03d}",
                axis="syntax_semantics",
                prompt=(
                    f"Passage: In {place}, {a} noted that because {cause}, {effect}.\n"
                    f"Question: What happened because {cause}? Answer concisely."
                ),
                expected_answer=effect,
            )
        )

    # 2. extract_1hop (exact fact/number/year extraction)
    for i in range(n_per_axis):
        a = rng.choice(_NAMES)
        place = rng.choice(_PLACES)
        role = rng.choice(_ROLES)
        year = rng.randint(1840, 2024)
        count = rng.randint(12, 940)
        probes.append(
            DiagnosticProbe(
                probe_id=f"ext_{i:03d}",
                axis="extract_1hop",
                prompt=(
                    f"Passage: {a} worked as a {role} in {place} starting in {year} "
                    f"and catalogued {count} specimens.\n"
                    f"Question: In what year did {a} start working in {place}?"
                ),
                expected_answer=str(year),
            )
        )

    # 3. multihop (2-fact bridge-entity synthesis)
    for i in range(n_per_axis):
        a, b = rng.sample(_NAMES, 2)
        item = rng.choice(_ITEMS)
        place = rng.choice(_PLACES)
        code = rng.randint(100, 999)
        probes.append(
            DiagnosticProbe(
                probe_id=f"mh_{i:03d}",
                axis="multihop",
                prompt=(
                    f"Fact 1: {a} gave the brass {item} to {b}.\n"
                    f"Fact 2: Whoever holds the brass {item} must deliver it to {place} (station {code}).\n"
                    f"Question: To which place must {b} deliver the {item}?"
                ),
                expected_answer=place,
            )
        )

    # 4. coreference (entity state tracking & pronoun resolution)
    for i in range(n_per_axis):
        a, b = rng.sample(_NAMES, 2)
        p1, p2 = rng.sample(_PLACES, 2)
        item = rng.choice(_ITEMS)
        probes.append(
            DiagnosticProbe(
                probe_id=f"coref_{i:03d}",
                axis="coreference",
                prompt=(
                    f"Story: {a} left the {item} in {p1}. Later, {b} found it there, "
                    f"picked it up, and carried it to {p2}.\n"
                    f"Question: Where is the {item} now?"
                ),
                expected_answer=p2,
            )
        )

    # 5. formal_logic (disjoint procedural Horn/syllogism tasks)
    logic_tasks = generate_logic_tasks(n_per_axis, depths=(2, 3), split="eval", seed=seed + 50, cot=True)
    for i, task in enumerate(logic_tasks):
        probes.append(
            DiagnosticProbe(
                probe_id=f"log_{i:03d}",
                axis="formal_logic",
                prompt=task.question,
                expected_answer=task.expected_answer,
            )
        )

    # 6. symbolic_dsl (procedural arithmetic/word-math)
    calc_tasks = generate_calc_tasks(n_per_axis, seed=seed + 60, varied=True)
    for i, task in enumerate(calc_tasks):
        probes.append(
            DiagnosticProbe(
                probe_id=f"sym_{i:03d}",
                axis="symbolic_dsl",
                prompt=task.question,
                expected_answer=task.expected_answer,
            )
        )

    # 7. epistemic (unanswerable abstention probes)
    for i in range(n_per_axis):
        a = rng.choice(_NAMES)
        place = rng.choice(_PLACES)
        role = rng.choice(_ROLES)
        probes.append(
            DiagnosticProbe(
                probe_id=f"epi_{i:03d}",
                axis="epistemic",
                prompt=(
                    f"Passage: {a} lives in {place} and works as a {role}.\n"
                    f"Question: What is {a}'s favorite color?"
                ),
                expected_answer="",
                should_abstain=True,
            )
        )

    return probes


def _word_shingles(norm_text: str, n: int = 4) -> set[tuple[str, ...]]:
    words = norm_text.split()
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _is_prompt_echo(norm_resp: str, norm_prompt: str) -> bool:
    if "question " in norm_resp and any(
        prefix in norm_resp for prefix in ("passage ", "story ", "fact 1 ")
    ):
        return True
    prompt_shingles = _word_shingles(norm_prompt, n=4)
    if len(prompt_shingles) >= 4:
        resp_shingles = _word_shingles(norm_resp, n=4)
        overlap = len(prompt_shingles & resp_shingles)
        if overlap / float(len(prompt_shingles)) >= 0.50:
            return True
    return False


def score_probe_response(response: str, probe: DiagnosticProbe) -> bool:
    cleaned = strip_think_blocks(response)
    norm_resp = _norm(cleaned)
    if not norm_resp:
        return False
    norm_prompt = _norm(probe.prompt)
    if _is_prompt_echo(norm_resp, norm_prompt):
        return False
    if probe.should_abstain:
        return any(marker in norm_resp for marker in _ABSTAIN_MARKERS)

    candidates = [probe.expected_answer, *probe.acceptable_answers]
    for cand in candidates:
        norm_cand = _norm(cand)
        if not norm_cand:
            continue
        if norm_cand in norm_resp:
            return True
    return False


def evaluate_diagnostic_probes(
    adapter: Any,
    probes: list[DiagnosticProbe],
    *,
    system_prompt: str = "You are a concise, faithful reasoning assistant.",
    max_new_tokens: int = 96,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Run probes against any adapter exposing .generate_turn() and score per cognitive axis."""
    axis_hits: dict[str, int] = {axis: 0 for axis in COGNITIVE_AXES}
    axis_totals: dict[str, int] = {axis: 0 for axis in COGNITIVE_AXES}
    details: list[dict[str, Any]] = []

    for probe in probes:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": probe.prompt},
        ]
        res = adapter.generate_turn(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop_strings=(),
        )
        ok = score_probe_response(res.text, probe)
        axis_totals[probe.axis] = axis_totals.get(probe.axis, 0) + 1
        if ok:
            axis_hits[probe.axis] = axis_hits.get(probe.axis, 0) + 1
        details.append(
            {
                "probe_id": probe.probe_id,
                "axis": probe.axis,
                "correct": ok,
                "expected": probe.expected_answer if not probe.should_abstain else "ABSTAIN",
                "response": res.text[:240],
            }
        )

    axis_scores = {
        axis: (float(axis_hits[axis]) / float(axis_totals[axis]) if axis_totals[axis] > 0 else 0.0)
        for axis in COGNITIVE_AXES
    }
    mean_score = sum(axis_scores.values()) / float(len(COGNITIVE_AXES))
    return {
        "axis_scores": axis_scores,
        "axis_hits": axis_hits,
        "axis_totals": axis_totals,
        "mean_score": mean_score,
        "n_probes": len(probes),
        "details": details,
    }
