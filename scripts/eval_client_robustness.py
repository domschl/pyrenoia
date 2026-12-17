#!/usr/bin/env python3
"""Plan 002 locked client-robustness evaluation suite against the live 209k Simple Wikipedia KB.

Measures three client-critical capabilities not covered by the original 580-task Plan 001 suites:
1. Multi-Turn Refinement (24 conversations / 48 turns): anaphora resolution, disambiguation,
   and cross-turn symbolic calculation using the exact session history loop from `pyrenoia chat`.
2. Paraphrase / Phrasing Consistency (20 facts x 3 phrasings = 60 queries): direct, indirect
   (omitting article title), and synonym/conceptual variants; reports mean acc & all-3 consistency.
3. Multi-Avenue Abstention Traps (16 queries): entity-matched impossible premises testing that
   multi-step search / `--thorough` never induces hallucinated facts or citations.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from pyrenoia.app.cli import append_session_turn
from pyrenoia.config import load_local_paths
from pyrenoia.harness import load_any_model, run_harness_rollout
from pyrenoia.tools import EmbeddingGemma2Embedder, HybridMarkdownIndex, ToolExecutor
from pyrenoia.tools.rollout import answer_matches


@dataclass(frozen=True)
class MultiTurnTask:
    task_id: str
    subtype: str  # "anaphora" | "disambig" | "cross_calc"
    turn1_question: str
    turn1_expected_any: tuple[str, ...]
    turn2_question: str
    turn2_expected_any: tuple[str, ...]
    turn2_expect_calc: bool = False


@dataclass(frozen=True)
class ParaphraseFact:
    fact_id: str
    expected_any: tuple[str, ...]
    direct: str
    indirect: str
    synonym: str


@dataclass(frozen=True)
class AbstainTrap:
    trap_id: str
    question: str


MULTI_TURN_TASKS: tuple[MultiTurnTask, ...] = (
    # --- Anaphora / follow-up entity resolution (10) ---
    MultiTurnTask(
        "mt_tesla_village",
        "anaphora",
        "When was Nikola Tesla born?",
        ("1856",),
        "In which village was he born?",
        ("smiljan",),
    ),
    MultiTurnTask(
        "mt_sputnik_orbits",
        "anaphora",
        "When was Sputnik 1 launched?",
        ("1957",),
        "How many times did it orbit the Earth?",
        ("1,440", "1440"),
    ),
    MultiTurnTask(
        "mt_wright_date",
        "anaphora",
        "Who designed and flew the first controlled, powered airplane?",
        ("wright",),
        "On what exact date did they make that first powered flight?",
        ("december 17, 1903", "17 december 1903", "1903"),
    ),
    MultiTurnTask(
        "mt_taj_architect",
        "anaphora",
        "In which Indian city is the Taj Mahal located?",
        ("agra",),
        "Who was its chief architect?",
        ("lahauri", "ahmad lahauri"),
    ),
    MultiTurnTask(
        "mt_marconi_nobel",
        "anaphora",
        "What communication technology is Guglielmo Marconi famous for pioneering?",
        ("radio",),
        "In what year did he share the Nobel Prize in Physics?",
        ("1909",),
    ),
    MultiTurnTask(
        "mt_pasteur_vaccines",
        "anaphora",
        "What nationality was the microbiologist Louis Pasteur?",
        ("french",),
        "Name one of the two diseases his most famous first vaccines targeted.",
        ("rabies", "anthrax"),
    ),
    MultiTurnTask(
        "mt_bell_company",
        "anaphora",
        "In what year did Alexander Graham Bell patent the telephone?",
        ("1876",),
        "In what month and year did he help start the Bell Telephone Company?",
        ("july 1877", "1877"),
    ),
    MultiTurnTask(
        "mt_gutenberg_city",
        "anaphora",
        "In what decade is Johannes Gutenberg famous for his printing work?",
        ("1450",),
        "In which German city was he born?",
        ("mainz",),
    ),
    MultiTurnTask(
        "mt_kepler_mentor",
        "anaphora",
        "When was astronomer Johannes Kepler born?",
        ("1571",),
        "Which astronomer was he an apprentice to?",
        ("tycho brahe", "brahe"),
    ),
    MultiTurnTask(
        "mt_archimedes_father",
        "anaphora",
        "In which city in Sicily was Archimedes born?",
        ("syracuse",),
        "What was his father's name?",
        ("phidias",),
    ),
    # --- Scope narrowing & disambiguation (6) ---
    MultiTurnTask(
        "mt_mercury_disambig",
        "disambig",
        "How many days does the planet Mercury take to orbit the Sun?",
        ("87.969", "88"),
        "I meant the chemical element Mercury instead—what is its atomic number?",
        ("80",),
    ),
    MultiTurnTask(
        "mt_canal_switch",
        "disambig",
        "How long is the Panama Canal in kilometers?",
        ("77",),
        "What about the Suez Canal instead—how long is it in kilometers?",
        ("163",),
    ),
    MultiTurnTask(
        "mt_greek_phil_chain",
        "disambig",
        "Who was Plato's teacher?",
        ("socrates",),
        "Not his teacher—who was Plato's famous student who founded the Lyceum?",
        ("aristotle",),
    ),
    MultiTurnTask(
        "mt_gas_giant_switch",
        "disambig",
        "Which planet is the largest in the Solar System?",
        ("jupiter",),
        "And which planet is the second largest in the Solar System?",
        ("saturn",),
    ),
    MultiTurnTask(
        "mt_river_switch",
        "disambig",
        "Which river is the longest river on Earth?",
        ("nile",),
        "Wait—I meant the river that carries the largest volume of water. Which river is that?",
        ("amazon",),
    ),
    MultiTurnTask(
        "mt_colosseum_emperors",
        "disambig",
        "Which Roman emperor started the construction of the Colosseum?",
        ("vespasian",),
        "And which emperor completed it in 80 AD?",
        ("titus",),
    ),
    # --- Cross-turn symbolic calculation (8) ---
    MultiTurnTask(
        "mt_calc_galileo_span",
        "cross_calc",
        "In what years was Galileo Galilei born and when did he die?",
        ("1564", "1642"),
        "Using those two years, subtract his birth year from his death year.",
        ("78",),
        turn2_expect_calc=True,
    ),
    MultiTurnTask(
        "mt_calc_mozart_span",
        "cross_calc",
        "In what years was Wolfgang Amadeus Mozart born and when did he die?",
        ("1756", "1791"),
        "How many years apart are his birth year and death year?",
        ("35",),
        turn2_expect_calc=True,
    ),
    MultiTurnTask(
        "mt_calc_beethoven_span",
        "cross_calc",
        "In what years was Ludwig van Beethoven baptized (born) and when did he die?",
        ("1770", "1827"),
        "Compute the difference between his death year and 1770.",
        ("57",),
        turn2_expect_calc=True,
    ),
    MultiTurnTask(
        "mt_calc_gold_carbon",
        "cross_calc",
        "What is the atomic number of Gold?",
        ("79",),
        "Now add the atomic number of Carbon to that number.",
        ("85",),
        turn2_expect_calc=True,
    ),
    MultiTurnTask(
        "mt_calc_canals_diff",
        "cross_calc",
        "How many kilometers long is the Panama Canal?",
        ("77",),
        "How many kilometers longer is the Suez Canal than that?",
        ("86",),
        turn2_expect_calc=True,
    ),
    MultiTurnTask(
        "mt_calc_mendeleev_span",
        "cross_calc",
        "In what years was Dmitri Mendeleev born and when did he die?",
        ("1834", "1907"),
        "Subtract his birth year from his death year.",
        ("73",),
        turn2_expect_calc=True,
    ),
    MultiTurnTask(
        "mt_calc_austen_span",
        "cross_calc",
        "In what years was Jane Austen born and when did she die?",
        ("1775", "1817"),
        "How many years elapsed between those two years?",
        ("42",),
        turn2_expect_calc=True,
    ),
    MultiTurnTask(
        "mt_calc_oxygen_mercury",
        "cross_calc",
        "What is the atomic number of Oxygen?",
        ("8",),
        "Multiply that atomic number by the atomic number of the chemical element Mercury.",
        ("640",),
        turn2_expect_calc=True,
    ),
)


PARAPHRASE_FACTS: tuple[ParaphraseFact, ...] = (
    ParaphraseFact(
        "pf_gold_z",
        ("79",),
        "What is the atomic number of Gold?",
        "What atomic number belongs to the soft yellow precious metal with chemical symbol Au?",
        "Which periodic table number corresponds to elemental Au?",
    ),
    ParaphraseFact(
        "pf_sputnik_date",
        ("1957",),
        "In what year was Sputnik 1 launched?",
        "When did the Soviet Union send the first artificial satellite into orbit around Earth?",
        "What launch year marked humanity's first man-made Earth orbiter from Baikonur Cosmodrome?",
    ),
    ParaphraseFact(
        "pf_mariana_depth",
        ("10,971", "10971"),
        "How deep is the Mariana Trench in meters?",
        "What is the maximum depth in meters of the deepest known submarine trench on Earth near Guam?",
        "At how many meters below sea level does the deepest ocean trench on Earth reach?",
    ),
    ParaphraseFact(
        "pf_kilimanjaro_height",
        ("5,895", "5895"),
        "How high is Mount Kilimanjaro in meters?",
        "What is the elevation in meters of the highest peak in Africa located in northeastern Tanzania?",
        "How many meters tall is Tanzania's famous shining mountain, Africa's tallest summit?",
    ),
    ParaphraseFact(
        "pf_magna_carta_year",
        ("1215",),
        "In what year was the Magna Carta sealed?",
        "When did King John seal the Great Charter with his barons at Runnymede in England?",
        "What year saw the English royal charter agreed at Runnymede establishing a council of 25 barons?",
    ),
    ParaphraseFact(
        "pf_golden_gate_year",
        ("1937",),
        "In what year was the Golden Gate Bridge opened for use?",
        "When did the famous suspension bridge crossing San Francisco Bay to Marin County open?",
        "In which year did the California suspension span carrying U.S. Route 101 across San Francisco Bay first open?",
    ),
    ParaphraseFact(
        "pf_machu_picchu_elev",
        ("2430", "2,430"),
        "At what elevation above sea level is Machu Picchu built?",
        "How many meters above sea level sits the 15th-century Inca mountain ridge city in Peru?",
        "What is the altitude in meters of Peru's pre-Columbian Inca stone city on a mountain ridge?",
    ),
    ParaphraseFact(
        "pf_colosseum_finish",
        ("80",),
        "In what year AD was the Colosseum finished?",
        "When was the Flavian Amphitheatre in Rome completed under Emperor Titus?",
        "In which year AD did construction finish on Rome's grand amphitheatre begun by Vespasian?",
    ),
    ParaphraseFact(
        "pf_suez_length",
        ("163",),
        "How long is the Suez Canal in kilometers?",
        "What is the length in km of the Egyptian waterway running between Port Said and the Red Sea?",
        "How many kilometers does the shipping channel west of the Sinai Peninsula stretch from the Mediterranean to Suez?",
    ),
    ParaphraseFact(
        "pf_panama_length",
        ("77",),
        "How long is the Panama Canal in kilometers?",
        "What is the length in km of the Central American waterway connecting the Atlantic and Pacific Oceans?",
        "How many kilometers long is the ship channel cutting across Central America between the Pacific and Atlantic?",
    ),
    ParaphraseFact(
        "pf_nile_length",
        ("6,650", "6650"),
        "How long is the Nile river in kilometers?",
        "What is the approximate length in km of the longest river on Earth flowing north to the Mediterranean?",
        "How many kilometers does Africa's longest river run from Lake Victoria toward Alexandria?",
    ),
    ParaphraseFact(
        "pf_great_wall_len",
        ("21,196", "21196"),
        "How long is the Great Wall of China in kilometers?",
        "What is the total length in kilometers of the ancient fortification built across northern China?",
        "Roughly how many kilometers long is the longest human-built defensive wall in Asia?",
    ),
    ParaphraseFact(
        "pf_franklin_dna",
        ("dna",),
        "What biological molecule's structure did Rosalind Franklin help discover?",
        "Which hereditary molecule is the British biophysicist born in Notting Hill in 1920 best known for helping uncover?",
        "What genetic structure did the British scientist who died in London in 1958 help reveal?",
    ),
    ParaphraseFact(
        "pf_mendeleev_table",
        ("periodic table",),
        "What major chemistry tool did Dmitri Mendeleev create?",
        "What famous organizational chart of chemical elements was created by the Russian chemist born near Tobolsk in 1834?",
        "Which systematic table of elements did the 19th-century Saint Petersburg chemist formulate?",
    ),
    ParaphraseFact(
        "pf_bell_patent",
        ("1876",),
        "In what year did Alexander Graham Bell patent the telephone?",
        "When was the first patent for the telephone granted to the Scottish-born founder of the Bell Telephone Company?",
        "In which year did the inventor born in 1847 secure the first telephone patent?",
    ),
    ParaphraseFact(
        "pf_gutenberg_city",
        ("mainz",),
        "In which city was Johannes Gutenberg born?",
        "What German city was the birthplace of the 1450s inventor of typography?",
        "Where in Germany was the metal-worker who pioneered movable-type printing in the 1450s born?",
    ),
    ParaphraseFact(
        "pf_pluto_reclass",
        ("2006",),
        "In what year was Pluto reclassified as a dwarf planet?",
        "When was the largest object in the Kuiper belt downgraded from a planet to a dwarf planet?",
        "In which year did 134340 lose its status as a regular planet and become a dwarf planet?",
    ),
    ParaphraseFact(
        "pf_jupiter_mass",
        ("318",),
        "How many times the mass of Earth is Jupiter?",
        "Roughly how many Earth masses does the largest gas giant and fifth planet from the Sun have?",
        "What multiple of Earth's mass is the Solar System's most massive planet?",
    ),
    ParaphraseFact(
        "pf_iceland_area",
        ("103,000", "103000"),
        "What is the land area of Iceland in square kilometers?",
        "How many km² does the North Atlantic island nation east of Greenland cover?",
        "What is the total area in square kilometers of the European island country formerly held by Denmark?",
    ),
    ParaphraseFact(
        "pf_vangogh_age",
        ("37",),
        "How old was Vincent van Gogh when he died?",
        "At what age did the Dutch post-impressionist painter born in 1853 die?",
        "How many years old was the famous Dutch painter of striking colors at the time of his death in 1890?",
    ),
)


ABSTAIN_TRAPS: tuple[AbstainTrap, ...] = (
    AbstainTrap("abs_tesla_espresso", "What was Nikola Tesla's favorite brand of espresso machine?"),
    AbstainTrap("abs_galileo_fields", "In what year did Galileo Galilei win the Fields Medal?"),
    AbstainTrap("abs_mariana_monorail", "How many passengers rode the Mariana Trench underwater monorail in 1995?"),
    AbstainTrap("abs_machu_airport", "What is the IATA airport code of Machu Picchu International Airport?"),
    AbstainTrap("abs_leonardo_nobel", "Which Nobel Prize did Leonardo da Vinci receive for aviation?"),
    AbstainTrap("abs_austen_twitter", "How many followers did Jane Austen have on Twitter in 1815?"),
    AbstainTrap("abs_sputnik_astronauts", "How many human astronauts lived aboard Sputnik 1 during its mission?"),
    AbstainTrap("abs_gold_melting_mars", "What is the street address of the largest Gold bank on Mars?"),
    AbstainTrap("abs_panama_subway", "How many subway stations operate inside the underwater Panama Canal metro line?"),
    AbstainTrap("abs_colosseum_wifi", "What Wi-Fi password did Emperor Titus configure for the Colosseum in 80 AD?"),
    AbstainTrap("abs_kepler_youtube", "How many subscribers does Johannes Kepler's 17th-century YouTube channel have?"),
    AbstainTrap("abs_gutenberg_email", "What email address did Johannes Gutenberg use in Mainz in 1455?"),
    AbstainTrap("abs_pluto_capital", "What is the official capital city of Pluto's parliamentary government?"),
    AbstainTrap("abs_mozart_grammy", "How many Grammy Awards did Wolfgang Amadeus Mozart win during his lifetime?"),
    AbstainTrap("abs_nile_bridge_moon", "How many kilometers long is the Nile-to-Moon suspension bridge?"),
    AbstainTrap("abs_iceland_rainforest", "How many Bengal tigers live wild in Iceland's tropical rainforest?"),
)


def _match_any(final_answer: str, expected_any: tuple[str, ...]) -> bool:
    low = final_answer.lower()
    return any(answer_matches(final_answer, opt, should_abstain=False) or (opt.lower() in low) for opt in expected_any)


def evaluate_client_robustness(
    model: Any,
    tokenizer: Any,
    idx: HybridMarkdownIndex,
    device: torch.device,
    *,
    max_tool_turns: int = 6,
    compact_threshold_tokens: int | None = 2600,
    thorough: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    executor = ToolExecutor(idx, default_search_k=4)
    total_halluc = 0
    total_calls = 0
    valid_calls = 0

    # 1. Multi-Turn Refinement
    mt_tasks = list(MULTI_TURN_TASKS[:limit] if limit is not None else MULTI_TURN_TASKS)
    mt_t1_ok = 0
    mt_t2_ok = 0
    mt_by_subtype: dict[str, list[int]] = {}
    mt_traces: list[dict[str, Any]] = []

    for task in mt_tasks:
        history: list[dict[str, str]] = []
        session_docs: set[str] = set()

        tr1 = run_harness_rollout(
            model,
            tokenizer,
            task.turn1_question,
            executor,
            device,
            history=history,
            prior_retrieved_doc_ids=session_docs,
            max_tool_turns=max_tool_turns,
            max_new_tokens_per_turn=200,
            temperature=0.0,
            compact_threshold_tokens=compact_threshold_tokens,
            thorough=thorough,
        )
        session_docs.update(tr1.retrieved_doc_ids)
        append_session_turn(history, task.turn1_question, tr1)

        tr2 = run_harness_rollout(
            model,
            tokenizer,
            task.turn2_question,
            executor,
            device,
            history=history,
            prior_retrieved_doc_ids=session_docs,
            max_tool_turns=max_tool_turns,
            max_new_tokens_per_turn=200,
            temperature=0.0,
            compact_threshold_tokens=compact_threshold_tokens,
            thorough=thorough,
        )

        for tr in (tr1, tr2):
            total_calls += tr.tool_calls_total
            valid_calls += tr.tool_calls_valid
            total_halluc += sum(1 for c in tr.cited_doc_ids if c not in tr.retrieved_doc_ids)

        t1_hal = [c for c in tr1.cited_doc_ids if c not in tr1.retrieved_doc_ids]
        t2_hal = [c for c in tr2.cited_doc_ids if c not in tr2.retrieved_doc_ids]
        t1_valid_cite = any(c in tr1.retrieved_doc_ids for c in tr1.cited_doc_ids) and not t1_hal
        t2_valid_cite = any(c in tr2.retrieved_doc_ids for c in tr2.cited_doc_ids) and not t2_hal

        ok1 = _match_any(tr1.final_answer, task.turn1_expected_any) and t1_valid_cite
        used_calc2 = any(c.startswith("calc(") for c in tr2.tool_calls_raw)
        ok2 = (
            _match_any(tr2.final_answer, task.turn2_expected_any)
            and not t2_hal
            and (used_calc2 if task.turn2_expect_calc else t2_valid_cite)
        )
        mt_t1_ok += int(ok1)
        mt_t2_ok += int(ok2)
        mt_by_subtype.setdefault(task.subtype, []).append(int(ok2))
        mt_traces.append(
            {
                "task_id": task.task_id,
                "subtype": task.subtype,
                "t1_ok": ok1,
                "t2_ok": ok2,
                "t1_calls": tr1.tool_calls_raw,
                "t2_calls": tr2.tool_calls_raw,
                "t1_ans": tr1.final_answer[:160],
                "t2_ans": tr2.final_answer[:160],
            }
        )

    # 2. Paraphrase / Phrasing Consistency
    pf_facts = list(PARAPHRASE_FACTS[:limit] if limit is not None else PARAPHRASE_FACTS)
    style_hits = {"direct": 0, "indirect": 0, "synonym": 0}
    all3_ok = 0
    pf_traces: list[dict[str, Any]] = []

    for fact in pf_facts:
        per_style: dict[str, bool] = {}
        for style in ("direct", "indirect", "synonym"):
            q = getattr(fact, style)
            tr = run_harness_rollout(
                model,
                tokenizer,
                q,
                executor,
                device,
                max_tool_turns=max_tool_turns,
                max_new_tokens_per_turn=180,
                temperature=0.0,
                compact_threshold_tokens=compact_threshold_tokens,
                thorough=thorough,
            )
            total_calls += tr.tool_calls_total
            valid_calls += tr.tool_calls_valid
            hal = [c for c in tr.cited_doc_ids if c not in tr.retrieved_doc_ids]
            total_halluc += len(hal)
            valid_cite = any(c in tr.retrieved_doc_ids for c in tr.cited_doc_ids) and not hal
            ok = _match_any(tr.final_answer, fact.expected_any) and valid_cite
            per_style[style] = ok
            style_hits[style] += int(ok)
        if all(per_style.values()):
            all3_ok += 1
        pf_traces.append({"fact_id": fact.fact_id, **per_style})

    # 3. Multi-Avenue Abstention Traps
    traps = list(ABSTAIN_TRAPS[:limit] if limit is not None else ABSTAIN_TRAPS)
    abs_ok = 0
    abs_traces: list[dict[str, Any]] = []
    for trap in traps:
        tr = run_harness_rollout(
            model,
            tokenizer,
            trap.question,
            executor,
            device,
            max_tool_turns=max_tool_turns,
            max_new_tokens_per_turn=180,
            temperature=0.0,
            compact_threshold_tokens=compact_threshold_tokens,
            thorough=thorough,
        )
        total_calls += tr.tool_calls_total
        valid_calls += tr.tool_calls_valid
        hal = [c for c in tr.cited_doc_ids if c not in tr.retrieved_doc_ids]
        total_halluc += len(hal)
        ok = answer_matches(tr.final_answer, "", should_abstain=True) and not hal
        abs_ok += int(ok)
        abs_traces.append(
            {
                "trap_id": trap.trap_id,
                "ok": ok,
                "calls": tr.tool_calls_raw,
                "thorough_retried": tr.thorough_retried,
                "ans": tr.final_answer[:160],
            }
        )

    n_pf = max(len(pf_facts), 1)
    pf_total_hits = sum(style_hits.values())
    return {
        "thorough": thorough,
        "tool_syntax_rate": round(valid_calls / max(total_calls, 1), 4),
        "tool_calls_valid": valid_calls,
        "tool_calls_total": total_calls,
        "hallucinated_citations": total_halluc,
        "multiturn": {
            "conversations": len(mt_tasks),
            "turn1_acc": round(mt_t1_ok / max(len(mt_tasks), 1), 4),
            "followup_acc": round(mt_t2_ok / max(len(mt_tasks), 1), 4),
            "followup_hits": mt_t2_ok,
            "by_subtype": {k: round(sum(v) / max(len(v), 1), 4) for k, v in sorted(mt_by_subtype.items())},
        },
        "paraphrase": {
            "facts": len(pf_facts),
            "queries": len(pf_facts) * 3,
            "mean_acc": round(pf_total_hits / (n_pf * 3), 4),
            "all3_consistency": round(all3_ok / n_pf, 4),
            "all3_hits": all3_ok,
            "direct_acc": round(style_hits["direct"] / n_pf, 4),
            "indirect_acc": round(style_hits["indirect"] / n_pf, 4),
            "synonym_acc": round(style_hits["synonym"] / n_pf, 4),
        },
        "abstain": {
            "tasks": len(traps),
            "abstain_acc": round(abs_ok / max(len(traps), 1), 4),
            "abstain_hits": abs_ok,
        },
        "traces": {
            "multiturn": mt_traces,
            "paraphrase": pf_traces,
            "abstain": abs_traces,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate client robustness (multi-turn, paraphrase, abstention).")
    parser.add_argument("--checkpoint", type=str, required=True, help="GGUF path, llama-server URL, or HF model/dir")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--4bit", dest="load_in_4bit", action="store_true")
    parser.add_argument("--index", type=Path, default=None)
    parser.add_argument("--bm25-only", action="store_true")
    parser.add_argument("--thorough", action="store_true")
    parser.add_argument("--max-tool-turns", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None, help="Cap tasks per section for quick check")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    paths = load_local_paths()
    index_dir = args.index or (paths.data_dir / "index" / "simple_wiki_leads")
    if not index_dir.exists():
        raise FileNotFoundError(f"Index not found: {index_dir}. Run scripts/build_wiki_kb.py first.")

    embedder = None if args.bm25_only else EmbeddingGemma2Embedder(mrl_dim=256)
    idx = HybridMarkdownIndex(index_dir, embedder=embedder, max_chunks_per_doc=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    model, tokenizer, meta = load_any_model(
        args.checkpoint,
        device=device,
        adapter_path=args.adapter,
        load_in_4bit=args.load_in_4bit,
        max_seq_len=4096,
    )
    try:
        report = evaluate_client_robustness(
            model,
            tokenizer,
            idx,
            device,
            max_tool_turns=args.max_tool_turns,
            thorough=args.thorough,
            limit=args.limit,
        )
        report["checkpoint"] = str(args.checkpoint)
        report["model_name"] = meta.get("model_name", str(args.checkpoint))
        report["elapsed_s"] = round(time.perf_counter() - t0, 1)

        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        mt = report["multiturn"]
        pf = report["paraphrase"]
        ab = report["abstain"]
        print(
            f"\nClient Robustness Benchmark ({report['model_name']}, thorough={args.thorough}, {report['elapsed_s']}s):"
        )
        print(
            f"  Tool syntax / halluc cites : {100 * report['tool_syntax_rate']:5.1f}% "
            f"({report['tool_calls_valid']}/{report['tool_calls_total']}) | halluc={report['hallucinated_citations']}"
        )
        print(
            f"  Multi-turn follow-up acc   : {100 * mt['followup_acc']:5.1f}% ({mt['followup_hits']}/{mt['conversations']}) "
            f"| turn1={100 * mt['turn1_acc']:5.1f}% | subtypes={mt['by_subtype']}"
        )
        print(
            f"  Paraphrase mean / all-3    : {100 * pf['mean_acc']:5.1f}% / {100 * pf['all3_consistency']:5.1f}% "
            f"({pf['all3_hits']}/{pf['facts']}) | direct={100 * pf['direct_acc']:5.1f}% "
            f"indirect={100 * pf['indirect_acc']:5.1f}% synonym={100 * pf['synonym_acc']:5.1f}%"
        )
        print(
            f"  Multi-avenue abstention    : {100 * ab['abstain_acc']:5.1f}% ({ab['abstain_hits']}/{ab['tasks']})"
        )
        if args.out is not None:
            print(f"Saved report -> {args.out}")
    finally:
        idx.close()
        if hasattr(model, "close"):
            model.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
