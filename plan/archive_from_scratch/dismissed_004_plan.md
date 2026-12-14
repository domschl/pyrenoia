THIS PLAN HAS BEEN DISMISSED - it is not applicable.

# `pyrenoia` Plan 004 DRAFT: Ontology-Grounded World Knowledge, Scaling-Aware Curriculum & Architecture Prep
### Curating Symbolic-Ontological Datasets, Dual Scope/Capacity Scaling, Three-Domain Probes, & Pilot Runs for Plan 005

> *Follows [`003_plan.md`](003_plan.md) (`201M` `4+[4×2]+8` `v3` English Cognitive Core, currently completing Stage 3.2/3.3). Plan 004 covers dataset curation/synthesis, curriculum design, evaluation harnesses, and small-scale preparation test-runs. Full-scale training with live release test-gates is deferred to upcoming `005_plan.md`.*

---

## 0. Executive Summary & Synthesis of the Coherence-Governor Thesis

Across `001`–`003`, `pyrenoia` (formerly `coregrad`) proved that a compact Outer-GRU core (`33M–201M`) can achieve near-perfect tool syntax, `100%` `pyrenoia-DSL` execution over unseen pseudowords, and clean grounded RAG retrieval (`95%` `R@3`). Yet small nets remain brittle whenever they must apply **implicit everyday world knowledge** cleanly without external retrieval—exhibiting type violations, brittle variable binding, and fluent confabulation when pushed off-template.

Plan 004 addresses this by integrating **symbolic, ontology-grounded world relations** directly into the training stream alongside natural English from step 0:

1. **Why small nets lose coherence:** Under broad, noisy adult text, small models hit a factual capacity ceiling (~2 bits/parameter; Allen-Zhu & Li, 2023–2024) and fall into **superposition**—unrelated concepts smear across shared dimensions, producing grammatically fluent nonsense.
2. **Coherence governors via compression:** Transformers construct clean latent world-state and binding circuits when **discovering underlying structural rules is cheaper in parameters than memorizing surface n-grams**.
3. **Why purely fictional syllogisms are insufficient:** [`src/pyrenoia/synthetic/logic_gen.py`](../src/pyrenoia/synthetic/logic_gen.py) currently uses disjoint fictional pseudowords (`zorplin`, `quoril`) to prevent memorization shortcuts, and [`prepare_stage3a_stream.py`](../scripts/prepare_stage3a_stream.py) invokes `logic_dsl` with `cot=False`. While essential as a **pure syntactic deduction control**, pseudoword chains leave actual English lexical embeddings (`robin`, `cup`, `spill`, `eat`, `Tuesday`) ungrounded.
4. **Core hypothesis of Plan 004:** Replacing mere random/abstract syllogisms with **valid, reasoner-verified ontological relations** (taxonomies, selectional restrictions, causal/event scripts, and explicit type-mismatch negatives)—trained **jointly with English prose across the entire training process** and expanded along a **scaling-aware curriculum**—forces the model's English embeddings and Outer-GRU core to act as a **semantic coherence governor**, while keeping encyclopedic trivia external in RAG.

---

## 1. Cognitive Core Boundaries & Hardware Envelope

### 1.1 What Belongs in Weights vs. External Retrieval
To preserve the `pyrenoia` cognitive-core thesis ([`README.md`](../README.md), [`003_plan.md`](003_plan.md)):
* **Inside the Cognitive Core (Weights via Plan 004):** Coarse ontological categories (`LivingThing`, `PhysicalObject`, `Liquid`, `Event`, `AbstractTime`), inheritance & part-whole invariants (`IsA`, `PartOf`), selectional restrictions (`eat` requires `Agent[+animate]`, `Patient[+edible]`), everyday physical affordances & causal scripts (`CapableOf`, `Causes`, `[PRE] → [EVENT] → [POST]`), and **negative type-violation boundaries**.
* **Outside the Cognitive Core (External RAG):** Long-tail encyclopedic facts, arbitrary entities, dates, biographies, and domain documents (`EmbeddingGemma 2` + SQLite FTS5 BM25).

### 1.2 Hardware & Compute Constraints (`1×` RTX 4070 Ti, `12 GB` VRAM)
* **Measured throughput anchors:**
  * `32M–65M` (`d=512–640`, `ctx=2048–4096`): `~50k–65k tok/s` (`~5.9 GB` VRAM) → **`300M`-token pilot arm takes ~1.3–1.7 hours**.
  * `201M` (`4+[4×2]+8`, `d=1024`, `MTP(2)+Align`, `ctx=4096`, `mb=2, ga=16`): `~22.1k–26.4k tok/s` (`10.0–10.8 GB` VRAM) → `~1.9–2.3B tok/day`.
* **Synthesis constraint:** Data generation cannot rely primarily on slow frontier-LLM prompting. Plan 004 prioritizes **deterministic symbolic compilation** (graph walks + Datalog/ASP/Prolog verification + `safe_dsl` execution + varied templates) and reserves local open-weights LLM paraphrasing strictly for verifier-gated diversity augmentation.

---

## 2. Prior Work & Open Ontology Dataset Sources

### 2.1 Foundational Research Links (Extending [`docs/REFERENCES.md`](../docs/REFERENCES.md))
* **Developmental Curricula & Domain Narrowing:** Elman (1993) *"Starting Small"*; *TinyStories* (Eldan & Li, 2023); *BabyLM Challenge* (Warstadt et al., 2023).
* **Capacity vs. Reasoning Phase Transitions:** *Physics of Language Models* (Allen-Zhu & Li, 2023–2024) — ~2 bits/param storage ceiling; structured dependency graphs unlock multi-hop generalization.
* **KG-to-Text & Deductive Rule Grounding:** *RuleTaker* (Clark et al., 2020); *ProofWriter* (Tafjord et al., 2021); *KELM* (Agarwal et al., 2021); *EntiGraph* (Yang et al., 2024); *EntailmentBank* (Dalvi et al., 2021).
* **Error Detection & Latent State Tracking:** *Stream of Search* (Gandhi et al., 2024 — explicit contradiction/backtracking traces); *Program-of-Thought* (Chen et al., 2022).

### 2.2 Candidate Open Ontology & World-Relation Datasets
All sources must carry permissive/open licenses compatible with [`docs/DATASETS.md`](../docs/DATASETS.md):

| Tier / Role | Open Source Dataset | License | Extracted Symbolic Structure | Use in `pyrenoia` Plan 004 |
| :--- | :--- | :--- | :--- | :--- |
| **Upper Ontology & Disjointness** | **SUMO**, **BFO**, **Schema.org** | Open / Apache-2.0 / CC-BY | Core types (`PhysicalObject`, `Process`, `Abstract`), disjointness axioms | Type-system backbone + generating impossible/type-mismatch contrasts |
| **Lexical Taxonomy** | **Open English WordNet / WordNet 3.1** | CC-BY-4.0 / Princeton | `hypernym` (`IsA`), `meronym` (`PartOf`), antonymy, synset glosses | Grounding common English nouns/verbs into clean inheritance DAGs |
| **Commonsense Graph** | **ConceptNet 5.7** *(confidence-filtered)* | CC-BY-SA 4.0 | `IsA`, `CapableOf`, `UsedFor`, `HasProperty`, `Causes`, `AtLocation`, `HasPrerequisite` | Everyday physical affordances, properties, and multi-hop world rules |
| **Event Scripts & Selectional Types** | **ATOMIC-2020**, **VerbNet**, **FrameNet** | CC-BY | `xNeed`, `xEffect`, `HinderedBy`, verb argument types (`Agent[+animate]`, `Patient[+solid]`) | Dynamic `[PRE] → [EVENT] → [POST]` state-transition trajectories |
| **Clean Typed Facts & Entailment** | **YAGO 4/4.5**, **EntailmentBank** | CC-BY / Apache-2.0 | SHACL-typed `(subj, rel, obj)` + multi-step science/world entailment trees | Tier 2 structured domain expansion (science, biology, geography) |
| **Simulator-Backed Worlds** | **PDDL domains / TextWorld / ScienceWorld** | MIT / Apache-2.0 | Exact preconditions, effects, valid/invalid action trajectories | Zero-hallucination state-tracking & failed-precondition recovery |

---

## 3. Dataset Curation & Synthesis Architecture

### 3.1 Reconciling Existing `coregrad` Logic (`dsl.py` & `logic_gen.py`)
Two critical design decisions prevent Plan 004 from breaking existing `pyrenoia-DSL` guarantees:
1. **Keep Pseudoword `logic_gen.py` as a Zero-Shortcut Control:** Do **not** replace `eval_dsl.py`'s unseen-vocabulary pseudoword logic split (`_EVAL_PREDS`). Keep it as the pure syntactic-deduction control so we can verify that world-knowledge training does not degrade content-free formal reasoning.
2. **Extend `pyrenoia-DSL` (`prove`) for Grounded Ontologies:** [`_eval_prove_call`](../src/pyrenoia/tools/dsl.py) currently supports only single-entity unary rules (`x : A`, `A -> B`, `A -/> B`) and treats any overlap as `"Contradiction"`. Real-world ontologies require two lightweight extensions (evaluated in §6):
   * **Typed Binary Relations:** e.g., `Rel(sub, obj)` (`IsA`, `CapableOf`, `PartOf`, `AtLocation`, `Causes`) or compact predicate-pair clauses.
   * **Defeasible / Default Rules (`~>`):** e.g., `bird ~> fly` overridden by `penguin -> !fly` (specificity wins rather than crashing to `"Contradiction"`).

### 3.2 Canonical Interleaved Data Formats
All training streams preserve the `pyrenoia` special-token protocol (`<|system|>`, `<|user|>`, `<|think|>`, `<|call|>`, `<|result|>`, `<|assistant|>`, `<|eos|>`) plus compact inline symbolic blocks for unsupervised/pretraining prose:

1. **Ontology-Grounded Syllogism & Inheritance Traces (Direct + `prove`):**
   * *Monotonic & multi-hop:* `IsA(robin, bird) ∧ CapableOf(bird, fly) → CapableOf(robin, fly)` paired with natural English derivations.
   * *Defeasible / exception:* Explicitly pair `bird ~> fly` with `IsA(penguin, bird)` and `penguin -> !fly` so the model learns default inheritance *and* specific overrides.
2. **Negative Type-Mismatch & Contrastive Coherence Traps (15–25% of symbolic mix):**
   * Sample valid VerbNet/ConceptNet templates and corrupt one argument using a **disjoint** upper-ontology class from SUMO/WordNet:
     ```text
     [CHECK] drink(alice, Tuesday)
     [INVALID: type_mismatch(Patient: expected Liquid, got AbstractTime)]
     English: Alice cannot drink Tuesday because Tuesday is a day of the week, not a liquid.
     ```
   * Trains an explicit **coherence governor** and epistemic boundary (`[INVALID]` / `"impossible because..."`), countering cross-entropy's tendency to smooth over absurd combinations.
3. **Inline `[STATE]` / `[EVENT]` / `[DELTA]` Narrative Traces (VerbNet / ATOMIC / PDDL):**
   ```text
   [STATE: alice@kitchen, cup=full, door=locked]
   Alice drank the coffee and tried to open the door, but it was locked.
   [DELTA: cup=empty] [FAIL: open(door), precondition=unlocked(door)]
   ```
   * Solves entity-attribute binding explicitly in token space and includes failed-action / backtracking trajectories (*Stream of Search*).
4. **Vocabulary-Aligned Clean English Prose:**
   * Filter existing clean corpora (`edu-en`, `wiki-en`, `Simple English Wikipedia`, `cosmo`) by active tier vocabulary coverage so every symbolic relation introduced has rich natural-English distributional context.

### 3.3 Deterministic Synthesis & Verification Pipeline
1. **Upper-Ontology Lock & Sense Disambiguation:** Freeze ~25–40 upper-ontology classes and ~15–25 core relation predicates. Filter ConceptNet/WordNet edges by confidence score (`weight ≥ 2.0`), single-sense canonical lemmas, and acyclic `IsA` verification.
2. **Reasoner Compilation (`Soufflé` Datalog / `Clingo` ASP / Python Fixpoint):** Load each ontology tier into a deterministic solver to materialize 1-to-5-hop entailment trees and purge contradictions *before* serialization.
3. **Compositional Train/Eval Splits (Zero-Leakage):**
   * Hold out **entity-relation pairs** (`IsA(robin, bird)` and `CapableOf(bird, fly)` seen separately in train, `CapableOf(robin, fly)` tested zero-shot).
   * Hold out **higher hop depths** (train 1–3 hops, test 4–5 hops) and **unseen entity fillers** for selectional-restriction violation probes.

---

## 4. World-Knowledge Scale-Up Strategy & Curriculum

A central requirement of Plan 004 is **training simultaneously over English text and ontology-infused logical relations across the entire training process**, while still **starting small in world-knowledge scope and expanding safely**. We decouple **modality mixing** (constant from step 0) from **scope curriculum** (expanding across tiers):

### 4.1 Concern 1: Hardware Limitations (`12 GB` VRAM)
* **High information density per token:** Compiled ontology graphs + verbalized proofs pack 10×–50× more causal/type constraints per token than raw web scraping.
* **Modular memmap tiering:** Build separate, hash-deduplicated tier streams (`tier0_kernel`, `tier1_everyday`, `tier2_domains`) using [`scripts/prepare_stage3a_stream.py`](../scripts/prepare_stage3a_stream.py) patterns so experiments can mix weights dynamically without re-tokenizing the entire corpus.

### 4.2 Concern 2: Avoiding Concept Overload & Preserving Essentialization
Dumping tens of thousands of concepts at step 0 saturates a small model's bit-budget and traps it in memorization. Instead:
* **Invariant Upper-Ontology Spine:** All tiers share the **exact same** core predicates and upper types, forcing the network to reuse relational circuits rather than allocating separate parameters per domain.
* **Three Progressive Scope Tiers:**
  * **Tier 0 — Core Physical & Agency Kernel (~500 concepts):** Everyday objects, containers, agents, living vs. non-living, spatial containment (`Inside`, `On`), basic physics (`solid`, `liquid`, `breakable`), simple `IsA`/`PartOf` inheritance, and core type-disjointness.
  * **Tier 1 — Everyday Social & Action World (~2,000 concepts):** Household scripts, tools, animals (including defeasible exceptions), food, weather, ATOMIC `xNeed`/`xEffect`, VerbNet selectional restrictions, and PDDL/TextWorld multi-step state diffs.
  * **Tier 2 — Structured Explanatory Domains (~5,000–10,000 concepts):** Elementary science, mechanics, biology, and geography drawn from `EntailmentBank` and `YAGO 4` SHACL-filtered subgraphs.
* **Mandatory Replay + Capacity-Wall Trigger:** Every new tier retains **20–30% replay** of earlier tiers (and **100%** of Tier 0 invariants). If adding Tier $k$ causes Tier $k-1$ ontological accuracy to drop despite replay, that signals a **parameter capacity wall**—triggering model width/depth scaling rather than blind data addition.

### 4.3 Concern 3: Verifying Simultaneous Learning Across All Three Domains
Aggregate validation BPB cannot distinguish a fluent confabulator from an ontologically grounded model. Every checkpoint and tier transition is scored on **three decoupled diagnostic suites**:

| Domain | Core Question | Evaluation Suite & Metrics |
| :--- | :--- | :--- |
| **a. Language Fluency** | Does symbolic infusion preserve natural, grammatical English? | Held-out clean English BPB (`edu-en`, `wiki-en`); `GRAMMAR_MINIMAL_PAIRS` (BLiMP-style, [`probes.py`](../src/pyrenoia/eval/probes.py)); `rep4(T=0.7)` repetition rate; non-templated generation quality. |
| **b. Logical Reasoning** | Can the model execute multi-hop deduction & exception handling? | Unseen-pseudoword `eval_dsl.py` (`logic` control); grounded 2–5 hop ontology syllogisms (with unseen hop-depth generalization); defeasible override accuracy (`penguin` vs. `bird`); contradiction detection. |
| **c. Ontological Grounding** | Are English concepts bound to valid world types & persistent state? | **Type-Mismatch Rejection** (binary/structured judgment on impossible VerbNet/SUMO combinations); **Compositional Inheritance** (unseen `entity × property` combinations); **Multi-Event State Consistency** (`[STATE]` accuracy after 4–6 prose actions); downstream transfer to [`eval_real_research.py`](../scripts/eval_real_research.py). |

---

## 5. Preparation Phase: Architecture & Hyperparameter Pilot Matrix

Before launching Plan 005 full training, execute controlled **`300M`-token pilot runs** (`ctx=2048` or `4096`, `seed=4001`) on **Tier 0 + Tier 1** to lock architecture, symbolic format, and optimization hyperparameters.

### 5.1 Small-Model Starting Ladder (Parameter Counts & Topologies)
Can we start small with model parameter counts? **Yes**—on a focused Tier 0/1 ontology (`500–2,000` concepts), phase transitions occur far earlier than on full open-domain text:
* **Arm P1 (`~25M`, `d=512`, `2+[4×3]+2` Outer-GRU):** Ultra-fast (`~1h` per `300M` tok) baseline to find the lower parameter bound for Tier 0 coherence + type-checking.
* **Arm P2 (`~45M–65M`, `d=640`, `4+[4×3]+4` Outer-GRU, `002` topology):** Tests whether `65M`—which saturated on raw open Wikipedia—succeeds cleanly when world knowledge is structured via Tier 0/1 ontology + replay.
* **Arm P3 (`~65M`, `d=640`, `4+[4×4]+4` or `4+[4×2]+8`):** Compares deeper recurrent iterations (`4×4` loop) vs. wider coda (`+8`) specifically on 4–5 hop ontology chains and `[STATE]` tracking.
* **Arm P4 (`~156M–201M`, `d=1024`, `4+[4×2]+8`, `003` topology):** Reference scale-up arm tested once Tier 0/1 clears P1–P3, quantifying the parameter-vs.-ontology-tier scaling curve up to Tier 2.

### 5.2 Representation, Auxiliary Objective & Hyperparameter Ablations
1. **Inline Symbolic Overhead vs. Clean Prose:** Compare (i) interleaved `[FACT]`/`[STATE]`/`[ERROR]` blocks inside prose, (ii) tool-only `prove(...)` + `calc(...)` trajectories, and (iii) **annealed scaffolding** (heavy inline `[STATE]`/`[CHECK]` early, annealed down in cooldown so the model internalizes type governors without needing verbose tags at inference).
2. **Modality & Negative-Contrast Ratios:**
   * Sweep English : Ontology-Symbolic mixture (`70:30`, `50:50`, `30:70`).
   * Sweep Negative Type-Mismatch share (`10%`, `20%`, `30%`).
3. **Latent Semantic Alignment (`EmbeddingGemma 2` `256d`):** Test extending [`prepare_latent_anchors.py`](../scripts/prepare_latent_anchors.py) with **ontological concept anchors** (do `robin` and `sparrow` cluster tightly inside `bird`, separated from `AbstractTime`, inside the prelude/loop latent space?).
4. **Grokking / Generalization Hyperparameters:** Verify whether standard Muon (`muon_lr=0.015, wd=0.05`) triggers clean multi-hop grokking on Tier 0/1 or requires slightly higher weight decay (`0.05 → 0.10`) on smaller `25M–65M` arms.

---

## 6. Execution Roadmap & Deliverables (Handoff to Plan 005)

| Stage | Concrete Deliverable | Status |
| :--- | :--- | :---: |
| **Stage 4.0** | **Reconcile `003` Stage 3.3 Baseline & Extend `dsl.py`:** Record final `pyrenoia_201m_en_v3` Stage 3.3 audit scores as reference; prototype & unit-test defeasible/relational `prove(...)` support in `dsl.py` (`tests/test_dsl.py`). | **NEXT** |
| **Stage 4.1** | **Ontology Ingestion & Tier 0/1/2 Synthesis Pipeline:** Write `scripts/prepare_ontology_data.py` ingesting WordNet, ConceptNet 5.7, ATOMIC-2020, VerbNet, SUMO/Schema.org disjointness, and EntailmentBank; compile via Datalog/fixpoint solver; emit compositional train/val/test splits (`0` contradictions, `0` train-test entity-pair leaks). | **PLANNED** |
| **Stage 4.2** | **Three-Domain Diagnostic Suite (`scripts/eval_ontology.py`):** Implement automated scoring for (a) fluency (`BPB`, grammar minimal pairs, `rep4`), (b) logical reasoning (`eval_dsl.py` pseudowords + grounded multi-hop + defeasible overrides), and (c) ontological grounding (type-mismatch rejection, unseen compositional inheritance, multi-event `[STATE]` tracking). | **PLANNED** |
| **Stage 4.3** | **Pilot Matrix (`300M` tok/arm on `25M → 65M → 201M`):** Run architecture, modality-ratio, negative-contrast, and scaffolding-annealing ablations on Tier 0/1; map capacity-vs.-tier curve across Tiers 0 → 1 → 2. | **PLANNED** |
| **Stage 4.4** | **Freeze Specs & Draft `005_plan.md`:** Lock final dataset mixture, tier curriculum schedule, baseline/target model architecture, and quantitative Go/No-Go **test-gates** for Plan 005 full-scale training. | **GATE** |

### Exit Criteria for Plan 004 (Prerequisites to Open Plan 005)
1. **Verified Dataset Suite:** Reproducible Tier 0 (`~500` concepts), Tier 1 (`~2k`), and Tier 2 (`~5k–10k`) streams with `0` solver contradictions and verified compositional holdout splits.
2. **Validated Evaluation Harness:** `eval_ontology.py` + `eval_dsl.py` + `eval_real_research.py` running end-to-end with clean baselines on `pyrenoia_201m_en_v3`.
3. **Empirical Architecture & Scaling Law:** Pilot curves establishing the minimum viable parameter count (`25M` vs. `65M` vs. `201M`) per ontology tier, optimal English:Symbolic and negative-contrast ratios, and confirmed zero degradation on pure pseudoword `eval_dsl.py` and English BPB.
