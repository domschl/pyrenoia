# Datasets, Base Models & License Hygiene

`pyrenoia` uses **100% open-licensed public datasets and base weights** plus deterministic procedural generators. All upstream sources are declared by public Hugging Face repo ID and revision in [`configs/datasets.yaml`](../configs/datasets.yaml) — local cache paths are never committed to Git.

---

## 1. Active Public Datasets (`configs/datasets.yaml`)

| Key | Hugging Face Repo | License | Role in `pyrenoia` |
| :--- | :--- | :--- | :--- |
| `sft-smoltalk` | `HuggingFaceTB/smol-smoltalk` | `Apache-2.0` | Direct no-tool chat trajectories (`1,500` train / `64` val) preventing spurious `search()` calls on general conversation |
| `rag-squad-v2` | `rajpurkar/squad_v2` | `CC-BY-SA-4.0` | Neutral-ID answerable (`2,500`) & unanswerable (`2,500`) extractive RAG SFT + disjoint `validation` split (`50` + `50`) for OOD eval (`scripts/eval_ood.py`) |
| `math-gsm8k` | `openai/gsm8k` | `MIT` | Multi-step word-problem `calc(expr=...)` SFT (`train` split, stratified quota `900`) + disjoint `test` split (`50` tasks) for OOD eval |
| `math-svamp` | `ChilleD/SVAMP` | `MIT` | Short arithmetic word-problem `calc(expr=...)` SFT (`train` split, stratified quota `200`) |
| `wiki-simple` | `wikimedia/wikipedia` (`20231101.simple`) | `CC-BY-SA-4.0` | `209k`-document Simple Wikipedia hybrid FTS5 + `EmbeddingGemma 2` KB (`scripts/build_wiki_kb.py`), live-style 1-hop/2-hop/multi-turn/multi-avenue SFT synthesis (eval entities strictly blacklisted), and live research evals (`scripts/eval_real_research.py`, `scripts/eval_client_robustness.py`) |

---

## 2. Reference Open-Weights Models

| Role | Hugging Face Repo | License | Notes |
| :--- | :--- | :--- | :--- |
| **Base Cognitive Core** | `Qwen/Qwen3-4B-Instruct-2507` | `Apache-2.0` | `4.02B` parameters; selected in Plan 001 Stage 1.3 bake-off as the locked base model |
| **Dense Retrieval Embedder** | `google/embeddinggemma-2` | `Apache-2.0` | Text-only Matryoshka (`256d` MRL) embedder paired with script-aware SQLite FTS5 BM25 via RRF |

---

## 3. Procedural Synthetic Generators (`src/pyrenoia/synthetic/`)

All symbolic, logic, compaction, and Plan 002 client-robustness trajectories are generated deterministically by code inside [`src/pyrenoia/synthetic/`](../src/pyrenoia/synthetic/) and assembled + audited by [`scripts/prepare_sft.py`](../scripts/prepare_sft.py):

- **`dsl_gen.py`:** `pyrenoia-DSL` programs (let-bindings, `|>` array pipelines, bounded recursion, SymPy algebra/calculus) verified directly by executing `safe_dsl()`.
- **`logic_gen.py`:** Open-vocabulary multi-hop Horn & symmetric-exclusion deduction tasks compiled into `prove(...)` calls with disjoint train/eval synthetic vocabularies.
- **`calc_gen.py`:** Multi-step procedural arithmetic (`calc_1step`, `calc_2step`, `calc_3step`) plus `GSM8K` and `SVAMP` trajectory loaders.
- **`retrieval_gen.py`:** Grounded citation & distractor-heavy retrieval tasks with neutral randomized `doc_id`s.
- **`client_v2_gen.py`:** Phase 002 multi-turn refinement (`anaphora`, `disambig`, `cross_calc` using `-100`-masked `history_assistant` turns), multi-avenue search/read/`list_docs` recovery, and 2-search multi-avenue abstention trajectories.
- **Compaction pairs (`scripts/prepare_sft.py`):** Deterministic `<|notes|>` distillation and answer-from-notes pairs preserving exact `<|cite|>` tags.

---

## 4. Locked Evaluation Suites (`data/eval/` & `scripts/`)

Every evaluation set is strictly disjoint from training splits and guarded by `_EVAL_BLACKLIST_TERMS` in `scripts/prepare_sft.py`:

| Suite | Script | Tasks | Source |
| :--- | :--- | ---: | :--- |
| Gate 2 (Syntax / Calc / Ret / Cite / Abstain) | `scripts/eval_gate2.py` | `220` | Deterministic eval split (`data/eval/gate2_eval_tasks.json`) |
| `pyrenoia-DSL` & Open-Vocab Logic | `scripts/eval_dsl.py` | `160` | Unseen-vocab eval split (`data/eval/dsl_eval_tasks.json`) |
| OOD `SQuAD v2` + `GSM8K` | `scripts/eval_ood.py` | `150` | Official `SQuAD v2` validation (`50`+`50`) + `GSM8K` test (`50`) |
| Live Simple Wikipedia Research | `scripts/eval_real_research.py` | `40` | Live `209k` Simple Wiki KB (1-hop, 2-hop+`calc`, word math, abstain, direct chat) |
| `<\|notes\|>` Compaction Probe | `src/pyrenoia/eval/suite.py` | `6` | Multi-document working-memory retention & citation check |
| Plan 002 Client Robustness | `scripts/eval_client_robustness.py` | `100` | Live `209k` Simple Wiki KB (`24` multi-turn + `60` paraphrase + `16` abstain traps) |

---

## 5. Local Cache Setup & Hygiene Rules

1. **Configure local storage (gitignored):**
   ```bash
   cp configs/sources.example.yaml configs/sources.local.yaml
   # Set hf_cache_dir, data_dir, runs_dir — or export PYRENOIA_HF_CACHE=/path/to/hf-cache
   ```
2. **Download & verify datasets:**
   ```bash
   uv run python scripts/sync_datasets.py
   uv run python scripts/check_sources.py
   ```
3. **Never commit raw data, binaries, or absolute local paths:** Run `uv run python scripts/check_hygiene.py` before every commit. It enforces `.gitignore` coverage and rejects tracked `.gguf`, `.parquet`, `.pt`, `.safetensors`, `.sqlite`, and absolute user paths.

*(For the historical Epoch 1 from-scratch pretraining corpora — FineWeb-Edu, FineWeb-2, Cosmopedia, Python-Edu, and OpenWebMath — see GitHub release [`v1.0.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.0.0).)*
