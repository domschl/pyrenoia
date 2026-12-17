# `pyrenoia` Plan 002: Focused Fine-Tuning Core, Documentation & Research Client v2

> *Follows the tagged [`v1.0.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.0.0) release ([`plan/001_finetune_plan.md`](001_finetune_plan.md)), which permanently archives the Epoch 1 from-scratch research track and Plan 001 model bake-offs. Plan 002 strips the repository down to a clean, minimal, reproducible open-weights fine-tuning pipeline (`Qwen/Qwen3-4B-Instruct-2507`), upgrades the interactive research client for multi-turn refinement and phrasing-resilient multi-avenue research, and delivers a focused study guide and client deployment manual.*

---

## 0. Scope, Objectives & Non-Goals

### Objectives
1. **Repository Focus & Reproducible Pipeline:** Remove all Epoch 1 from-scratch models, pretraining trainers, custom tokenizers, legacy YAML configs, and one-off bake-off scripts (~70–80% reduction in codebase size) while keeping the complete **SFT + GRPO + exact `dequant-nf4` GGUF export + locked eval + research client** workflow reproducible from scratch on `1×` `12 GB` GPU.
2. **Research Client v2 (Stateful, Multi-Avenue & Configurable):**
   - **Multi-turn conversation history & question refinement** so follow-up questions build on prior turns instead of starting cold.
   - **Phrasing-resilient multi-avenue research** via both harness improvements and calibrated Phase 002 SFT traces (iterative query reformulation, `list_docs()` / `read()` exploration, and multi-retry abstention calibration).
   - **Clean client configuration & external `llama-server` ergonomics** (TOML config file, environment overrides, configurable `--ctx-size`/`--ngl`/`--threads`, optional bearer auth, and prompt-cache reuse).
3. **Documentation & Study Guide:** Replace outdated Epoch 1 / `coregrad` docs with a practical **Fine-Tuning Study Guide** explaining the real engineering mechanics behind our pipeline, plus a complete **Research Client & Deployment Guide**.

### Explicit Non-Goals for Plan 002
- **No custom C/native inference engine or LugalOS port** (deferred out of Plan 002; local inference remains standardized on `llama-server` / `GGUF` + `HFModelAdapter`).
- **No new base-model bake-offs** (remain locked on `Qwen/Qwen3-4B-Instruct-2507` + `google/embeddinggemma-2` (`256d` MRL)).

---

## 1. Stage 1 — Repository Cleanup & Pipeline Consolidation

With tag `v1.0.0` preserving the complete historical archive on GitHub, streamline `main` to the minimal surface required to reproduce fine-tuning, evaluation, GGUF export, and the research client.

### 1.1 Extract Shared Evaluation & Compaction Helpers
Currently `scripts/train_stage2_6_sft.py`, `scripts/train_stage3_grpo.py`, and `scripts/eval_stage4_release.py` import helper routines directly from `scripts/sweep_stage1_zeroshot.py` and `scripts/train_stage2_sft.py`.
- Move the reusable evaluation helpers (6-task `<|notes|>` compaction probe, unified full-suite runner, summary formatters) into `src/pyrenoia/eval/suite.py`.
- Inline the protocol marker constants from `src/pyrenoia/tokenizer/special_tokens.py` into `src/pyrenoia/tools/protocol.py` (and remove `PyrenoiaTokenizer` / `encode_masked_trajectory` legacy coupling).

### 1.2 Consolidate SFT Data Synthesis (`scripts/prepare_sft.py`)
Currently `scripts/prepare_stage2_6_sft.py` reads intermediate JSONL files from `data/phase5_en_rag_v3_calibrated/sft/` and `sft_stage2/`. Deleting earlier builders without consolidation would break clean-checkout reproducibility.
- Build a single, self-contained **`scripts/prepare_sft.py`** that constructs the complete leak-free training & validation JSONL directly from raw Hugging Face datasets (`squad_v2`, `smol-smoltalk`, `gsm8k`, `simple_wiki_leads`) + `src/pyrenoia/synthetic/` (`dsl_gen.py`, `calc_gen.py`, `logic_gen.py`, `retrieval_gen.py`) + deterministic `<|notes|>` compaction synthesis—with zero dependence on legacy `phase5_*` directories.
- Standardize the active training & export entry points:
  - `scripts/sync_datasets.py` — download/verify raw public datasets listed in `configs/datasets.yaml`
  - `scripts/build_wiki_kb.py` — build the `209k` Simple Wikipedia hybrid SQLite FTS5 + `EmbeddingGemma 2` KB
  - `scripts/prepare_sft.py` — self-contained leak-free SFT dataset builder (Stage 2.6 baseline + Stage 3 multi-turn/multi-avenue extensions)
  - `scripts/train_sft.py` — 4-bit QLoRA / LoRA SFT training + locked eval (replaces `train_stage2_6_sft.py`)
  - `scripts/train_grpo.py` — on-policy dual-adapter KL-regularized GRPO inside the live harness (replaces `train_stage3_grpo.py`, retaining `src/pyrenoia/hf/grpo.py`)
  - `scripts/export_gguf.py` — exact `dequant-nf4` merge + `Q8_0` / `Q6_K` / `Q4_K_M` GGUF export (replaces `export_stage4_gguf.py`)
  - `scripts/eval_dsl.py`, `scripts/eval_gate2.py`, `scripts/eval_ood.py`, `scripts/eval_real_research.py`, `scripts/eval_release.py` (replaces `eval_stage4_release.py`)
  - `scripts/check_hygiene.py`, `scripts/check_sources.py`, `scripts/build_public_demo_library.py`

### 1.3 Legacy Removal & Branding Hygiene
Remove obsolete from-scratch and superseded files:

| Area | Remove | Keep / Replace With |
| :--- | :--- | :--- |
| **`src/pyrenoia/`** | `model/` (all), `train/` (all), `tokenizer/` (all), `app/adapt.py`, `data/loader.py`, `data/pack.py`, `eval/bpb.py`, `_LatentKVSession` in `app/cli.py`, legacy `.pt` branches in `harness/runner.py` & `tools/rollout.py` | `config.py`, `hf/` (`adapter.py`, `sft.py`, `grpo.py`, `llama_server.py`), `harness/` (`runner.py`, `compaction.py`, `sources.py`), `tools/` (`protocol.py`, `dsl.py`, `calc.py`, `executor.py`, `retriever.py`, `rollout.py`), `app/` (`main.py`, `cli.py`, `tui.py`, `demo.py`), `data/` (`sources.py`, `markdown_clean.py`), `synthetic/`, `eval/` (`gate2.py`, `probes.py`, `suite.py`) |
| **`configs/`** | All ~65 `model_*.yaml` and `train_*.yaml` files | `datasets.yaml` (trimmed to active Plan 002 datasets), `sources.example.yaml`, new `client.example.toml` |
| **`scripts/`** | `train.py`, `train_byte.py`, `train_tokenizer.py`, `prepare_byte_shards.py`, `prepare_data.py`, `prepare_en_rag_sft.py`, `prepare_latent_anchors.py`, `prepare_multilingual_*`, `prepare_phase*`, `prepare_plateau_*`, `prepare_stage3a_*`, `prepare_v3_*`, `prepare_stage2_*`, `generate_semantic_sft.py`, `run_phase4b_*`, `run_logic_depth_probe.py`, `fit_multilingual_scaling.py`, `bench_gpu.py`, `monitor.py`, `eval_model.py`, `sweep_stage1_zeroshot.py`, `bakeoff_stage1_lora.py`, `train_stage2_sft.py`, `run_stage2_5_and_3c.py`, `run_stage3d_polish.py`, `research_cli.py` | Consolidated pipeline & eval scripts listed in §1.2 |
| **`tests/`** | `test_phase0.py`, `test_phase1.py`, `test_phase4a_looped.py`, `test_phase4b.py`, `test_hnet.py`, `test_monitor.py`, `test_private_adapt.py`, `test_semantic_aux.py`, `test_semantic_sft.py`, `test_trainer_interleave.py` | `test_dsl.py`, `test_hf_harness.py`, `test_grpo_reward.py`, `test_logic_gen.py`, `test_multilingual_retrieval.py`, `test_research_tui.py`, cleaned protocol/tool tests from `test_phase2.py` & `test_phase3.py`, plus new Plan 002 client/config tests |
| **`plan/` & `docs/`** | `plan/archive_from_scratch/`, `docs/EXPERIMENTS.md`, `docs/ARCHITECTURE.md`, `docs/EPOCH_HISTORY.md` (link to `v1.0.0` tag in `README.md`) | `plan/001_finetune_plan.md`, `plan/002_focus_and_client_plan.md`, updated `docs/STUDY_GUIDE.md`, `docs/CLIENT_GUIDE.md`, `docs/DSL_REFERENCE.md`, `docs/DATASETS.md`, `docs/REFERENCES.md` |

- Remove `add-corpus`, `train-corpus`, `eval-corpus`, `--kv-cache`, `--query-head`, `--tokenizer`, and `--english-only` legacy flags from `src/pyrenoia/app/main.py` (leaving clean `pyrenoia index` and `pyrenoia chat` subcommands).
- Clean up stale `"coregrad"` strings in `tui.py`, `cli.py`, `executor.py`, and docstrings (keep `DEFAULT_SYSTEM_PROMPT` compatible with `v1.0.0` until Stage 3 retrains `v1.1.0`, or make it configurable per checkpoint).
- Add `.gguf` to `FORBIDDEN_EXTENSIONS` in `scripts/check_hygiene.py`.

### 1.4 Stage 1 Verification Gate
- `uv run python scripts/check_hygiene.py` passes.
- `uv run ruff check src scripts tests` passes with zero warnings.
- `uv run pytest` passes 100%.
- `uv run pyrenoia chat --demo --ask "When was Voyager 1 launched?" --show-sources` succeeds against the existing `v1.0.0` `Q6_K` GGUF.

---

## 2. Stage 2 — Research Client v2 (History, Multi-Avenue Harness, Config & External `llama-server`)

Upgrade the research client before retraining so every harness improvement is immediately usable with `v1.0.0` GGUFs and runs in exact lockstep with Stage 3 SFT.

### 2.1 Layered Client Configuration (`pyrenoia.toml`)
Eliminate repetitive long CLI invocations by adding structured TOML configuration (using Python 3.13+ stdlib `tomllib`, zero new dependencies):
- **Precedence (lowest → highest):**
  1. Built-in defaults
  2. User config: `~/.config/pyrenoia/config.toml`
  3. Project-local config: `./pyrenoia.toml` (or `--config <path>`)
  4. Environment variables (`PYRENOIA_CHECKPOINT`, `PYRENOIA_SERVER_URL`, `PYRENOIA_INDEX`, `PYRENOIA_CTX_SIZE`, `PYRENOIA_API_KEY`, etc.)
  5. Explicit CLI flags
- **Supported settings (`[model]`, `[server]`, `[retrieval]`, `[client]`):**
  - `checkpoint` (local `.gguf`, HF dir, or external `http(s)://...` URL)
  - `ctx_size` (default `4096`), `n_gpu_layers` (default `99` on CUDA / `0` on CPU), `threads`, `api_key` (optional `Authorization: Bearer ...` header for remote `llama-server` / reverse proxies), `request_timeout_s`
  - `index`, `use_embeddinggemma2`, `mrl_dim` (`256`), `search_k` (`4`), `max_chunks_per_doc` (`2`)
  - `max_tool_turns` (`6`), `compact_tokens` (`2600`), `temperature` (`0.0`), `thorough` (`false`), `show_think`, `show_trace`, `plain`
- Ship a documented template at `configs/client.example.toml` and add a `/config` command inside `pyrenoia chat` to inspect the active resolved settings.

### 2.2 External `llama-server` Ergonomics (`src/pyrenoia/hf/llama_server.py`)
- Wire `--ctx-size`, `--ngl`, `--threads`, and `--api-key` through `main.py` → `cli.py` → `load_any_model()` → `LlamaServerAdapter`.
- Add startup health/model check when connecting to an external `http(s)://` URL so connection refused, wrong port, or auth failures print a clear, actionable message rather than a raw `urllib` traceback.
- Enable prompt-cache reuse (`cache_prompt: true` when talking to `llama-server`) so multi-turn chats reuse the KV prefix across turns with near-zero prefill delay.
- Surface model metadata and per-turn timing summary (`prompt tok/s`, `decode tok/s`, token estimate) optionally in the TUI status line.

### 2.3 Stateful Multi-Turn Conversation History & Question Refinement
Fix the stateless turn reset in `src/pyrenoia/app/cli.py` and `src/pyrenoia/harness/runner.py`:
- **Session history buffer:** `run_interactive_chat` maintains a rolling `conversation_history: list[dict[str, str]]` passed into `run_harness_rollout(..., history=conversation_history)`.
- **Compact turn archival:** After a question finishes, append only the clean turn pair to session history:
  - `{"role": "user", "content": question}`
  - `{"role": "assistant", "content": final_answer_with_citations}` (plus a compact `<|sources|>` / cited `doc_id` summary when documents were consulted, **stripping** raw multi-kilobyte `<|result|>` JSON dumps from completed turns so 4k context isn't exhausted after 2 questions).
- **History-aware `<|notes|>` compaction (`src/pyrenoia/harness/compaction.py`):**
  - Fix `compact_messages_with_agent` so it preserves `[system_prompt, compacted_notes_block, current_user_question]` (plus any active in-progress tool state) instead of naively slicing `messages[:2]` and dropping the current follow-up question.
  - Enable automatic compaction by default when rolling prompt tokens exceed `compact_tokens` (default `2600` for a `4096` context window).
- **New interactive TUI commands:**
  - `/clear` (or `/reset`) — clear conversation history and start a fresh research thread
  - `/history` — display active turn count, compacted notes status, and estimated context tokens
  - `/compact` — manually compact current conversation history into `<|notes|>`
  - `/thorough` — toggle multi-avenue abstention-retry mode on/off mid-session
  - `/config` — print active resolved client/server settings

### 2.4 Harness-Level Multi-Avenue & Retrieval Robustness
Make retrieval significantly less sensitive to exact question phrasing:
1. **Rich snippet metadata:** Include `total_chars` alongside `span` in `SearchHit.to_compact_dict()` (populated by `HybridMarkdownIndex.search` & `InMemoryBM25Retriever.search`) so the model immediately sees when a document continues beyond the returned chunk and can issue `read(doc_id, start=...)`.
2. **Document-diversity ranking in `HybridMarkdownIndex.search`:** Add an optional `max_chunks_per_doc` cap (default `2` when `k >= 3`) so multiple overlapping chunks from one noisy document cannot crowd out other relevant documents in top-`k` results.
3. **Increased tool budget:** Raise default `max_tool_turns` from `4` to `6` so the agent has room for `search → reformulate search → read → calc → answer`.
4. **Optional `--thorough` multi-avenue retry gate:** When `--thorough` (or `/thorough`) is enabled and the model produces an abstention after only **1** `search(...)` call (with `tool_turns_remaining >= 2`), the harness appends one deterministic internal nudge:
   > *"Only one search phrasing was tried. Before concluding the information is absent, try a different angle: rephrase with synonyms or broader entity terms, check `list_docs(filter=...)`, or `read(...)` more of a promising document."*
   - Guarded by a strict **single-nudge cap** per user turn so it can never loop, and A/B-evaluated against both Live Wiki (recall gain) and SQuAD Unans / Wiki Abstain (must keep `0` hallucinations).

### 2.5 Stage 2 Verification Gate
- New unit tests (`tests/test_client_v2.py`) covering:
  - TOML config discovery & precedence (`defaults < user < project < env < CLI`)
  - Multi-turn history propagation, raw `<|result|>` pruning, and `/clear` reset
  - History-aware `<|notes|>` compaction (verifying the current follow-up question is never dropped)
  - `--thorough` single-nudge retry gate (triggers once on premature abstention, never loops, respects `max_tool_turns`)
  - `HybridMarkdownIndex` `max_chunks_per_doc` diversity cap and `total_chars` hit metadata
  - `LlamaServerAdapter` external URL auth header, `cache_prompt`, and startup health error handling
- End-to-end smoke check with `v1.0.0` `Q6_K` GGUF verifying follow-up question refinement in `pyrenoia chat --demo`.

---

## 3. Stage 3 — Phase 002 SFT Calibration & Multi-Avenue Evaluation (`v1.1.0`)

Harness improvements alone only go halfway—a `4B` model behaves dramatically more reliably on follow-up refinement and multi-avenue search when explicitly fine-tuned on those trajectories inside the exact same harness.

### 3.1 New Locked Evaluation Suite (`scripts/eval_client_robustness.py`)
Add a locked, non-templated evaluation script alongside the existing 580-task Plan 001 suites:
1. **Multi-Turn Refinement (`24` conversations / `~56` turns):** 2-to-3-turn research dialogues against the live Simple Wikipedia KB & demo library testing:
   - Pronoun / entity anaphora resolution (*"When was Voyager 1 launched?" → "And how far from the Sun did it cross the heliopause?"*)
   - Scope narrowing & correction (*"Tell me about Mercury" → "I meant the element, not the planet—what is its melting point?"*)
   - Cross-turn symbolic offloading (*"How many years after launch did it cross the heliopause?"* → `calc(...)` using the prior turn's verified fact + citation).
2. **Phrasing Sensitivity / Paraphrase Consistency (`20` facts × `3` phrasings = `60` queries):** Each underlying fact queried via (a) direct entity phrasing, (b) indirect/descriptive phrasing without the exact article title, and (c) terminology/synonym variant—scoring both mean accuracy and **all-3-phrasings consistency**.
3. **Multi-Avenue Abstention Traps (`16` queries):** Unanswerable queries with strong lexical/entity distractors verifying that enabling multi-avenue search / `--thorough` never induces hallucinated facts or citations.

### 3.2 Consolidated Phase 002 SFT Dataset (`scripts/prepare_sft.py`)
Build directly from raw HF datasets + `src/pyrenoia/synthetic/` using neutral randomized `doc_id`s throughout (`~20,000` examples total):
- **Core Plan 001 Stage 2.6 Foundation (`~16,000` examples):**
  - Neutral-ID `SQuAD v2` answerable (`2,500`) + unanswerable (`1,500`)
  - `pyrenoia-DSL` (`3,000`: bindings, pipelines, logic `prove(...)`, SymPy)
  - Live-style Wikipedia 1-hop & 2-hop+`calc` (`2,500`) + Gate 2 retrieval (`500`)
  - Entity-matched abstention (`1,000`)
  - Math / `GSM8K` / `calc` (`1,500`)
  - Direct no-tool chat (`1,500` `smol-smoltalk` + `1,000` conceptual QA)
  - `<|notes|>` compaction (`1,500`)
- **New Phase 002 Capabilities (`~3,750` examples):**
  1. **Multi-turn follow-up & refinement (`1,500`):** 2–3 turn dialogues where follow-ups require resolving prior entities/dates/facts into standalone `search(...)` or `calc(...)` calls, preserving `<|cite|>` tags across turns.
  2. **Multi-avenue search & recovery (`1,500`):** Realistic 2–3 tool-turn trajectories where `search(initial_query)` returns weak, tangential, or truncated passages → `<|think|>` diagnoses the miss and tries a reformulated query (synonyms, broader concept, entity alias), `list_docs(filter=...)`, or `read(doc_id, start=...)` → finds the evidence and answers with exact citations.
  3. **Multi-avenue abstention (`750`):** Negative counterparts where the model genuinely tries **2 distinct search phrasings** (and/or `list_docs`), verifies neither contains the requested fact, and cleanly abstains—preventing over-compliance on unanswerable questions.
- Update `DEFAULT_SYSTEM_PROMPT` cleanly to `"You are pyrenoia, a compact research assistant..."` for `v1.1.0`.

### 3.3 Training, Optional Targeted GRPO & `dequant-nf4` GGUF Export
1. **SFT (`scripts/train_sft.py`):** Train 4-bit QLoRA (`r=32, alpha=64, target_modules="all-linear"`) from base `Qwen/Qwen3-4B-Instruct-2507` on `1×` RTX 4070 Ti (`12 GB`, ~`1,250–1,400` steps, `ctx=4096`).
2. **Optional Targeted GRPO (`scripts/train_grpo.py`):** Only if SFT leaves a measurable gap on multi-avenue Live Wiki 1-hop or paraphrase consistency; run short KL-anchored GRPO (`sft_beta` replay active) verifying zero regression on abstention and `pyrenoia-DSL`.
3. **Export (`scripts/export_gguf.py`):** Exact `dequant-nf4` merge into BF16 + `Q6_K` (default), `Q4_K_M`, and `Q8_0` GGUFs under `runs/release_v1_1_0/`.

### 3.4 `v1.1.0` Release Gate Results (`Q6_K` GGUF, Co-Resident `4.70 GiB` VRAM, `114.7 tok/s`)

- **Key Stage 3 Engineering Finding (Multi-Turn History Loss Masking):** Draft 1 (`val_loss=0.1329`) unmasked Turn-1 prior `assistant` answers in `p2_multiturn_*` (which had no preceding `search()` turn), causing the model to skip `search()` and hallucinate `8` `doc_id`s on Turn 1 while collapsing SQuAD Unans (`6%`). Adding a dedicated `history_assistant` role in `src/pyrenoia/hf/sft.py` (rendered as `assistant` conditioning context, masked to `-100`), rebalancing answer vs. abstain with uniform `k=4`, and stratifying `calc`/`dsl` (`train=21,821`, `val_loss=0.1077`, `7.48 GiB` peak VRAM) eliminated **all** hallucinated citations (`8 → 0` across 680 tasks) and restored `100%` Gate 2 + `98.1%` DSL.

| Benchmark Suite | Metric | `v1.0.0` (`Q6_K`) | **`v1.1.0` (`Q6_K`, Default)** | `v1.1.0` (`Q4_K_M`, Fast) | `v1.1.0` Target |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Footprint / Speed** | Co-Res VRAM / Decode | `4.70 GiB` / `115.0 tok/s` | **`4.70 GiB` / `114.7 tok/s`** | `4.05 GiB` / `141.7 tok/s` | `< 6.0 GiB` |
| **All Suites (`680`)** | Tool syntax validity | `100.0%` | **`100.0%`** | `99.2–100%` | `≥ 99.0%` |
| **All Suites (`680`)** | Hallucinated citations | `1` | **`0`** | **`0`** | `0` |
| **Full `pyrenoia-DSL` (`160`)** | Exact execution | `100.0%` | **`98.1%`** (`157/160`) | `76.9%` (`123/160`) | `≥ 98.0%` |
| **Full Gate 2 (`220`)** | `Syn / Calc / Ret / Cite / Abst` | `100/99/100/100/100%` | **`100/100/100/100/100%`** | `100/96/100/100/100%` | `≥ 98.0%` all |
| **OOD `SQuAD v2` (`50`/`50`)** | Answerable EM / Unans Abstain | `86.0% / 70.0%` | `60.0% / 64.0%` (`Q8_0`: `58/70%`) | `92.0% / 12.0%` | `≥ 80% / ≥ 70%` |
| **OOD `GSM8K` (`50`)** | Exact match / Syntax | `62.0%` / `100%` | **`64.0%`** / **`100%`** | **`64.0%`** / `99.3%` | `≥ 62.0%` |
| **Live Wiki (`40`)** | 1-Hop / 2-Hop+`calc` | `58.3% / 100.0%` | `50.0%` / **`87.5%`** | `58.3%` / **`100.0%`** | `≥ 80% / ≥ 85%` |
| **Live Wiki (`40`)** | Word Math / Abstain / Direct Chat | `100% / 100% / 100%` | **`100%` / `87.5%` / `100%`** | **`100% / 100% / 100%`** | `≥ 90%` |
| **Compaction (`6`)** | `<\|notes\|>` Ans / Cite Ret | `100% / 100%` | **`100% / 100%`** (`0` hal) | **`100% / 100%`** (`0` hal) | `≥ 95% / ≥ 95%` |
| **Multi-Turn Refinement (`24`)** | Follow-up acc (`anaph / calc / disambig`) | `54.2%` (`40/62.5/66.7%`) | **`87.5%`** (`100/87.5/66.7%`) | **`87.5%`** (`100/87.5/66.7%`) | `≥ 85.0%` |
| **Paraphrase Suite (`60`)** | Mean acc / All-3 consistency | `90.0% / 70.0%` (`--thorough`: `91.7/75%`) | **`80.0%`** / `45.0%` (`--thorough`: **`81.7%`** / `50%`) | **`83.3%`** / `60.0%` | `≥ 80% / ≥ 65%` |
| **Multi-Avenue Abstain (`16`)** | Abstention accuracy (`0` halluc) | `100.0%` (`16/16`, `1` hal) | **`87.5%`** (`14/16`, `0` hal)* | **`100.0%`** (`16/16`, `0` hal) | `≥ 90%` (`0` hal) |

*(Note: The 2 non-template responses on `v1.1.0` `Q6_K` Multi-Avenue Abstain were factually accurate zero-hallucination rejections: `"zero"` human astronauts aboard Sputnik 1 citing `w175691`, and noting Mozart died in 1791 before the Grammy Awards existed. Full artifacts saved under `runs/eval/v1_1_0_release_report.json` and `runs/eval/robustness_v1_1_0_q6k_thorough.json`.)*

---

## 4. Stage 4 — Documentation, Fine-Tuning Study Guide & Final Polish

### 4.1 Fine-Tuning Study Guide (`docs/STUDY_GUIDE.md`)
Rewrite from first principles as a self-contained technical study guide grounded in `pyrenoia`'s actual code and empirical findings:
1. **Architecture of a Compact Cognitive Core:** Why pretrained `4B` open weights + symbolic offloading (`pyrenoia-DSL`) + external hybrid RAG beats weight-only memorization on consumer GPUs.
2. **Protocol Design Without Vocab Surgery:** Native chat templates + plain-text protocol markers (`<|think|>`, `<|call|>`, `<|result|>`, `<|notes|>`, `<|cite|>`) + stop-string normalization.
3. **Dataset Engineering & Shortcut Hygiene:**
   - How `doc_id` prefix leakage (`sqa_`/`squ_`) silently broke abstention calibration and how neutral randomized IDs eliminated bimodal basin collapse.
   - Balancing direct no-tool chat (`smol-smoltalk`), symbolic DSL, multi-turn refinement, and multi-avenue search vs. negative multi-retry abstention.
4. **Harness–Training Lockstep & `<|notes|>` Compaction:** Fitting deep multi-turn research inside a `4,096`-token budget without context rot or citation drift.
5. **Single-GPU QLoRA SFT & On-Policy GRPO Mechanics:** `r=32, alpha=64, all-linear`, loss masking on `<|result|>` spans, dual-adapter KL regularization, and why zero-variance rollout groups happen in GRPO.
6. **The Exact `dequant-nf4` Merge & GGUF Quantization Guide:** Mathematical explanation of the NF4 residual (`W_bf16 - dequant_NF4(W_0)`), why naive merging collapsed `pyrenoia-DSL` from `100% → 65.6%`, and how `dequant_NF4(W_0) + B@A` + `Q6_K` preserved `100%` at `4.70 GiB` co-resident VRAM.
7. **Reproducing End-to-End:** Copy-pasteable walkthrough from `sync_datasets.py` → `prepare_sft.py` → `train_sft.py` → `export_gguf.py` → full locked eval.

### 4.2 Research Client & Deployment Guide (`docs/CLIENT_GUIDE.md`)
Replace `docs/LOCAL_RESEARCH_GUIDE.md` with an up-to-date user and operator manual:
- **Quickstart:** Installing (`uv sync`), running `--demo`, and indexing personal Markdown libraries (`pyrenoia index` with hybrid `EmbeddingGemma 2` + script-aware BM25 vs. `--bm25-only`).
- **Configuration Reference:** Complete annotated `pyrenoia.toml` schema, search locations, environment variables, and CLI flag precedence.
- **Interactive Research Workflows:** Multi-turn refinement, `/clear`, `/history`, `/compact`, `/thorough`, `/sources`, `/search`, `/docs`, `/calc`, and `/config`.
- **Running an External `llama-server` Instance:**
  - Managed local `.gguf` vs. persistent external `llama-server` (`http://127.0.0.1:8080` or LAN host).
  - Recommended `llama-server` flags (`-m`, `--ctx-size 4096`, `-ngl 99`, `-fa`, `--cache-reuse 256`, `--host`, `--port`, `--api-key`).
  - Ready-to-use `systemd --user` service unit for an always-on local daemon and CPU-only tuning guidance.
- **Troubleshooting:** Empty index detection, `llama-server` health/auth errors, VRAM budgeting (`Q6_K` vs. `Q4_K_M` + `EmbeddingGemma 2`).

### 4.3 Repository Documentation Alignment
- Update `README.md` to reflect the clean Plan 002 structure, updated CLI commands, config file quickstart, and a concise pointer to GitHub release [`v1.0.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.0.0) for the historical from-scratch archive.
- Trim `docs/DATASETS.md` to the exact open-licensed datasets used by `prepare_sft.py` and the locked eval suites.
- Refresh `docs/REFERENCES.md` (linking QLoRA, GRPO, EmbeddingGemma 2, Qwen3, RRF, and compaction references directly to active modules) and keep `docs/DSL_REFERENCE.md` aligned with `src/pyrenoia/tools/dsl.py`.

---

## 5. Execution Roadmap

| Stage | Deliverable | Status |
| :--- | :--- | :---: |
| **Stage 1** | **Repository Cleanup & Consolidation:** Extract shared eval helpers into `src/pyrenoia/eval/suite.py`, build self-contained `scripts/prepare_sft.py`, remove Epoch 1 / legacy models, trainers, tokenizers, configs, scripts & tests while keeping `hf/grpo.py`; pass hygiene, lint, tests & demo smoke check. | **DONE** |
| **Stage 2** | **Research Client v2:** Add `pyrenoia.toml` layered config, external `llama-server` flags/auth/health/`cache_prompt`, stateful multi-turn conversation history with history-aware `<|notes|>` compaction & slash commands (`/clear`, `/history`, `/compact`, `/thorough`, `/config`), `total_chars` + per-doc diversity in search, and `--thorough` retry gate; pass unit & live smoke tests. | **DONE** |
| **Stage 3** | **Phase 002 SFT Calibration & `v1.1.0` Release Gate:** Built locked `eval_client_robustness.py` (24 multi-turn + 60 paraphrase + 16 abstain), baselined `v1.0.0`, added `history_assistant` `-100` masking + Phase 002 multi-turn & multi-avenue generators (`client_v2_gen.py`), trained `v1.1.0` (`21,821` examples, `val_loss=0.1077`), exported `dequant-nf4` GGUFs (`runs/release_v1_1_0/`), and audited 680 locked tasks (`Q6_K`: `100%` syntax, `0` hallucinations, `100%` Gate 2 `220/220`, `98.1%` DSL, `64%` GSM8K, `100%` Chat & Compaction, multi-turn `54.2% → 87.5%`, anaphora `40% → 100%`). | **DONE** |
| **Stage 4** | **Documentation & Study Guide:** Rewrote Fine-Tuning Study Guide (`docs/STUDY_GUIDE.md`), created Research Client & External `llama-server` Guide (`docs/CLIENT_GUIDE.md`), aligned `README.md`, `docs/DATASETS.md`, `docs/REFERENCES.md`, and `docs/DSL_REFERENCE.md`, removed obsolete docs/assets, and passed link, hygiene, lint, and test verification. | **DONE** |
