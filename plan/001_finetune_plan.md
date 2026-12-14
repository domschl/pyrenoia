# `pyrenoia` Plan 001: Co-Designed Cognitive Core & Low-Footprint Research Harness

> *Follows the archived single-GPU from-scratch research track ([`archive_from_scratch/README.md`](archive_from_scratch/README.md), [`EXPERIMENTS.md`](../docs/EXPERIMENTS.md)). Starting fresh from open-weights pretrained bases (`0.5B–4B`) trained on `1×` RTX 4070 Ti (`12 GB` VRAM), co-designed with a lean, always-on research harness for weak hardware.*

---

## 0. Pivot Rationale & Core Vision

Our from-scratch experiments (`001–003`) proved the entire **`pyrenoia` cognitive-core harness**:
- **`pyrenoia-DSL` (`safe_dsl`):** Deterministic `let`-binding expressions, `|>` pipelines, SymPy algebra/calculus, and `prove(...)` deduction (`100%` syntax & execution).
- **Hybrid Local Retrieval:** `google/embeddinggemma-2` (`256d` MRL) + SQLite FTS5 BM25 over `209,666` Simple Wikipedia leads (`95.0%` `R@3`) and local Markdown libraries.
- **Verifier-Gated Trajectories & RLVR:** `35,000` teacher-verified multi-hop/abstention/direct-chat examples + `grpo.py` process/outcome rewards + locked audit scripts (`eval_real_research.py`, `eval_dsl.py`, `eval_gate2.py`, `eval_ood.py`).

What `201M` trained from scratch on `13.5B` tokens (`~7 days`) could *not* cross on `1×` `12 GB` GPU is the **world-model wall**—free-prose conceptual explanations and 1-hop reading comprehension still suffered from entity confabulation because `13.5B` tokens is `150×–2,500×` smaller than modern open-weights pretraining (`2T–36T` tokens).

**New Strategy (Co-Designed Core + Always-On Harness):**
Start from compact, permissively licensed open-weights models (`0.5B–4B`) that *already* possess fluent language, reading comprehension, and broad world knowledge, and **co-design the fine-tuning and research harness together**. Instead of fine-tuning in isolation or relying on heavyweight external agents, `pyrenoia` specializes a small-footprint core (`< 4–6 GB` total RAM/VRAM co-resident with its embedder) for the exact tool contract, retrieval pipeline, and context-compaction loop it runs in production—completely self-contained and ready for always-on weak-hardware deployment.

---

## 1. Co-Designed Low-Footprint Research Harness Architecture

Compact `0.5B–4B` models lose major performance when paired with ad-hoc prompts or overflowing raw retrieval dumps. Co-designing the harness and training data around four invariants turns a small model into a reliable, always-on research agent:

1. **Tight, Token-Efficient Tool & Data-Source Contract:**
   - Unified schema covering local hybrid `EmbeddingGemma 2` (`256d`) + SQLite FTS5 BM25 retrieval (local Markdown / Wikipedia indexes), optional pluggable read-only external connectors (Wikipedia / arXiv / OpenAlex), and `pyrenoia-DSL` (`calc` / `dsl` / `prove`).
   - Compact snippet formatting with stable `doc_id` headers and strict token budgets per tool turn.
2. **Learned Context Compaction (`<|notes|>` Working Memory):**
   - When rolling context crosses a configurable threshold (e.g., `2,048–3,072` tokens) or after multi-hop retrieval bursts, the harness triggers a **compaction step** where the model distills raw `<|result|>` passages into a tight, `doc_id`-cited `<|notes|>` working-memory block before continuing.
   - Because the model is explicitly trained on compaction turns, deep multi-step research fits cleanly inside a `4k–8k` KV-cache budget on weak hardware without context rot or lost citations.
3. **Always-On Hardware Footprint Target:**
   - Quantized `GGUF` (`Q4_K_M` / `Q8_0`) core (`~0.5–2.5 GB` RAM/VRAM) + co-resident `EmbeddingGemma 2` (`~0.6 GB`) + SQLite FTS5 index = **`< 4 GB` total footprint** for `0.6B–1.7B` cores (and **`< 6 GB`** for `3B–4B`), enabling fast, always-on CPU/GPU inference with **zero model-swapping overhead**.
4. **Harness–Training Lockstep:**
   - Every Stage 2 SFT trajectory (multi-hop query reformulation, empty/noisy result recovery, and `<|notes|>` compaction) and every Stage 3 RLVR rollout executes inside the **exact same harness** (`src/pyrenoia/harness/`) used by `pyrenoia chat`.

---

## 2. Stage 1 — Harness Prototype, HF Adapter, & Open-Model Bake-Off (`First Concrete Step`)

Before committing to full multi-stage post-training, wire up the lean harness + unified Hugging Face adapter and evaluate candidate open bases on our **exact existing problem sets** (`eval_real_research.py`, `eval_dsl.py`, `eval_gate2.py`, `eval_ood.py`).

### 2.1 Candidate Slate (`12 GB` Training / `4–6 GB` Deployment Compatible, Open Licenses)

| Tier | Model | Params | License | Train Fit (`12 GB` VRAM) | Always-On Deploy (`Q4_K_M`) | Why Test |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **Sub-1B Fast** | `HuggingFaceTB/SmolLM2-360M-Instruct` | `0.36B` | Apache-2.0 | BF16 Full / LoRA | `~0.3 GB` | Ultra-fast tiny anchor for weak CPUs |
| **Sub-1B Fast** | `Qwen/Qwen2.5-0.5B-Instruct` | `0.5B` | Apache-2.0 | BF16 Full / LoRA | `~0.4 GB` | Compact `18T`-tok base; fast full-FT & GRPO |
| **Sub-1B Fast** | `Qwen/Qwen3-0.6B` | `0.6B` | Apache-2.0 | BF16 Full / LoRA | `~0.5 GB` | `36T`-tok base with native `<think>` support |
| **1B–2B Sweet Spot** | `google/gemma-3-1b-it` | `1.0B` | Gemma | BF16 LoRA | `~0.8 GB` | Strong distilled 1B prose & reading comprehension |
| **1B–2B Sweet Spot** | `Qwen/Qwen2.5-1.5B-Instruct` | `1.5B` | Apache-2.0 | BF16 LoRA | `~1.1 GB` | Proven math/coding/instruction sweet spot |
| **1B–2B Sweet Spot** | `Qwen/Qwen3-1.7B` | `1.7B` | Apache-2.0 | BF16 LoRA | `~1.2 GB` | Native reasoning + strong `36T`-tok world model |
| **1B–2B Sweet Spot** | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `1.7B` | Apache-2.0 | BF16 LoRA | `~1.2 GB` | Clean `11T`-tok open-recipe reference |
| **3B–4B Upper Bound** | `Qwen/Qwen2.5-3B-Instruct` | `3.0B` | Qwen Research | 4-bit QLoRA | `~2.0 GB` | Reading/abstention ceiling check |
| **3B–4B Upper Bound** | `microsoft/Phi-4-mini-instruct` | `3.8B` | MIT | 4-bit QLoRA | `~2.4 GB` | Strong MIT-licensed reasoning/math base |
| **3B–4B Upper Bound** | `Qwen/Qwen3-4B` | `4.0B` | Apache-2.0 | 4-bit QLoRA | `~2.5 GB` | Upper bound for `6 GB` always-on research core |

### 2.2 Step 1.1 — Unified HF / PEFT Adapter (`src/pyrenoia/hf/`) & Lean Harness (`src/pyrenoia/harness/`)
- Add `peft` (and optional `bitsandbytes` / `accelerate`) to `pyproject.toml`.
- Build `HFModelAdapter` implementing the exact generation/chat interface expected by `eval_real_research.py`, `eval_dsl.py`, `eval_gate2.py`, `eval_ood.py`, and `pyrenoia chat`.
- Build the lean `src/pyrenoia/harness/` loop (tool dispatcher, pluggable source registry for local hybrid RAG + optional read-only web/API connectors, and configurable `<|notes|>` context-compaction trigger).
- **Protocol Mapping (Zero Vocab Surgery First):** Render `<|think|>`, `<|call|>`, `<|result|>`, `<|notes|>`, and `<|cite|>doc_id<|/cite|>` as **plain-text markers inside each model's native chat template** (`tokenizer.apply_chat_template`) rather than resizing embeddings. This preserves pretrained embedding geometry and works identically across all model families with LoRA.

### 2.3 Step 1.2 — Zero-Shot Baseline Sweep (`~5–10 min` / model)
- Score every candidate **before any fine-tuning** on all 4 locked suites plus a lightweight **context-compaction / multi-hop evidence retention** probe (testing both pure `DEFAULT_SYSTEM_PROMPT` and a 1-shot format-example prompt so formatting friction is separated from world-knowledge / reading-comprehension capability).
- Measure: raw `Wiki 1-hop`, `Wiki multihop+calc`, `word_math`, `anti-fantasy abstention`, `direct_chat`, `OOD SQuAD`, `OOD GSM8K`, compaction citation retention, plus local inference throughput (`tok/s`) and peak RAM/VRAM.

### 2.4 Step 1.3 — Standardized Fast LoRA Bake-Off (`~1–2h` / model)
- Select the top 3–4 candidates across size tiers (e.g., best sub-1B, best `1.5B–1.7B`, and best `3B–4B`).
- Train each with standardized LoRA (`r=32, alpha=64`, target `q/k/v/o/gate/up/down`, `ctx=4096`, `bf16` or 4-bit QLoRA for `3B+`, cosine LR `2e-4`, `1–2` epochs) on our calibrated `v3` SFT dataset (`data/phase5_en_rag_v3_calibrated/sft/`).
- Compare accuracy vs. footprint (`tok/s`, RAM/VRAM) across all suites to lock the **winning always-on base model(s)** for Stages 2–4.

---

## 3. Stage 2 — Calibrated Multi-Turn & Compaction SFT

Using self-contained deterministic verification and local open-weights synthesis (without external agent dependencies), fix the three Stage 3.3 regressions and train native harness fluency:
1. **Restore `pyrenoia-DSL` `let`-Bindings (`0% → 100%`):** Ensure multi-step word problems (`A lab purchases 30 sensors...`) route to `dsl("let ...")` rather than being outvoted by scalar `calc(...)` chains.
2. **Eliminate Spurious `calc()` & Over-Compliance (`Abstention 25% → ≥90%`, `SQuAD Unans 8% → ≥75%`):** Balance plain 1-hop and negative abstention examples so impossible premises (`a_eiffel_purple`, `a_newton_nobel`, `a_mars_subway`) trigger explicit abstention instead of fabricated arithmetic.
3. **Sharpen No-Tool Direct Chat (`0% → ≥90%`):** Give clear boundary examples so conceptual questions (`stack vs. queue`, `recursion`, `hash table`, `binary search`) answer cleanly from the pretrained world model without unnecessary `search(...)` calls.
4. **Harness-Native Multi-Turn & `<|notes|>` Compaction Traces:** Train on query-reformulation, empty/noisy-hit recovery, and verifier-checked `<|notes|>` compaction (`0` dropped or hallucinated `doc_id`s).
5. **Conceptual Sanity Audit:** Verify on free-prose prompts and `direct_chat` that the fine-tuned model retains the base model's conceptual accuracy with zero confabulation.

---

## 4. Stage 3 — On-Policy Verifiable RLVR (GRPO Inside the Live Harness)

Adapt `src/pyrenoia/train/grpo.py` for PEFT LoRA adapters (`kl_beta` anchored to the Stage 2 SFT adapter) and run targeted GRPO (`150–400` steps) directly inside `src/pyrenoia/harness/` over:
- Live `simple_wiki_leads` 1-hop & 2-hop+`calc` tasks (rewarding exact answer + valid `<|cite|>` + zero hallucinations),
- Multi-turn compaction rollouts (penalizing dropped `doc_id`s or ungrounded claims after `<|notes|>` compression),
- Entity-matched abstention traps (symmetric `+1.0 / -1.0` abstention reward),
- `pyrenoia-DSL` & `word_math` exact execution, and
- Direct no-tool chat routing discipline.

---

## 5. Stage 4 — Always-On Local Deployment (`GGUF`) & `v1.0.0` Release Gate

Merge the winning LoRA adapter back into base weights and export `GGUF` (`Q4_K_M` / `Q8_0`) for ultra-fast local `llama-server` / CPU+GPU inference alongside BF16 in `pyrenoia chat`, verifying `< 4–6 GB` total co-resident footprint with `EmbeddingGemma 2`.

### `v1.0.0` Release Gate Thresholds

| Benchmark Suite | Metric | `v1.0.0` Target |
| :--- | :--- | :---: |
| **All Suites** | Tool syntax validity | **`≥ 99.0%`** |
| **Locked `pyrenoia-DSL`** | Overall (`bindings / logic / pipelines / symbolic`) | **`≥ 98.0%`** |
| **Locked Gate 2** | `Syntax / Calc / Retrieval / Cite / Abstain` | **`≥ 98.0%`** all (`0` hallucinated cites) |
| **Live Wiki (`209k` KB)** | `R@3` Hit / Query Cleanliness | **`≥ 90.0%`** / `≥ 95.0%` |
| **Live Wiki (`209k` KB)** | Wiki 1-Hop Grounded Accuracy | **`≥ 85.0%`** |
| **Live Wiki (`209k` KB)** | Wiki Multi-Hop + `calc` Accuracy | **`≥ 75.0%`** |
| **Live Wiki (`209k` KB)** | Valid Citation Rate (Hallucinated) | **`≥ 98.0%`** (`0` hallucinated) |
| **Live Wiki (`209k` KB)** | Word Math (`calc`) Accuracy | **`≥ 85.0%`** |
| **Live Wiki (`209k` KB)** | Anti-Fantasy Abstention | **`≥ 90.0%`** |
| **Live Wiki (`209k` KB)** | Direct Conceptual Chat | **`≥ 90.0%`** |
| **Harness Compaction** | `<|notes|>` Citation Retention (`0` hallucinated) | **`≥ 95.0%`** |
| **Locked OOD** | `GSM8K` EM / `SQuAD v2` EM & Abstain | **`≥ 60.0%`** / **`≥ 70.0%`** |

---

## 6. Execution Roadmap

| Stage | Deliverable | Status |
| :--- | :--- | :---: |
| **Stage 1.1** | **HF / PEFT Adapter (`src/pyrenoia/hf/`) & Lean Harness (`src/pyrenoia/harness/`):** Unified `.generate()` / chat-template adapter, tool dispatcher, pluggable retrieval/source contract, and `<|notes|>` compaction hook wired into `eval_*.py` and `pyrenoia chat`. | **NEXT** |
| **Stage 1.2** | **Zero-Shot Suitability Sweep:** Score `0.36B–4B` open candidates zero-shot on all 4 locked suites + compaction probe + `tok/s` / RAM-VRAM footprint. | **PLANNED** |
| **Stage 1.3** | **Standardized LoRA Bake-Off:** Fine-tune top 3–4 candidates on `v3` SFT; lock winning always-on base model(s). | **PLANNED** |
| **Stage 2** | **Calibrated Multi-Turn & Compaction SFT:** Fix `bindings`, `abstain`, `direct_chat`, and add verifier-gated `<|notes|>` compaction traces; verify zero free-prose confabulation. | **PLANNED** |
| **Stage 3** | **On-Policy GRPO / RLVR (LoRA in Harness):** Verifiable reward polish over live Wiki, compaction fidelity, DSL, math, and abstention traps. | **PLANNED** |
| **Stage 4** | **Merge, Quantize (`GGUF`), & `v1.0.0` Gate:** Verify `< 4–6 GB` always-on footprint, clear all release thresholds, and ship `pyrenoia chat`. | **GATE** |
