# `pyrenoia` Plan 001: Fine-Tuning Open-Weights Models Into a Verifiable Cognitive Core

> *Follows the archived single-GPU from-scratch research track ([`archive_from_scratch/README.md`](archive_from_scratch/README.md), [`EXPERIMENTS.md`](../docs/EXPERIMENTS.md)). Starting fresh from open-weights pretrained bases (`0.5B–4B`) on `1×` RTX 4070 Ti (`12 GB` VRAM).*

---

## 0. Pivot Rationale & Core Vision

Our from-scratch experiments (`001–003`) proved the entire **`pyrenoia` cognitive-core harness**:
- **`pyrenoia-DSL` (`safe_dsl`):** Deterministic `let`-binding expressions, `|>` pipelines, SymPy algebra/calculus, and `prove(...)` deduction (`100%` syntax & execution).
- **Hybrid Local Retrieval:** `google/embeddinggemma-2` (`256d` MRL) + SQLite FTS5 BM25 over `209,666` Simple Wikipedia leads (`95.0%` `R@3`) and local Markdown libraries.
- **Verifier-Gated Trajectories & RLVR:** `35,000` teacher-verified multi-hop/abstention/direct-chat examples + `grpo.py` process/outcome rewards + locked audit scripts (`eval_real_research.py`, `eval_dsl.py`, `eval_gate2.py`, `eval_ood.py`).

What `201M` trained from scratch on `13.5B` tokens (`~7 days`) could *not* cross on `1×` `12 GB` GPU is the **world-model wall**—free-prose conceptual explanations and 1-hop reading comprehension still suffered from entity confabulation because `13.5B` tokens is `150×–2,500×` smaller than modern open-weights pretraining (`2T–36T` tokens).

**New Strategy:** Start from compact, permissively licensed open-weights models (`0.5B–4B`) that *already* possess fluent language, reading comprehension, and broad world knowledge, and adapt them in hours—via LoRA/QLoRA SFT + on-policy verifiable GRPO—into disciplined, zero-hallucination `pyrenoia` cognitive cores.

---

## 1. Stage 1 — Compact Open-Model Suitability Bake-Off (`First Concrete Step`)

Before committing to full multi-stage post-training, systematically evaluate candidate open bases on our **exact existing problem sets** (`eval_real_research.py`, `eval_dsl.py`, `eval_gate2.py`, `eval_ood.py`).

### 1.1 Candidate Slate (`12 GB` VRAM Compatible, Open Licenses)

| Tier | Model | Params | License | Fit Mode (`12 GB` VRAM) | Why Test |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Sub-1B Fast** | `HuggingFaceTB/SmolLM2-360M-Instruct` | `0.36B` | Apache-2.0 | BF16 Full / LoRA | Ultra-fast tiny anchor (`~250+ tok/s` inference) |
| **Sub-1B Fast** | `Qwen/Qwen2.5-0.5B-Instruct` | `0.5B` | Apache-2.0 | BF16 Full / LoRA | Compact `18T`-tok base; fast full-FT & GRPO |
| **Sub-1B Fast** | `Qwen/Qwen3-0.6B` | `0.6B` | Apache-2.0 | BF16 Full / LoRA | `36T`-tok base with native `<think>` support |
| **1B–2B Sweet Spot** | `google/gemma-3-1b-it` | `1.0B` | Gemma | BF16 LoRA | Strong distilled 1B prose & reading comprehension |
| **1B–2B Sweet Spot** | `Qwen/Qwen2.5-1.5B-Instruct` | `1.5B` | Apache-2.0 | BF16 LoRA | Proven math/coding/instruction sweet spot |
| **1B–2B Sweet Spot** | `Qwen/Qwen3-1.7B` | `1.7B` | Apache-2.0 | BF16 LoRA | Native reasoning + strong `36T`-tok world model |
| **1B–2B Sweet Spot** | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `1.7B` | Apache-2.0 | BF16 LoRA | Clean `11T`-tok open-recipe reference |
| **3B–4B Upper Bound** | `Qwen/Qwen2.5-3B-Instruct` | `3.0B` | Qwen Research | 4-bit QLoRA | Reading/abstention ceiling check |
| **3B–4B Upper Bound** | `microsoft/Phi-4-mini-instruct` | `3.8B` | MIT | 4-bit QLoRA | Strong MIT-licensed reasoning/math base |
| **3B–4B Upper Bound** | `Qwen/Qwen3-4B` | `4.0B` | Apache-2.0 | 4-bit QLoRA | Upper bound for `12 GB` local research core |

### 1.2 Step 1.1 — Unified HF / PEFT Adapter (`src/pyrenoia/hf/`)
- Add `peft` (and optional `bitsandbytes` / `accelerate`) to `pyproject.toml`.
- Build a thin `HFModelAdapter` implementing the exact generation/chat interface expected by `eval_real_research.py`, `eval_dsl.py`, `eval_gate2.py`, `eval_ood.py`, and `pyrenoia chat`.
- **Protocol Mapping (Zero Vocab Surgery First):** Render `<|think|>...<|/think|>`, `<|call|>...<|/call|>`, `<|result|>...<|/result|>`, and `<|cite|>doc_id<|/cite|>` as **plain-text XML/bracket markers inside each model's native chat template** (`tokenizer.apply_chat_template`) rather than resizing embeddings. This preserves pretrained embedding geometry and works identically across all model families with LoRA.

### 1.3 Step 1.2 — Zero-Shot Baseline Sweep (`~5–10 min` / model)
- Score every candidate **before any fine-tuning** on all 4 locked suites (testing both pure `DEFAULT_SYSTEM_PROMPT` and a 1-shot format-example prompt so formatting friction is separated from world-knowledge / reading-comprehension capability).
- Measure: raw `Wiki 1-hop`, `Wiki multihop+calc`, `word_math`, `anti-fantasy abstention`, `direct_chat`, `OOD SQuAD`, `OOD GSM8K`, plus local inference throughput (`tok/s`) and peak VRAM.

### 1.4 Step 1.3 — Standardized Fast LoRA Bake-Off (`~1–2h` / model)
- Select the top 3–4 candidates across size tiers (e.g., best sub-1B, best `1.5B–1.7B`, and best `3B–4B`).
- Train each with standardized LoRA (`r=32, alpha=64`, target `q/k/v/o/gate/up/down`, `ctx=4096`, `bf16` or 4-bit QLoRA for `3B+`, cosine LR `2e-4`, `1–2` epochs) on our calibrated `v3` SFT dataset (`data/phase5_en_rag_v3_calibrated/sft/`).
- Compare all 4 locked suites + `tok/s` + VRAM to lock the **winning base model(s)** for Stages 2–4.

---

## 2. Stage 2 — Calibrated Multi-Turn SFT & Data Hygiene

Before (or right after) the bake-off, fix the three data-mix regressions isolated in the Stage 3.3 audit:
1. **Restore `pyrenoia-DSL` `let`-Bindings (`0% → 100%`):** Ensure multi-step word problems (`A lab purchases 30 sensors...`) route to `dsl("let ...")` rather than being outvoted by scalar `calc(...)` chains.
2. **Eliminate Spurious `calc()` & Over-Compliance (`Abstention 25% → ≥90%`, `SQuAD Unans 8% → ≥75%`):** Balance plain 1-hop and negative abstention examples so impossible premises (`a_eiffel_purple`, `a_newton_nobel`, `a_mars_subway`) trigger explicit abstention instead of fabricated arithmetic.
3. **Sharpen No-Tool Direct Chat (`0% → ≥90%`):** Give clear boundary examples so conceptual questions (`stack vs. queue`, `recursion`, `hash table`, `binary search`) answer cleanly from the pretrained world model without unnecessary `search(...)` calls.
4. **Conceptual Sanity Audit:** Verify on free-prose prompts and `direct_chat` that the fine-tuned model retains the base model's conceptual accuracy with zero confabulation.

---

## 3. Stage 3 — On-Policy Verifiable RLVR (GRPO on LoRA)

Adapt `src/pyrenoia/train/grpo.py` for PEFT LoRA adapters (`kl_beta` anchored to the Stage 2 SFT adapter) and run targeted GRPO (`150–400` steps) over:
- Live `simple_wiki_leads` 1-hop & 2-hop+`calc` tasks (rewarding exact answer + valid `<|cite|>` + zero hallucinations),
- Entity-matched abstention traps (symmetric `+1.0 / -1.0` abstention reward),
- `pyrenoia-DSL` & `word_math` exact execution, and
- Direct no-tool chat routing discipline.

---

## 4. Stage 4 — Local Deployment (`pyrenoia chat`) & `v1.0.0` Release Gate

Merge the winning LoRA adapter back into base weights (and export `GGUF` `Q4_K_M` / `Q8_0` for ultra-fast local `llama-server` / CPU+GPU inference alongside BF16 in `pyrenoia chat`).

### `v1.0.0` Release Gate Thresholds (Upgraded for Pretrained Open Bases)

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
| **Locked OOD** | `GSM8K` EM / `SQuAD v2` EM & Abstain | **`≥ 60.0%`** / **`≥ 70.0%`** |

---

## 5. Execution Roadmap

| Stage | Deliverable | Status |
| :--- | :--- | :---: |
| **Stage 1.1** | **HF / PEFT Adapter (`src/pyrenoia/hf/`):** Unified `.generate()` / chat-template adapter + `peft` dependencies wired into `eval_*.py` and `pyrenoia chat`. | **NEXT** |
| **Stage 1.2** | **Zero-Shot Suitability Sweep:** Score `0.5B–4B` open candidates zero-shot on all 4 locked suites + `tok/s` / VRAM. | **PLANNED** |
| **Stage 1.3** | **Standardized LoRA Bake-Off:** Fine-tune top 3–4 candidates on `v3` SFT; lock winning base model(s). | **PLANNED** |
| **Stage 2** | **Calibrated Multi-Turn SFT:** Fix `bindings`, `abstain`, and `direct_chat` proportions; verify zero free-prose confabulation. | **PLANNED** |
| **Stage 3** | **On-Policy GRPO / RLVR (LoRA):** Verifiable reward polish over live Wiki, DSL, math, and abstention traps. | **PLANNED** |
| **Stage 4** | **Merge, Quantize (`GGUF`), & `v1.0.0` Gate:** Clear all release thresholds and ship `pyrenoia chat` integration. | **GATE** |
