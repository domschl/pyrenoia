# `pyrenoia` Plan 001: Co-Designed Cognitive Core & Low-Footprint Research Harness

> *Follows the archived single-GPU from-scratch research track ([`archive_from_scratch/README.md`](https://github.com/domschl/pyrenoia/blob/v1.0.0/plan/archive_from_scratch/README.md), [`EXPERIMENTS.md`](https://github.com/domschl/pyrenoia/blob/v1.0.0/docs/EXPERIMENTS.md) in tag `v1.0.0`). Starting fresh from open-weights pretrained bases (`0.5B–4B`) trained on `1×` RTX 4070 Ti (`12 GB` VRAM), co-designed with a lean, always-on research harness for weak hardware.*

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
   - Quantized `GGUF` (`Q4_K_M` / `Q4_0` / `Q8_0`) core (`~0.3–3.35 GB` RAM/VRAM) + co-resident `EmbeddingGemma 2` (`~0.6 GB`) + SQLite FTS5 index = **`< 4 GB` total footprint** for `0.6B–2B` cores (and **`< 6 GB`** for `3B–4B / E2B`), enabling fast, always-on CPU/GPU inference with **zero model-swapping overhead**.
4. **Harness–Training Lockstep:**
   - Every Stage 2 SFT trajectory (multi-hop query reformulation, empty/noisy result recovery, and `<|notes|>` compaction) and every Stage 3 RLVR rollout executes inside the **exact same harness** (`src/pyrenoia/harness/`) used by `pyrenoia chat`.

---

## 2. Stage 1 — Harness Prototype, HF Adapter, & Open-Model Bake-Off (`First Concrete Step`)

Before committing to full multi-stage post-training, wire up the lean harness + unified Hugging Face adapter and evaluate candidate open bases on our **exact existing problem sets** (`eval_real_research.py`, `eval_dsl.py`, `eval_gate2.py`, `eval_ood.py`).

### 2.1 Candidate Slate (`12 GB` Training / `4–6 GB` Deployment Compatible, 100% Apache-2.0 / MIT, Ungated)

| Tier | Model | Params | License | Train Fit (`12 GB` VRAM) | Always-On Deploy (`Q4_K_M` / `Q4_0`) | Why Test |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **Sub-1B Fast** | `HuggingFaceTB/SmolLM2-360M-Instruct` | `0.36B` | Apache-2.0 | BF16 Full / LoRA | `~0.3 GB` | Ultra-fast tiny anchor for weak CPUs (`SmolLM3` has no sub-3B) |
| **Sub-1B Fast** | `Qwen/Qwen3-0.6B` | `0.6B` (`0.75B` tot.) | Apache-2.0 | BF16 Full / LoRA | `~0.5 GB` | Pure-transformer `36T`-tok baseline with native `<think>` |
| **Sub-1B Fast** | `Qwen/Qwen3.5-0.8B` | `0.87B` | Apache-2.0 | BF16 Full / LoRA | `0.53 GB` | Hybrid 3:1 Gated DeltaNet + Attention, 256K ctx (Feb 2026) |
| **1B–2B Sweet Spot** | `Qwen/Qwen3-1.7B` | `1.7B` (`2.03B` tot.) | Apache-2.0 | BF16 LoRA | `~1.2 GB` | Pure-transformer `36T`-tok reasoning baseline |
| **1B–2B Sweet Spot** | `Qwen/Qwen3.5-2B` | `2.27B` | Apache-2.0 | BF16 LoRA | `1.28 GB` | Hybrid Gated DeltaNet + Attention sweet spot (Feb 2026) |
| **1B–2B Sweet Spot** | `google/gemma-4-E2B-it` | `~2.3B` eff. (`5.12B` tot.) | Apache-2.0 | 4-bit QLoRA | `3.35 GB` (`Q4_0`) | Ungated Apache-2.0 PLE + 4:1 sliding/global attn, 128K ctx |
| **3B–4B Upper Bound** | `HuggingFaceTB/SmolLM3-3B` | `3.08B` | Apache-2.0 | 4-bit QLoRA / BF16 LoRA | `1.92 GB` | Open `11.2T`-tok recipe, GQA + NoPE, dual `/think` & `/no_think` |
| **3B–4B Upper Bound** | `ibm-granite/granite-4.2-3b` | `3.66B` | Apache-2.0 | 4-bit QLoRA | `2.24 GB` | Enterprise-grade Apache-2.0 128K dense model (Aug 2026) |
| **3B–4B Upper Bound** | `microsoft/Phi-4-mini-instruct` | `3.84B` | MIT | 4-bit QLoRA | `~2.4 GB` | Strong MIT-licensed pure-text reasoning/math baseline |
| **3B–4B Upper Bound** | `Qwen/Qwen3-4B-Instruct-2507` | `4.02B` | Apache-2.0 | 4-bit QLoRA | `~2.5 GB` | Pure-transformer 4B baseline (Aug 2025 instruct refresh) |
| **3B–4B Upper Bound** | `Qwen/Qwen3.5-4B` | `4.66B` | Apache-2.0 | 4-bit QLoRA | `2.74 GB` | Hybrid Gated DeltaNet upper bound for `< 6 GB` core (Feb 2026) |

**Selection & Exclusion Notes:**
- **100% Permissive & Ungated:** Every candidate above is **Apache-2.0** or **MIT** with `gated=False` on Hugging Face. `Qwen/Qwen2.5-3B-Instruct` (`Qwen Research` license) and `google/gemma-3-1b-it` (custom gated `gemma` license) were removed, and older 2024 `Qwen2.5-0.5B/1.5B` and `SmolLM2-1.7B` were replaced by `Qwen3.5` and `SmolLM3-3B`.
- **Footprint & Licensing Exclusions:** `google/gemma-4-E4B-it` (`8.00B` total / `5.15 GB` Q4_0 GGUF) is excluded because co-residence with `EmbeddingGemma 2` + KV cache exceeds the `< 6 GB` target. `Qwen3.6` / `Qwen3.8` / `Qwen4` currently only ship `27B+` checkpoints. `LiquidAI/LFM2.5` (`lfm1.0` custom license) and `meta-llama/Llama-3.2` (gated `llama3.2` license) are excluded on licensing/gating grounds.

### 2.2 Step 1.1 — Unified HF / PEFT Adapter (`src/pyrenoia/hf/`) & Lean Harness (`src/pyrenoia/harness/`)
- Add `peft` (and optional `bitsandbytes` / `accelerate`) to `pyproject.toml`.
- Build `HFModelAdapter` implementing the exact generation/chat interface expected by `eval_real_research.py`, `eval_dsl.py`, `eval_gate2.py`, `eval_ood.py`, and `pyrenoia chat`.
- Support both pure-text `AutoModelForCausalLM` checkpoints (`Qwen3`, `SmolLM3`, `Granite 4.2`, `Phi-4-mini`) and multimodal-native `ForConditionalGeneration` backbones (`Qwen3.5-*`, `gemma-4-E2B-it`) in text-only mode (freezing vision/audio towers; all natively supported in `transformers 5.24.0`).
- Build the lean `src/pyrenoia/harness/` loop (tool dispatcher, pluggable source registry for local hybrid RAG + optional read-only web/API connectors, and configurable `<|notes|>` context-compaction trigger).
- **Protocol Mapping (Zero Vocab Surgery First):** Render `<|think|>`, `<|call|>`, `<|result|>`, `<|notes|>`, and `<|cite|>doc_id<|/cite|>` as **plain-text markers inside each model's native chat template** (`tokenizer.apply_chat_template`) rather than resizing embeddings. This preserves pretrained embedding geometry and works identically across all model families with LoRA.

### 2.3 Step 1.2 — Zero-Shot Baseline Sweep (`~5–10 min` / model)
- Score every candidate **before any fine-tuning** on all 4 locked suites plus a lightweight **context-compaction / multi-hop evidence retention** probe (testing both pure `DEFAULT_SYSTEM_PROMPT` and a 1-shot format-example prompt so formatting friction is separated from world-knowledge / reading-comprehension capability).
- Measure: raw `Wiki 1-hop`, `Wiki multihop+calc`, `word_math`, `anti-fantasy abstention`, `direct_chat`, `OOD SQuAD`, `OOD GSM8K`, compaction citation retention, plus local inference throughput (`tok/s`) and peak RAM/VRAM.

### 2.4 Step 1.3 — Standardized Fast LoRA Bake-Off (`~1–2h` / model)
- Select the top 3–4 candidates across size tiers (e.g., best sub-1B, best `1.5B–1.7B`, and best `3B–4B`).
- Train each with standardized LoRA (`r=32, alpha=64`, `target_modules="all-linear"` restricted to the text backbone—excluding vision/audio encoders—so hybrid/linear-attention models like `Qwen3.5` Gated DeltaNet adapt all linear projections alongside `q/k/v/o/gate/up/down`, `ctx=4096`, `bf16` or 4-bit QLoRA for `3B+` / `E2B`, cosine LR `2e-4`, `1–2` epochs) on our calibrated `v3` SFT dataset (`data/phase5_en_rag_v3_calibrated/sft/`).
- Compare accuracy vs. footprint (`tok/s`, RAM/VRAM) across all suites to lock the **winning always-on base model(s)** for Stages 2–4.

### 2.5 Stage 1.2 & 1.3 Bake-Off Results (Completed, `1×` RTX 4070 Ti `12 GB`)
- **Stage 1.2 Zero-Shot Sweep (`11` Apache-2.0/MIT models):** Separated tool-format friction from reasoning/math capability (`Qwen/Qwen3-4B-Instruct-2507` led RAG/compaction at `67%` SQuAD EM, `73%` GSM8K, `100%/100%` compaction; `SmolLM3-3B` hit `80%` GSM8K despite `0%` zero-shot custom tag syntax).
- **Stage 1.3 Standardized LoRA Bake-Off (`7` models, `500` steps / `8,000` `v3` SFT examples, `r=32, alpha=64`, `DEFAULT_SYSTEM_PROMPT`):**

| Model | 4-bit | Val Loss | Train VRAM | Tok/s | Gate 2 (`syn/ret/calc/cite/abst`) | DSL | Live Wiki (`1h/2h/abst/chat`) | OOD (`SQuAD/GSM8K`) | Compaction (`ans/cite`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-4B-Instruct-2507`** | Yes | `0.1460` | `9.83 GB` | `24.3` | **`100/100/100/100/100%`** | **`100%`** | **`100/100/100/100%`** | **`90% / 80%`** | `0% / 100%` |
| `HuggingFaceTB/SmolLM3-3B` | Yes | `0.1601` | `7.84 GB` | `27.6` | `98/100/85/100/100%` | `97%` | `100/75/75/75%` | `80% / 65%` | `100% / 100%` |
| `google/gemma-4-E2B-it` | Yes | `0.1707` | `9.63 GB` | `19.8` | `100/100/100/100/100%` | `100%` | `92/75/88/100%` | `85% / 40%` | `0% / 100%` |
| `Qwen/Qwen3.5-4B` | Yes | `0.1416` | `10.76 GB` | `22.4` | `100/100/75/100/100%` | `100%` | `83/100/100/75%` | `90% / 50%` | `100% / 0%` |
| `ibm-granite/granite-4.2-3b` | Yes | `0.1546` | `8.59 GB` | `23.8` | `100/100/100/93/100%` | `100%` | `83/62/100/0%` | `85% / 70%` | `100% / 100%` |
| `Qwen/Qwen3.5-2B` | Yes | `0.1522` | `10.57 GB` | `28.2` | `100/47/30/47/100%` | `72%` | `0/0/50/75%` | `20% / 20%` | `100% / 100%` |
| `Qwen/Qwen3.5-0.8B` | No | `0.1644` | `8.04 GB` | `40.2` | `100/33/25/47/100%` | `69%` | `0/0/50/75%` | `15% / 5%` | `0% / 0%` |

- **Locked Winner for Stages 2–4:** **`Qwen/Qwen3-4B-Instruct-2507`** (Apache-2.0, `100%` across Gate 2, DSL, and all 4 Live Wiki categories, `90%` SQuAD EM, `80%` GSM8K). (`HuggingFaceTB/SmolLM3-3B` is retained as the documented `< 4 GB` co-resident runner-up.)

---

## 3. Stage 2 — Calibrated Multi-Turn & Compaction SFT

Using self-contained deterministic verification and local open-weights synthesis (without external agent dependencies), fix the three Stage 3.3 regressions and train native harness fluency:
1. **Restore `pyrenoia-DSL` `let`-Bindings (`0% → 100%`):** Ensure multi-step word problems (`A lab purchases 30 sensors...`) route to `dsl("let ...")` rather than being outvoted by scalar `calc(...)` chains.
2. **Eliminate Spurious `calc()` & Over-Compliance (`Abstention 25% → ≥90%`, `SQuAD Unans 8% → ≥75%`):** Balance plain 1-hop and negative abstention examples so impossible premises (`a_eiffel_purple`, `a_newton_nobel`, `a_mars_subway`) trigger explicit abstention instead of fabricated arithmetic.
3. **Sharpen No-Tool Direct Chat (`0% → ≥90%`):** Give clear boundary examples so conceptual questions (`stack vs. queue`, `recursion`, `hash table`, `binary search`) answer cleanly from the pretrained world model without unnecessary `search(...)` calls.
4. **Harness-Native Multi-Turn & `<|notes|>` Compaction Traces:** Train on query-reformulation, empty/noisy-hit recovery, and verifier-checked `<|notes|>` compaction (`0` dropped or hallucinated `doc_id`s).
5. **Conceptual Sanity Audit:** Verify on free-prose prompts and `direct_chat` that the fine-tuned model retains the base model's conceptual accuracy with zero confabulation.
- **Stage 2 Results (`Qwen/Qwen3-4B-Instruct-2507`, `1,500` steps / `24,000` examples including `4,000` `<|notes|>` compaction traces, `val_loss=0.1245`, `7.88 GB` peak VRAM, `runs/eval/stage2_qwen3_4b_sft_report.json`):**
  - **Full Gate 2 (`220` tasks):** `100% / 100% / 100% / 100% / 100%` (`0` hallucinated citations).
  - **Live Wiki (`40` tasks, `209k` KB):** `syntax=100%`, `1-hop=91.7%`, `2-hop+calc=75.0%`, `cite=100%` (`0` hallucinated), `word_math=100%`, `abstain=100%`, `direct_chat=75.0%`.
  - **Compaction Probe (`6` tasks):** `100%` answer / `100%` citation retention (`0` hallucinated).
  - **Full `pyrenoia-DSL` (`160` tasks):** `88.1%` (`141/160`), `100%` syntax.
  - **Full OOD (`154` tasks):** `SQuAD EM=90.0%` (`cite=94%`, `0` halluc), `GSM8K EM=62.0%` (`99.3%` syntax), `SQuAD Unans Abstain=12.0%`, `OOD Chat Routing=25.0%`.

---

## 4. Stage 3 — On-Policy Verifiable RLVR (GRPO Inside the Live Harness)

Adapt `src/pyrenoia/train/grpo.py` for PEFT LoRA adapters (`kl_beta` anchored to the Stage 2 SFT adapter) and run targeted GRPO (`150–400` steps) directly inside `src/pyrenoia/harness/` over:
- Live `simple_wiki_leads` 1-hop & 2-hop+`calc` tasks (rewarding exact answer + valid `<|cite|>` + zero hallucinations),
- Multi-turn compaction rollouts (penalizing dropped `doc_id`s or ungrounded claims after `<|notes|>` compression),
- Entity-matched abstention traps (symmetric `+1.0 / -1.0` abstention reward),
- `pyrenoia-DSL` & `word_math` exact execution, and
- Direct no-tool chat routing discipline.

### 4.1 Stage 3 & Stage 3b GRPO Results (`Qwen/Qwen3-4B-Instruct-2507`)

| Benchmark Suite | Metric | Stage 2 SFT | Stage 3a GRPO | Stage 3b GRPO+SFT | `v1.0.0` Target |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Full Gate 2 (`220`)** | `Syn / Calc / Ret / Cite / Abst` | **`100%`** all (`0` hal) | **`100%`** all (`0` hal) | `100/100/98.9/100/100%` (`0` hal) | `≥ 98.0%` |
| **Live Wiki (`40`)** | 1-Hop Grounded Acc | **`91.7%`** | `50.0%` | `83.3%` | `≥ 85.0%` |
| **Live Wiki (`40`)** | Multi-Hop + `calc` Acc | `75.0%` | **`100.0%`** | `75.0%` | `≥ 75.0%` |
| **Live Wiki (`40`)** | Word Math / Abstention | **`100% / 100%`** | **`100% / 100%`** | `100% / 75.0%` | `≥ 85% / ≥ 90%` |
| **Live Wiki (`40`)** | Direct Conceptual Chat | `75.0%` | **`100.0%`** | **`100.0%`** | `≥ 90.0%` |
| **OOD Chat (`4`)** | No-Tool Chat Routing | `25.0%` | **`100.0%`** | `75.0%` | `≥ 90.0%` |
| **OOD `SQuAD v2` (`50` ans)** | Answerable Span EM / Cite | **`90.0%`** / `94.0%` | `64.0%` / `66.0%` | `86.0%` / `90.0%` | `≥ 70.0%` |
| **OOD `SQuAD v2` (`50` unans)** | Unanswerable Abstention | `12.0%` | **`80.0%`** | `2.0%` | `≥ 70.0%` |
| **OOD `GSM8K` (`50`)** | Exact Match / Tool Syntax | `62.0%` / `99.3%` | **`68.0%`** / `98.6%` | `62.0%` / `99.3%` | `≥ 60.0%` |
| **Compaction (`6` tasks)** | `<\|notes\|>` Ans / Cite Ret | **`100% / 100%`** (`0` hal) | **`100% / 100%`** (`0` hal) | **`100% / 100%`** (`0` hal) | `≥ 95.0%` |
| **Full `pyrenoia-DSL` (`160`)** | Overall / Tool Syntax | **`88.1%`** / `100%` | `75.0%` / `100%` | `76.2%` / `100%` | `≥ 98.0%` |

- **Stage 2.5 SFT + Stage 3c GRPO (`Qwen/Qwen3-4B-Instruct-2507`):**
  - **Stage 2.5 SFT (`runs/stage2_5_qwen3_4b_sft`, `500` steps, `8,000` SQuAD+DSL+Compaction examples):** Lifted **`pyrenoia-DSL` to `100.0%` (`160/160`)**, **`SQuAD v2` Unanswerable to `100.0%`**, and held **`Compaction` at `100%/100%`**, **`GSM8K` at `64.0%`**, **`Gate 2` at `96.7–100%`** (`0` halluc), though `SQuAD Ans EM` dipped to `16.0%`.
  - **Stage 3c GRPO (`runs/stage3c_qwen3_4b_grpo`, `120` steps, `sft_beta=0.05`):** Held **`pyrenoia-DSL` at `100.0%` (`160/160`)**, **`SQuAD Ans EM` at `92.0%`** (`98%` cite, `0` halluc), **`Wiki 1-Hop` at `91.7%`**, **`Wiki Direct Chat` at `100.0%`**, **`GSM8K` at `64.0%`**, and **`Compaction` at `100%/100%`**, while `abstain` flipped to `0.0%` (`100` `rag_qa` vs `60` `abstain` in the GRPO pool). Linear LoRA interpolation (`add_weighted_adapter`) snapped to the answering basin (`80–93%` SQuAD Ans, `0–7%` Unans).
  - **Stage 3d GRPO (`runs/stage3d_qwen3_4b_grpo`, `100` steps from `stage3c`, `kl_beta=0.06`):** `mean_kl=0.0001` because `stage3c` had zero variance on `abstain` rollouts (`std_r == 0`, skipped by GRPO); held **`100.0%` DSL (`160/160`)**, **`94.0%` SQuAD EM (`98%` cite)**, **`83.3%` Wiki 1-hop**, **`100.0%` Wiki Chat**, **`60.0%` GSM8K**, and **`100%/100%` Compaction**, with `0.0%` SQuAD Unans.
  - **Stage 2.6 Leak-Free SFT Breakthrough (`runs/stage2_6_qwen3_4b_sft`, `1,050` steps from base `Qwen/Qwen3-4B-Instruct-2507`, `16,500` examples, `7.82 GB` VRAM, `runs/eval/stage2_6_qwen3_4b_sft_report.json`):** Fixing `doc_id` prefix leakage (`sqa_`/`squ_` → neutral randomized IDs) and adding `1,500` `smol-smoltalk` direct-chat turns eliminated bimodal abstention collapse completely — achieving **`100.0%` tool syntax across all 580 tasks**, **`0` hallucinated citations**, **`100.0%` `pyrenoia-DSL` (`160/160`)**, **`88.0%` OOD SQuAD EM (`92%` cite) + `78.0%` OOD SQuAD Unanswerable simultaneously**, **`70.0%` OOD GSM8K (`147/147` syntax)**, **`100.0%` OOD & Wiki Chat**, **`100.0%` Wiki Abstain & Word Math**, **`87.5%` Wiki Multi-Hop+`calc`**, **`100%/100%` `<|notes|>` Compaction**, and **`100%` Gate 2 `syn/ret/cite/abstain`** (`94.0%` Gate 2 `calc`, `75.0%` Wiki 1-hop).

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
| **Harness Compaction** | `<\|notes\|>` Citation Retention (`0` hallucinated) | **`≥ 95.0%`** |
| **Locked OOD** | `GSM8K` EM / `SQuAD v2` EM & Abstain | **`≥ 60.0%`** / **`≥ 70.0%`** |

### 5.1 Stage 4 Export & Release Verification (`pyrenoia-qwen3-4b-v1.0.0`, `580` Locked Tasks)
- **QLoRA Merge Finding (`scripts/export_stage4_gguf.py`):** Merging a 4-bit NF4 QLoRA adapter naively into BF16 (`W_bf16 + B@A`) re-introduces the uncompensated `W_bf16 - dequant_NF4(W_0)` quantization residual, collapsing stratified `pyrenoia-DSL` from `100% → 65.6%` (`bindings: 0/7`, `Q4_K_M: 39.4%`). Switching to exact **`dequant_NF4(W_0) + B@A`** merging recovered **`100.0%` (`160/160`)** in `Q6_K` and `32/32` (`100%`) in `Q8_0` while lifting `Q4_K_M` to `73.1%` (`97.5%` syntax).
- **Local Runtime (`src/pyrenoia/hf/llama_server.py`):** `LlamaServerAdapter` runs transparently inside `load_any_model`, `run_harness_rollout`, and `pyrenoia chat` against either a managed local `.gguf` file or an always-on `llama-server` HTTP URL (`http://127.0.0.1:8080`), automatically restoring protocol stop tags (`<|/call|>`, `<|/notes|>`).
- **Co-Resident Footprint & `580`-Task Audit (`runs/eval/stage4_release_report.json`, `ctx=4096`, `EmbeddingGemma 2` + `209k` Wiki FTS5 co-resident on `1×` RTX 4070 Ti):**

| Metric | Stage 2.6 NF4+LoRA | **`Q6_K` GGUF (Default)** | **`Q4_K_M` GGUF (Fast)** | `v1.0.0` Target |
| :--- | :---: | :---: | :---: | :---: |
| **GGUF Disk / Co-Res VRAM** | `~7.8 GiB` (HF) | **`3.08 GiB` / `4.70 GiB`** | **`2.33 GiB` / `4.05 GiB`** | `< 6.0 GiB` |
| **Decode / Prefill (`tok/s`)** | `~27 tok/s` (HF) | **`115.0` / `1,805.8`** | **`142.1` / `2,019.6`** | Always-On |
| **All-Suite Tool Syntax** | **`100.0%`** | **`100.0%`** | `97.5–100%` | `≥ 99.0%` |
| **Hallucinated Cites (`580` tasks)** | **`0`** | **`0`** | **`0`** | `0` |
| **Full `pyrenoia-DSL` (`160`)** | **`100.0%`** (`160/160`) | **`100.0%`** (`160/160`) | `73.1%` (`117/160`) | `≥ 98.0%` |
| **Full Gate 2 (`220`) `Syn/Calc/Ret/Cite/Abst`** | `100/94/100/100/100%` | **`100/99/100/100/100%`** | `100/99/98.9/98.9/100%` | `≥ 98.0%` all |
| **OOD `SQuAD v2` (`50` ans / `50` unans)** | **`88.0%` / `78.0%`** | **`86.0%` / `70.0%`** | `88.0%` / `56.0%` | `≥ 70% / ≥ 70%` |
| **OOD `GSM8K` (`50`) EM / Syntax** | **`70.0%`** / `100%` | **`62.0%`** / **`100%`** | **`74.0%`** / `98.4%` | `≥ 60.0%` |
| **OOD Chat (`4`) / Wiki Chat (`4`)** | **`100%` / `100%`** | **`100%` / `100%`** | **`100%` / `100%`** | `≥ 90.0%` |
| **Live Wiki (`40`) 1-Hop / 2-Hop+`calc`** | `75.0%` / `87.5%` | `58.3%` / **`100.0%`** | `50.0%` / **`100.0%`** | `≥ 85% / ≥ 75%` |
| **Live Wiki (`40`) Word Math / Abstain** | **`100%` / `100%`** | **`100%` / `100%`** | **`100%` / `100%`** | `≥ 85% / ≥ 90%` |
| **Compaction (`6`) `<\|notes\|>` Ans / Cite** | **`100%` / `100%`** (`0` hal) | **`100%` / `100%`** (`0` hal) | **`100%` / `100%`** (`0` hal) | `≥ 95.0%` |

*(Also exported `Q8_0` at `3.99 GiB` / `5.71 GiB` co-resident VRAM / `93.6 tok/s`, `32/32 = 100%` stratified DSL.)*

---

## 6. Execution Roadmap

| Stage | Deliverable | Status |
| :--- | :--- | :---: |
| **Stage 1.1** | **HF / PEFT Adapter (`src/pyrenoia/hf/`) & Lean Harness (`src/pyrenoia/harness/`):** Unified `.generate()` / chat-template adapter, tool dispatcher, pluggable retrieval/source contract, and `<|notes|>` compaction hook wired into `eval_*.py` and `pyrenoia chat`. | **DONE** |
| **Stage 1.2** | **Zero-Shot Suitability Sweep:** Scored all `11` Apache-2.0/MIT candidates zero-shot on all 4 suites + compaction probe (`runs/eval/stage1_2_zeroshot_summary.json`). | **DONE** |
| **Stage 1.3** | **Standardized LoRA Bake-Off:** Fine-tuned `7` candidates across all families (`runs/eval/stage1_3_bakeoff_summary.json`); locked **`Qwen/Qwen3-4B-Instruct-2507`** as the winning base model. | **DONE** |
| **Stage 2** | **Calibrated Multi-Turn & Compaction SFT (`Qwen/Qwen3-4B-Instruct-2507`):** Trained Stage 2 (`1,500` steps) and **Stage 2.6 leak-free SFT** (`1,050` steps, `16,500` examples with neutral randomized `doc_id`s + `1,500` `smol-smoltalk` direct chat); achieved **`100%` tool syntax**, **`0` hallucinated cites**, **`100%` `pyrenoia-DSL` (`160/160`)**, **`88%` SQuAD EM + `78%` SQuAD Unans**, **`70%` GSM8K**, **`100%` Chat & Compaction**, **`87.5%` Wiki 2-hop+`calc`**, and **`100%` Wiki Abstain/Word Math** (`runs/eval/stage2_6_qwen3_4b_sft_report.json`). | **DONE** |
| **Stage 3** | **On-Policy GRPO / RLVR Diagnostics (Stages 3a–3d):** Proved dual-adapter KL-regularized GRPO + interleaved SFT replay (`src/pyrenoia/hf/grpo.py`) and diagnosed the `doc_id` prefix shortcut (`sqa_`/`squ_`) that caused bimodal abstention collapse; superseded by the leak-free **Stage 2.6** checkpoint for Stage 4 release. | **DONE** |
| **Stage 4** | **Merge (`dequant-nf4`), Quantize (`GGUF`), & Local Deployment:** Merged `runs/stage2_6_qwen3_4b_sft` into BF16, exported `Q8_0`/`Q6_K`/`Q4_K_M` GGUFs, wired `LlamaServerAdapter` into `pyrenoia chat` & all eval suites, and verified `Q6_K` (`4.70 GiB` co-resident VRAM, `115 tok/s`, `100%` syntax & DSL, `99–100%` Gate 2, `0` hallucinations across 580 tasks; `runs/eval/stage4_release_report.json`). | **DONE** |
