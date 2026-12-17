# `pyrenoia` Fine-Tuning Study Guide

> *A self-contained technical manual explaining how `pyrenoia` adapts a `4B` open-weights LLM (`Qwen/Qwen3-4B-Instruct-2507`) into a disciplined, zero-hallucination local research & symbolic-reasoning core on a single `12 GB` consumer GPU — grounded directly in the active codebase and empirical failure modes we solved along the way.*

**Prerequisites:** Basic familiarity with PyTorch, Transformers, and LoRA. Every equation and design rule below links directly to its implementation in [`src/pyrenoia/`](../src/pyrenoia/) and [`scripts/`](../scripts/).

---

## 1. Architecture of a Compact Cognitive Core

A `4B`-parameter model cannot reliably memorize an encyclopedia or mentally execute 12-step arithmetic and formal deduction without error. `pyrenoia` treats the neural model not as a knowledge database, but as a **cognitive core** whose weights are spent on three things: language comprehension, disciplined tool routing, and faithful synthesis of verified observations.

```text
User Question (+ Session History)
        │
        ▼
┌────────────────────────────────────────────────────────────────────┐
│  Cognitive Core: Qwen/Qwen3-4B-Instruct-2507 + QLoRA Fine-Tune    │
│  (GGUF Q6_K via llama-server · 3.08 GiB disk · 115 tok/s decode)  │
└───────────────┬────────────────────────────────┬───────────────────┘
                │ <|call|>...<|/call|>           │ Final cited answer
                ▼                                │ or calibrated abstention
┌─────────────────────────────────────┐          ▼
│  Deterministic 4-Tool Coprocessor   │   Verified Output (`0` hallucinated
│  src/pyrenoia/tools/executor.py     │   citations across 680 locked tasks)
│                                     │
│  1. search(query, k=4) ──► Hybrid   │
│     • google/embeddinggemma-2 256d  │
│     • Script-aware SQLite FTS5 BM25 │
│     • Reciprocal Rank Fusion (RRF)  │
│  2. read(doc_id, start, length)     │
│  3. list_docs(filter)               │
│  4. calc(expr) ──► pyrenoia-DSL     │
│     • AST evaluator + SymPy + prove │
└─────────────────────────────────────┘
```

### Why Pretrained `4B` + Offloading Wins on Consumer Hardware

1. **World-model floor:** Earlier Epoch 1 experiments (archived under GitHub release [`v1.0.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.0.0)) trained `33M–201M` models from scratch on `13.5B` tokens and hit an open-domain comprehension ceiling. Starting from `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0, `4.02B` params — selected via our 11-model zero-shot / 7-model LoRA bake-off in [`plan/001_finetune_plan.md`](../plan/001_finetune_plan.md)) provides broad multilingual fluency and strong instruction-following out of the box.
2. **Zero-drift symbolic execution:** Arithmetic, rate/unit equations, array pipelines, symbolic algebra/calculus (SymPy), and formal forward-chaining logic (`prove(...)`) are offloaded through a single `calc(expr="...")` tool backed by the sandboxed `pyrenoia-DSL` interpreter ([`src/pyrenoia/tools/dsl.py`](../src/pyrenoia/tools/dsl.py), documented in [`docs/DSL_REFERENCE.md`](DSL_REFERENCE.md)).
3. **External, auditable memory:** Documents live in a local hybrid index ([`src/pyrenoia/tools/retriever.py`](../src/pyrenoia/tools/retriever.py)) combining `google/embeddinggemma-2` truncated via Matryoshka Representation Learning (`256d`) with script-aware SQLite FTS5 BM25 (Latin/Cyrillic/Greek/Arabic word tokens + CJK character bigrams) fused via Reciprocal Rank Fusion (`RRF`). The entire runtime — `Q6_K` `4B` model + `4,096`-token KV cache + `EmbeddingGemma 2` + `209k` Simple Wikipedia FTS5 index — fits in **`4.70 GiB` co-resident VRAM**.

---

## 2. Protocol Design Without Vocab Surgery

A common mistake when fine-tuning open-weights models for tool use is calling `tokenizer.add_special_tokens(...)` and `model.resize_token_embeddings(...)`. Adding untrained token embeddings forces you to unfreeze `embed_tokens` and `lm_head` (blowing up VRAM and breaking standard LoRA checkpoints), risks silent ID mismatches during GGUF conversion, and degrades base-model priors.

`pyrenoia` performs **zero vocabulary surgery**:

- **Native chat template:** Every model uses its own Hugging Face chat template (`system` / `user` / `assistant`) via `HFModelAdapter.render_messages` ([`src/pyrenoia/hf/adapter.py`](../src/pyrenoia/hf/adapter.py)) and `llama-server`'s `/v1/chat/completions` endpoint ([`src/pyrenoia/hf/llama_server.py`](../src/pyrenoia/hf/llama_server.py)).
- **Plain-text protocol markers:** All structured reasoning and tool boundaries are plain ASCII markers defined in [`src/pyrenoia/tools/protocol.py`](../src/pyrenoia/tools/protocol.py):

| Marker Pair | Role | Where It Appears |
| :--- | :--- | :--- |
| `<\|think\|>...<\|/think\|>` | Brief private planning step | Prefix of assistant turns |
| `<\|call\|>...<\|/call\|>` | Exactly one tool invocation (`search`, `read`, `list_docs`, `calc`) | Assistant tool-request turn (generation stops on `<\|/call\|>`) |
| `<\|result\|>...<\|/result\|>` | Deterministic tool output JSON / scalar | Subsequent `user` message injected by the harness |
| `<\|notes\|>...<\|/notes\|>` | Compressed working memory with preserved citations | Emitted by compaction step (generation stops on `<\|/notes\|>`) |
| `<\|cite\|>doc_id<\|/cite\|>` | Grounded document attribution | Inline inside assistant final answers and `<\|notes\|>` |

### Stop-String Restoration in `LlamaServerAdapter`

OpenAI-compatible servers (including `llama-server`) **strip** the matched stop string from `choices[0].message.content`. If the model emits `<|call|>search(query="Voyager 1")<|/call|>` with `stop=["<|/call|>"]`, the HTTP response arrives truncated right before `<|/call|>`, which would break `parse_tool_call()`.

`_reattach_stop_string()` in [`src/pyrenoia/hf/llama_server.py`](../src/pyrenoia/hf/llama_server.py) restores stripped end tags deterministically using `stopping_word` (with a structural fallback checking for an unclosed `<|call|>` or `<|notes|>`). Always verify stop-string parity whenever wiring a new inference backend!

### BPE-Aligned DSL Operator Spacing

In byte-level BPE tokenizers, English prose words almost always begin with a leading space (`" quoril"`). Writing tight operators like `quoril->glorim` drops that leading space and forces a completely different tokenization of the second identifier. Padding `pyrenoia-DSL` operators with spaces (`quoril -> glorim`, `a + b`, `x |> sum`) lets the model copy unseen identifiers verbatim across BPE boundaries, which improved unseen-vocabulary logic accuracy by `+34%` ID / `+20%` OOD while using *fewer* tokens ([`docs/DSL_REFERENCE.md`](DSL_REFERENCE.md) §1).

---

## 3. Dataset Engineering & Shortcut Hygiene

Most failure modes in compact tool-use fine-tuning come from subtle **data shortcuts and distributional imbalances**, not from optimizer hyperparameters. Every major leap in `pyrenoia` (`v1.0.0` Stage 2.6 and `v1.1.0` Plan 002 Stage 3) came from auditing traces and fixing data hygiene in [`scripts/prepare_sft.py`](../scripts/prepare_sft.py).

### Lesson 1: The `doc_id` Prefix Leak (`sqa_` / `squ_`)

In our early Plan 001 Stage 2 SFT run, answerable `SQuAD v2` documents had IDs prefixed `sqa_...` while unanswerable documents had IDs prefixed `squ_...`. Because `search()` returned `doc_id` inside `<|result|>`, the `4B` model learned a trivial classifier: *"if `doc_id` starts with `squ_`, abstain; otherwise answer."*

On out-of-distribution `SQuAD v2` (which used neutral IDs), this caused **bimodal basin collapse**: the model either refused almost everything or answered unanswerable traps.

**Fix (`_neutral_doc_id` in `scripts/prepare_sft.py`):** Every document across answerable RAG, unanswerable RAG, multi-turn refinement, and multi-avenue abstention uses an indistinguishable randomized neutral ID (`d10000`–`d999999`, `p...`, `w...`). Removing the prefix leak immediately lifted `v1.0.0` `SQuAD v2` to `88%` Answerable EM / `78%` Unanswerable Abstain with `0` hallucinations.

### Lesson 2: Multi-Turn History Loss Masking (`history_assistant`)

When building Phase 002 multi-turn refinement data ([`src/pyrenoia/synthetic/client_v2_gen.py`](../src/pyrenoia/synthetic/client_v2_gen.py)), our client prunes raw `<|result|>` dumps from completed turns so history looks like:

```text
user:      When was Nikola Tesla born?
assistant: Nikola Tesla was born in 1856 <|cite|>w41820<|/cite|>.   <-- Turn 1 (completed)
user:      In which village was he born?                             <-- Turn 2 (active)
assistant: <|think|>...<|/think|><|call|>search(query="Nikola Tesla birthplace village")<|/call|>
...
```

In our Stage 3 **Draft 1** run (`val_loss=0.1329`), Turn 1's pruned `assistant` message was stored with `role: "assistant"`, so the SFT loss **trained the model to emit a cited answer immediately after a `user` question with zero `search()` call!** At evaluation time, that single bug taught the model to skip `search()` on Turn 1 and **hallucinate `8` `doc_id`s**.

**Fix (`history_assistant` in [`src/pyrenoia/hf/sft.py`](../src/pyrenoia/hf/sft.py)):**
- Prior completed assistant turns use `role: "history_assistant"`.
- `turns_to_chat_messages()` renders them identically as `{"role": "assistant", ...}` inside the chat template (preserving exact runtime conditioning), but marks `"trainable": False`.
- `encode_chat_sft_example()` masks all `trainable=False` spans to **`-100`**, so gradients flow **only** through the active turn's `<|think|>`, `<|call|>`, and grounded final answer.
- Result: hallucinated citations dropped from **`8 → 0`** across all `680` locked tasks, and `val_loss` improved from `0.1329 → 0.1077`.

### Lesson 3: Answer vs. Abstain Calibration & Retrieval-`k` Consistency

Three quieter data bugs also surfaced in Stage 3 Draft 1 and are now enforced as invariants in [`scripts/prepare_sft.py`](../scripts/prepare_sft.py):

1. **Uniform `search_k = 4`:** Mixing `k=3` SQuAD examples with `k=4` Phase 002 examples taught the model inconsistent passage expectations. Standardizing `k=4` across both training data and `ClientConfig.search_k` stabilized retrieval behavior.
2. **Answer vs. Abstain Pareto balance:** Stacking positive recovery trajectories (`p2_recovery_*`) on top of answerable SQuAD without matching negative multi-avenue abstention (`p2_multi_abstain`) pushed the answer-to-abstain ratio to `~3.5:1` and collapsed SQuAD Unanswerable accuracy to `6%`. Rebalancing to `1:1` SQuAD (`2,500` ans / `2,500` unans) plus `1,200` multi-avenue recovery vs. `1,000` multi-avenue abstain + `1,000` entity-matched abstain restored calibrated abstention (`0` hallucinations) while lifting multi-turn follow-up accuracy from `54.2% → 87.5%`.
3. **Stratified math quotas:** Sampling a single pooled math bucket allowed `7,473` `GSM8K` rows to crowd out procedural `calc` tasks (`104` rows), dropping Gate 2 `calc` from `100% → 92%`. Explicit stratification (`600` procedural `calc` + `200` `SVAMP` + `900` `GSM8K`) restored Gate 2 `calc` to **`100.0%`** while lifting OOD `GSM8K` to **`64.0%`**.

### Current `v1.1.0` Training Mixture (`21,821` train / `608` val)

Every trajectory is verified before writing by `_audit_record()` in [`scripts/prepare_sft.py`](../scripts/prepare_sft.py) (checking tool syntax, confirming every `<|cite|>` exists in prior `<|result|>` or `history_assistant` turns, and enforcing `_EVAL_BLACKLIST_TERMS` disjointness against both `eval_real_research.py` and `eval_client_robustness.py`):

| Category | Train Examples | Purpose |
| :--- | ---: | :--- |
| Neutral-ID `SQuAD v2` (Answerable / Unanswerable) | `2,500` / `2,500` | Grounded extractive QA & strict abstention (`k=4`) |
| `pyrenoia-DSL` + Open-Vocab Formal Logic (`prove`) | `2,800` / `800` | Pipelines, recursion, SymPy algebra/calculus, Horn/exclusion deduction |
| Live-Style Simple Wiki 1-Hop & 2-Hop+`calc` | `2,500` | Multi-document synthesis + symbolic arithmetic |
| Stratified Math (`calc` / `GSM8K` / `SVAMP`) | `600` / `900` / `200` | Word-problem decomposition into `calc(expr=...)` |
| Entity-Matched Abstention + Gate 2 Retrieval | `1,000` / `1,000` | Distractor-heavy unanswerable & exact-span retrieval |
| Direct No-Tool Chat (`smol-smoltalk` + Conceptual QA) | `1,500` / `450` | General conversation without spurious `search()` calls |
| `<\|notes\|>` Compaction Pairs (Distill + Answer) | `1,500` | Working-memory compression preserving exact citations |
| Phase 002 Multi-Turn Refinement (`history_assistant` masked) | `1,400` | Anaphora resolution, disambiguation, cross-turn `calc` |
| Phase 002 Multi-Avenue Recovery (`reformulate` / `read` / `list_docs`) | `1,200` | Recovering from weak/truncated first search hits |
| Phase 002 Multi-Avenue Abstention (2 searches → abstain) | `1,000` | Negative counterpart preventing over-compliance on retries |

---

## 4. Harness–Training Lockstep & `<|notes|>` Compaction

A fine-tuned tool-use model is only as reliable as the **exact match** between its training serialization and its inference harness.

1. **Exact formatting lockstep:** `turns_to_chat_messages()` in [`src/pyrenoia/hf/sft.py`](../src/pyrenoia/hf/sft.py) and `run_harness_rollout()` in [`src/pyrenoia/harness/runner.py`](../src/pyrenoia/harness/runner.py) share the exact same system prompt (`DEFAULT_SYSTEM_PROMPT`), plain-text tags, JSON `SearchHit.to_compact_dict()` schema (including `span` and `total_chars`), and alternating `user` / `assistant` turn structure.
2. **Pruning completed turns (`append_session_turn`):** Inside `pyrenoia chat` ([`src/pyrenoia/app/cli.py`](../src/pyrenoia/app/cli.py)), only `(user_question, assistant_final_answer_with_citations)` is appended to `history` after a turn finishes. Raw multi-kilobyte `<|result|>` JSON blobs from previous turns are discarded so a `4,096`-token window lasts across many follow-up questions instead of saturating after turn 2.
3. **History-aware `<|notes|>` compaction ([`src/pyrenoia/harness/compaction.py`](../src/pyrenoia/harness/compaction.py)):**
   - **Mid-turn compaction (`compact_messages_with_agent`):** When a single multi-hop query exceeds `compact_tokens` (default `2,600`), the harness asks the model to distill all verified facts and `<|cite|>doc_id<|/cite|>` tags into `<|notes|>...<|/notes|>` (stopping on `<|/notes|>`). Critically, it tracks `current_user_index` so `[system_prompt, active_user_question, notes_block]` is preserved even when prior conversation turns sit before the active question.
   - **Between-turn compaction (`compact_history_with_agent`):** Triggered manually via `/compact` or automatically in interactive chat once rolling history reaches `85%` of `compact_tokens`, collapsing prior turns into a single verified working-memory pair.
   - **Zero-hallucination verification:** `verify_compaction_citations()` audits every `<|cite|>` in `<|notes|>` against `session_retrieved_docs`; our locked 6-task compaction probe scores **`100%` answer retention / `100%` citation retention / `0` hallucinations**.
4. **Opt-in `--thorough` abstention-retry gate ([`src/pyrenoia/harness/runner.py`](../src/pyrenoia/harness/runner.py)):** When `--thorough` (or `/thorough`) is enabled and the model abstains after only **1** `search(...)` call with `>= 2` tool turns remaining, the harness injects a single deterministic nudge inviting one alternative search phrasing, `list_docs(filter=...)`, or `read(...)`. A strict **1-nudge cap** prevents loops while preserving `0` hallucinations.

---

## 5. Single-GPU QLoRA SFT & On-Policy GRPO Mechanics

### 5.1 QLoRA SFT (`src/pyrenoia/hf/sft.py` & `scripts/train_sft.py`)

Training a `4.02B` model in full BF16 AdamW requires `> 32 GiB` VRAM. `pyrenoia` fits comfortably inside **`7.48 GiB` peak VRAM** on a single `12 GB` RTX 4070 Ti via:

- **4-bit NF4 base weights:** `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)` in [`src/pyrenoia/hf/adapter.py`](../src/pyrenoia/hf/adapter.py).
- **All-linear LoRA:** `r=32, alpha=64, lora_dropout=0.05, target_modules="all-linear"` (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) — `~66M` trainable parameters (`1.6%` of total weights).
- **Gradient checkpointing + accumulation:** `batch_size=1, grad_accum=16` (effective batch `16`), `max_seq_len=2048`, cosine LR schedule (`lr=1.5e-4`, `5%` warmup), `1,360` steps (`~1` epoch over `21,821` examples, `~40 min` wall-clock on RTX 4070 Ti).
- **Exact character-offset `-100` loss masking:** In `encode_chat_sft_example()`, we render the full conversation once, locate every `trainable=True` assistant message (plus its closing EOS/turn marker) by character offset, and map those spans onto token indices via `return_offsets_mapping=True`. Every `system`, `user`, `<|result|>`, and `history_assistant` token is masked to `-100`.

### 5.2 Dual-Adapter KL-Regularized GRPO (`src/pyrenoia/hf/grpo.py` & `scripts/train_grpo.py`)

`pyrenoia` retains an on-policy **Group Relative Policy Optimization (GRPO / RLVR)** trainer that executes live multi-turn rollouts inside `run_harness_rollout()` with programmatic rewards (`score_grpo_task()`):

- **Dual-adapter zero-copy KL reference:** Loading two copies of a `4B` model would exceed `12 GB` VRAM. Instead, `train_hf_lora_grpo()` loads the NF4 base model **once** and attaches two LoRA adapters:
  - `"default"` (`is_trainable=True`) — the active policy $\pi_\theta$
  - `"ref"` (`is_trainable=False`) — a frozen clone of the SFT adapter $\pi_{\text{ref}}$
  Switching between `peft_model.set_adapter("default")` and `peft_model.set_adapter("ref")` computes the unbiased `k3` KL divergence $\mathrm{KL}(\pi_\theta \| \pi_{\text{ref}}) = \exp(\log \pi_{\text{ref}} - \log \pi_\theta) - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1$ at virtually zero extra VRAM.
- **Group advantage & why zero-variance groups skip updates:** For each task, the trainer samples $G=4$ rollouts at `temperature=0.7` and normalizes rewards within the group:
  $$A_i = \frac{r_i - \bar{r}}{\sigma_r + \varepsilon}$$
  If all $G$ rollouts earn the exact same reward ($\sigma_r < 10^{-6}$ — e.g., all 4 solve a task or all 4 fail identically), $A_i = 0$ for every rollout and the step performs no policy update. That is why GRPO shines specifically on **boundary tasks** where the SFT policy succeeds `25–75%` of the time, and why fixing systematic data bugs in SFT (like `sqa_`/`squ_` or `history_assistant`) must always come before RL.
- **Interleaved SFT replay (`sft_beta=0.25, sft_every=4`):** Periodically mixes masked SFT cross-entropy steps into the GRPO loop to anchor formatting syntax (`pyrenoia-DSL`, `<|cite|>`) against reward hacking.

---

## 6. The Exact `dequant-nf4` Merge & GGUF Quantization Guide

Exporting a QLoRA adapter to `llama.cpp` GGUF harbors a notorious trap that silently destroys precision-sensitive capabilities like `pyrenoia-DSL`.

### The NF4 Merge Residual Trap

During QLoRA training, the forward pass of every adapted linear layer computes:

$$y = \left(\operatorname{dequant}_{\text{NF4}}(W_0) + \frac{\alpha}{r}\, B A\right) x$$

Because the adapter $(A, B)$ was optimized against the **4-bit quantized** weights $\operatorname{dequant}_{\text{NF4}}(W_0)$ rather than the original BF16 weights $W_{\text{BF16}}$, it implicitly learns to compensate for the per-layer NF4 quantization error:

$$\Delta_{\text{NF4}} = W_{\text{BF16}} - \operatorname{dequant}_{\text{NF4}}(W_0)$$

If you follow standard PEFT documentation and merge the adapter onto a freshly loaded BF16 base model (`merge_and_unload()`), you actually export:

$$W_{\text{naive}} = W_{\text{BF16}} + \frac{\alpha}{r}\, B A = \underbrace{\left(\operatorname{dequant}_{\text{NF4}}(W_0) + \frac{\alpha}{r}\, B A\right)}_{W_{\text{trained}}} + \Delta_{\text{NF4}}$$

Re-introducing that uncompensated $\Delta_{\text{NF4}}$ residual shattered `pyrenoia-DSL` in our Plan 001 Stage 4 export ablation:

| Export Method (`v1.0.0`) | GGUF Quant | `pyrenoia-DSL` (`160` tasks) | Gate 2 `calc` |
| :--- | :--- | :---: | :---: |
| Naive `W_bf16 + B@A` | `Q6_K` | `65.6%` (`105/160`) | degraded |
| Naive `W_bf16 + B@A` | `Q4_K_M` | `39.4%` (`63/160`) | degraded |
| **Exact `dequant_NF4(W_0) + B@A`** | **`Q6_K`** | **`100.0%` (`160/160`)** | **`99–100%`** |

### Exact `dequant-nf4` Implementation (`scripts/export_gguf.py`)

`merge_lora_to_bf16(..., merge_mode="dequant-nf4")` loads the exact NF4 base model with `BitsAndBytesConfig`, attaches the LoRA adapter, and replaces each `PeftLinear4bit` module layer-by-layer with a clean CPU `nn.Linear(dtype=torch.bfloat16)`:

```python
w_deq = bnb.functional.dequantize_4bit(
    mod.base_layer.weight.data,
    mod.base_layer.weight.quant_state,
).to(torch.bfloat16)
delta = mod.get_delta_weight("default").to(torch.bfloat16)
w_merged = (w_deq + delta).cpu()
```

It then strips `quantization_config` metadata from `config.json`, saves clean BF16 safetensors, converts to a temporary BF16 GGUF via `llama.cpp`'s `convert_hf_to_gguf.py`, and runs `llama-quantize` for `Q8_0`, `Q6_K`, and `Q4_K_M`.

### Quantization Trade-Offs (`v1.1.0`, RTX 4070 Ti `12 GB`, `ctx=4096`)

| Quant | Disk Size | Co-Res VRAM* | Prefill / Decode | DSL (`160`) | Gate 2 (`220`) | Multi-Turn (`24`) | Recommended Use |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Q8_0`** | `3.99 GiB` | `~5.6 GiB` | `1,810 / 92 tok/s` | `98.8%` | `100%` | `87.5%` | Reference / highest precision |
| **`Q6_K` (Default)** | **`3.08 GiB`** | **`4.70 GiB`** | **`1,813 / 114.7 tok/s`** | **`98.1%`** | **`100%`** | **`87.5%`** | **Best balance (default in `pyrenoia chat`)** |
| **`Q4_K_M` (Fast)** | `2.33 GiB` | `4.05 GiB` | `1,871 / 141.7 tok/s` | `76.9%` | `96–100%` | `87.5%` | Tight VRAM (`6–8 GB` GPUs) or CPU-only |

*\*Co-resident VRAM includes `llama-server` (`ctx=4096`), `google/embeddinggemma-2` (`256d` MRL), and the `209k` Simple Wikipedia index.*

---

## 7. Reproducing End-to-End

Every stage below runs cleanly on `1×` `12 GB` CUDA GPU with zero dependence on legacy artifacts.

### Step 1: Environment & Dataset Cache

```bash
# Install dev + retrieval + GGUF export dependencies
uv sync --extra dev --extra retrieval --extra export

# Point pyrenoia at a local HF dataset cache directory
cp configs/sources.example.yaml configs/sources.local.yaml
# Edit configs/sources.local.yaml (or export PYRENOIA_HF_CACHE=/path/to/hf-cache)

# Download & verify all open-licensed datasets in configs/datasets.yaml
uv run python scripts/sync_datasets.py
```

### Step 2: Build the `209k` Simple Wikipedia Hybrid Knowledge Base

```bash
uv run python scripts/build_wiki_kb.py --use-embeddinggemma2
```

### Step 3: Synthesize Leak-Free SFT Data & Locked Eval Suites

```bash
# Produces data/sft/{train,val}.jsonl (21,821 / 608 rows, 0 audit errors)
# plus locked data/eval/gate2_eval_tasks.json & data/eval/dsl_eval_tasks.json
uv run python scripts/prepare_sft.py
```

### Step 4: Train QLoRA SFT (`~40 min` on RTX 4070 Ti, `7.48 GiB` peak VRAM)

```bash
TRITON_DEFAULT_FP_FUSION=1 uv run python scripts/train_sft.py \
  --sft-dir data/sft \
  --out-dir runs/v1_1_0_qwen3_4b_sft \
  --max-steps 1360 \
  --lr 1.5e-4 \
  --seed 2029 \
  --skip-eval
```

*(Optional)* Run targeted on-policy KL-regularized GRPO on top of an SFT adapter:

```bash
TRITON_DEFAULT_FP_FUSION=1 uv run python scripts/train_grpo.py \
  --sft-adapter runs/v1_1_0_qwen3_4b_sft \
  --out-dir runs/v1_1_0_qwen3_4b_grpo
```

### Step 5: Exact `dequant-nf4` Merge & GGUF Export

Requires `llama-quantize` on `PATH` and `convert_hf_to_gguf.py` (via `LLAMA_CPP_DIR` or `--converter-script`):

```bash
uv run --extra export python scripts/export_gguf.py \
  --adapter runs/v1_1_0_qwen3_4b_sft \
  --out-dir runs/release_v1_1_0 \
  --stem pyrenoia-qwen3-4b-v1.1.0 \
  --merge-mode dequant-nf4 \
  --quants Q8_0 Q6_K Q4_K_M
```

### Step 6: Run the Full `680`-Task Locked Audit

```bash
# Full footprint + 680-task release audit (Gate 2, DSL, OOD SQuAD/GSM8K, Live Wiki, Compaction, Client Robustness)
uv run python scripts/eval_release.py \
  --targets \
    Q6_K=runs/release_v1_1_0/pyrenoia-qwen3-4b-v1.1.0-q6_k.gguf \
    Q4_K_M=runs/release_v1_1_0/pyrenoia-qwen3-4b-v1.1.0-q4_k_m.gguf \
  --out runs/eval/v1_1_0_release_report.json

# Or run the 100-task Plan 002 client-robustness suite standalone (with --thorough):
uv run python scripts/eval_client_robustness.py \
  --checkpoint runs/release_v1_1_0/pyrenoia-qwen3-4b-v1.1.0-q6_k.gguf \
  --thorough \
  --out runs/eval/robustness_v1_1_0_q6k_thorough.json
```

### Locked Reference Benchmark (`v1.1.0` `Q6_K` vs. `v1.0.0` `Q6_K`, `680` Tasks)

| Suite | Metric | `v1.0.0` (`Q6_K`) | **`v1.1.0` (`Q6_K`)** |
| :--- | :--- | :---: | :---: |
| **All Suites (`680`)** | Tool syntax / Hallucinated citations | `100.0%` / `1` | **`100.0%` / `0`** |
| **Gate 2 (`220`)** | `Syn / Calc / Ret / Cite / Abst` | `100/99/100/100/100%` | **`100/100/100/100/100%`** |
| **`pyrenoia-DSL` (`160`)** | Exact execution | `100.0%` | **`98.1%`** (`157/160`) |
| **OOD `GSM8K` (`50`)** | Exact match / Syntax | `62.0%` / `100%` | **`64.0%` / `100%`** |
| **OOD `SQuAD v2` (`50`/`50`)** | Answerable EM / Unans Abstain | `86.0% / 70.0%` | `60.0% / 64.0%` (`Q8_0`: `58/70%`) |
| **Compaction (`6`) & Chat** | `<\|notes\|>` retention / Direct chat | `100% / 100%` | **`100% / 100%`** |
| **Multi-Turn Refinement (`24`)** | Follow-up (`anaph / calc / disambig`) | `54.2%` (`40/62.5/66.7%`) | **`87.5%`** (`100/87.5/66.7%`) |
| **Paraphrase (`60`)** | Mean / All-3 (`--thorough`) | `90.0% / 70.0%` (`91.7/75%`) | **`80.0%` / `45.0%`** (`81.7/50%`) |
| **Multi-Avenue Abstain (`16`)** | Zero-hallucination abstention | `100.0%` (`1` hal) | **`87.5%` template / `100%` factual (`0` hal)** |

---

## Next Steps

- **Deploy and configure the interactive client:** See [`docs/CLIENT_GUIDE.md`](CLIENT_GUIDE.md) for `pyrenoia.toml`, multi-turn workflows, and running an external `llama-server` daemon.
- **Full DSL syntax & sandbox rules:** See [`docs/DSL_REFERENCE.md`](DSL_REFERENCE.md).
- **Datasets & academic citations:** See [`docs/DATASETS.md`](DATASETS.md) and [`docs/REFERENCES.md`](REFERENCES.md).
