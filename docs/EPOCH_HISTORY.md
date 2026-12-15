# `pyrenoia` Project History: Epoch 1 & Epoch 2

`pyrenoia` (*Greek* **πυρήν** "kernel" + **διάνοια** "discursive reasoning") evolved through two distinct research epochs on a single consumer GPU (`1×` NVIDIA RTX 4070 Ti, `12 GB` VRAM).

---

## Epoch 1 — From-Scratch Consumer-GPU Cognitive Core (`2025–2026`, Plans `001–003`)

Epoch 1 (originally developed under `coregrad`) investigated how far a **100% from-scratch cognitive core** could go on `1×` `12 GB` GPU without relying on any pretrained external LLM weights.

### Architectural & Systems Milestones
- **Compact Custom Architectures (`12M–201M`):** Evolved from `16k` BPE `PyrenoiaLM` (`Pre-RMSNorm`, `SwiGLU`, `GQA`, `QK-Norm`, `RoPE`, `Muon + AdamW` WSD schedule) to tokenizer-free UTF-8 `PyrenoiaByteLM` with Entropy-Adaptive **H-Net** dynamic patching (`9` languages / `6` scripts) and `4+[4×2]+8` **Outer-GRU** depth-recurrent models with Multi-Token Prediction (`MTP(2)`).
- **`pyrenoia-DSL` (`safe_dsl`):** Deterministic `let`-binding expressions, `|>` pipelines, bounded recursion, SymPy algebra/calculus, and `prove(...)` deduction (`100.0%` `160/160` at `65M`).
- **Hybrid Local Retrieval:** `google/embeddinggemma-2` (`256d` MRL) + script-aware SQLite FTS5 BM25 via RRF (`95.0%` `R@3` on `209,666` Simple Wikipedia leads).
- **Latent Memory Bridge Falsification & Query Head:** Proved zero-init gated cross-attention (`RETRO`/`Flamingo`) learned a content-blind format bias via a strict `SHUFFLED` control (`Δ_causal ≈ 0.000`), while a 2-layer `LatentQueryHead` reached `82.8%` of `EmbeddingGemma 2`'s `R@5` with `0` search tokens.

### Why Epoch 1 Pivoted (The World-Model Wall)
Even our largest from-scratch run (`201M` Outer-GRU trained on `13.5B` tokens over ~7 days) still confabulated basic conceptual explanations and dropped 1-hop facts in free prose. `13.5B` tokens on `1×` `12 GB` GPU is **`150×–2,500×` smaller** than modern open-weights pretraining (`2T–36T` tokens). Epoch 1 proved the entire **harness, DSL, hybrid RAG, verifier-gated data, and audit suite**, motivating the pivot to Epoch 2.

### Epoch 1 Documentation & Reference Map
- **Post-Mortem & Archived Plans:** [`plan/archive_from_scratch/README.md`](../plan/archive_from_scratch/README.md) (`001_plan.md`, `002_plan.md`, `003_plan.md`)
- **Empirical Record & Ablations:** [`docs/EXPERIMENTS.md`](EXPERIMENTS.md)
- **Architecture & DSL:** [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) · [`docs/DSL_REFERENCE.md`](DSL_REFERENCE.md)
- **Datasets & Licenses:** [`docs/DATASETS.md`](DATASETS.md)
- **Academic References:** [`docs/REFERENCES.md`](REFERENCES.md)
- **Local Research & Study Guides:** [`docs/LOCAL_RESEARCH_GUIDE.md`](LOCAL_RESEARCH_GUIDE.md) · [`docs/STUDY_GUIDE.md`](STUDY_GUIDE.md)

---

## Epoch 2 — Open-Weights Fine-Tuning & Co-Designed Harness (`2026`, `Plan 001`)

Epoch 2 starts from permissively licensed (`Apache-2.0` / `MIT`, ungated) compact open-weights models (`0.36B–4.66B`) and co-designs **QLoRA/LoRA SFT + `<|notes|>` context compaction + on-policy GRPO** around the exact production harness (`src/pyrenoia/hf/`, `src/pyrenoia/harness/`).

### Stage Progression (`plan/001_finetune_plan.md`)
1. **Stage 1.1 (Infrastructure):** Built `HFModelAdapter` (`Zero Vocab Surgery` plain-text markers inside native chat templates, `strip_non_text_towers`, and `offload_per_layer_embeddings` for Gemma 4's `4.70 GB` PLE table) + lean `src/pyrenoia/harness/` (`SourceRegistry`, `<|notes|>` compaction, unified `run_harness_rollout`).
2. **Stage 1.2 (Zero-Shot Sweep, `11` models):** Separated tool-format friction from reasoning/math capability across `Qwen3`, `Qwen3.5`, `SmolLM2/3`, `Gemma 4`, `Granite 4.2`, and `Phi-4-mini`.
3. **Stage 1.3 (Standardized LoRA Bake-Off, `7` models):** Fine-tuned `7` candidates (`500` steps / `8,000` `v3` SFT examples); locked **`Qwen/Qwen3-4B-Instruct-2507`** (`100%` Gate 2 / DSL / Live Wiki, `90%` SQuAD EM, `80%` GSM8K), with `HuggingFaceTB/SmolLM3-3B` as the `< 4 GB` co-resident runner-up.
4. **Stage 2 (Calibrated + `<|notes|>` Compaction SFT):** Trained `1,500` steps over `24,000` examples (`4,000` verifier-gated `<|notes|>` compaction traces), lifting compaction from `0% → 100% / 100%` (`0` hallucinated citations) while holding `100%` Gate 2, `91.7%` Wiki 1-hop, `90%` SQuAD EM, and `62%` GSM8K.
5. **Stage 3a–3d (On-Policy GRPO & Forensic Root-Cause Diagnosis):**
   - **Stage 3a / 3b** proved dual-adapter KL-regularized GRPO + interleaved SFT replay (`src/pyrenoia/hf/grpo.py`), while exposing a bimodal abstention swing (`Stage 3a`: `80%` SQuAD Unans / `64%` EM; `Stage 3b/3c/3d`: `86–94%` EM / `0–2%` Unans).
   - **Forensic Breakthrough:** Inspection of Stage 2.5/3 data revealed a synthetic **`doc_id` prefix shortcut** (`sqa_*` = answerable vs. `squ_*` = unanswerable) and missing general conversational chat anchors.
6. **Stage 2.6 (Leak-Free SFT Breakthrough — Release Candidate):**
   - Replaced leaky prefixes with neutral randomized `doc_id`s, varied abstention phrasings, and added `1,500` `HuggingFaceTB/smol-smoltalk` direct chat examples (`16,500` total, `1,050` steps from base `Qwen/Qwen3-4B-Instruct-2507`, `7.82 GB` VRAM).
   - Cleared **12/14 `v1.0.0` gates simultaneously in SFT alone** with **`0` hallucinated citations across all 580 locked tasks**: **`100.0%` tool syntax**, **`100.0%` `pyrenoia-DSL` (`160/160`)**, **`88.0%` OOD SQuAD EM + `78.0%` OOD SQuAD Unans**, **`70.0%` OOD GSM8K**, **`100.0%` OOD & Wiki Chat**, **`100%/100%` `<|notes|>` Compaction**, **`87.5%` Wiki Multi-Hop+`calc`**, and **`100%` Gate 2 `syn/ret/cite/abstain`** (`94%` calc, `75%` Wiki 1-hop).
7. **Stage 4 (Exact `dequant-nf4` Merge, `GGUF` Export & Always-On `llama-server` Deployment):**
   - Controlled A/B testing proved that naively merging an NF4 QLoRA adapter into BF16 (`W_bf16 + B@A`) degrades `pyrenoia-DSL` (`100% → 65.6%`), whereas exact **`dequant_NF4(W_0) + B@A`** merging (`scripts/export_stage4_gguf.py`) preserves **`100.0%` (`160/160`)** in `Q6_K` and `Q8_0`.
   - Wired `LlamaServerAdapter` (`src/pyrenoia/hf/llama_server.py`) into `pyrenoia chat` and all eval suites for seamless managed `.gguf` or always-on `http://...` `llama-server` inference.
   - Verified **`pyrenoia-qwen3-4b-v1.0.0-q6_k.gguf`** (`3.08 GiB` on disk) at **`4.70 GiB` total co-resident VRAM** with `EmbeddingGemma 2` + `209k` Wiki FTS5 (`115.0 tok/s` decode, **`100.0%` tool syntax**, **`0` hallucinated citations** across 580 tasks, **`100%` DSL**, **`99–100%` Gate 2**, **`86%/70%` SQuAD v2**, **`62%` GSM8K**, **`100%` Compaction / Chat / Wiki 2-hop**), alongside **`Q4_K_M`** (`2.33 GiB`, `4.05 GiB` co-resident VRAM, `142.1 tok/s`, `74%` GSM8K, `0` hallucinations).

### Epoch 2 Documentation
- **Active Plan & Tables:** [`plan/001_finetune_plan.md`](../plan/001_finetune_plan.md)
- **Epoch 2 References, Datasets & Study Chapters:** [`docs/REFERENCES.md`](REFERENCES.md#8-epoch-2--open-weights-fine-tuning-qlora--compaction-references) · [`docs/DATASETS.md`](DATASETS.md#6-epoch-2-datasets-calibrated-v3-sft-stage-2-compaction--grpo-pools) · [`docs/STUDY_GUIDE.md`](STUDY_GUIDE.md#chapter-11--epoch-2-open-weights-fine-tuning--zero-vocab-surgery)
