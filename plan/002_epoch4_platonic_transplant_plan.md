# Plan 002 — Epoch 4: Platonic Weight-Space Transplant & Healing (`Qwen3-0.6B` → `~110M` Non-Emb Core)

> **Status:** Active — Executing Gate 1 (pure-English pruning & healing, no tools)
> **Previous Epoch:** [Plan 001 — Epoch 3 (`plan/001_epoch3_synthetic_core_plan.md`)](001_epoch3_synthetic_core_plan.md) *(Closed — structured mechanics passed, free-prose language understanding failed)*
> **Hardware Target:** Single consumer GPU (`1×` RTX 4070 Ti, `12 GB` VRAM)

---

## 1. Thesis & Inspiration

Epoch 3 showed that training a `50M–108M` transformer **from scratch** on `1.0B` mixed synthetic/template tokens easily learns formal tool syntax (`100.0%`), `pyrenoia-DSL` (`89.4–90.0%`), and calibrated abstention (`75–100%`), **but fails to acquire general English language understanding and synthesis** (`0/12` live Wikipedia 1-hop, `6.0%` OOD `SQuAD v2` EM).

Rather than trying to rediscover English grammar and world semantics from random initialization inside our `12 GB` compute budget, **Epoch 4 tests the weight-space transplant hypothesis**:

> Can we importance-prune an already-competent small model (`Qwen/Qwen3-0.6B`) down to a **`~110M` non-embedding core** (`~266M` total keeping tied embeddings intact) and **heal** it with combined **CE + top-k KL logit distillation + final-hidden-state cosine alignment** from the unpruned teacher — preserving usable English comprehension **before** adding any tools, `pyrenoia-DSL`, or abstention protocols?

### Key Inspirations
- Huh et al. (2024), *The Platonic Representation Hypothesis* (`arXiv:2405.07987`)
- Muralidharan et al. (2024), *Compact Language Models via Pruning and Knowledge Distillation (Minitron)* (`arXiv:2407.14679`)
- Levin, M. (2026), *Ingressing Minds: Causal, Non-Physical Patterns In-Form Natural, Synthetic, and Hybrid Embodiments*, *Philosophies* 11(5):161 (`https://www.mdpi.com/2409-9287/11/5/161`)
- Balestriero, R., & LeCun, Y. (2026), *Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data* (`https://arxiv.org/abs/2611.41696`)

---

## 2. Two-Gate Experimental Protocol

### Gate 1 — Pure-English Preservation (No Tools, No DSL)
1. **Teacher / Source Model:** `Qwen/Qwen3-0.6B` (`28L`, `d_model=1024`, `d_ff=3072`, `16H/8KVH`, `head_dim=128`, `vocab=151936`, tied embeddings).
2. **Importance Calibration (`64` English prose batches):**
   - **Depth (layer) importance:** Block Influence `1 - mean(cos(h_in, h_out))` per transformer layer. Layers with lowest change contribute least to representation transport.
   - **Width (MLP intermediate) importance:** Mean L2 norm of `mlp.down_proj` inputs across calibration tokens (captures activation magnitude per SwiGLU channel).
3. **Two Iso-Parameter Pruning Arms (`110.1M` Non-Embedding):**
   - **Arm 1 — Shallow-Wide (`depth_mlp`: `10L / d=1024 / d_ff=1536`, cosine alignment):**
     - Always keep layer `0` and layer `27`, plus the top `8` middle layers by Block Influence.
     - Slice `gate_proj` / `up_proj` output rows and `down_proj` input columns to the top `1536` channels per kept layer.
     - Keep `embed_tokens` / `lm_head` (`151,936 × 1024`, tied) untouched.
     - Resulting size: **`110.1M` non-embedding / `265.7M` total parameters**.
   - **Arm 2 — Deep-Thin (`width_pca`: `28L / d=512 / d_ff=1536 / 8H-4KVH`, PCA-SVD projection + Gram-matrix alignment):**
     - Keep all **`28` layers** and `head_dim = 128` (RoPE, `q_norm`, `k_norm` intact).
     - Project residual stream, `embed_tokens`, and all linear layers into the top `512` global PCA directions `U ∈ R^{1024 × 512}` (folding `RMSNorm` scales `γ` into following projections), prune KV head groups `8 → 4` (`16 → 8` Q heads), and prune MLP width `3072 → 1536`.
     - Replace direct `cos(h_S, h_T)` with dimension-invariant **Gram-matrix relational MSE** between normalized token-to-token similarity matrices `S_S = ĥ_S ĥ_Sᵀ` and `S_T = ĥ_T ĥ_Tᵀ`.
     - Resulting size: **`110.1M` non-embedding / `187.9M` total parameters** (embeddings shrink `2×`).
4. **Healing Data (`~150M` train / `~4M` val tokens):**
   - Clean English prose tokenized with `Qwen/Qwen3-0.6B` into `uint32` shards (`data/epoch4_english_qwen/`), drawn from cached `FineWeb-Edu` (`sample/10BT`) and `SimpleWiki` (`20231101.simple`).
   - Zero tool tags, zero DSL, zero synthetic templates.
5. **Healing Objective (Online from Frozen Unpruned `Qwen/Qwen3-0.6B`):**
   $$\mathcal{L} = (1 - \alpha_{\text{KL}})\,\mathcal{L}_{\text{CE}} + \alpha_{\text{KL}}\,T^2\,\mathcal{L}_{\text{KL}}^{\text{top-}k}(z_S / T, z_T / T) + \lambda_{\text{hid}}\,\bigl(1 - \cos(h_S, h_T)\bigr)$$
   - Defaults: `seq_len=1024`, `mb=1`, `ga=32` (`32,768` tok/step), `total_steps=4500` (`~147M` tokens), `warmup_steps=150`, `cooldown_steps=900` (WSD schedule, `peak_lr=2e-4`), `alpha_kl=0.5`, `lambda_hid=0.2`, `temperature=2.0`, `top_k=32`, gradient checkpointing enabled, `bf16` autocast.
6. **Three-Way Evaluation (`src/pyrenoia/transplant/eval_english.py`):**
   - **Baseline:** Unpruned `Qwen/Qwen3-0.6B`
   - **Step 0:** Raw pruned `10L / 1536` (before healing)
   - **Healed:** After WSD healing on `~150M` clean English tokens
   - Metrics:
     - Unseen English `val_loss` and perplexity (`val_0000.bin`)
     - Plain-text `SQuAD v2` answerable (`50` tasks, no tools): Exact Match (EM) and token F1
     - Unseen plain-English probes (`syntax_semantics`, `extract_1hop`, `multihop`, `coreference`, `12` per axis, `seed=9999`)
     - `3` qualitative free-prose continuations
7. **Gate 1 Pass Bar:**
   - Plain-text `SQuAD v2` token F1 **≥ 70%** of unpruned `Qwen3-0.6B`
   - Unseen plain-English probe mean score **≥ 70%** of unpruned `Qwen3-0.6B`
   - Unseen English `val_loss` within **`+0.45`** nats of unpruned `Qwen3-0.6B`

### Gate 2 — Interleaved Cognitive Core Fine-Tuning (Only if Gate 1 Passes)
- Interleave live-Wikipedia grounded QA + `pyrenoia-DSL` + calibrated abstention + protocol-aligned `pyrenoia-qwen3-4b-v1.1.0` distillation on top of the healed `~110M` core, with continuous English prose replay to prevent forgetting.
- Audit on the locked Epoch 3 suites (`eval_gate2.py`, `eval_dsl.py`, `eval_ood.py`, and live `209k` SimpleWiki audit).

---

## 3. Code Layout

| Component | Path |
| :--- | :--- |
| Importance calibration & structured pruning | [`src/pyrenoia/transplant/prune.py`](../src/pyrenoia/transplant/prune.py) |
| Online KL + latent-cosine WSD healer | [`src/pyrenoia/transplant/heal.py`](../src/pyrenoia/transplant/heal.py) |
| Pure-English Gate 1 evaluator | [`src/pyrenoia/transplant/eval_english.py`](../src/pyrenoia/transplant/eval_english.py) |
| English prose shard builder | [`scripts/build_english_prose_shards.py`](../scripts/build_english_prose_shards.py) |
| Gate 1 end-to-end runner | [`scripts/run_epoch4_gate1.py`](../scripts/run_epoch4_gate1.py) |
| Unit tests | [`tests/test_transplant.py`](../tests/test_transplant.py) |

---

## 4. Results Log

*(To be populated once Gate 1 completes.)*
