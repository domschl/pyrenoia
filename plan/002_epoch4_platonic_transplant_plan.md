# Plan 002 — Epoch 4: Platonic Weight-Space Transplant & Healing (`Qwen3-0.6B` → `~110M` Non-Emb Core)

> **Status:** Closed — Gate 1 Complete (English fluency & probes passed; zero-shot SQuAD v2 F1 failed on both arms; Gate 2 not executed)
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

### Gate 1 — Arm 1 (`depth_mlp`: `10L / d=1024 / d_ff=1536`, cosine alignment, `110.1M` non-emb / `265.7M` total)
- **Kept layers:** `[0, 1, 2, 3, 4, 5, 6, 7, 9, 27]` (`0.25×` non-embedding retention of `440.5M`).
- **Healing:** `4,500` steps (`147.5M` English tokens), `8,228 tok/s`, `17,922s` (`4h 59m`), `val_ce: 15.051 → 3.155` (best checkpoint; `3.198` on `val_batches=32` eval).

| Metric | Unpruned `Qwen3-0.6B` (`440.5M`) | Arm 1 Step 0 (`110.1M`) | Arm 1 Healed (`110.1M`) | Retention vs `0.6B` | Gate 1 Bar |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unseen English `val_ce` (PPL) | `3.0799` (`21.76`) | `15.0577` (`3.46M`) | **`3.1980` (`24.48`)** | **`+0.1181` nats** | `≤ +0.45` (PASS) |
| Unseen Probes (mean) | `0.6708` | `0.0000` | **`0.6860`** | **`102.3%`** | `≥ 70%` (PASS) |
| — `syntax_semantics` | `0.5167` | `0.0000` | `0.4105` | `79.4%` | — |
| — `extract_1hop` | `1.0000` | `0.0000` | **`1.0000`** | **`100.0%`** | — |
| — `multihop` | `0.3333` | `0.0000` | **`0.5833`** | **`175.0%`** | — |
| — `coreference` | `0.8333` | `0.0000` | **`0.7500`** | **`90.0%`** | — |
| Plain-text `SQuAD v2` (EM / F1) | `0.36` / `0.5963` | `0.00` / `0.0000` | `0.00` / `0.0802` | `13.5%` F1 | `≥ 70%` (FAIL) |

- **Qualitative diagnosis:** Arm 1 recovered fluent English prose and matched/exceeded the teacher on unseen reading probes (`+0.118` nats `val_ce`, `102.3%` probes), **but failed plain-text `SQuAD v2` (`0.0802` F1)**. Spot-checking 5 predictions showed `[0]` included the right answer inside a verbose restated sentence, while `[1]–[4]` produced fluent but ungrounded continuations — consistent with losing mid/late-layer attention copying heads (`layers 10..26`) when cutting depth `28 → 10`.

### Gate 1 — Arm 2 (`width_pca`: `28L / d=512 / d_ff=1536 / 8H-4KVH`, Gram-matrix alignment, `110.1M` non-emb / `187.9M` total)
- **Projection & pruning:** Global PCA-SVD basis (`1024 → 512`), KV groups `8 → 4` (`16 → 8` Q heads), MLP width `3072 → 1536`, `head_dim = 128` intact (`0.25×` non-embedding retention of `440.5M`; `187.9M` total vs. Arm 1's `265.7M`).
- **Healing:** `4,500` steps (`147.5M` English tokens), `7,206 tok/s`, `20,463s` (`5h 41m`), `val_ce: 11.953 → 3.148` (best checkpoint; `3.199` on `val_batches=32` eval).

| Metric | Unpruned `Qwen3-0.6B` (`440.5M`) | Arm 2 Step 0 (`110.1M`) | Arm 2 Healed (`110.1M`) | Retention vs `0.6B` | Gate 1 Bar |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unseen English `val_ce` (PPL) | `3.0799` (`21.76`) | `12.3800` (`237.98k`) | **`3.1987` (`24.50`)** | **`+0.1187` nats** | `≤ +0.45` (PASS) |
| Unseen Probes (mean) | `0.6708` | `0.0000` | **`0.5804`** | **`86.5%`** | `≥ 70%` (PASS) |
| — `syntax_semantics` | `0.5167` | `0.0000` | `0.0714` | `13.8%` | — |
| — `extract_1hop` | `1.0000` | `0.0000` | **`1.0000`** | **`100.0%`** | — |
| — `multihop` | `0.3333` | `0.0000` | **`0.8333`** | **`250.0%`** | — |
| — `coreference` | `0.8333` | `0.0000` | `0.4167` | `50.0%` | — |
| Plain-text `SQuAD v2` (EM / F1) | `0.36` / `0.5963` | `0.00` / `0.0000` | `0.00` / `0.0769` | `12.9%` F1 | `≥ 70%` (FAIL) |

### Arm 1 vs. Arm 2 — Iso-Parameter Comparison (`110.1M` Non-Embedding)

| Metric | Unpruned `0.6B` | Arm 1 (`10L / d=1024`, Cosine) | Arm 2 (`28L / d=512`, PCA + Gram) | Better Arm |
| :--- | :---: | :---: | :---: | :---: |
| Total / Non-Emb Params | `596.0M` / `440.5M` | `265.7M` / `110.1M` | **`187.9M` / `110.1M`** | Arm 2 (`-77.8M` total) |
| Step-0 Raw `val_ce` | `3.0799` | `15.0577` | **`12.3800`** | Arm 2 (`-2.68` nats) |
| Best Heal `val_ce` (PPL) | `3.0799` (`21.76`) | `3.1550` (`23.45`) | **`3.1483` (`23.30`)** | Tie (Arm 2 `-0.007`) |
| Final Eval `val_ce` (`Δ`) | `3.0799` | **`3.1980` (`+0.1181`)** | `3.1987` (`+0.1187`) | Tie (`+0.118–0.119`) |
| Unseen Probes (mean) | `0.6708` | **`0.6860` (`102.3%`)** | `0.5804` (`86.5%`) | Arm 1 (`+0.106`) |
| — `syntax_semantics` | `0.5167` | **`0.4105`** | `0.0714` | Arm 1 (`+0.339`) |
| — `extract_1hop` | `1.0000` | `1.0000` | `1.0000` | Tie |
| — `multihop` | `0.3333` | `0.5833` | **`0.8333`** | Arm 2 (`+0.250`) |
| — `coreference` | `0.8333` | **`0.7500`** | `0.4167` | Arm 1 (`+0.333`) |
| Plain-text `SQuAD v2` F1 | `0.5963` | **`0.0802` (`13.5%`)** | `0.0769` (`12.9%`) | Tie (both failed) |

- **Honest diagnosis:** Both arms clearly passed English language preservation (`val_ce` within **`+0.118–0.119` nats** of the `4×` larger teacher, unseen probes **`86.5–102.3%`**). Keeping depth in Arm 2 dramatically improved step-0 preservation (`12.38` vs `15.06`) and **`multihop` (`0.8333` vs `0.5833`)** with `78M` fewer total parameters, while Arm 1's wider `d=1024` residual stream retained stronger `syntax_semantics` (`0.4105` vs `0.0714`) and `coreference` (`0.7500` vs `0.4167`). Crucially, **both arms collapsed equally on zero-shot `SQuAD v2` F1 (`~0.08`)** — not because of pruning geometry, but because **`4,500` steps of raw-prose-only healing erased QA/instruction formatting**, turning both models back into prose completers (repeating questions or opening sentences instead of emitting concise answer spans).

---

## 5. Final Epoch 4 Postmortem (Closed)

1. **Gate 1 Verdict (Partial Pass — Gate 2 Not Executed):** Both iso-parameter `110.1M` non-embedding arms (`0.25×` of `Qwen3-0.6B`'s `440.5M` non-embedding core) passed English language preservation (`val_ce` `+0.1181` / `+0.1187` nats vs. `≤ +0.45` bar; unseen probes `102.3%` for Arm 1 and `86.5%` for Arm 2 vs. `≥ 70%` bar), demonstrating that weight-space transplant + online KL/latent healing overcomes Epoch 3's from-scratch English fluency ceiling. However, both arms failed the plain-text `SQuAD v2` F1 bar (`0.0802` / `13.5%` and `0.0769` / `12.9%` vs. `≥ 70%`), so Gate 2 was not triggered.
2. **Root Cause of `SQuAD v2` Collapse:** The failure was independent of pruning geometry — both `10L / d=1024` and `28L / d=512` collapsed identically to `~0.08` F1. Running `4,500` steps (`147.5M` tokens) of raw-prose-only healing erased QA/instruction formatting, reverting both models into prose completers.
3. **Geometry Findings (Shallow-Wide vs. Deep-Thin):** Arm 2 (`28L / d=512`, global PCA-SVD projection + Gram-matrix relational alignment) used `77.8M` fewer total parameters (`187.9M` vs. `265.7M`), preserved far better step-0 `val_ce` (`12.38` vs. `15.06`), and excelled on `multihop` (`0.8333` vs. `0.5833`), while Arm 1's wider `d=1024` residual stream retained stronger `syntax_semantics` (`0.4105` vs. `0.0714`) and `coreference` (`0.7500` vs. `0.4167`).
4. **Reusable Assets & Closure:** Reusable assets include `src/pyrenoia/transplant/` pruners (`depth_mlp` and `RMSNorm`-folded `width_pca`), the online top-`k` KL + cosine/Gram-matrix WSD healer, and the pure-English Gate 1 harness. Any future revisit should interleave lightweight QA/instruction replay during healing rather than training on raw prose alone. For a working local cognitive core on `1× 12 GB` GPU, release **[`v1.1.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.1.0)** (fine-tuned `Qwen3-4B`) remains the recommended baseline.
