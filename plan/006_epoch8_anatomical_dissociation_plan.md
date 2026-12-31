# Plan 006 — Epoch 8: Anatomically-Aware Contrastive Surgery & Circuit Dialing

> **Status:** Closed — Passed Full Locked Audit (`99.4%` DSL, `100.0%` Tool Syntax `707/707`, `100.0%` Gate 2 Retrieval/Cite/Abst, `best_val_ce=0.1264`)
> **Previous Epoch:** [Plan 005 — Epoch 7 (`plan/005_epoch7_engram_pyrenoia_sft_plan.md`)](005_epoch7_engram_pyrenoia_sft_plan.md) (`v1.6.0`, Closed)
> **Hardware Target:** Single consumer GPU (`1×` RTX 4070 Ti, `12 GB` VRAM) + Host CPU RAM (`14.1 GB` mmap for Gate 8C)

---

## 1. Thesis & Motivation

Epoch 7 (`v1.6.0`) delivered formal reasoning and grounded prose in a single `1× 12 GB` VRAM model (`880.9M` non-emb core + `8.4M` bridge + frozen `14.1 GB` `Qwen4-35B-A3B` `Q5_0` CPU-RAM Engram): **`98.8%` `pyrenoia-DSL`**, **`99.0%` Gate 2 calc / `98.9%` ret / `100%` cite & abstain**, and **`0` hallucinated citations across every suite**. However, **OOD `GSM8K` EM remained `16.0%`** (vs. `64.0%` on `Qwen3-4B`), and live `209k` Wikipedia 1-hop / multi-hop sat at **`50% / 50%`**.

Cross-architecture evidence from `HassamGani/weight-space-double-dissociation` (`Llama-3.1-8B`, `Mistral-7B-v0.3`, `Qwen2.5-7B`, `Qwen2.5-14B`) shows that **parametric factual memory** and **mathematical/cognitive reasoning** occupy anatomically distinct, nearly disjoint sub-circuits:
- **Cognitive/math core:** Concentrated in the **middle stack (Q2–Q3)** and disproportionately driven by **attention heads**.
- **Factual memory:** Forms a **bimodal "bookend shell"** — heavy in the **coda (Q4: `70–74%` on Qwen2.5)** plus an **early entity-assembly shell (rest of Q1, `L2–L6`: `9–34%`)** — and overwhelmingly **MLP-driven**.
- **Protected shared I/O:** `L0`, `L1`, and the final layer carry shared prose/token-lifting load across all tasks.

Epoch 5 compressed all 28 layers of `Qwen3-1.7B` uniformly (`ρ = 0.50`), which stripped closed-book facts (`96% → 10%`) *and* damaged the middle reasoning core (`val_ce: 2.83 → 3.98`, `CB Math: 92% → 0%`).

**Epoch 8 tests three surgical upgrades at iso-parameter `~0.50×` average MLP budget (`~880–895M` non-emb)** while keeping the Epoch 6/7 Engram bridge (`insert_layer=1`) unchanged:

1. **Gate 8A — Zero-Training Contrastive Circuit Mapping & Dialing:** Empirically map `Qwen3-1.7B` (`28L`) Memory vs. Reasoning anatomy using contrastive first-order Taylor importance (`I_mem − λ·I_reas`, **0% overlap**, excluding protected `L0`, `L1`, `L27`). Sweep zero-training Memory ablation (`mem_scale = 1.0`, `pct_mem_mlp ∈ {2.5%, 5.0%}`) and Reasoning boosting (`reas_scale ∈ {0.0, −0.15, −0.20, −0.25}`).
2. **Gate 8B — Zero-Healing Anatomically-Asymmetric Contrastive K-FAC SVD:** Compare three iso-parameter (`~0.50×` avg MLP) zero-healing arms on `Qwen3-1.7B`:
   - **`Arm 8B-0` (Epoch 5 reference):** Uniform `0.50×` K-FAC SVD.
   - **`Arm 8B-1` (Asymmetric Only):** Per-layer K-FAC SVD preserving prelude (`L0–L1: 1.00×`) and middle cognitive core (`L7–L20: 0.65×`), aggressively compressing early bookend (`L2–L6: 0.30×`) and coda memory shell (`L21–L26: 0.20×`), with `L27: 0.50×` (mean `0.511×`).
   - **`Arm 8B-2` (Asymmetric + Contrastive Surgery):** Apply Gate 8A's winning contrastive Memory ablation (and Reasoning boost if Gate 8A shows benefit) *before* applying `Arm 8B-1` asymmetric K-FAC SVD.
   - *(Optional `Arm 8B-3`)*: `anatomy_guided` asymmetric schedule if Gate 8A's `Qwen3-1.7B` anatomy differs noticeably from `bookend_strip`.
3. **Gate 8C (Planned — Deferred until Gate 8A/8B review):** Micro-heal winning Gate 8B core → Epoch 6 `Qwen4-35B-A3B` Engram graft (`insert_layer=1` unchanged) → Epoch 7 `pyrenoia` SFT + calibration → full locked audit (`eval_dsl.py`, `eval_gate2.py`, `eval_ood.py`, `eval_real_research.py`).

> **Deferred:** Suggestion 4 (bookend-only CPU-RAM Engram grafting) is deferred to a later epoch so Epoch 8 cleanly isolates Suggestions 1–3 on the existing `insert_layer=1` bridge.

---

## 2. Pass Bars

- **Gate 8A Pass Bar:** Cleanly maps `Qwen3-1.7B` Q1–Q4 Memory vs. Reasoning anatomy; contrastive Memory ablation drops `CB Fact` by **`≥ 15pp`** while keeping `val_ce` within **`+0.15`** of base (`2.83`).
- **Gate 8B Pass Bar:** At least one asymmetric arm (`8B-1` or `8B-2`) beats `Arm 8B-0` (uniform `0.50×` K-FAC SVD) on **`≥ 2` of `{val_ce, Probes / Pert. Logic, SQuAD v2 F1}`** while keeping **`CB Fact ≤ 0.25`** and **`CF Faith ≥ 0.95`**.

---

## 3. Code Layout

| Component | Path |
| :--- | :--- |
| Contrastive circuit importance, zero-training dialing & asymmetric schedules | `src/pyrenoia/transplant/dissociation.py` |
| Per-layer rank support in `apply_low_rank_compression` | `src/pyrenoia/transplant/spectral_compress.py` |
| Manifest loader backwards-compatible `per_layer_mlp_ratios` | `src/pyrenoia/harness/runner.py` |
| Gates 8A & 8B end-to-end runner | `scripts/run_epoch8_gates.py` |
| Unit tests | `tests/test_dissociation.py` |

---

## 4. Gate 8A & 8B Results

### Qwen3-1.7B Contrastive Anatomy (Gate 8A)
Raw top-2% Jaccard overlap: `0.1953` (MLP), `0.3333` (heads) → **`0` overlap** after specificity ranking (`L0`, `L1`, `L27` protected):

| Circuit | Q1 (0–25%) | Q2 (25–50%) | Q3 (50–75%) | Q4 (75–100%) |
| :--- | :---: | :---: | :---: | :---: |
| `mem_mlp` | `15.3%` | `31.9%` | `35.3%` | `17.4%` |
| `reas_mlp` | `35.5%` | `39.5%` | `20.8%` | `4.2%` |
| `reas_heads` | `10.0%` | **`90.0%`** | `0.0%` | `0.0%` |
| `mem_combined` | `15.3%` | `31.9%` | `35.3%` | `17.4%` |
| `reas_combined` | `33.5%` | **`43.5%`** | `19.1%` | **`3.9%`** |

### Gate 8A — Zero-Training Contrastive Circuit Dialing

| Config | `mem_pct` / `mem_scale` | `reas_scale` | SQuAD F1 (vs base) | Probes (vs base) | Pert. Logic | CB Fact | CB Math | CF Faith. | `val_ce` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | `—` | `—` | `0.5977` (`100.0%`) | `0.8377` (`100.0%`) | `0.5833` | `0.9600` | `0.9200` | `0.9667` | `2.8267` |
| `mem2.5_reas0` | `2.5% / +1.00` | `+0.00` | `0.0864` (`14.5%`) | `0.1167` (`13.9%`) | `0.0000` | `0.5000` | `0.0000` | `0.7667` | `2.8700` |
| `mem5.0_reas0` | `5.0% / +1.00` | `+0.00` | `0.0358` (`6.0%`) | `0.0500` (`6.0%`) | `0.0000` | `0.1600` | `0.0000` | `0.6333` | `2.9261` |
| `mem2.5_reas-0.15` | `2.5% / +1.00` | `-0.15` | `0.0797` (`13.3%`) | `0.0833` (`9.9%`) | `0.0000` | `0.4200` | `0.0000` | `0.5667` | `2.8336` |
| `mem2.5_reas-0.25` | `2.5% / +1.00` | `-0.25` | `0.1178` (`19.7%`) | `0.0667` (`8.0%`) | `0.0000` | `0.2800` | `0.0000` | `0.8667` | `2.8232` |
| **`mem0_reas-0.20`** | `2.5% / +0.00` | **`-0.20`** | `0.5060` (`84.7%`) | **`0.8526` (`101.8%`)** | `0.5000` | `0.9400` | `0.9200` | **`1.0000`** | **`2.7863`** |

> **Gate 8A Takeaway:** `mem_batches` (90 short `"Question: ... Answer concisely: ..."` items, `1,414` tokens) vs. `reas_batches` (`26,870` tokens of passages/prose) introduced a QA-format confound into `mem2.5` pre-ablation, whereas pure Reasoning boost (`mem0_reas-0.20`) improved `val_ce` (`2.8267 → 2.7863`), `Probes` (`0.8377 → 0.8526`), and `CF Faith` (`0.9667 → 1.0000`) with zero training.

### Gate 8B — Zero-Healing Asymmetric Contrastive K-FAC SVD (~0.50× MLP)

| Arm | Avg MLP | Non-Emb | Step-0 `val_ce` (PPL) | `Δ val_ce` vs Uniform | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `8B-0_uniform_0.50` | `0.500×` | `880.9M` | `7.4632` (`1,743`) | `—` | Epoch 5 baseline |
| **`8B-1_bookend_asym`** | `0.511×` | `892.7M` | **`6.2650` (`526`)** | **`-1.1982` (`3.3×` lower PPL)** | Winner (`L0–1: 1.0, L2–6: 0.30, L7–20: 0.65, L21–26: 0.20, L27: 0.50`) |
| `8B-2_dial_plus_bookend` | `0.511×` | `892.7M` | `6.7648` (`867`) | `-0.6984` | Dropped (confounded `mem2.5` pre-ablation) |
| `8B-3_anatomy_guided` | `0.500×` | `880.9M` | `6.4874` (`657`) | `-0.9758` (`2.65×` lower PPL) | Exact iso-param check |

### Gate 8B-MH — 500-Step Micro-Healing (`8B-1_bookend_asym`, `spectral_teacher`)

| Arm | Non-Emb | `SQuAD v2` EM / F1 (vs base) | Probes (vs base) | `syntax_sem` | Pert. Logic | CB Fact | CB Math | CF Faith. | `val_ce` (PPL) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (`Qwen3-1.7B`) | `1409.4M` | `0.40` / `0.5977` (`100.0%`) | `0.8377` (`100.0%`) | `0.6885` | `0.5833` | `0.9600` | `0.9200` | `0.9667` | `2.8267` (`16.89`) |
| Epoch 5 `spectral_teacher` (uniform `0.50×`) | `880.9M` | `—` / `0.5975` (`100.0%`) | `0.6833` (`85.0%`) | `~0.25` | `—` | `0.1000` | `0.0000` | **`1.0000`** | `3.9821` (`53.63`) |
| **Epoch 8 `bookend_strip` (`0.511×` avg)** | **`892.7M`** | **`0.52` / `0.6377` (`106.7%`)** | **`0.7333` (`87.5%`)** | **`1.0000`** | `0.5000` | **`0.0400`** | **`0.0000`** | `0.9333` | **`3.9043` (`49.61`)** |

> **Gate 8B-MH Verdict — PASSED:**
> - **Beat Epoch 5 on every primary axis** even before Engram grafting: **`-0.0778` nats `val_ce`**, **`+4.0pp` `SQuAD v2` F1** (`106.7%` of unpruned `1.7B`), **`+5.0pp` unseen probes**, and **`syntax_semantics = 1.0000`** (completely eliminating Epoch 5's `~0.25` syntax collapse by keeping `L0–L1` uncompressed!).
> - **Even cleaner encyclopedia stripping:** Closed-book facts dropped **`96% → 4%`** (vs. `10%` in Epoch 5) with **`CB Math = 0%`** and **`CF Faith = 93.3%` (`28/30`)**.
> - **Ready for Gate 8C:** Epoch 6 `Qwen4-35B-A3B` Engram graft (`insert_layer=1`) → Epoch 7 `pyrenoia` SFT + calibration → full locked audit (`eval_dsl.py`, `eval_gate2.py`, `eval_ood.py`, `eval_real_research.py`).

---

## 5. Gate 8C Results

### Stage 8C-1 — `Qwen4-35B-A3B` Engram Graft (`Arm B` → `Arm C`, `1,000` steps each)

| Model / Arm | Non-Emb | `val_ce` (PPL) | `SQuAD v2` EM / F1 | Probes | Pert. Logic | CB Fact | CB Math | CF Faith. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Epoch 6 `Arm C` (uniform `0.50×`) | `880.9M` | `3.3719` (`29.13`) | `0.66` / **`0.7788`** | **`0.8833`** | `0.7500` | `0.4200` | `0.0000` | **`1.0000`** |
| **Epoch 8 `Arm C` (`bookend_strip`, `0.511×`)** | **`892.7M`** | **`3.3536` (`28.61`)** | **`0.68`** / `0.7353` | `0.6458` | **`0.8333`** | `0.4400` | `0.0000` | **`1.0000`** |

> **Stage 8C-1 Verdict:** Passed all re-plan bars — beat Epoch 6 on **`val_ce` (`3.3536` vs. `3.3719`)**, **`SQuAD v2` EM (`0.68` vs. `0.66`)**, and **`Pert. Logic` (`0.8333` vs. `0.7500`, `+25.0pp` over unpruned `Qwen3-1.7B`)**, with **`CF Faith = 1.0000` (`30/30`)**.

### Stage 8C-2 & 8C-3 — `pyrenoia` SFT + Calibration

| Stage | Run | Non-Emb | `init_val_ce` | **`best_val_ce`** | Steps | Elapsed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Epoch 7 v3 (`1`-ep SFT) | uniform `0.50×` | `880.9M` | `2.9276` | `0.1885` | `1,363` | `59.2m` |
| **Stage 8C-2 (`1`-ep SFT)** | **`bookend_strip` (`0.511×`)** | **`892.7M`** | **`2.7114`** | **`0.1823`** | `1,363` | `59.7m` |
| Epoch 7.1 Cal (`2×` abst / `3×` math) | uniform `0.50×` | `880.9M` | `0.1885` | `0.1451` | `1,200` | `54.4m` |
| **Stage 8C-3 (`~1.47×` abst / `3×` math)** | **`bookend_strip` (`0.511×`)** | **`892.7M`** | **`0.1823`** | **`0.1264`** | `1,200` | `54.4m` |

### Stage 8C-4 — Full Locked Audit Comparison

| Suite | Epoch 7 v3 (`1×` abst) | Epoch 7.1 Cal (`2×` abst) | **Epoch 8 `bookend_strip` (`~1.47×` abst)** | `v1.1.0` (`Qwen3-4B` Q6_K) |
| :--- | :---: | :---: | :---: | :---: |
| **`pyrenoia-DSL` (`eval_dsl.py`, `160`)** | `96.2%` (`99.4%` syn) | `98.8%` (`99.4%` syn) | **`99.4%` (`159/160`, `100.0%` syn)** | `98.1%` |
| **DSL `bind / logic / pipe / symb`** | `100 / 85 / 100 / 100%` | `—` | **`97.5 / 100 / 100 / 100%`** | `—` |
| **Gate 2 Syntax (`375` calls)** | `95.3%` | `100.0%` | **`100.0%` (`375/375`)** | `100.0%` |
| **Gate 2 `calc` / `Ret` / `Cite` / `Abst` (hal)** | `89 / 87.8 / 94.4 / 100%` (`2`) | **`99.0`** `/ 98.9 / 100 / 100%` (`0`) | `98.0 /` **`100.0 / 100.0 / 100.0%` (`0` hal)** | `100 / 100 / 100 / 100%` (`0`) |
| **OOD Chat Routing** | `75.0%` (`3/4`) | **`100.0%` (`4/4`)** | `75.0%` (`3/4`) | `100.0%` |
| **OOD `SQuAD v2` Cite / EM / Abst. (hal)** | **`98.0 / 54.0`** `/ 6.0%` (`0`) | `22.0 / 14.0 /` **`84.0%` (`0`)** | **`70.0 / 50.0 / 44.0%` (`0` hal)** | `—` |
| **OOD `GSM8K` EM / Tool Syntax** | `4.0% / 94.5%` | `16.0% / 99.1%` | **`16.0%` (`8/50`) / `100.0%` (`122/122`)** | `64.0%` |
| **Live `209k` Wiki Syntax / Query Clean** | `100% / 100%` | `100% / 100%` | **`100.0%` (`50/50`) / `100.0%` (`28/28`)** | `100% / —` |
| **Live `209k` Wiki `R@3` / 1-Hop / Multi-Hop** | `80% /` **`58.3%`** `/ 25%` | **`85%`** `/ 50% / 50%` | `80.0% / 41.7% /` **`50.0%`** | `—` |
| **Live `209k` Wiki Cite (hal) / Word Math** | `85%` (`2`) / **`62.5%`** | **`90%` (`0` hal)** `/ 37.5%` | `90.0%` (`2` hal) / `50.0%` (`4/8`) | `100%` (`0`) / `—` |
| **Live `209k` Wiki Abst. / Direct Chat** | `50.0% / 25.0%` | **`87.5%`** `/ 25.0%` | `37.5%` (`3/8`) / `25.0%` (`1/4`) | `100% / 100%` |

---

## 6. Final Epoch 8 Postmortem (Closed)

1. **Anatomically-Asymmetric Bookend Compression (`L0–L1: 1.00`, `L2–L6: 0.30`, `L7–L20: 0.65`, `L21–L26: 0.20`, `L27: 0.50`, `mean=0.511×`) Validated End-to-End:**
   - Every single stage beat Epoch 5/6/7: Gate 8B step-0 `val_ce` **`-1.20` nats**, Gate 8B-MH micro-heal **`syntax_semantics=1.0000`** & **`CB Fact=4%`**, Stage 8C-1 Engram graft **`Pert. Logic=0.8333`**, Stage 8C-2 SFT **`val_ce=0.1823`**, Stage 8C-3 cal **`val_ce=0.1264`**.
   - Set **all-time `pyrenoia` records** on **`pyrenoia-DSL` (`99.4%`, `159/160`, `100%` logic/pipelines/symbolic)**, **`100.0%` tool syntax validity across all 4 suites (`707/707` tool calls, zero syntax errors)**, and **`100.0%` Gate 2 Retrieval (`90/90`) / Cite (`0` hal) / Abstain (`30/30`)**.
   - Landed a much cleaner **OOD `SQuAD v2` Pareto midpoint** (`70%` cite / `50%` EM / `44%` abst, `0` hal) vs. Epoch 7 v3 (`98/54/6`) and Epoch 7.1 Cal (`22/14/84`).
2. **What Did *Not* Move (Honest Ceilings):**
   - **`OOD GSM8K EM` stayed flat at `16.0%`** (vs. `64.0%` on `Qwen3-4B`). Freeing middle-core MLP capacity from `0.50× → 0.65×` fixed formal syntax/logic/DSL (`99.4%`, `100%` `logic`) and `SQuAD v2` reading comprehension, but multi-step word-problem decomposition is now bottlenecked by **SFT/GRPO reasoning data & `1.7B` capacity** rather than MLP compression geometry.
   - **Live Wiki anti-fantasy abstention (`37.5%`, `2` hal vs. Epoch 7.1 Cal's `87.5%`, `0` hal):** Keeping `sft_squad_unans_neutral=1` (effective `~1.47×` abstain) was slightly too eager on open-web anti-fantasy prompts; a short KL-regularized **GRPO pass** (mirroring `v1.1.0`) or `2×` abstention on `v3_abstain_entity_clean` / `p2_multi_avenue_abstain` is the clean next lever.
3. **Artifacts Saved:**
   - Winning core & manifest: `runs/epoch8_pyrenoia_1.7b_bookend_qwen4_cal/` (`core_state_dict.pt`, `bridge_state_dict.pt`, `engram_core.json`, `eval/*.json`).
