<p align="center">
  <img src="docs/assets/pyrenoia_banner.jpg" alt="pyrenoia — reasoning kernel" width="100%"/>
</p>

# pyrenoia

> **`pyrenoia`** *(Greek **πυρήν** [pyren] "stone, pit, kernel" + **διάνοια** [dianoia] "discursive reasoning" — literally **"reasoning kernel"**)*
>
> Single-GPU (`1×` `12 GB` VRAM) cognitive-core research across eight epochs: static from-scratch pretraining (**Epoch 1**, `v1.0.0`), fine-tuned `Qwen3-4B` core & client (**Epoch 2**, `v1.1.0`), from-scratch mixed-provenance synthetic curriculum + distillation (**Epoch 3**, `v1.2.0`), Platonic weight-space pruning & healing (**Epoch 4**, `v1.3.0`), K-FAC spectral reasoning extraction (**Epoch 5**, `v1.4.0`), frozen CPU-RAM Engram fluency grafting (**Epoch 6**, `v1.5.0`), full `pyrenoia` tool/DSL/RAG adaptation on `1.7B + Qwen4-35B-A3B` Engram (**Epoch 7**, `v1.6.0`), and anatomically-asymmetric `bookend_strip` K-FAC SVD (`L0–L1: 1.00`, `L2–L6: 0.30`, `L7–L20: 0.65`, `L21–L26: 0.20`, `L27: 0.50`) + contrastive circuit dialing (**Epoch 8**, `v1.7.0`).

Instead of trying to memorize encyclopedias in tiny weights, Epoch 3 targets pure cognitive operations over provided context — **reading comprehension, multi-hop synthesis, coreference, formal logic, symbolic offloading, `<|notes|>` compaction, and calibrated abstention** — built on four pillars:

1. **Symbolic & Formal Offloading (`pyrenoia-DSL`):** Offload arithmetic, unit/rate equations, `let`-bindings, `|>` pipelines, SymPy algebra/calculus, and deterministic `prove(...)` deduction to a sandboxed interpreter ([`src/pyrenoia/tools/dsl.py`](src/pyrenoia/tools/dsl.py)).
2. **Grounded Local RAG Harness:** Hybrid `google/embeddinggemma-2` (`256d` MRL) + script-aware SQLite FTS5 BM25 retrieval ([`src/pyrenoia/tools/retriever.py`](src/pyrenoia/tools/retriever.py)) and unified multi-turn rollout + `<|notes|>` compaction harness ([`src/pyrenoia/harness/`](src/pyrenoia/harness/)).
3. **Mixed-Provenance Synthetic & Distillation Engine:** Tier A CPU procedural generators ([`src/pyrenoia/synthetic/`](src/pyrenoia/synthetic/)), Tier B/C seeded `llama-server` teacher synthesis (`src/pyrenoia/hf/llama_server.py`), vetted human anchor data, and online KL logit distillation.
4. **Locked Audit Harness & Curriculum Firewall:** Strict separation between rotatable diagnostic probes (7 cognitive axes) and locked holdout evaluations (`eval_gate2.py`, `eval_dsl.py`, `eval_ood.py`, `eval_real_research.py`, `eval_client_robustness.py`).

## Recent Research Epochs (Closed)

- **[Plan 006 — Epoch 8: Anatomically-Aware Contrastive Surgery & `bookend_strip` K-FAC SVD (`plan/006_epoch8_anatomical_dissociation_plan.md`)](plan/006_epoch8_anatomical_dissociation_plan.md)** *(Closed — `99.4%` DSL, `100.0%` Tool Syntax `707/707`, `100.0%` Gate 2 Ret/Cite/Abst)*:
  - Replaced Epoch 5's uniform `0.50×` K-FAC SVD with an anatomically-asymmetric **`bookend_strip` schedule** (`L0–L1: 1.00`, `L2–L6: 0.30`, `L7–L20: 0.65`, `L21–L26: 0.20`, `L27: 0.50`, `mean=0.511×`, `892.7M` non-emb) inspired by `HassamGani/weight-space-double-dissociation`, followed by micro-healing (`syntax_semantics=1.0000`, `CB Fact=4%`), `Qwen4-35B-A3B` Engram grafting (`val_ce=3.3536`, `Pert. Logic=0.8333`), and `pyrenoia` SFT + calibration (`best_val_ce=0.1264`, `~1.47×` abstain / `3×` math & multi-hop).

| Suite | Epoch 7 v3 (`1×` abst) | Epoch 7.1 Cal (`2×` abst) | **Epoch 8 `bookend_strip` (`~1.47×`)** | `v1.1.0` (`Qwen3-4B`) |
| :--- | :---: | :---: | :---: | :---: |
| **`pyrenoia-DSL` (`160`)** | `96.2%` (`99.4%` syn) | `98.8%` (`99.4%` syn) | **`99.4%` (`159/160`, `100.0%` syn)** | `98.1%` |
| **Gate 2 Syntax / `calc` / `Ret` / `Cite` / `Abst` (hal)** | `95.3 / 89 / 88 / 94 / 100%` (`2`) | `100 / 99 / 98.9 / 100 / 100%` (`0`) | **`100 / 98 / 100 / 100 / 100%` (`0` hal)** | `100 / 100 / 100 / 100 / 100%` (`0`) |
| **OOD `SQuAD v2` Cite / EM / Abst. (hal)** | **`98 / 54`** `/ 6%` (`0`) | `22 / 14 /` **`84%` (`0`)** | **`70 / 50 / 44%` (`0` hal)** | — |
| **OOD `GSM8K` EM / Tool Syntax** | `4.0% / 94.5%` | `16.0% / 99.1%` | **`16.0%` / `100.0%` (`122/122`)** | `64.0%` |
| **Live `209k` Wiki `R@3` / 1-Hop / Multi-Hop** | `80% /` **`58.3%`** `/ 25%` | **`85%`** `/ 50% / 50%` | `80% / 41.7% /` **`50.0%`** | — |
| **Live `209k` Wiki Cite (hal) / Word Math / Abst.** | `85%` (`2`) / **`62.5%`** `/ 50%` | **`90%` (`0`)** `/ 37.5% /` **`87.5%`** | `90%` (`2`) / `50.0% / 37.5%` | `100%` (`0`) / — / `100%` |

> **Epoch 8 Conclusion (Closed):** Leaving `L0–L1` uncompressed and shifting capacity from the memory bookends into the middle cognitive core set all-time `pyrenoia` records (**`99.4%` DSL**, **`100.0%` tool syntax across `707/707` calls**, **`100.0%` Gate 2 retrieval/cite/abstain**, **`best_val_ce=0.1264`**) and landed a balanced OOD `SQuAD v2` Pareto midpoint (`70/50/44%`, `0` hal). `OOD GSM8K EM` stayed flat at `16.0%` (bounded by SFT/GRPO reasoning data & `1.7B` capacity). See [`plan/006_epoch8_anatomical_dissociation_plan.md`](plan/006_epoch8_anatomical_dissociation_plan.md#6-final-epoch-8-postmortem-closed).

- **[Plan 005 — Epoch 7: `pyrenoia` Tool / DSL / RAG Adaptation on `1.7B + Qwen4-35B-A3B Engram` (`plan/005_epoch7_engram_pyrenoia_sft_plan.md`)](plan/005_epoch7_engram_pyrenoia_sft_plan.md)** *(Closed — `98.8%` DSL, `0` Hallucinated Citations Across All Suites)*:
  - Adapted Epoch 6's `880.9M` non-emb core + `8.4M` bridge + frozen `14.1 GB` `Qwen4-35B-A3B` `Q5_0` CPU-RAM Engram table via calibrated SFT (`v3`: `1` epoch; `7.1 cal`: `+1,200` steps with `3×` math/multi-hop, `2×` abstention).

| Suite | Epoch 3 (`88.1M` scratch) | Epoch 7 v3 (`1`-ep SFT) | **Epoch 7.1 Cal (`+1,200` steps)** | `v1.1.0` (`Qwen3-4B`) |
| :--- | :---: | :---: | :---: | :---: |
| **`pyrenoia-DSL` (`160`)** | `89.4%` | `96.2%` | **`98.8%` (`158/160`)** | `98.1%` |
| **Gate 2 `calc` / `Ret` / `Cite` / `Abst` (hal)** | `73/11/21/100%` | `89/88/94/100%` (`2`) | **`99.0/98.9/100/100%` (`0`)** | `100/100/100/100%` (`0`) |
| **OOD `SQuAD v2` Cite / EM / Abst. (hal)** | `16/6/80%` (`0`) | **`98/54`**/6% (`0`) | `22/14/`**`84%` (`0`)** | — |
| **OOD `GSM8K` EM / Tool Syntax** | `6% / 100%` | `4% / 94.5%` | **`16.0%` / `99.1%`** | `64.0%` |
| **Live `209k` Wiki `R@3` / 1-Hop / Multi-Hop** | `80% / 0% / 0%` | `80% /` **`58.3%`** `/ 25%` | **`85% / 50% / 50%`** | — |
| **Live `209k` Wiki Cite (hal) / Abst.** | `0%` (`3`) / `75%` | `85%` (`2`) / `50%` | **`90%` (`0` hal) / `87.5%`** | `100%` (`0`) / `100%` |

> **Epoch 7 Conclusion (Closed):** Delivered both formal reasoning and grounded free-prose language in a single `1× 12 GB` VRAM model (`+14.1 GB` CPU RAM) — **`98.8%` `pyrenoia-DSL`**, **`100%` live Wikipedia syntax & query cleanliness**, **`0` hallucinated citations across every suite**. See [`plan/005_epoch7_engram_pyrenoia_sft_plan.md`](plan/005_epoch7_engram_pyrenoia_sft_plan.md#4-final-epoch-7-postmortem-closed).

- **[Plan 004 — Epoch 6: Frozen Pretrained `Qwen3.8` / `Qwen4` Engram Fluency Graft (`plan/004_epoch6_engram_healing_plan.md`)](plan/004_epoch6_engram_healing_plan.md)** *(Closed — Winner: `1.7B` + `Qwen4-35B-A3B` `Q5_0` `14.1 GB` Engram)*:
  - Grafted frozen CPU-RAM Engram/`PLE` tables (`0 GB` VRAM) onto Epoch 5's `-50%` MLP-compressed reasoning cores using a two-stage warm-start (`Arm B` bridge warmup → `Arm C-v2` joint fine-tuning).

| Model / Donor Engram (`1,000` steps) | Table RAM | Bridge | `val_ce` (PPL) | `SQuAD v2` EM / F1 (vs base) | Probes (vs base) | Pert. Logic | CB Fact | CF Faith. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1.7B` base** (`1409.4M` non-emb) | — | — | `2.8267` (`16.89`) | `0.40` / `0.5977` (`100.0%`) | `0.8377` (`100.0%`) | `0.5833` | `0.9600` | `0.9667` |
| `1.7B` Arm A (`heal_alone`) | — | — | `3.5540` (`34.95`) | `0.44` / `0.5974` (`100.0%`) | `0.8333` (`99.5%`) | `0.5833` | `0.3400` | `1.0000` |
| `1.7B` Arm C-v2 + `Qwen3.8` (`51.2B`) | `27 GB` | `10.5M` | `3.3723` (`29.15`) | `0.66` / `0.7746` (`129.6%`) | `0.8833` (`105.4%`) | `0.5833` | `0.3800` | **`1.0000`** |
| **`1.7B` Arm C-v2 + `Qwen4-35B-A3B` (`20.5B`, `Q5_0`)** | **`14.1 GB`** | **`8.4M`** | **`3.3719` (`29.13`)** | **`0.66` / `0.7788` (`130.3%`)** | **`0.8833` (`105.4%`)** | **`0.7500`** | `0.4200` | **`1.0000`** |

> **Epoch 6 Conclusion (Closed):** Two-stage Engram grafting beat `heal_alone` by **`-0.182` nats `val_ce`** (`+68%` larger lift on `1.7B` than `0.6B`), **`+18.1pp` `SQuAD v2` F1** (`130.3%` of unpruned `1.7B`), **`+16.7pp` perturbed logic**, and **`100.0%` counterfactual faithfulness** (`CB Math = 0%`). See [`plan/004_epoch6_engram_healing_plan.md`](plan/004_epoch6_engram_healing_plan.md#6-final-epoch-6-postmortem-closed).

- **[Plan 003 — Epoch 5: K-FAC Spectral Reasoning Extractor (`plan/003_epoch5_spectral_reasoning_core_plan.md`)](plan/003_epoch5_spectral_reasoning_core_plan.md)** *(Closed — Passed Gate 5A & Gate 5B-MH)*:
  - Applied Goodfire's K-FAC loss-curvature spectral filter (`arXiv:2510.24256`) and physical `FactorizedLinear` K-FAC-whitened SVD (`-50%` MLP params) + `500`-step (`4.1M`-token) reasoning-anchored micro-healing on `Qwen3-0.6B` and `Qwen3-1.7B` (`0 GB` teacher VRAM on `1.7B` via offline CPU cache).

| Model & Arm (`kfac_svd 0.50×`) | Non-Emb | `SQuAD v2` F1 (vs base) | Probes (vs base) | CB Fact | CB Math | CF Faith. | `val_ce` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.6B` base** | `440.5M` | `0.5963` (`100.0%`) | `0.6367` (`100.0%`) | `0.8400` | `0.9400` | `1.0000` | `3.0799` |
| `0.6B` `spectral_teacher` (`ρ=0.50`) | `308.3M` | `0.5609` (`94.1%`) | **`0.7500` (`117.8%`)** | **`0.1600`** | **`0.0000`** | **`1.0000`** | `3.9776` |
| **`1.7B` base** | `1409.4M` | `0.5977` (`100.0%`) | `0.8044` (`100.0%`) | `0.9600` | `0.9200` | `0.9667` | `2.8267` |
| **`1.7B` `spectral_teacher` (`ρ=0.50`)** | **`880.9M`** | **`0.5975` (`100.0%`)** | `0.6833` (`85.0%`) | **`0.1000`** | **`0.0000`** | **`1.0000`** | `3.9821` |

> **Epoch 5 Conclusion (Closed):** Successfully separated reasoning from the encyclopedia — stripping `~90%` of closed-book facts (`96% → 10%` on `1.7B`) and `100%` of mental math while holding **`100.0%` `SQuAD v2` F1** and **`100.0%` counterfactual faithfulness**. Across all 4 arms, only `syntax_semantics` (`~0.52 → 0.25`) and `val_ce` (`3.63–3.98`) dropped, setting up a clean fluency target for **Epoch 6 (CPU-RAM Engram graft)**. See [`plan/003_epoch5_spectral_reasoning_core_plan.md`](plan/003_epoch5_spectral_reasoning_core_plan.md#7-final-epoch-5-postmortem-closed).

- **[Plan 002 — Epoch 4: Platonic Weight-Space Transplant & Healing (`plan/002_epoch4_platonic_transplant_plan.md`)](plan/002_epoch4_platonic_transplant_plan.md)** *(Closed — Postmortem Logged)*:
  - Compared two iso-parameter **`110.1M` non-embedding** pruning arms from `Qwen/Qwen3-0.6B` (`440.5M` non-emb), healed on `147.5M` clean English tokens (`CE + top-32 KL + latent alignment`): **Arm 1** (`10L / d=1024 / d_ff=1536`, cosine alignment) and **Arm 2** (`28L / d=512 / d_ff=1536 / 8H-4KVH`, global PCA-SVD projection + Gram-matrix relational alignment).

| Model (`1×` RTX 4070 Ti) | Total / Non-Emb | `val_ce` (`Δ` vs `0.6B`) | Unseen Probes | `SQuAD v2` F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Unpruned `Qwen3-0.6B`** | `596.0M` / `440.5M` | `3.0799` (`—`) | `0.6708` (`100.0%`) | `0.5963` (`100.0%`) |
| **Arm 1 Healed (`10L / d=1024`, Cosine)** | `265.7M` / `110.1M` | **`3.1980` (`+0.1181`)** | **`0.6860` (`102.3%`)** | **`0.0802` (`13.5%`)** |
| **Arm 2 Healed (`28L / d=512`, PCA + Gram)** | **`187.9M`** / `110.1M` | `3.1987` (`+0.1187`) | `0.5804` (`86.5%`) | `0.0769` (`12.9%`) |

> **Epoch 4 Conclusion (Closed):** Both arms passed English preservation (`val_ce` `+0.118–0.119` nats, probes `86.5–102.3%`), overcoming Epoch 3's from-scratch fluency ceiling. However, both failed zero-shot plain-text `SQuAD v2` F1 (`~0.08`) because raw-prose-only healing erased QA/instruction formatting, so Gate 2 was not executed. See the full postmortem in [`plan/002_epoch4_platonic_transplant_plan.md`](plan/002_epoch4_platonic_transplant_plan.md#5-final-epoch-4-postmortem-closed).

- **[Plan 001 — Epoch 3: From-Scratch Minimal Cognitive Core (`plan/001_epoch3_synthetic_core_plan.md`)](plan/001_epoch3_synthetic_core_plan.md)** *(Closed — Postmortem Logged)*:
  - Mixed-provenance 3-tier synthetic + vetted human anchor + **offline top-16 logit distillation** from protocol-aligned `pyrenoia-qwen3-4b-v1.1.0`.
  - `K = 10` WSD-plateau adaptive curriculum with **Marginal Learning Progress ($\Delta L_a$)** and **`[0.05, 0.20]`** per-axis weight caps (`torch.compile`: **`34.6k tok/s`**, **`5.25 GiB`** peak VRAM on `1×` RTX 4070 Ti).

| Run (`1×` RTX 4070 Ti) | Non-Emb / Tok | Tool Syntax | `pyrenoia-DSL` | Gate 2 Abst. | OOD `SQuAD v2` Cite / EM / Abst. | OOD `GSM8K` | Unseen Probes | Live Wiki `R@3` / Abst. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A (Control, static web)** | `50.3M` / `300M` | `0.0%` | `1.9%` | `0.0%` | `0 / 0 / 0%` | `6.0%` | `1.2%` | — |
| **Arm B v2 (`16k`, `K=3`)** | `50.3M` / `300M` | `93.7–99.3%` | `65.6%` | `90.0%` | `50 / 10 / 22%` | `10.0%` | `9.5%` | — |
| **Arm C v3 (Offline `4B`, `K=3`)** | `50.3M` / `300M` | `99.5–100%` | **`90.0%`** | `96.7%` | `8 / 0 /` **`86%`** | **`16.0%`** | `17.9%` | — |
| **Stage 2.0 R7 Cooldown** | `88.1M` / `645M` | **`100.0%`** | `77.5%` | **`100.0%`** | **`70 / 28`** / `6%` | `6.0%` | **`26.2%`** | `65.0%` / `0.0%` |
| **Stage 2.1 (`265.7M` pool)** | `88.1M` / `1.0B` | **`100.0%`** | **`89.4%`** | **`100.0%`** | `16 / 6 /` **`80%`** | `6.0%` | `23.8%` | **`80.0%` / `75.0%`** |

> **Epoch 3 Conclusion (Closed):** While Epoch 3 succeeded on **structured/formal mechanics** from scratch in `1.0B` tokens (`100%` tool syntax, `89.4–90.0%` `pyrenoia-DSL`, `80%` live `R@3`, `75–100%` abstention), it **failed on its most important target — free-prose language usage & grounded reading comprehension** (`0/12` live Wikipedia 1-hop, `0/8` multi-hop+`calc`, `6%` OOD `SQuAD v2` EM). See the full postmortem in [`plan/001_epoch3_synthetic_core_plan.md`](plan/001_epoch3_synthetic_core_plan.md#final-epoch-3-postmortem-closed). For a working local cognitive core on `1×` `12 GB` GPU, use release **[`v1.1.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.1.0)** (fine-tuned `Qwen3-4B`).

## Setup & Verification

```bash
# 1. Provision environment (Python 3.13/3.14 + PyTorch)
uv sync --extra dev --extra retrieval

# 2. Configure local dataset cache & optional llama.cpp paths
cp configs/sources.example.yaml configs/sources.local.yaml
# Edit configs/sources.local.yaml or set env vars:
#   PYRENOIA_HF_CACHE, PYRENOIA_LLAMA_SERVER_BIN, PYRENOIA_GGUF_DIR

# 3. Verify repo hygiene, lint, and unit tests
uv run python scripts/check_hygiene.py
uv run ruff check src scripts tests
uv run pytest
```

## Documentation

- **[Epoch 8 Plan (`plan/006_epoch8_anatomical_dissociation_plan.md`)](plan/006_epoch8_anatomical_dissociation_plan.md):** Anatomically-asymmetric `bookend_strip` K-FAC SVD, contrastive circuit dialing, and full locked audit (`99.4%` DSL, `100.0%` tool syntax `707/707`).
- **[Epoch 7 Plan (`plan/005_epoch7_engram_pyrenoia_sft_plan.md`)](plan/005_epoch7_engram_pyrenoia_sft_plan.md):** `pyrenoia` tool/`DSL`/RAG SFT adaptation on the Epoch 6 `1.7B + Qwen4-35B-A3B Engram` core.
- **[Epoch 6 Plan (`plan/004_epoch6_engram_healing_plan.md`)](plan/004_epoch6_engram_healing_plan.md):** Frozen pretrained `Qwen3.8-Flash-Next` Engram (`51.2B` CPU-RAM `IQ4_NL` mmap) fluency graft on Epoch 5 reasoning cores.
- **[Epoch 5 Plan (`plan/003_epoch5_spectral_reasoning_core_plan.md`)](plan/003_epoch5_spectral_reasoning_core_plan.md):** K-FAC spectral reasoning extraction (zero healing), Gate 5A/5B protocol, and Epoch 6 Engram healing pointers.
- **[Epoch 4 Plan (`plan/002_epoch4_platonic_transplant_plan.md`)](plan/002_epoch4_platonic_transplant_plan.md):** Weight-space pruning (`depth_mlp` & `width_pca`), online KL + cosine/Gram-matrix healing, and Gate 1 postmortem.
- **[Epoch 3 Plan (`plan/001_epoch3_synthetic_core_plan.md`)](plan/001_epoch3_synthetic_core_plan.md):** Architecture, data/distillation stack, adaptive curriculum protocol, and Stage 1 Go/No-Go gates.
- **[`pyrenoia-DSL` Language Reference](docs/DSL_REFERENCE.md):** Syntax, `let` bindings, `|>` pipelines, bounded recursion, SymPy symbolic bridge, `prove(...)` logic engine, and sandbox limits.
- **[Datasets & Licenses](docs/DATASETS.md):** Open-licensed Hugging Face manifests and procedural generators.
- **[Prior Research & References](docs/REFERENCES.md):** Bibliography linking papers to `src/pyrenoia/` modules.

## Historical Releases & Archives

Previous phases are preserved intact as tagged GitHub releases:

- **[`v1.6.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.6.0) — Epoch 7 (`pyrenoia` Adaptation on `1.7B + Qwen4-35B-A3B` Engram, Closed):** Full `pyrenoia` SFT + calibration (`7.1 cal`) on Epoch 6's `880.9M` core + `8.4M` bridge + frozen `14.1 GB` `Qwen4-35B-A3B` `Q5_0` CPU-RAM Engram — **`98.8%` `pyrenoia-DSL`** (beating `v1.1.0` `4B`), **`99.0%` calc / `98.9%` ret / `100%` cite & abstain**, **`85%` live Wiki `R@3` / `50%` 1-hop & multi-hop / `87.5%` abst**, **`0` hallucinated citations across all suites**.
- **[`v1.5.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.5.0) — Epoch 6 (Frozen Pretrained Engram Fluency Graft, Closed):** Two-stage CPU-RAM Engram/`PLE` grafting (`Qwen4-35B-A3B` `20.5B` `Q5_0` `14.1 GB` beating `Qwen3.8-Flash-Next` `51.2B` `27 GB`) onto Epoch 5's `-50%` MLP-compressed `Qwen3-1.7B` core — **`val_ce -0.182` vs. heal-alone**, **`SQuAD v2 F1=0.7788` (`130.3%` of base)**, **`Pert. Logic=0.7500`**, **`CF Faith=100.0%`**.
- **[`v1.4.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.4.0) — Epoch 5 (K-FAC Spectral Reasoning Extractor & Micro-Healing, Closed):** Goodfire K-FAC spectral filter (`Gate 5A`) and physical `FactorizedLinear` K-FAC-whitened SVD (`-50%` MLP params) + `500`-step micro-healing (`Gate 5B-MH`) on `Qwen3-0.6B` and `Qwen3-1.7B` — stripping `~90%` of closed-book facts (`96% → 10%`) and `100%` of mental math while holding `100.0%` `SQuAD v2` F1 and `100.0%` counterfactual faithfulness.
- **[`v1.3.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.3.0) — Epoch 4 (Platonic Weight-Space Transplant & Healing, Closed):** Iso-parameter `110.1M` non-emb pruning from `Qwen3-0.6B` (`10L/d=1024` cosine vs. `28L/d=512` PCA-SVD + Gram-matrix alignment), passing English fluency & probes (`val_ce +0.118–0.119`, `86.5–102.3%` probes) while failing zero-shot `SQuAD v2` F1 (`~0.08`) due to raw-prose-only healing; Gate 2 not executed.
- **[`v1.2.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.2.0) — Epoch 3 (From-Scratch Minimal Cognitive Core, Closed):** Mixed-provenance 3-tier synthetic data, offline top-16 `4B` logit distillation, and `K=10` WSD Marginal Learning Progress curriculum (`88.1M` non-emb / `1.0B` tokens): `100%` tool syntax, `89.4%` `pyrenoia-DSL`, `80%` live Wikipedia `R@3`, `0` hallucinated cites, closed on the free-prose understanding ceiling.
- **[`v1.1.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.1.0) — Epoch 2 (Fine-Tuned `Qwen3-4B` Cognitive Core & Research Client v2):** QLoRA SFT, dual-adapter KL-regularized GRPO, exact `dequant-nf4` GGUF export (`Q6_K`, `4.70 GiB` co-resident VRAM, `115 tok/s`, `0` hallucinated citations across `680` locked tasks), interactive `pyrenoia chat` TUI client, `docs/STUDY_GUIDE.md`, and `docs/CLIENT_GUIDE.md`.
- **[`v1.0.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.0.0) — Epoch 1 (Initial From-Scratch Research, `33M–201M`):** Static human-curated dataset pretraining (`Outer-GRU`, UTF-8 byte-level `H-Net`, `13.5B` tokens) and the full `docs/EXPERIMENTS.md` monograph.

## Authors & AI Collaboration

- **Project Concept & Direction:** `domschl`
- **Architecture, Implementation & Planning:** Antigravity (Gemini, Google DeepMind) in collaboration with `domschl`

## License

`pyrenoia` source code, configs, and documentation are released under the **[MIT License](LICENSE)**. Upstream public datasets and base model weights retain their respective open licenses.
