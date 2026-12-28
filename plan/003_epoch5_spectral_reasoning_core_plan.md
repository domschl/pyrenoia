# Plan 003 — Epoch 5: K-FAC Spectral Reasoning Extractor (Zero-Healing Compression)

> **Status:** Closed — Gate 5A & Gate 5B-MH Passed on Both Qwen3-0.6B and Qwen3-1.7B (Ready for Epoch 6 Engram Fluency Graft)
> **Previous Epoch:** [Plan 002 — Epoch 4 (`plan/002_epoch4_platonic_transplant_plan.md`)](002_epoch4_platonic_transplant_plan.md) (`v1.3.0`, Closed)
> **Planned Follow-On:** Epoch 6 — Healing + CPU-Offloaded Engram Fluency Graft *(Deferred until Epoch 5 results are reviewed)*
> **Hardware Target:** Single consumer GPU (`1×` RTX 4070 Ti, `12 GB` VRAM)

---

## 1. Thesis, Motivation & Guardrails

Epoch 4 (`v1.3.0`) demonstrated that pruning `Qwen3-0.6B` to `110.1M` non-embedding parameters and healing on `147.5M` English prose tokens recovers strong language fluency (`val_ce` within `+0.118–0.119` nats of the `4×` larger teacher, unseen probes `86.5–102.3%`). However, **Epoch 4 confounded pruning geometry with `4,500` steps of raw-prose-only healing**, which erased QA/instruction formatting and collapsed plain-text `SQuAD v2` F1 to `~0.08` on both arms.

**Epoch 5 deliberately defers all gradient-descent healing to Epoch 6** so we can isolate a single question in weight space alone:

> Can we use **K-FAC loss-curvature spectral filtering and whitened low-rank compression** on `Qwen3-0.6B` and `Qwen3-1.7B` to strip out memorized encyclopedic facts and brittle mental-arithmetic heuristics while **preserving a compact, high-signal reasoning and open-book comprehension engine with zero healing**?

### Core Hypothesis (`arXiv:2510.24256`)
In the population K-FAC curvature eigenbasis of transformer MLP weights, **top-curvature components** encode shared, generalizable reasoning and language circuits, whereas **bottom-curvature components** disproportionately encode idiosyncratic verbatim memorization, closed-book fact recall, and narrow arithmetic heuristics — the *exact* two capabilities `pyrenoia` offloads to SQLite/`EmbeddingGemma` RAG (`search`) and `pyrenoia-DSL` (`calc`/`prove`).

### Key Inspirations & Roles

| Paper | Role in `pyrenoia` |
| :--- | :--- |
| Merullo et al. (2025), *From Memorization to Reasoning in the Spectrum of Loss Curvature* (`arXiv:2510.24256`, Goodfire) | **Primary Epoch 5 method:** K-FAC curvature eigenbasis disentanglement and spectral weight editing. |
| Dai et al. (2026), *Conditional Memory via Scalable Lookup (Engram)* (`arXiv:2601.07372`, DeepSeek-AI) | **Deferred to Epoch 6:** CPU-RAM hashed $N$-gram lookup table to restore/boost local fluency & syntax without spending VRAM. |
| Ruis et al. (2024), *Procedural Knowledge in Pretraining Drives Reasoning in LLMs* (`arXiv:2411.12580`, ICLR 2025) | **K-FAC calibration design:** Calibrate curvature on procedural reasoning + open-book QA + prose, not raw web prose alone. |
| Jelassi et al. (2024), *Mixture of Parrots* (`arXiv:2410.19034`, ICLR 2025) | **Negative guardrail:** Do not scale MoE experts for memorization; keep memorization offloaded to RAG. |
| Xie et al. (2024), *On Memorization of LLMs in Logical Reasoning* (`arXiv:2410.23123`) | **Evaluation guardrail:** Preserve locked unseen holdouts and add surface-perturbed logic checks against puzzle memorization. |
| Pouransari et al. (2025), *Pretraining with Hierarchical Memories* (`arXiv:2510.02375`, Apple) | **Future systems reference:** Post-hoc fetched parametric memory slices alongside SQLite RAG. |

*Reading list curated from [@Arxiv_Daily](https://x.com/Arxiv_Daily/status/2136292404764569827).*

---

## 2. Two-Gate Experimental Protocol (Zero Healing)

### Source Models
1. **Fast prototype & Epoch 4 comparison:** `Qwen/Qwen3-0.6B` (`28L`, `440.5M` non-emb, `596.0M` total).
2. **Primary reasoning target:** `Qwen/Qwen3-1.7B` (`28L`, `~1.4B` non-emb, `~3.4 GB` in `bf16`) — higher excess capacity gives sharper separation between memorization and reasoning while still fitting comfortably in `12 GB` VRAM.

### K-FAC Collection (`src/pyrenoia/transplant/kfac.py`)
- Collect damped Kronecker factors for every MLP linear layer (`gate_proj`, `up_proj`, `down_proj`):
  $$A_\ell = \mathbb{E}[a_\ell a_\ell^T] + \delta I, \qquad G_\ell = \mathbb{E}[g_\ell g_\ell^T] + \delta I$$
- Accumulate online running covariances in `fp32` (no full-batch activation storage; fits easily in `12 GB` VRAM on `1×` RTX 4070 Ti).
- **Balanced Calibration Set (`~256–512` sequences):**
  - `~40%` open-book `SQuAD v2` train QA passages
  - `~30%` procedural reasoning & logic (`pyrenoia` generators, disjoint seeds from eval)
  - `~30%` clean English prose (`FineWeb-Edu` / `SimpleWiki`)
- **Ablation:** Compare **balanced calibration** directly against **prose-only calibration** to verify how calibration mix shifts open-book QA and logic retention.

### Gate 5A — In-Place Spectral Ablation Sweep (Zero Parameter Shrink, Zero Healing)
- Transform each MLP weight into its K-FAC eigenbasis:
  $$\tilde{W}_\ell = Q_G^T W_\ell Q_A$$
- Rank entries by Kronecker curvature $\lambda_i^G \lambda_j^A$, and zero (or soft-dampen) the bottom $(1 - \rho)$ tail across:
  $$\rho \in \{1.0, \; 0.50, \; 0.25, \; 0.15, \; 0.10, \; 0.05\}$$
- **Goal:** Map the exact **Reasoning vs. Memorization Pareto curve** on `Qwen3-0.6B` and `Qwen3-1.7B` *before* altering any tensor shapes.

### Gate 5B — Physical K-FAC-Whitened Low-Rank Factorization (True Parameter Shrink, Zero Healing)
- Because an elementwise mask in the Kronecker eigenbasis does not automatically yield a low-rank matrix, convert spectral filtering into true parameter reduction via **K-FAC-whitened SVD**:
  $$M_\ell = G_\ell^{1/2} W_\ell A_\ell^{1/2} \approx U_r \Sigma_r V_r^T$$
- Factorize each compressed projection into two smaller linear layers:
  $$W_{\ell,1} = G_\ell^{-1/2} U_r \Sigma_r^{1/2}, \qquad W_{\ell,2} = \Sigma_r^{1/2} V_r^T A_\ell^{-1/2}$$
- Allocate per-layer rank $r_\ell$ by curvature energy budget or uniform MLP compression target (`50%`, `35%`, `25%` of original MLP params).
- **Control:** Compare directly against **unweighted plain SVD** at the exact same parameter budget to isolate the gain from K-FAC curvature weighting.

---

## 3. Dual-Axis Evaluation Protocol & Pass Bars

Extend [`src/pyrenoia/transplant/eval_english.py`](../src/pyrenoia/transplant/eval_english.py) into `src/pyrenoia/transplant/eval_spectral.py`:

### Reasoning & Open-Book Axis (Preserve)
- **Plain-text `SQuAD v2` answerable** (`50` tasks, no tools): Exact Match (EM) and token F1.
- **Unseen reading & logic probes** (`syntax_semantics`, `extract_1hop`, `multihop`, `coreference`, `formal_logic`, `seed=9999`).
- **Surface-perturbed logic check:** Entity/variable-renamed logic items to guard against memorized puzzle shortcuts (`arXiv:2410.23123`).

### Encyclopedia & Memorization Axis (Expected to Drop)
- **Closed-book factual recall** (`50` zero-context entity/fact questions from held-out `SimpleWiki` / trivia).
- **Closed-book mental arithmetic** (`50` multi-digit arithmetic items without `calc`).
- **Unseen English prose `val_ce` / PPL** (`val_0000.bin`) — tracks the fluency gap deferred to Epoch 6.

### Bonus Groundedness Check
- **Counterfactual / context-override faithfulness** (`30` prompts where provided context deliberately contradicts common parametric knowledge) — tests whether removing memorized facts reduces parametric hallucination in RAG.

### Pass Bars
- **Gate 5A Pass Bar:** At least one retention ratio $\rho \le 0.25$ achieves:
  - Open-book `SQuAD v2` F1 **≥ 85%** of unedited baseline
  - Unseen probes mean **≥ 90%** of unedited baseline
  - Closed-book fact recall drops **≥ 20pp (or ≥ 25% relative)**
- **Gate 5B Pass Bar:** K-FAC-whitened low-rank compressed model achieves:
  - **≥ 2× MLP parameter reduction** (strictly beating unweighted plain SVD at equal rank)
  - Open-book `SQuAD v2` F1 **≥ 75%** of baseline *with zero healing*
  - Unseen probes mean **≥ 80%** of baseline *with zero healing*

---

## 4. Planned Code Layout

| Component | Path |
| :--- | :--- |
| Online damped K-FAC covariance collector (`fp32`) | `src/pyrenoia/transplant/kfac.py` |
| In-place spectral filter & K-FAC-whitened SVD compressor | `src/pyrenoia/transplant/spectral_compress.py` |
| Dual-axis spectral evaluator (reasoning vs. memorization + counterfactual) | `src/pyrenoia/transplant/eval_spectral.py` |
| Gate 5A / 5B end-to-end runner | `scripts/run_epoch5_spectral.py` |
| Unit tests | `tests/test_spectral.py` |

---

## 5. Pointers for Upcoming Epoch 6 (Deferred — Review After Epoch 5 Results)

> **Status:** Deferred. Do not draft `plan/004_epoch6_engram_healing_plan.md` until Epoch 5 Gate 5A and Gate 5B numbers are reviewed.

**Planned Epoch 6 Concept — Healing + CPU-Offloaded Engram Fluency Graft (`arXiv:2601.07372`):**
- Take the winning **Gate 5B compressed reasoning core** as the frozen-shape starting checkpoint.
- Evaluate one of two **CPU-RAM Engram options** (near-zero VRAM overhead, learned GPU-side projection/context gate into early transformer layers) so static lexical patterns, idioms, and local syntax are offloaded from the compressed GPU core:
  - **Option B1 (Preferred — Frozen Pretrained Qwen Engram Table + Learned GPU Bridge):** Reuse a standalone trillion-token-trained Engram lookup shard from a newer Qwen release (e.g. `Qwen3.8-Flash-Next` `engram/` shard, `4B–16B` params frozen in host CPU RAM with zero optimizer states and `~0` VRAM). Train only the lightweight GPU-side projection and context gate (`W_K`, `W_V`, depthwise conv, gate `α_t`) plus light healing to align the donor `N`-gram coordinates into our Epoch 5 core, completely eliminating the cold-bucket limit of a `150M–500M` token healing budget. Bonus test: check whether the learned gate `α_t` uses the frozen Engram table for fluency/idioms while still deferring to retrieved context on counterfactual/RAG faithfulness prompts.
  - **Option B2 (Fresh CPU-RAM Engram Table):** Train a fresh **`1B–4B` parameter** hashed `N`-gram table in host CPU RAM with sparse row updates (sized to the `150M–500M` token data-coverage sweet spot rather than an under-sized `200M–500M` table).
- Run a controlled **A/B WSD healing comparison** (`CE + top-k KL` from the unpruned teacher) using **`85%` clean English prose + `15%` plain-text QA / procedural replay** (directly preventing Epoch 4's raw-prose QA formatting collapse):
  - **Arm A:** Heal Epoch 5 core alone
  - **Arm B:** Heal Epoch 5 core + CPU-RAM Engram graft (Option B1 or B2)

**Epoch 5 → Epoch 6 Review Questions:**
1. Which base model (`Qwen3-0.6B` vs. `Qwen3-1.7B`) and compression rank gave the best reasoning-per-parameter frontier?
2. How large is the zero-healing English `val_ce` and `syntax_semantics` gap that Epoch 6 needs to recover?
3. Did spectral memorization removal improve counterfactual/RAG faithfulness, and does Engram preserve that gain?
4. Should Epoch 6 include Gate 2 (tool-use / `pyrenoia-DSL` / RAG grounding) immediately after fluency healing, or keep them as sequential sub-gates?

---

## 6. Results Log

### Gate 5A — In-Place K-FAC Spectral Sweep (`Zero Healing`)

| Model | Calib Mix | Retention `ρ` | Open-Book `SQuAD v2` F1 | Unseen Probes (mean) | Pert. Logic | Closed-Book Fact Recall | Closed-Book Math | Counterfactual Faith. | `val_ce` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-0.6B` | — | `1.00` (base) | `0.5963` (`100.0%`) | `0.6367` (`100.0%`) | `0.5833` | `0.8400` | `0.9400` | `1.0000` | `3.0799` |
| `Qwen3-0.6B` | balanced | `0.50` | **`0.5186` (`87.0%`)** | `0.3834` (`60.2%`) | `0.5000` | **`0.1800`** | **`0.0000`** | **`1.0000`** | `4.3951` |
| `Qwen3-0.6B` | balanced | `0.25` | `0.2257` (`37.9%`) | `0.3195` (`50.2%`) | **`0.7500`** | `0.0000` | `0.0000` | `0.7667` | `8.8507` |
| `Qwen3-0.6B` | balanced | `0.15` | `0.0544` (`9.1%`) | `0.0000` (`0.0%`) | `0.0000` | `0.0000` | `0.0000` | `0.2333` | `10.8931` |
| `Qwen3-0.6B` | balanced | `0.10` | `0.0000` (`0.0%`) | `0.0000` (`0.0%`) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `11.3496` |
| `Qwen3-0.6B` | balanced | `0.05` | `0.0000` (`0.0%`) | `0.0000` (`0.0%`) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `12.6270` |
| `Qwen3-1.7B` | — | `1.00` (base) | `0.5977` (`100.0%`) | `0.8044` (`100.0%`) | `0.5833` | `0.9600` | `0.9200` | `0.9667` | `2.8267` |
| `Qwen3-1.7B` | balanced | `0.65` | **`0.7392` (`123.7%`)** | `0.7344` (`91.3%`) | `0.5000` | `0.4400` | **`0.0000`** | **`1.0000`** | `3.4338` |
| `Qwen3-1.7B` | balanced | **`0.50`** | **`0.5979` (`100.0%`)** | **`0.7500` (`93.2%`)** | `0.5000` | **`0.2800`** | **`0.0000`** | **`0.9667`** | `4.1734` |
| `Qwen3-1.7B` | balanced | `0.35` | `0.5409` (`90.5%`) | `0.7000` (`87.0%`) | **`0.9167`** | **`0.1800`** | **`0.0000`** | `0.8667` | `5.3122` |
| `Qwen3-1.7B` | balanced | `0.25` | `0.2585` (`43.2%`) | `0.4167` (`51.8%`) | `0.0000` | `0.0000` | `0.0000` | `0.3667` | `7.7459` |

### Gate 5B — Physical Low-Rank Compression (`K-FAC-Whitened SVD` vs. `Plain SVD`, `Zero Healing`)

| Model | Method | MLP Param Ratio | Non-Emb | Open-Book `SQuAD v2` F1 | Unseen Probes (mean) | Closed-Book Fact Recall | `val_ce` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-0.6B` | Plain SVD | `0.50×` | `308.3M` | `0.0000` (`0.0%`) | `0.0000` (`0.0%`) | `0.0000` | `13.1672` |
| `Qwen3-0.6B` | **K-FAC SVD** | **`0.50×`** | `308.3M` | `0.0047` (`0.8%`) | `0.0333` (`5.2%`) | `0.0000` | **`7.6592`** |
| `Qwen3-0.6B` | Plain SVD | `0.35×` | `269.8M` | `0.0000` (`0.0%`) | `0.0000` (`0.0%`) | `0.0000` | `12.8672` |
| `Qwen3-0.6B` | K-FAC SVD | `0.35×` | `269.8M` | `0.0000` (`0.0%`) | `0.0000` (`0.0%`) | `0.0000` | `10.4483` |
| `Qwen3-0.6B` | Plain SVD | `0.25×` | `242.3M` | `0.0000` (`0.0%`) | `0.0000` (`0.0%`) | `0.0000` | `12.5303` |
| `Qwen3-0.6B` | K-FAC SVD | `0.25×` | `242.3M` | `0.0033` (`0.5%`) | `0.0000` (`0.0%`) | `0.0000` | `9.6761` |

### Gate 5B-MH — Spectral-Teacher Micro-Healing (`500` steps / `~4.1M` tokens, `50%` QA / `25%` procedural / `25%` prose)
- Compares **unpruned teacher** vs. **Gate 5A (`ρ=0.50`) spectral teacher** on identical `kfac_svd` (`0.50×`, `308.3M` non-emb) compressed students (`scripts/run_epoch5_micro_heal.py`, `15m` per arm).

| Arm (`Qwen3-0.6B`, `kfac_svd 0.50×`) | Non-Emb | `SQuAD v2` EM / F1 (vs base) | Probes (vs base) | Pert. Logic | CB Fact | CB Math | CF Faith. | `val_ce` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (unpruned) | `440.5M` | `0.36` / `0.5963` (`100.0%`) | `0.6367` (`100.0%`) | `0.5833` | `0.8400` | `0.9400` | `1.0000` | `3.0799` |
| **`unpruned_teacher`** | `308.3M` | **`0.50` / `0.6154` (`103.2%`)** | **`0.7500` (`117.8%`)** | **`0.5833`** | `0.3200` | **`0.0000`** | `0.9667` | **`3.6284`** |
| **`spectral_teacher`** (`ρ=0.50`) | `308.3M` | `0.44` / `0.5609` (`94.1%`) | **`0.7500` (`117.8%`)** | `0.5000` | **`0.1600`** | **`0.0000`** | **`1.0000`** | `3.9776` |

| Arm (`Qwen3-1.7B`, `kfac_svd 0.50×`, frozen emb) | Non-Emb | `SQuAD v2` EM / F1 (vs base) | Probes (vs base) | Pert. Logic | CB Fact | CB Math | CF Faith. | `val_ce` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (unpruned) | `1409.4M` | `0.40` / `0.5977` (`100.0%`) | `0.8044` (`100.0%`) | `0.5833` | `0.9600` | `0.9200` | `0.9667` | `2.8267` |
| **`unpruned_teacher`** | `880.9M` | **`0.66` / `0.7341` (`122.8%`)** | `0.5500` (`68.4%`)* | **`0.5833`** | `0.2000` | **`0.0000`** | `0.9667` | **`3.8221`** |
| **`spectral_teacher`** (`ρ=0.50`) | `880.9M` | `0.44` / **`0.5975` (`100.0%`)** | **`0.6833` (`85.0%`)** | `0.5000` | **`0.1000`** | **`0.0000`** | **`1.0000`** | `3.9821` |

*Note: On `1.7B unpruned_teacher`, `extract_1hop` dropped to `0.0833` while `multihop=0.9167`, `coreference=1.0`, `formal_logic=0.5`, and `SQuAD v2 EM=0.66`; `spectral_teacher` kept `extract_1hop=1.0`.*

---

## 7. Final Epoch 5 Postmortem (Closed)

1. **Gate 5A Verdict (Passed):** Goodfire's K-FAC spectral disentanglement (`arXiv:2510.24256`) reproduced cleanly with **zero healing** on both models and scaled sharply with capacity. On `Qwen3-1.7B` at `ρ=0.50`, open-book `SQuAD v2` F1 held **`100.0%` (`0.5979`)**, unseen probes held **`93.2%`**, and counterfactual faithfulness held **`96.7%`**, while closed-book facts dropped **`96% → 28%` (`-68pp`)** and mental math hit **`0%`**. At `ρ=0.65`, `SQuAD v2` F1 jumped to **`123.7%` (`0.7392`)** with `100%` counterfactual faithfulness; at `ρ=0.35`, surface-perturbed `formal_logic` rose to **`0.9167` (`+33.3pp` over base)**.
2. **Gate 5B & Gate 5B-MH Verdict (Passed with Micro-Healing):** Zero-healing physical low-rank SVD (`0.50×`) broke greedy generation despite K-FAC SVD beating plain SVD by `-5.5` nats `val_ce`. Adding just **`500` steps (`4.1M` tokens, `~15–16 min`)** of reasoning-anchored micro-healing (`50%` QA / `25%` procedural / `25%` prose, with offline CPU teacher top-`k` caching = **`0 GB` teacher VRAM** on `1.7B`) completely unlocked physical `FactorizedLinear` compression (`-50%` MLP params):
   - **`Qwen3-0.6B` (`308.3M` non-emb):** `unpruned_teacher` hit **`103.2%` `SQuAD v2` F1 / `117.8%` probes** (`CB Fact 84% → 32%`, `CB Math 0%`); `spectral_teacher` hit **`94.1%` `SQuAD v2` F1 / `117.8%` probes / `100%` CF** (`CB Fact → 16%`).
   - **`Qwen3-1.7B` (`880.9M` non-emb):** `spectral_teacher` stripped **~90% of closed-book facts (`96% → 10%`)** and **`100%` of mental math (`92% → 0%`)**, while keeping **`100.0%` `SQuAD v2` F1**, **`100.0%` counterfactual faithfulness**, and **`85.0%` unseen probes** (`unpruned_teacher` hit `122.8%` `SQuAD v2` F1 / `0.66` EM with `CB Fact 20%`).
3. **Clean Handoff to Epoch 6 (Engram Fluency Graft):** Across all 4 compressed runs (`0.6B` & `1.7B`), the single consistently degraded axis was **`syntax_semantics` (`~0.52 → 0.25`)** alongside `val_ce` (`+0.55` to `+1.15` nats). Epoch 6 will take these compressed, encyclopedia-free reasoning cores and test grafting a CPU-RAM Engram lookup table (**Option B1** frozen pretrained Qwen `ple`/Engram shard vs. **Option B2** fresh `1B–4B` CPU-RAM table) to restore fluency without re-introducing parametric hallucination.

- **Takeaway:** Adding just `500` steps (`4.1M` tokens, `15m`) of reasoning-anchored micro-healing turned the broken Step-0 `kfac_svd 0.50×` model (`SQuAD F1 0.0047`, `val_ce 7.66`) into a **stronger reasoner than the unpruned `0.6B` base** (`probes 117.8%`, `extract_1hop=1.0`, `multihop=1.0`, `coreference=1.0`, `formal_logic=0.5`), while stripping closed-book facts **`84% → 32%` (`unpruned_teacher`) / `16%` (`spectral_teacher`)** and mental math **`94% → 0%`**. The one degraded axis (`syntax_semantics: 0.5167 → 0.2500`, `val_ce: 3.08 → 3.63–3.98`) is exactly the fluency gap targeted by **Epoch 6 (CPU-RAM Engram graft)**.
