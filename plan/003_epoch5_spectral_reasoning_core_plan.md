# Plan 003 — Epoch 5: K-FAC Spectral Reasoning Extractor (Zero-Healing Compression)

> **Status:** Active — Ready for Gate 5A (In-Place K-FAC Spectral Sweep)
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

| Model | Calib Mix | Retention `ρ` | Open-Book `SQuAD v2` F1 | Unseen Probes (mean) | Closed-Book Fact Recall | Closed-Book Math | Counterfactual Faith. | `val_ce` (PPL) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-0.6B` | — | `1.00` (base) | — | — | — | — | — | — |
| `Qwen3-0.6B` | balanced | `0.50` / `0.25` / `0.15` / `0.10` / `0.05` | — | — | — | — | — | — |
| `Qwen3-1.7B` | — | `1.00` (base) | — | — | — | — | — | — |
| `Qwen3-1.7B` | balanced | `0.50` / `0.25` / `0.15` / `0.10` / `0.05` | — | — | — | — | — | — |

### Gate 5B — Physical Low-Rank Compression (`K-FAC-Whitened SVD` vs. `Plain SVD`, `Zero Healing`)

| Model | Method | MLP Param Ratio | Total / Non-Emb | Open-Book `SQuAD v2` F1 | Unseen Probes (mean) | Closed-Book Fact Recall | `val_ce` (PPL) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-0.6B` | Plain SVD | `0.50×` / `0.35×` / `0.25×` | — | — | — | — | — |
| `Qwen3-0.6B` | K-FAC SVD | `0.50×` / `0.35×` / `0.25×` | — | — | — | — | — |
| `Qwen3-1.7B` | Plain SVD | `0.50×` / `0.35×` / `0.25×` | — | — | — | — | — |
| `Qwen3-1.7B` | K-FAC SVD | `0.50×` / `0.35×` / `0.25×` | — | — | — | — | — |
