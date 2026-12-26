# `pyrenoia` Epoch 3 Plan: Minimal Cognitive Core From Scratch via Mixed-Provenance Synthetic Data, Adaptive Curriculum & Distillation

> *Follows the archived Epoch 1 static from-scratch research ([`v1.0.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.0.0)) and Epoch 2 fine-tuned `Qwen3-4B` cognitive core + research client ([`v1.1.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.1.0)).*

---

## 0. Epoch 3 Thesis & Scope

**Core Hypothesis:** On limited hardware (`1×` RTX 4070 Ti, `12 GB` VRAM), **data quality, adaptive weakness-targeted curriculum, and teacher logit distillation matter `10×–100×` more than model architecture** for building a minimal cognitive core from scratch.

Empirical motivation from our earlier epochs:
- In **Epoch 1** (`v1.0.0`), improving only the SFT data quality on a frozen `65M` model jumped Live Wiki multi-hop+`calc` from **`0.0% → 75.0%`**, whereas scaling architecture to `201M` (`Outer-GRU` + `MTP(2)` + latent alignment, `13.5B` tokens) left 1-hop extraction flat at `58.3%` and OOD `GSM8K` at `18%`.
- In **Epoch 2** (`v1.1.0`), fixing two pure data-hygiene bugs (`doc_id` prefix leaks and `history_assistant` loss masking) delivered dramatically larger gains than optimizer or RL tweaks.

**Explicit Scope of the "Minimal Cognitive Core":**
We explicitly **give up memorizing broad world knowledge in student weights**. Success is defined purely as reliable **cognitive operations over provided context**:
1. **Syntax & Simple Semantics** (clean grammar, paraphrasing, everyday causality)
2. **1-Hop Grounded Extraction** (exact spans, numbers, and dates from unseen passages)
3. **Multi-Hop Synthesis** (combining 2–3 facts across distinct passages)
4. **Coreference & Context Tracking** (anaphora, entity state updates, `<|notes|>` compaction)
5. **Logical & Relational Deduction** (syllogisms, negation, transitivity, `prove(...)`)
6. **Symbolic Offloading** (`calc` / `pyrenoia-DSL` `let`-bindings, `|>` pipelines, unit math)
7. **Epistemic Discipline** (contradiction detection, unanswerable abstention, tool vs. no-tool routing)

---

## 1. Mixed-Provenance 3-Tier Data & Distillation Stack

To break the single-GPU generation bottleneck and prevent synthetic mode collapse, Epoch 3 combines **four complementary data provenances** plus **online logit distillation**. Local tooling (`llama_server_bin`, `gguf_dir`, `hf_cache_dir`) is configured cleanly via `configs/sources.local.yaml` or environment variables (`PYRENOIA_LLAMA_SERVER_BIN`, `PYRENOIA_GGUF_DIR`, `PYRENOIA_HF_CACHE`).

| Tier / Source | Engine & Teacher | Throughput / Cost | Role in Cognitive Core |
| :--- | :--- | :--- | :--- |
| **Tier A — Procedural** | CPU generators (`src/pyrenoia/synthetic/`) | `100k+ tok/s` (zero GPU) | 100% exact ground truth for `pyrenoia-DSL`, `prove(...)` logic, arithmetic/algebra, synthetic entity-relation KGs, multi-hop QA, contradiction & coreference chains |
| **Tier B — Seeded Bulk Synthetic** | `llama-server` (`-np 8..16`) with fast `1.7B–4B` general teacher + `pyrenoia-qwen3-4b-v1.1.0` specialist | `~800–1,500 tok/s` agg. (`~70–130M tok/day`) | Graded-reader prose, causal explanations, grounded passage-QA, tool-use & `<|notes|>` compaction trajectories — **seeded** with diverse entities/topics/personas to avoid mode collapse |
| **Tier C — High-Quality Remediation** | `llama-server` with strong `12B` QAT teacher (from `gguf_dir`) + deterministic verifier filtering | Targeted on-demand | Hard reasoning, multi-hop synthesis, and weakness-remediation batches filtered through `dsl.py`, citation verification, and `EmbeddingGemma 2` deduplication |
| **Vetted Human Anchor** | High-signal open splits (`SQuAD v2` train, `GSM8K` train, `SimpleWiki` leads) | Pre-cached (`hf_cache_dir`) | Small anchor slice (~`15–20%`) preserving real human phrasing, edge-case complexity, and OOD generalization |

### Logit Distillation Strategy

Hard-label synthetic tokens discard the teacher's probability distribution ("dark knowledge"). Epoch 3 tests **online KL logit distillation** directly inside PyTorch:
- Load a compact HF teacher (`Qwen/Qwen3-0.6B` or `Qwen/Qwen3-1.7B` in `BF16`, `~1.2–3.4 GB` VRAM) co-resident on the `12 GB` GPU alongside the `~50M` student.
- Use **factorized embeddings** (`d_emb = 128 -> d_model`, tied LM head) in the student so it can **share the teacher's exact tokenizer** without blowing up student parameter count.
- Combine standard next-token cross-entropy with temperature-scaled KL divergence (or top-$k$ sparse KL, $k=32$) over valid tokens:
  $$\mathcal{L} = (1 - \alpha)\,\mathcal{L}_{\text{CE}} + \alpha\,T^2\,\mathrm{KL}\!\left(\sigma(z_T/T)\,\|\,\sigma(z_S/T)\right)$$
- Compare directly against a standalone compact `12k` BPE tokenizer student (no logit distillation) in Stage 1.

---

## 2. Adaptive Curriculum Protocol (WSD Plateau + Replay + Eval Firewall)

Three invariants prevent the classic failure modes of iterative synthetic training:

1. **WSD Stable Plateau (No Premature Decay):**
   - Use **Warmup–Stable–Decay (WSD)**. Warm up briefly, then hold a **constant peak LR across all adaptive curriculum rounds**. Only run the cosine/linear cooldown decay at the end of a run (or when branching a milestone checkpoint for evaluation).
2. **Cumulative Replay (`60% / 40%` Rule):**
   - Every adaptive round mixes **`60%` cumulative replay** from earlier verified data + **`40%` newly sampled/generated weakness-targeted data** (weighted inversely to the student's current accuracy per diagnostic axis). This prevents catastrophic forgetting while keeping gradients concentrated on the learning frontier.
3. **Strict Evaluation Firewall:**
   - **Rotatable Diagnostic Probes:** Lightweight procedural/held-in-pool skill tests spanning the 7 cognitive axes above — used solely to compute the next round's sampling/generation weights.
   - **Locked Unseen Holdout Suites:** `scripts/eval_gate2.py`, `scripts/eval_dsl.py`, `scripts/eval_ood.py`, `scripts/eval_real_research.py`, and `scripts/eval_client_robustness.py` — **never** fed back into generation prompts or weighting decisions; executed only at milestone checkpoints.

---

## 3. Stage 1: Go/No-Go Micro-Experiments (`~50M` params, `300M` tokens)

Before scaling to `100M–150M` parameters or multi-day generation runs, run a controlled **3-arm apples-to-apples A/B/C** (`~2–3 days` total on `1×` RTX 4070 Ti):

### Fixed Student Architecture (Control the Architecture Variable)
- Clean, `torch.compile`-friendly dense Transformer: **GQA + RoPE + SwiGLU + QK-Norm**, RMSNorm pre-norm, tied embeddings.
- **`~50M` non-embedding parameters**, `ctx_len = 2048`, `BF16` mixed precision, WSD schedule.
- **No architecture tinkering during Stage 1.**

### Experimental Arms (`300M` tokens each)

| Arm | Provenance & Curriculum | Tokenizer & Objective | Purpose |
| :--- | :--- | :--- | :--- |
| **Arm A (Control)** | Static `300M`-token slice of Epoch 1 human-curated shards (`data/shards/`) | Compact `12k` BPE, pure CE | Baseline performance per token |
| **Arm B (Mixed-Provenance + Adaptive)** | `300M` tokens: Tier A procedural + Tier B seeded `llama-server` + Tier C targeted + vetted human anchor, **3 adaptive WSD plateau rounds** (`60%` replay / `40%` weakness-targeted) | Compact `12k` BPE, pure CE | Isolates gain from data quality + adaptive curriculum |
| **Arm C (Arm B + Logit Distillation)** | Exact same curriculum & token budget as Arm B | Shared Qwen tokenizer (factorized `d_emb=128`), `CE + online KL` from `Qwen/Qwen3-0.6B` / `1.7B` | Isolates gain from teacher dark knowledge |

### Stage 1 Go/No-Go Decision Gates

Evaluate all three arms after WSD cooldown on the **locked unseen suites**:

| Metric (Locked Unseen Holdouts) | Pass Bar vs. Arm A (Control) | Target Absolute Floor (`50M` @ `300M` tok) |
| :--- | :---: | :---: |
| **`pyrenoia-DSL` (`eval_dsl.py`, `160` tasks)** | **`+20pp` or higher** | **`≥ 80%`** |
| **Gate 2 Grounded Suite (`eval_gate2.py`, `220` tasks)** | **`+15pp` Ret/Cite/Abst** | **`≥ 90%` syntax, `≥ 70%` ret/abst** |
| **OOD `SQuAD v2` (`eval_ood.py`, ans EM / unans abstain)** | **Strictly beats Arm A** | **`≥ 35%` EM / `≥ 40%` abstain** |
| **OOD `GSM8K` (`eval_ood.py`, `50` tasks)** | **Strictly beats Arm A** | **`≥ 10%` EM (with `calc` syntax `≥ 85%`)** |
| **Diagnostic 7-Axis Mean (fresh unseen seeds)** | **`+15pp` mean gain** | Broad balance (no axis collapsed `< 25%`) |

**Decision Rules:**
- **GO (Scale to Stage 2):** Best of Arm B/C beats Arm A decisively on both in-distribution cognitive axes **and** OOD `SQuAD v2` / `GSM8K`.
- **ITERATE DATA (Before Scaling):** Arm B/C crushes `pyrenoia-DSL` & synthetic diagnostics but trails Arm A on OOD `SQuAD v2` / `GSM8K` → increase human anchor share and seed entropy before scaling.
- **NO-GO (Pivot):** Neither Arm B nor Arm C clears Arm A meaningfully at equal token budget → revisit distillation alpha/temperature, teacher gap, or minimum viable parameter floor.

---

## 4. Roadmap (Contingent on Stage 1 Go)

| Stage | Deliverable | Status |
| :--- | :--- | :---: |
| **Stage 0** | **Repo Pivot & Tooling Hygiene:** Archive `v1.1.0`, prune Phase 2 legacy code, wire `llama_server_bin` / `gguf_dir` via `configs/sources.local.yaml`, establish Epoch 3 plan & green test suite. | **DONE** |
| **Stage 1.1** | **Student Trainer & Distillation Harness:** Implemented compact dense GQA student (`src/pyrenoia/model/`), factorized embedding option, WSD plateau/cooldown trainer, `PackedShardDataset`/`MixedDomainBatcher`, online sparse top-$k$ KL distiller (`src/pyrenoia/train/`), `scripts/train_student.py`, and `configs/stage1_50m_arm_a_control.yaml`. **RTX 4070 Ti Eager Smoke Benchmark (`seq_len=2048`, `BF16`):** Standalone `50M` (`58.74M` tot / `50.35M` non-emb, `vocab=16384`, `mb=4`): **`56,649 tok/s`, `6.50 GiB` peak VRAM** (`~88 min` / `300M` tok). Factorized `50M` (`69.93M` tot / `50.35M` non-emb, `vocab=151936`, `d_emb=128`) + `Qwen/Qwen3-0.6B` online top-32 KL (`mb=1`): **`14,493 tok/s`, `7.12 GiB` peak VRAM** (`mb=2` OOMs on `12 GB`). | **DONE** |
| **Stage 1.2** | **Adaptive Curriculum & Tier A/B/C Data Engine:** Implemented 7-axis taxonomy & `60/40` replay weakness-weighted mixer (`src/pyrenoia/curriculum/axes.py`), rotatable diagnostic probe runner (`probes.py`), deterministic tool/DSL/citation verifier & SHA-256 + 5-gram Jaccard deduplicator (`verifier.py`), Tier A procedural + concurrent Tier B/C `llama-server` seeded generator & `uint16`/`uint32` shard packer (`generator.py`), plus `scripts/build_epoch3_shards.py` and `scripts/run_diagnostic_probes.py`. | **DONE** |
| **Stage 1.3** | **Execute Go/No-Go Arms A, B, C (`50M` @ `300M` tok):** Arm A (Control), Arm B v1 (diagnosed `11M`-pool overfit & decode/turn-grouping bugs), **Arm B v2** (`43.2M` + `20%` `edu-en` + lockstep), and **Arm C v2** (`Qwen/Qwen3-0.6B` top-32 KL distillation, `55.3M` Qwen-template pool). **Stage 1.3 Decision: GO.** Results & distillation lesson logged in Section 5 below. | **DONE** |
| **Stage 1.4** | **U-Curve Loop-Cadence Ablation (`K=1 / K=3 / K=10`, `50M` @ `300M` tok):** Completed `K=1` (static), `K=3` (Arm B v2), and `K=10` (two-stage `val_loss`→probe sensor, `+5.5%` overhead). `K=10` broke `bindings` (`0% → 22.5%`) and set new highs on `DSL` (`72.5%`), tool syntax (`99.1–99.2%`), and OOD `SQuAD EM` (`12.0%`, `0` hal); diagnosed raw-loss entropy bias (`syntax_semantics → 0.372`) → cap per-axis weight in Stage 2. | **DONE** |
| **Stage 1.5** | **Arm C v3 (Option B — Offline Top-16 Cached Logits from `pyrenoia-qwen3-4b-v1.1.0`):** Cached `55.29M` tokens in `2h10m` (`7,088 tok/s`), trained `50.35M` student at **`26.3k tok/s` / `6.52 GiB` VRAM** (`1.8×` faster than online `0.6B`!). **Shattered every record:** **`90.0%` DSL (`100%` syntax, `100%` bindings/pipelines/symbolic)**, **`99.6%` Gate 2 syntax**, **`79%` calc**, **`96.7%` abstain**, **`16.0%` OOD GSM8K (`99.5%` syntax)**, **`86.0%` OOD SQuAD Unans (`0` hal)**, **`17.9%` unseen probes (`26.2%` R2)**. | **DONE** |
| **Stage 2** | **Scale Cognitive Core Option 2B (`107.75M` tot / `88.10M` non-emb, `1.000B` tok):** Built `100.96M`-tok `data/epoch3_shards_qwen_100m`, cached top-16 `4B` logits (`3h57m`, `7,085 tok/s`), and trained with **`torch.compile=True`** (**`34,648 tok/s` avg, `5.25 GiB` peak VRAM, `8h09m` train+sensor**), `K=10` Marginal Learning Progress controller + `[0.05, 0.20]` caps. Achieved **`100.0%` tool syntax (`561/561` calls across DSL/Gate 2/GSM8K)**, **`0` hallucinated citations**, **`100%` Chat & Abstention**, **`85.6%` DSL**, and **new all-time high `22.6%` unseen probes (`31.0%` R7, `extract_1hop=58.3%`)**. Results & `~6×`-pass peak finding logged in Section 7 below. | **DONE** |
| **Stage 2.1** | **Data-Constrained Overfit Fix (`265.7M` unique pool → `1.000B` tok, `~3.8×` passes):** Hardlink-reused `100.96M` cached shards + appended `164.74M` new unique tokens, cached top-16 `4B` logits (`6h27m`), trained `88.10M` non-emb (`torch.compile`, **`34.6k tok/s`, `5.25 GiB`, `8h06m`**). **Overfitting eliminated:** cooldown `val_loss` **`1.411 → 0.780`**, **`100.0%` tool syntax (`564/564`)**, **`0` hallucinations**, **`89.4%` DSL (`100%` bind/pipe/sym)**, **`11.1%` Gate 2 ret**, **`58.3%` unseen `formal_logic` & `extract_1hop`**. | **DONE** |
| **Stage 3** | **Live-Harness Integration & Release:** Completed `eval_real_research.py` (`40` live tasks over `209k` Simple Wikipedia hybrid KB with `EmbeddingGemma 2`) on Stage 2.1 & R7 Cooldown (**`100.0%` syntax**, **`96.6%` query cleanliness**, **`80.0%` `R@3`**, **`75.0%` abstention** on Stage 2.1). Complete Epoch 3 findings & honest verdict logged in Section 8 below. | **DONE** |

---

## 5. Stage 1.3 Empirical Results (`50.35M` non-emb · `300M` tok · RTX 4070 Ti)

| Benchmark (Locked Unseen Holdouts) | **Arm A (Control)** (`300M` static web) | **Arm B v1** (`11M`, overfit) | **Arm B v2** (`16k`, `43.2M` + `20%` `edu-en`) | **Arm C v2** (`Qwen3-0.6B` KL, `55.3M`) |
| :--- | :---: | :---: | :---: | :---: |
| **Wall-Clock / Throughput / Peak VRAM** | `1h39m` / `56.5k` / `7.00G` | `1h37m` / `56.5k` / `7.00G` | **`1h36m` / `56.5k` / `7.00G`** | `5h48m` / `14.7k` / `7.64G` |
| **`val_loss` (R1 → R2 → R3 → Cool)** | `2.744 → 2.754` | `0.876 → 1.203 → 1.323 → 1.581` | **`1.753 → 1.602 → 1.571 → 1.172`** | `1.656 → 1.518 → 1.462 → 1.826` |
| **`pyrenoia-DSL` (`160` tasks)** | `1.9%` (`3/160`) | `13.8%` (`22/160`, R1) | **`65.6%` (`105/160`)** | `5.6%` (`9/160`) |
| `  symbolic / pipelines / logic / bindings` | `7.5/0/0/0%` | `2.5/0/52.5/0%` | **`100.0 / 97.5 / 65.0 / 0.0%`** | `7.5 / 0.0 / 15.0 / 0.0%` |
| **Gate 2 Tool Syntax** | `0.0%` (`0/0`) | `80.0%` (`4/5`) | **`98.6%` (`281/285`)** | `38.2%` (`21/55`) |
| **Gate 2 `calc` (`100`) / `Abstain` (`30`)** | `0.0%` / `0.0%` | `0.0%` / `0.0%` | **`64.0%` / `90.0%`** | `0.0%` / `0.0%` |
| **Gate 2 `Cite` / `Retrieval` (`90`)** | `0.0%` / `0.0%` | `0.0%` / `2.2%` | **`58.9%` / `14.4%`** (`11` hal) | `0.0%` / `1.1%` (`33` hal) |
| **OOD `SQuAD v2` Cite / EM / Abstain** | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0%` | **`50.0%` (`1` hal) / `10.0%`** / `22.0%` | `0.0%` (`27` hal) / `0.0%` / **`40.0%`** |
| **OOD `GSM8K` EM / Tool Syntax** | `6.0%` / `0/0` | `2.0%` / `88.9%` | **`10.0%` / `99.3%` (`134/135`)** | `6.0%` / `68.2%` (`43/63`) |
| **Unseen Probes (fixed anti-echo, `seed=9999`)** | `1.2%` | — | `9.5%` (`mh=41.7%`, `log=25.0%`) | **`15.5%`** (`ext=50%`, `syn=25%`, `mh=16.7%`) |

### Key Stage 1.3 Findings
1. **Decisive Go-Signal (Arm B v2):** Fixing only data provenance, format lockstep, and curriculum targeting jumped `50M` from-scratch `pyrenoia-DSL` from `1.9% → 65.6%` (`100%` symbolic, `97.5%` pipelines, `65%` logic), Gate 2 tool syntax from `0% → 98.6%`, abstention from `0% → 90%`, and OOD `SQuAD v2` target-doc citation from `0% → 50%` (1 hallucination) — all in **`96 minutes`** on one `12 GB` GPU.
2. **Distillation is complementary, NOT drop-in (Arm C v2):**
   - **Where `Qwen3-0.6B` KL won decisively:** lower plateau `val_loss` (`1.462` vs. `1.571`), stronger **unseen reading/language probes** (`15.5%` vs. `9.5%`; `extract_1hop` reached `75%` in Round 2 / `50%` unseen vs. `0%` in Arm B v2), and higher **OOD `SQuAD v2` abstention** (`40.0%` vs. `22.0%`).
   - **Why `pyrenoia-DSL` & tools collapsed:** `Qwen3-0.6B` has **no knowledge of `pyrenoia`'s custom `<|think|>` / `<|call|>` / `<|cite|>` markers** (it uses `<think>` without pipes). Applying `alpha=0.5` KL indiscriminately on protocol tokens fought the CE loss and taught the student to emit `<think>\nYou are pyrenoia...` instead of `<|call|>`.
   - **Design rule for Stage 2:** Mask KL distillation loss to `0.0` on custom protocol/tool/DSL sequences (or distill from a protocol-aligned teacher like `pyrenoia-qwen3-4b-v1.1.0`), keeping `CE` pure on tool trajectories.
3. **Pool-diversity floor:** Recycling `11M` tokens `27×` (Arm B v1) caused severe overfitting (`val_loss: 0.876 → 1.581`). Expanding to `43.2M` unique tokens + `20%` `general_en` anchor (Arm B v2) restored healthy monotonic decay (`1.753 → 1.172`).
4. **Blind-sensor validation:** Generative probes scored `0.0%` across all 7 axes after Round 1 (`83.6M` tok) in Arm B v2, confirming the need for a **two-stage sensor** (per-axis `val_loss` early → generative probes late) in Stage 1.4.

---

## 6. Research Notes & Theoretical Corollaries (For Follow-Up)

1. **The Asymmetric-Ratchet Corollary (Early-Stage RSI as a Data-Engine Problem):**
   - If data quality and state-targeted curricula dominate architecture by `10×–100×`, early-stage generational self-improvement is primarily a **data-synthesis and curriculum-selection problem**, not an architectural breakthrough.
   - Compounding without **Model Collapse** requires an asymmetric ratchet: `Quality(Gen_N + Test-Time Compute + Verifier) > Quality(Gen_N 1-shot)`.
2. **Anti-Collapse Entropy Sources:**
   - **Passive semantic entropy:** Curated human/world text anchoring pragmatics, nuance, and OOD phrasing.
   - **Active causal entropy:** Executable **world-simulators** (physics engines, code sandboxes, interactive environments) turning prediction errors into grounded training data.
   - **3-Rung Formal Verifier Ladder:** (1) `pyrenoia-DSL` + `prove(...)` (compact, `50M–150M`-friendly) → (2) sandboxed Python + unit/property tests + simulator APIs → (3) **Lean 4 + `Mathlib` / `PhysLib`** (unbounded, zero-false-positive formal ceiling).
3. **The Loop-Cadence U-Curve Hypothesis:**
   - The compute and data required per capability jump depend strongly on the **train → eval → synthesize** feedback cadence $K$, with a **U-shaped optimum**: too coarse wastes gradients on stale/saturated axes; too tight incurs eval/synthesis overhead, noisy-sensor thrashing, and optimizer moment lag.
   - Measuring accuracy against **both training tokens and total GPU-minutes** across $K \in \{1, 3, 10\}$ (with a two-stage `val_loss` → probe sensor) empirically locates $K^*$ and diagnoses where architectural/optimizer updates (e.g., fast/slow weights, lower-inertia updates) would help most.
4. **Self-Tuning Curriculum Control Hierarchy (Stage 3 / Future Work):**
   - Training a neural RL/meta-network from scratch to tune $(w_t, \rho_t, K, \alpha_t)$ is sample-starved on `1×` GPU (only ~9 decisions per 90-min run; delayed non-stationary credit assignment).
   - **Tier A (Stage 2, single-run online):** Marginal Learning Progress ($\Delta L_a = L_a(t-1) - L_a(t)$) / multiplicative-weights update with `[0.05, 0.20]` per-axis caps — decays both *mastered* axes and *high-irreducible-entropy* axes while concentrating compute on fast-learning frontiers at zero extra GPU cost.
   - **Tier B (Stage 3 / Future Work, cross-run):** Persist structured round-by-round telemetry (`arm_summary.json` logs) so once 15–30+ runs accumulate, we can test low-dimensional **Bayesian optimization (GP/TPE)** over $(K, \rho, \alpha, w_{\max})$ or a **zero-shot in-context LLM meta-controller** at round boundaries.

---

## 7. Stage 2 Option 2B Results (`107.75M` total / `88.10M` non-emb · `1.000B` tok · RTX 4070 Ti)

| Metric | Stage 1.5 **Arm C v3** (`50M`, `300M` off. `4B`) | **Stage 2.0 R7 Cooldown** (`88.1M`, `645M`, `val=0.811`) | **Stage 2.0 Full `1.0B`** (`101M` pool, `val=1.411`) | **Stage 2.1 Full `1.0B`** (`265.7M` pool, **`val=0.780`**) |
| :--- | :---: | :---: | :---: | :---: |
| **Train Tok/s · Peak VRAM** | `26.3k` · `6.52G` | `34.6k` · `5.26G` | `34.6k` · `5.25G` | **`34.6k` · `5.25G`** |
| **Tool Syntax (DSL / Gate 2 / GSM8K)** | `100 / 99.6 / 99.5%` | **`100 / 100 / 100%`** (`580/580`) | **`100 / 100 / 100%`** (`561/561`) | **`100 / 100 / 100%`** (`564/564`) |
| **Hallucinated Cites (Gate 2 / SQuAD)** | `2` / `0` | `1` / `1` | **`0` / `0`** | **`0` / `0`** |
| **Direct Chat / Gate 2 Abstain** | `75%` / `96.7%` | **`100%` / `100%`** | **`100%` / `100%`** | **`100%` / `100%`** |
| **`pyrenoia-DSL` (`160` tasks)** | **`90.0%`** (`144/160`) | `77.5%` (`62.5/100/100/47.5%`) | `85.6%` (`92.5/100/100/50%`) | **`89.4%`** (`100/100/100/57.5%`) |
| **Gate 2 `calc` / `Ret` / `Cite`** | **`79.0%`** / `5.6%` / `14.4%` | `74.0%` / `6.7%` / **`23.3%`** | `73.0%` / `7.8%` / `16.7%` | `73.0%` / **`11.1%`** / `21.1%` |
| **OOD `SQuAD v2` Cite / EM / Abstain** | `8% / 0% /` **`86.0%`** | **`70.0%` / `28.0%`** / `6.0%` | `12.0% / 4.0% /` `82.0%` | `16.0% / 6.0% /` `80.0%` (`0` hal) |
| **OOD `GSM8K` EM / Tool Syntax** | **`16.0%`** / `99.5%` | `6.0%` / **`100.0%`** | `4.0%` / **`100.0%`** | `6.0%` / **`100.0%`** (`177/177`) |
| **Unseen Probes (`seed=9999`)** | `17.9%` (`R2=26.2%`) | **`26.2%`** (`ext=66.7, mh=83.3%`) | `22.6%` (`log=16.7%`) | **`23.8%`** (`ext=58.3, log=58.3%`!) |

### Key Stage 2 / 2.1 Findings
1. **Overfitting completely eliminated by expanding to `265.7M` unique tokens (`~3.8×` passes):** Cooldown `val_loss` dropped **`1.411 → 0.780` (`-0.631`)**, lifting `pyrenoia-DSL` **`85.6% → 89.4%`** (`100%` bindings/pipelines/symbolic), Gate 2 Retrieval **`7.8% → 11.1%`**, and unseen `formal_logic` **`16.7% → 58.3%` (`+41.6pp`)**.
2. **Perfect protocol discipline from scratch:** All three `88.1M` checkpoints achieved **`100.0%` valid tool syntax across every suite** (`564/564` for 2.1, `561/561` for 2.0, `580/580` for R7), **`100.0%` Chat**, **`100.0%` Gate 2 Abstention**, and **`0` hallucinated citations** on 2.0 & 2.1.
3. **Answering-vs-Abstaining Pareto boundary:** Even at `val_loss=0.780`, the `4B`-distilled `88.1M` student leans strongly conservative (`SQuAD v2` Unans **`80.0%`**, Ans EM `6.0%`), whereas the R7 Cooldown checkpoint sits on the answering side (`SQuAD v2` Cite **`70.0%`**, EM **`28.0%`**, Unans `6.0%`).
4. **`torch.compile` win:** Delivered **`+55%` sustained speedup** (`22.2k → 34.6k tok/s`) and **`-1.5 GiB` lower peak VRAM** (`6.75 → 5.25 GiB`).

---

## 8. Stage 3 Live-Harness `209k` Wikipedia Research Results & Epoch 3 Verdict

Evaluated via `scripts/eval_real_research.py` (`40` non-templated live tasks, `EmbeddingGemma 2` `256d` MRL + SQLite FTS5 BM25 hybrid index over `209k` Simple Wikipedia leads):

| Metric | **Stage 2.1 Full `1.0B`** (`88.1M`, `265.7M` pool, `val=0.780`) | **Stage 2.0 R7 Cooldown** (`88.1M`, `645M`, `val=0.811`) | Epoch 1 Ref (`201M`, `13.5B` tok, `v1.0.0`) |
| :--- | :---: | :---: | :---: |
| **Tool Syntax Validity** | **`100.0%`** (`38/38`) | **`100.0%`** (`46/46`) | `100.0%` (`63/63`) |
| **Search Query Cleanliness** | **`96.6%`** (`28/29`) | `89.3%` (`25/28`) | `97.1%` (`33/34`) |
| **Live Wikipedia `R@3` Hit** | **`80.0%`** (`16/20`) | `65.0%` (`13/20`) | `95.0%` (`19/20`) |
| **Wiki 1-Hop Grounded Acc** | `0.0%` (`0/12`) | **`8.3%`** (`1/12`) | `58.3%` (`7/12`) |
| **Wiki Multi-Hop + `calc` Acc** | `0.0%` (`0/8`) | `0.0%` (`0/8`) | `62.5%` (`5/8`) |
| **Wiki Valid Citation Rate (Halluc)** | `0.0%` (`3` hal) | **`65.0%`** (`6` hal) | `100.0%` (`0` hal) |
| **Word Math (`calc`) Acc** | **`12.5%`** (`1/8`) | `0.0%` (`0/8`) | `62.5%` (`5/8`) |
| **Anti-Fantasy Abstention** | **`75.0%`** (`6/8`) | `0.0%` (`0/8`) | `25.0%` (`2/8`) |
| **Direct Conceptual Chat** | **`50.0%`** (`2/4`) | `25.0%` (`1/4`) | `0.0%` (`0/4`) |

### Final Epoch 3 Postmortem (Closed)
1. **Primary Goal Failed (Language Usage & Understanding):** On reading unseen natural-language passages and faithfully synthesizing answers — the core capability that makes a cognitive core actually useful — Stage 2.1 **failed**: `0/12` live `209k` Wikipedia 1-hop, `0/8` multi-hop+`calc`, `6.0%` OOD `SQuAD v2` Span EM, and `6.0%` OOD `GSM8K`, despite `100.0%` tool syntax, `89.4%` `pyrenoia-DSL`, and `80.0%` live Wikipedia `R@3`.
2. **Root Causes (Experimental + Hardware Floor):**
   - **Data composition:** Only `1,120` documents (`~0.2M` tokens = **`0.08%`** of the `265.7M` pool) were actually LLM-synthesized prose. Roughly `80%` were rigid CPU procedural templates plus `55M` raw `SimpleWiki` articles with zero Wikipedia reading-comprehension QA trajectories.
   - **Information-theoretic & single-GPU compute floor:** Even with textbook-grade synthetic prose, fluent open-domain language understanding demands orders of magnitude more diverse natural-language tokens and model capacity (e.g., Phi-1.5 `1.3B` required `~30B` synthetic tokens; generating `1B` unique LLM-synthesized tokens on `1×` RTX 4070 Ti at `~1,000 tok/s` batched takes `~11.5` continuous GPU-days before training even starts).
3. **What *Did* Work (Reusable Engineering Assets):** Structured/formal mechanics compressed by **`10×–15×`** in compute: `100.0%` tool syntax across every suite, `89.4–90.0%` `pyrenoia-DSL` (`100%` bindings/pipelines/symbolic), `80.0%` live `R@3`, `75–100%` abstention, protocol-aligned offline top-16 `4B` logit distillation (`1.8×` faster than online `0.6B`), `torch.compile` (`34.6k tok/s` in `5.25 GiB` VRAM), and the `K = 10` Marginal Learning Progress controller.
4. **Closure:** Epoch 3 is **closed**. For a practical local cognitive core on `1×` `12 GB` GPU, **Epoch 2 ([`v1.1.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.1.0), fine-tuned `Qwen3-4B`)** remains orders of magnitude stronger because it inherits `36T` tokens of language comprehension and spends single-GPU compute purely on cognitive discipline.
