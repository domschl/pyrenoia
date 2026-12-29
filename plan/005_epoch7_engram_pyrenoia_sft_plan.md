# Plan 005 — Epoch 7: `pyrenoia` Tool / DSL / RAG Adaptation on `1.7B + Qwen4-35B-A3B Engram`

> **Status:** Closed — Passed Locked pyrenoia Audit (`98.8%` DSL, `99%` Gate 2 Calc/Ret, `100%` Syntax/Cite/Abst, `0` Hallucinated Citations Across All Suites)
> **Previous Epoch:** [Plan 004 — Epoch 6 (`plan/004_epoch6_engram_healing_plan.md`)](004_epoch6_engram_healing_plan.md) (`v1.5.0`, Closed)
> **Hardware Target:** Single consumer GPU (`1×` RTX 4070 Ti, `12 GB` VRAM) + Host CPU RAM (`14.1 GB` mmap)

---

## 1. Thesis

We now have a **single-GPU, encyclopedia-stripped reasoning engine** (`Qwen3-1.7B`, `-50%` MLP params, `880.9M` non-emb) paired with a **frozen `20.5B` `Qwen4-35B-A3B` `Q5_0` CPU-RAM Engram table** (`14.1 GB`, `0 GB` VRAM) that simultaneously beats unpruned `Qwen3-1.7B` on:
- Open-book `SQuAD v2` (`0.66` EM / `0.7788` F1 = **`130.3%`**)
- Unseen reading & logic probes (`0.8833` = **`105.4%`**, `syntax=1.0`, `multihop=1.0`)
- Surface-perturbed `formal_logic` (`0.7500` = **`+16.7pp`**)
- Counterfactual faithfulness (**`100.0%`**, `30/30`)

**Epoch 7 tests the payoff question for the entire `pyrenoia` line:**

> When we adapt this Epoch 6 `1.7B + Qwen4-35B-A3B Engram` core to the full `pyrenoia` protocol (`search`, `read`, `calc`/`pyrenoia-DSL`, `<|notes|>` compaction, grounded citations, calibrated abstention), do we finally get **both** Epoch 3's formal tool discipline **and** strong real-world free-prose language understanding on the live `209k` Simple Wikipedia harness?

---

## 2. Training & Harness Architecture

1. **Starting Checkpoint:** `runs/epoch6_engram_1.7b_qwen4/arm_C_joint_heal_engram/` (`core_state_dict.pt` + `bridge_state_dict.pt`).
2. **Dataset (`data/sft/`):** The exact calibrated `v1.1.0` dataset (`21,821` train / `608` val trajectories):
   - `history_assistant` turns masked with `-100` (eliminating Turn-1 `doc_id` hallucination).
   - `system` and `user` turns masked with `-100`; loss computed **only** on `assistant` turns using the native `Qwen3` chat template (`HFModelAdapter.render_messages`).
3. **Training Recipe (`scripts/train_epoch7_sft.py`):**
   - `1` epoch (`mb=1, ga=16`, `~1,364` optimizer steps), `max_seq_len=1536`, `bf16` + gradient checkpointing.
   - Embeddings frozen (`--freeze-embeddings`); core `peak_lr=5e-5`, `EngramBridge` `bridge_lr=2e-4`, WSD (`5%` warmup, `15%` cooldown).
   - Saves a self-contained `engram_core.json` manifest (referencing `engram_gguf_relpath` under `gguf_dir`) alongside `core_state_dict.pt` and `bridge_state_dict.pt`.
4. **Native Harness Integration (`src/pyrenoia/harness/runner.py`):**
   - `load_any_model` natively loads any directory containing `engram_core.json` and attaches `EngramGraftedQwen3` with KV-cache-safe decode hooks so all locked eval scripts (`eval_dsl.py`, `eval_gate2.py`, `eval_ood.py`, `eval_real_research.py`) and `pyrenoia chat` work transparently.

---

## 3. Locked Audit Suites & Comparison Baselines

| Suite | Epoch 3 (`88.1M` scratch) | **Epoch 7 v3 (`1`-ep SFT)** | **Epoch 7.1 Cal (`+1,200` steps)** | Epoch 2 `v1.1.0` (`Qwen3-4B` Q6_K) |
| :--- | :---: | :---: | :---: | :---: |
| **`pyrenoia-DSL` (`eval_dsl.py`, `160`)** | `89.4%` (`100%` syn) | `96.2%` (`99.4%` syn) | **`98.8%` (`158/160`, `99.4%` syn)** | `98.1%` |
| **Gate 2 Syntax (`eval_gate2.py`, `220`)** | `100.0%` | `95.3%` (`363/381`) | **`100.0%` (`372/372`)** | `100.0%` |
| **Gate 2 `calc` / `Ret` / `Cite` / `Abst` (hal)** | `73 / 11 / 21 / 100%` | `89 / 87.8 / 94.4 / 100%` (`2`) | **`99.0 / 98.9 / 100.0 / 100.0%` (`0` hal)** | `100 / 100 / 100 / 100%` (`0`) |
| **OOD Chat Routing (`eval_ood.py`)** | `100.0%` | `75.0%` (`3/4`) | **`100.0%` (`4/4`)** | `100.0%` |
| **OOD `SQuAD v2` Cite / EM / Abst. (hal)** | `16 / 6 / 80%` (`0` hal) | **`98.0 / 54.0`** `/ 6.0%` (`0` hal) | `22.0 / 14.0 /` **`84.0%` (`0` hal)** | — |
| **OOD `GSM8K` EM / Tool Syntax** | `6.0% / 100%` | `4.0% / 94.5%` | **`16.0%` (`4×`) / `99.1%` (`115/116`)** | `64.0%` |
| **Live `209k` Wiki Syntax / Query Clean** | `100% / 96.6%` | `100% / 100%` | **`100.0%` (`52/52`) / `100.0%` (`30/30`)** | `100% / —` |
| **Live `209k` Wiki `R@3` Hit** | `80.0%` | `80.0%` (`16/20`) | **`85.0%` (`17/20`)** | — |
| **Live `209k` Wiki 1-Hop / Multi-Hop** | `0.0% / 0.0%` | **`58.3%`** `/ 25.0%` | **`50.0%` (`6/12`) / `50.0%` (`4/8`)** | — |
| **Live `209k` Wiki Cite Rate (hal) / Word Math** | `0.0%` (`3`) / `12.5%` | `85.0%` (`2`) / **`62.5%`** | **`90.0%` (`0` hal)** / `37.5%` (`3/8`) | `100%` (`0`) / — |
| **Live `209k` Wiki Abst. / Direct Chat** | `75% / 50%` | `50.0% / 25.0%` | **`87.5%` (`7/8`)** / `25.0%` (`1/4`) | `100% / 100%` |

### Key Epoch 7.1 Calibration Findings
1. **Zero hallucinated citations across *every single locked suite* (`Gate 2: 0`, `OOD SQuAD: 0`, `Live 209k Wiki: 0`):** Upweighting abstention `2×` and math/multi-hop `3×` lifted **`pyrenoia-DSL` to `98.8%` (`158/160`, beating `v1.1.0` `Qwen3-4B`'s `98.1%`)**, **Gate 2 to `99.0%` calc / `98.9%` ret / `100%` cite / `100%` abstain / `100%` syntax**, **OOD `GSM8K` `4×` (`4% → 16%`, `99.1%` syntax)**, and **live `209k` Wiki multi-hop `2×` (`25% → 50%`) + abstention `87.5%` (`7/8`) + `R@3` `85%` (`17/20`)**.
2. **Answering-vs-abstaining Pareto frontier:** `v3` (`1×` abstain) sits on the eager side (`SQuAD v2: 98% cite / 54% EM / 6% abst`), whereas `cal` (`2×` abstain) sits on the conservative side (`SQuAD v2: 22% cite / 14% EM / 84% abst`, `Live Wiki: 87.5% abst`). A future `1.3×` abstain or KL-regularized GRPO pass (mirroring `v1.1.0`!) can lock in the exact middle sweet spot.

### Key Epoch 7 v3 Findings
1. **Both reasoning AND language finally came together in one model:**
   - **Formal mechanics:** `96.2%` `pyrenoia-DSL` (`100%` bindings, `100%` pipelines, `100%` symbolic, `85%` logic), `100.0%` Gate 2 abstention, `100.0%` live `209k` Wikipedia tool syntax (`45/45`) and query cleanliness (`28/28`).
   - **Real-world grounded language understanding:** Gate 2 retrieval jumped **`11.1% → 87.8%`**, citations **`21.1% → 94.4%`**, OOD `SQuAD v2` cite **`16.0% → 98.0%` (`0` hallucinated)**, span EM **`6.0% → 54.0%` (`9×`)**, live `209k` Wiki 1-hop **`0.0% → 58.3%` (`7/12`)**, and word math **`12.5% → 62.5%` (`5/8`)**.
2. **Remaining gaps vs. `v1.1.0` (`Qwen3-4B`) — clean targets for Epoch 7.1 / GRPO:**
   - **Unanswerable calibration on `SQuAD v2`:** `98.0%` target cite & `54.0%` EM, but only `6.0%` unanswerable abstention (answers too eagerly compared to Epoch 3's conservative `80.0%`).
   - **OOD `GSM8K` EM (`4.0%` despite `94.5%` syntax):** Model calls `calc` cleanly (`62.5%` on simple word math) but struggles to decompose multi-step GSM8K equations in a single Epoch 7 SFT pass.
3. **Bugs caught & fixed during Epoch 7:**
   - Role-grouping bug in `train_epoch7_sft.py` (Qwen3 Jinja template dropped `think`/`call`/`result` roles).
   - 4-token `<think>\n\n</think>\n\n` shift in incremental `apply_chat_template` (fixed with exact ChatML turn-by-turn construction + alignment assertion).
   - `bf16` ULP stall on `EngramBridge.gamma` (fixed by keeping `bridge` in `fp32`).
   - Masked `lm_head` + CE on `y != -100` (`10×` less CE VRAM, `2.2×` faster training at `3,833 tok/s`).
   - `TypeError` catch in `src/pyrenoia/tools/executor.py` so malformed tool arguments return clean error strings.

---

## 4. Final Epoch 7 Postmortem (Closed)

1. **Primary Milestone Achieved — Both Reasoning *and* Grounded Language:** Adapting the Epoch 5–6 encyclopedia-stripped `880.9M` `Qwen3-1.7B` core (`-50%` MLP params) + `8.4M` GPU bridge + frozen `14.1 GB` `Qwen4-35B-A3B` `Q5_0` CPU-RAM Engram table to the full `pyrenoia` protocol delivered **`98.8%` `pyrenoia-DSL` (`158/160`, beating `v1.1.0` `Qwen3-4B`'s `98.1%`)**, **`100.0%` Gate 2 syntax/cite/abstain (`99.0%` calc, `98.9%` retrieval)**, **`100.0%` live `209k` Wikipedia tool syntax & query cleanliness (`85.0%` `R@3`, `50%` 1-hop, `50%` multi-hop+`calc`, `87.5%` abstention)**, and **`0` hallucinated citations across every single locked suite** (`Gate 2`, `OOD SQuAD`, `Live 209k Wiki`).
2. **Answering-vs-Abstaining Pareto Control:** `v3` (`1×` abstain) sits on the eager side (`OOD SQuAD v2: 98% cite / 54% EM / 6% abst`, `Live Wiki: 58.3% 1-hop`), while `7.1 cal` (`2×` abstain, `3×` math/multi-hop) sits on the conservative side (`OOD SQuAD v2: 22% cite / 14% EM / 84% abst`, `OOD GSM8K: 16.0% / 99.1% syntax`, `Live Wiki: 87.5% abst / 0 hal`). Future work can target a `1.3×` abstain weight or KL-regularized GRPO pass to lock in the midpoint.
3. **Engineering Fixes Landed:** Native `engram_core.json` loading in `src/pyrenoia/harness/runner.py` (with KV-cache-safe hooks and no `nn.Module` cycle), exact ChatML role-grouping + alignment assertions eliminating Qwen3's 4-token `<think>\n\n</think>\n\n` shift in `scripts/train_epoch7_sft.py`, `fp32` `EngramBridge` updates, masked `lm_head` CE (`10×` less CE VRAM, `2.2×` faster at `3,833–3,948 tok/s`), `--source-weights`/`--max-steps` calibration flags, and `TypeError` handling in `src/pyrenoia/tools/executor.py`.
