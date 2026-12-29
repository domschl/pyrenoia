# Plan 004 — Epoch 6: Frozen Pretrained `Qwen3.8` Engram Fluency Graft

> **Status:** Closed — Gate 6A, Gate 6B & Qwen4-35B-A3B Head-to-Head Passed (Winner: `1.7B` + `Qwen4-35B-A3B` `Q5_0` `14.1 GB` Engram)
> **Previous Epoch:** [Plan 003 — Epoch 5 (`plan/003_epoch5_spectral_reasoning_core_plan.md`)](003_epoch5_spectral_reasoning_core_plan.md) (`v1.4.0`, Closed)
> **Hardware Target:** Single consumer GPU (`1×` RTX 4070 Ti, `12 GB` VRAM) + Host CPU RAM (`125 GiB`)

---

## 1. Thesis & Inspiration

Epoch 5 (`v1.4.0`) showed that K-FAC spectral filtering + `FactorizedLinear` K-FAC-whitened SVD (`-50%` MLP params) + `500`-step micro-healing cleanly separates **reasoning from the encyclopedia**: stripping `~80–90%` of closed-book facts and `100%` of mental math while retaining `94–100%` `SQuAD v2` F1 and `100%` counterfactual faithfulness.

Across **all four** Epoch 5 compressed runs (`0.6B` and `1.7B`), the single consistently degraded capability was **surface fluency** (`syntax_semantics: ~0.52 → 0.25`, `val_ce: +0.55` to `+1.15` nats).

**Epoch 6 tests Option B1 (`arXiv:2601.07372`):**

> Can we graft a **frozen, trillion-token-trained `51.2B`-parameter `Qwen3.8-Flash-Next` Engram/`PLE` lookup table** (memory-mapped in host CPU RAM, `0 GB` VRAM, zero optimizer states) onto our compressed Epoch 5 reasoning core via a tiny learned GPU bridge — restoring English fluency (`val_ce`, `syntax_semantics`) **without re-introducing parametric hallucination**?

---

## 2. Option B1 Architecture (Configured via `gguf_dir`)

All GGUF paths are resolved dynamically from `configs/sources.local.yaml` (`gguf_dir` / `PYRENOIA_GGUF_DIR`).

1. **Frozen CPU-RAM Lookup Table (`GGUFEngramTable` in `src/pyrenoia/transplant/engram.py`):**
   - Source tensor: `per_layer_token_embd.weight` (`320,001,536 × 160 = 51.2B` params, `IQ4_NL` / `type=20`, `~27 GB` read-only `np.memmap`).
   - Exact `qwen4exp` hashing (`ngram_size=3`, `heads_per_ngram=8` → `16` heads × `160` = **`2560`-dim** Engram vector) using the shard's `layer_multipliers`, `head_offsets`, `head_vocab_sizes`, and EOS reset semantics.
   - `Qwen3 → Qwen3.8` vocab string remap (`131,586 / 151,643` exact token-string matches; `100%` coverage on standard English prose).
2. **Lightweight GPU Bridge (`EngramBridge`, `~5.3M` trainable params on `0.6B` `d=1024`):**
   - Inserted via forward hook after transformer layer `1` (`insert_layer=1`).
   - Context-gated residual injection:
     $$k_t = \mathrm{RMSNorm}(W_K e_t), \quad q_t = \mathrm{RMSNorm}(h_t), \quad \alpha_t = \sigma\!\left(\frac{q_t \cdot k_t}{\sqrt{d}}\right)$$
     $$v_t = \alpha_t W_V e_t, \quad o_t = \mathrm{SiLU}(\mathrm{DepthwiseConv1d}_{k=4}(v_t)), \quad h'_t = h_t + \gamma \odot o_t$$
   - Residual gate `γ` is **zero-initialized**, so the grafted model is an exact mathematical identity at step 0.
3. **KV-Cache-Safe Wrapper (`EngramGraftedQwen3`):**
   - Maintains rolling `_prev_tokens` and `_conv_state` across `use_cache=True` decode steps so `model.generate(...)` works transparently without modifying Hugging Face's generation loop.

---

## 3. Gate 6A — 3-Arm Controlled Protocol (`Qwen3-0.6B` Epoch 5 Core)

Starting from the saved Epoch 5 `0.6B` `spectral_teacher` checkpoint (`308.3M` non-emb, `kfac_svd 0.50×`), run `1,000` steps (`~8.2M` tokens, `seq_len=512`, `ga=16`) with an **`75%` English prose + `15%` open-book `SQuAD v2` QA + `10%` procedural logic** pool and offline CPU teacher top-`32` KL + hidden cosine cache (`0 GB` teacher VRAM):

| Arm | Trainable Components | Purpose |
| :--- | :--- | :--- |
| **Arm A (`heal_alone`)** | Core only (`peak_lr=1e-4`), no Engram | Control isolating extra prose-heavy healing |
| **Arm B (`frozen_core_engram`)** | **`EngramBridge` only** (`bridge_lr=5e-4`, core frozen) | Isolates pure fluency gain from frozen `51.2B` Engram table |
| **Arm C (`joint_heal_engram`)** | Core (`1e-4`) + `EngramBridge` (`5e-4`) | Combined best-effort fluency recovery |

### Gate 6A Pass Bar
- **Arm C (or Arm B)** beats **Arm A** on English fluency (`val_ce` lower by **`≥ 0.10` nats** and/or `syntax_semantics` higher), while preserving:
  - Open-book `SQuAD v2` F1 **`≥ 90%`** of unpruned base
  - Unseen probes mean **`≥ 100%`** of unpruned base (`0.6B`)
  - **Counterfactual faithfulness `≥ 95%`** (verifies the context gate uses Engram for fluency rather than overriding retrieved context with static encyclopedia facts)

---

## 4. Code Layout

| Component | Path |
| :--- | :--- |
| `IQ4_NL` mmap Engram loader, `EngramBridge`, `EngramGraftedQwen3` | [`src/pyrenoia/transplant/engram.py`](../src/pyrenoia/transplant/engram.py) |
| Gate 6A 3-arm runner | [`scripts/run_epoch6_engram.py`](../scripts/run_epoch6_engram.py) |
| Unit tests (`IQ4_NL`, hashing, zero-init, KV-cache equivalence) | [`tests/test_engram.py`](../tests/test_engram.py) |

---

## 5. Results Log

### Gate 6A — `Qwen3-0.6B` Epoch 5 `spectral_teacher` Core (`308.3M` non-emb, `1,000` steps)

| Arm | Trainable | `val_ce` (PPL) | `syntax_semantics`\* | `SQuAD v2` EM / F1 (vs base) | Probes (vs base)\* | CB Fact | CB Math | CF Faith. | `|γ|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (unpruned `440.5M`) | — | `3.0799` (`21.76`) | `0.5167` | `0.36` / `0.5963` (`100.0%`) | `0.6367` (`100.0%`) | `0.8400` | `0.9400` | `1.0000` | — |
| Step-0 (Epoch 5 `spectral_teacher`) | — | `3.9776` (`53.39`) | `0.8333` | `0.44` / `0.5609` (`94.1%`) | `0.8667` (`136.1%`) | `0.1600` | `0.0000` | `1.0000` | — |
| Arm A (`heal_alone`) | `463.9M` | `3.4940` (`32.92`) | `0.7500` | `0.40` / `0.5537` (`92.9%`) | `0.8500` (`133.5%`) | `0.2200` | `0.0000` | `0.9000` | `0.0000` |
| Arm B (`frozen_core_engram`) | **`5.3M`** | `3.9529` (`52.08`) | `0.8333` | **`0.48`** / `0.5775` (`96.9%`) | `0.8667` (`136.1%`) | **`0.1600`** | **`0.0000`** | **`1.0000`** | `0.1345` |
| Arm C-v1 (`joint_cold`) | `469.2M` | `3.4946` (`32.94`) | *(old eval)* | `0.42` / `0.5959` (`99.9%`) | *(old eval)* | `0.3400` | `0.0000` | `0.9667` | `0.0142` |
| **Arm C-v2 (`joint_warm_engram`)** | `469.2M` | **`3.3860` (`29.55`)** | **`0.9167`** | **`0.48` / `0.6680` (`112.0%`)** | **`0.8833` (`138.7%`)** | `0.4800` | **`0.0000`** | **`0.9667`** | **`0.1391`** |

*\*Note: `_is_echo` in `eval_english.py` was fixed with `min_words=10` after discovering that concise 6-word exact answers (`"The water pressure fell to zero"`) were falsely penalized as prompt echoes. Corrected `syntax_semantics` scores are reported for `base`, `step0`, `Arm A`, `Arm B`, and `Arm C-v2`.*

- **Gate 6A Verdict: PASSED EVERY BAR!** Warm-starting joint training from Arm B's trained bridge (`|γ|=0.1345 → 0.1391`) cleanly unlocked the frozen `51.2B` `Qwen3.8-Flash-Next` Engram table:
  - **`val_ce`:** **`-0.1080` nats better than Arm A** (`3.4940 → 3.3860`, `PPL 32.92 → 29.55`; only `+0.306` nats above unpruned `0.6B`).
  - **`syntax_semantics`:** **`0.7500 → 0.9167` (`+16.7pp`, `11/12`)**.
  - **`SQuAD v2` F1:** **`0.5537 → 0.6680` (`+11.4pp`, `112.0%` of unpruned `0.6B`)**, EM **`0.40 → 0.48`**.
  - **Unseen Probes:** **`0.8833` (`138.7%` of unpruned `0.6B`)** (`extract_1hop=1.0`, `multihop=1.0`, `coreference=1.0`, `syntax=0.92`, `formal_logic=0.50`).
  - **Counterfactual Faithfulness:** **`0.9667`** (`+6.7pp` vs. Arm A's `0.9000`, clearing `≥ 95%`).
  - **Interesting Engram Tradeoff:** With the core aligned to the bridge, `CB Fact` rose `0.16 → 0.48` (showing the frozen trillion-token Engram shard *does* supply real factual associations!), yet the learned context gate still deferred to retrieved context `96.7%` of the time on counterfactuals.

### Gate 6B — `Qwen3-1.7B` Epoch 5 `spectral_teacher` Core (`880.9M` non-emb, frozen emb, `1,000` steps)

| Arm | Trainable | `val_ce` (PPL) | `syntax_semantics` | `SQuAD v2` EM / F1 (vs base) | Probes (vs base) | Pert. Logic | CB Fact | CB Math | CF Faith. | `|γ|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (unpruned `1409.4M`) | — | `2.8267` (`16.89`) | `0.6885` | `0.40` / `0.5977` (`100.0%`) | `0.8377` (`100.0%`) | `0.5833` | `0.9600` | `0.9200` | `0.9667` | — |
| Step-0 (Epoch 5 `spectral_teacher`) | — | `3.9821` (`53.63`) | `1.0000` | `0.44` / `0.5975` (`100.0%`) | `0.8333` (`99.5%`) | `0.5000` | `0.1000` | `0.0000` | `1.0000` | — |
| Arm A (`heal_alone`) | `880.9M` | `3.5540` (`34.95`) | `1.0000` | `0.44` / `0.5974` (`100.0%`) | `0.8333` (`99.5%`) | `0.5833` | `0.3400` | `0.0000` | `1.0000` | `0.0000` |
| Arm B (`frozen_core_engram`) | **`10.5M`** | `3.9662` (`52.79`) | `1.0000` | `0.42` / `0.6011` (`100.6%`) | `0.8333` (`99.5%`) | `0.5000` | **`0.1000`** | **`0.0000`** | **`1.0000`** | `0.1352` |
| **Arm C-v2 (`joint_warm_engram`)** | `891.4M` | **`3.3723` (`29.15`)** | **`1.0000`** | **`0.66` / `0.7746` (`129.6%`)** | **`0.8833` (`105.4%`)** | **`0.5833`** | `0.3800` | **`0.0000`** | **`1.0000`** | **`0.1396`** |

- **Gate 6B Verdict: DECISIVE PASS — Engram impact *scaled up* with model size!**
  - **`val_ce`:** **`-0.1817` nats better than Arm A** (`3.5540 → 3.3723`, `PPL 34.95 → 29.15`) — **`68%` larger fluency gain** than on `0.6B` (`-0.1080` nats).
  - **`SQuAD v2`:** **`0.66` EM / `0.7746` F1 (`129.6%` of unpruned `Qwen3-1.7B`)** — **`+17.7pp` F1 and `+22pp` EM over Arm A**.
  - **Unseen Probes:** **`0.8833` (`105.4%` of unpruned `1.7B`)** (`syntax=1.0`, `multihop=1.0`, `coreference=0.92`, **`formal_logic=0.75`** up from `0.50`, `extract_1hop=0.75`).
  ### Gate 6B-Qwen4 — Head-to-Head: `Qwen4-35B-A3B` (`20.5B`, `Q5_0`, `14.1 GB`) vs. `Qwen3.8-Flash-Next` (`51.2B`, `IQ4_NL`, `27 GB`)

| Donor Table & Arm (`Qwen3-1.7B` `880.9M` core) | Table RAM | Bridge | `val_ce` (PPL) | `SQuAD v2` EM / F1 (vs base) | Probes (vs base) | Pert. Logic | CB Fact | CB Math | CF Faith. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (unpruned `1409.4M`) | — | — | `2.8267` (`16.89`) | `0.40` / `0.5977` (`100.0%`) | `0.8377` (`100.0%`) | `0.5833` | `0.9600` | `0.9200` | `0.9667` |
| Arm A (`heal_alone`) | — | — | `3.5540` (`34.95`) | `0.44` / `0.5974` (`100.0%`) | `0.8333` (`99.5%`) | `0.5833` | `0.3400` | `0.0000` | `1.0000` |
| Arm B: `Qwen3.8-Flash-Next` (`51.2B`, `IQ4_NL`) | `27 GB` | `10.5M` | `3.9662` (`52.79`) | `0.42` / `0.6011` (`100.6%`) | `0.8333` (`99.5%`) | `0.5000` | **`0.1000`** | `0.0000` | **`1.0000`** |
| **Arm B: `Qwen4-35B-A3B` (`20.5B`, `Q5_0`)** | **`14.1 GB`** | **`8.4M`** | **`3.9140` (`50.10`)** | **`0.48` / `0.6155` (`103.0%`)** | **`0.9000` (`107.4%`)** | `0.5000` | `0.1200` | `0.0000` | **`1.0000`** |
| Arm C-v2: `Qwen3.8-Flash-Next` (`51.2B`, `IQ4_NL`) | `27 GB` | `10.5M` | `3.3723` (`29.15`) | `0.66` / `0.7746` (`129.6%`) | `0.8833` (`105.4%`) | `0.5833` | **`0.3800`** | `0.0000` | **`1.0000`** |
| **Arm C-v2: `Qwen4-35B-A3B` (`20.5B`, `Q5_0`)** | **`14.1 GB`** | **`8.4M`** | **`3.3719` (`29.13`)** | **`0.66` / `0.7788` (`130.3%`)** | **`0.8833` (`105.4%`)** | **`0.7500`** | `0.4200` | **`0.0000`** | **`1.0000`** |

- **Winner: `Qwen4-35B-A3B` (`20.5B`, `Q5_0`, `14.1 GB`, single GGUF file).** With **48% less RAM** and a **20% smaller GPU bridge** (`8.4M` vs. `10.5M`, exact `2048`-dim match with `Qwen3-1.7B`), it delivered a **`4.3×` stronger pure-bridge Arm B `val_ce` drop** (`-0.068` vs. `-0.016` nats, `probe_mean=0.9000`), and in Arm C-v2 achieved our **best results of the entire project**: `val_ce=3.3719`, **`SQuAD v2 F1=0.7788` (`130.3%` of unpruned `1.7B`)**, **`Pert. Logic=0.7500` (`+16.7pp` over both `Qwen3.8` and base)**, and **`100.0%` counterfactual faithfulness**.

---

## 6. Final Epoch 6 Postmortem (Closed)

1. **Two-Stage Warm-Start Solved Bridge Cold-Start:** In Arm C-v1 (`0.6B`), the `463.9M` core moved before the zero-initialized bridge opened (`|γ|=0.0142`), tying Arm A. Warm-starting Arm C-v2 from Arm B's trained bridge (`|γ|≈0.12–0.14`) unlocked large, **scaling** Engram gains:
   - **`Qwen3-0.6B` (`308.3M` core + `5.3M` bridge):** `-0.1080` nats `val_ce` (`3.494 → 3.386`), `+11.4pp` `SQuAD v2` F1 (`112.0%` of base), `96.7%` CF faithfulness.
   - **`Qwen3-1.7B` (`880.9M` core + `8.4–10.5M` bridge):** **`-0.182` nats `val_ce`** (`3.554 → 3.372`, `+68%` larger fluency gain), **`+17.7–18.1pp` `SQuAD v2` F1** (`129.6–130.3%` of base, `0.66` vs `0.40` EM), and **`100.0%` CF faithfulness** (`30/30`).
2. **`Qwen4-35B-A3B` (`Q5_0`, `14.1 GB`) Beat `Qwen3.8-Flash-Next` (`IQ4_NL`, `27 GB`):** Despite less than half the RAM, `Qwen4-35B-A3B` produced a **`4.3×` stronger pure-bridge Arm B drop** (`-0.068` vs `-0.016` nats, `probe_mean=0.9000`), matched `val_ce` (`3.3719`), and led on `SQuAD v2` F1 (`0.7788`) and surface-perturbed `formal_logic` (`0.7500` vs `0.5833`).
3. **Eval Bugfix (`_is_echo`):** Fixed `_is_echo` in `eval_english.py` (`min_words=10`) after discovering concise 6-word extracted answers on `syntax_semantics` were falsely flagged as prompt echoes.
4. **Next Phase (Epoch 7):** Adapt the winning `Qwen3-1.7B + Qwen4-35B-A3B Q5_0 Engram` core to the full `pyrenoia` tool/`pyrenoia-DSL`/RAG protocol (`data/sft/train.jsonl`) and audit on `eval_dsl.py`, `eval_gate2.py`, `eval_ood.py`, and the live `209k` Simple Wikipedia harness (`eval_real_research.py`).
