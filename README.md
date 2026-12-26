<p align="center">
  <img src="docs/assets/pyrenoia_banner.jpg" alt="pyrenoia — reasoning kernel" width="100%"/>
</p>

# pyrenoia

> **`pyrenoia`** *(Greek **πυρήν** [pyren] "stone, pit, kernel" + **διάνοια** [dianoia] "discursive reasoning" — literally **"reasoning kernel"**)*
>
> **Epoch 3:** Training a minimal **cognitive core** (`50M–150M` parameters) **from scratch** on a single consumer GPU (`1×` `12 GB` VRAM) using **mixed-provenance data** (programmatic + seeded `llama.cpp` synthetic + vetted human anchor), an **adaptive weakness-driven curriculum on a WSD plateau**, and **teacher logit distillation**.

Instead of trying to memorize encyclopedias in tiny weights, Epoch 3 targets pure cognitive operations over provided context — **reading comprehension, multi-hop synthesis, coreference, formal logic, symbolic offloading, `<|notes|>` compaction, and calibrated abstention** — built on four pillars:

1. **Symbolic & Formal Offloading (`pyrenoia-DSL`):** Offload arithmetic, unit/rate equations, `let`-bindings, `|>` pipelines, SymPy algebra/calculus, and deterministic `prove(...)` deduction to a sandboxed interpreter ([`src/pyrenoia/tools/dsl.py`](src/pyrenoia/tools/dsl.py)).
2. **Grounded Local RAG Harness:** Hybrid `google/embeddinggemma-2` (`256d` MRL) + script-aware SQLite FTS5 BM25 retrieval ([`src/pyrenoia/tools/retriever.py`](src/pyrenoia/tools/retriever.py)) and unified multi-turn rollout + `<|notes|>` compaction harness ([`src/pyrenoia/harness/`](src/pyrenoia/harness/)).
3. **Mixed-Provenance Synthetic & Distillation Engine:** Tier A CPU procedural generators ([`src/pyrenoia/synthetic/`](src/pyrenoia/synthetic/)), Tier B/C seeded `llama-server` teacher synthesis (`src/pyrenoia/hf/llama_server.py`), vetted human anchor data, and online KL logit distillation.
4. **Locked Audit Harness & Curriculum Firewall:** Strict separation between rotatable diagnostic probes (7 cognitive axes) and locked holdout evaluations (`eval_gate2.py`, `eval_dsl.py`, `eval_ood.py`, `eval_real_research.py`, `eval_client_robustness.py`).

## Active Plan & Epoch 3 Highlights

- **[Plan 002 — Epoch 4: Platonic Weight-Space Transplant & Healing (`plan/002_epoch4_platonic_transplant_plan.md`)](plan/002_epoch4_platonic_transplant_plan.md)** *(Active — Gate 1)*:
  - Importance-prunes `Qwen/Qwen3-0.6B` (`28L / d_ff=3072`) down to **`10L / d_ff=1536`** (`~110M` non-embedding / `~266M` total, tied embeddings intact) and heals it on `~150M` clean English prose tokens with `CE + top-32 KL + latent cosine alignment` from the unpruned teacher **before** adding any tools or DSL.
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

- **[Epoch 3 Plan (`plan/001_epoch3_synthetic_core_plan.md`)](plan/001_epoch3_synthetic_core_plan.md):** Architecture, data/distillation stack, adaptive curriculum protocol, and Stage 1 Go/No-Go gates.
- **[`pyrenoia-DSL` Language Reference](docs/DSL_REFERENCE.md):** Syntax, `let` bindings, `|>` pipelines, bounded recursion, SymPy symbolic bridge, `prove(...)` logic engine, and sandbox limits.
- **[Datasets & Licenses](docs/DATASETS.md):** Open-licensed Hugging Face manifests and procedural generators.
- **[Prior Research & References](docs/REFERENCES.md):** Bibliography linking papers to `src/pyrenoia/` modules.

## Historical Releases & Archives

Previous phases are preserved intact as tagged GitHub releases:

- **[`v1.1.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.1.0) — Epoch 2 (Fine-Tuned `Qwen3-4B` Cognitive Core & Research Client v2):** QLoRA SFT, dual-adapter KL-regularized GRPO, exact `dequant-nf4` GGUF export (`Q6_K`, `4.70 GiB` co-resident VRAM, `115 tok/s`, `0` hallucinated citations across `680` locked tasks), interactive `pyrenoia chat` TUI client, `docs/STUDY_GUIDE.md`, and `docs/CLIENT_GUIDE.md`.
- **[`v1.0.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.0.0) — Epoch 1 (Initial From-Scratch Research, `33M–201M`):** Static human-curated dataset pretraining (`Outer-GRU`, UTF-8 byte-level `H-Net`, `13.5B` tokens) and the full `docs/EXPERIMENTS.md` monograph.

## Authors & AI Collaboration

- **Project Concept & Direction:** `domschl`
- **Architecture, Implementation & Planning:** Antigravity (Gemini, Google DeepMind) in collaboration with `domschl`

## License

`pyrenoia` source code, configs, and documentation are released under the **[MIT License](LICENSE)**. Upstream public datasets and base model weights retain their respective open licenses.
