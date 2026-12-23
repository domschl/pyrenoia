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

## Active Plan

- **[Plan 001 — Epoch 3: From-Scratch Minimal Cognitive Core (`plan/001_epoch3_synthetic_core_plan.md`)](plan/001_epoch3_synthetic_core_plan.md)** *(Active)*:
  - Mixed-provenance 3-tier synthetic + distillation architecture.
  - WSD-plateau adaptive curriculum (`60%` cumulative replay + `40%` weakness-targeted generation).
  - **Stage 1 Go/No-Go Micro-Experiment** (`~50M` non-embedding params, `300M` tokens): Control vs. Mixed-Provenance Adaptive Synthetic vs. Online Logit Distillation.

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
