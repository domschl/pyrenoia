<p align="center">
  <img src="docs/assets/pyrenoia_banner.jpg" alt="pyrenoia — reasoning kernel" width="100%"/>
</p>

# pyrenoia

> **`pyrenoia`** *(Greek **πυρήν** [pyren] "stone, pit, kernel" + **διάνοια** [dianoia] "discursive reasoning" — literally **"reasoning kernel"**)*
>
> A compact, verifiable **cognitive core** fine-tuned from open-weights LLMs (`Qwen/Qwen3-4B-Instruct-2507`) on a single consumer GPU (`1×` `12 GB` VRAM) for symbolic offloading, grounded local RAG, multi-turn research, and zero-hallucination abstention.

`pyrenoia` specializes a compact `4B` open-weights model around four pillars instead of trying to memorize facts in weights:

1. **Symbolic & Formal Offloading (`pyrenoia-DSL`):** Offload arithmetic, unit/rate equations, `let`-bindings, `|>` pipelines, SymPy algebra/calculus, and deterministic `prove(...)` deduction to a sandboxed interpreter ([`src/pyrenoia/tools/dsl.py`](src/pyrenoia/tools/dsl.py)).
2. **Grounded Local RAG & Multi-Turn Client:** Hybrid `google/embeddinggemma-2` (`256d` MRL) + script-aware SQLite FTS5 BM25 retrieval over local Markdown libraries or `209k` Simple Wikipedia leads, stateful multi-turn refinement, `<|notes|>` context compaction, `--thorough` multi-avenue retry, layered `pyrenoia.toml` configuration, and external `llama-server` support — with **`0` hallucinated citations** across `680` locked tasks.
3. **Single-GPU QLoRA SFT, GRPO & Exact `dequant-nf4` GGUF Export:** Reproducible end-to-end training (`7.48 GiB` peak VRAM on `1×` RTX 4070 Ti), optional on-policy dual-adapter KL-regularized GRPO ([`src/pyrenoia/hf/grpo.py`](src/pyrenoia/hf/grpo.py)), and exact `dequant_NF4(W_0) + B@A` export to `Q6_K` (`3.08 GiB` disk / `4.70 GiB` co-resident VRAM / `115 tok/s`).
4. **Locked `680`-Task Audit Harness:** Reproducible end-to-end verification across Gate 2 (`220`), `pyrenoia-DSL` (`160`), OOD `SQuAD v2` + `GSM8K` (`150`), live `209k` Simple Wikipedia research (`40`), `<|notes|>` compaction (`6`), and Plan 002 client robustness (`24` multi-turn refinement + `60` paraphrase + `16` abstention traps).

## Active Plans & Release Highlights

- **[Plan 002 — Focused Fine-Tuning Core, Documentation & Research Client v2 (`plan/002_focus_and_client_plan.md`)](plan/002_focus_and_client_plan.md)** *(Current — `v1.1.0`)*:
  - Streamlined repository to the clean minimal surface required to reproduce fine-tuning, evaluation, GGUF export, and the research client.
  - Upgraded `pyrenoia chat` with `pyrenoia.toml` layered config, external `llama-server` auth/health/`cache_prompt`, stateful multi-turn history + history-aware `<|notes|>` compaction, document-diversity ranking, and `--thorough` mode.
  - Calibrated `v1.1.0` (`Q6_K`, `4.70 GiB` co-resident VRAM, `114.7 tok/s`): **`100.0%`** tool syntax, **`0`** hallucinated citations across `680` tasks, **`100%`** Gate 2 (`220/220`), **`98.1%`** `pyrenoia-DSL`, **`64.0%`** OOD `GSM8K`, **`100%`** Chat & `<|notes|>` Compaction, and **`87.5%`** multi-turn follow-up accuracy (`anaphora: 40% → 100%`).
- **[Plan 001 — Open-Weights Cognitive Core (`plan/001_finetune_plan.md`)](plan/001_finetune_plan.md)** *(Completed — `v1.0.0`)*:
  - 11-model zero-shot / 7-model LoRA bake-off locking `Qwen/Qwen3-4B-Instruct-2507`, leak-free SFT calibration, diagnostic dual-adapter GRPO, and exact `dequant-nf4` GGUF export.

## Quickstart

```bash
# 1. Provision environment (Python 3.13/3.14 + PyTorch + Rich TUI + EmbeddingGemma 2)
uv sync --extra dev --extra retrieval

# 2. Try the built-in 9-language demo library immediately
#    (auto-discovers runs/release_v1_1_0/...q6_k.gguf, or pass --checkpoint <file.gguf | http://127.0.0.1:8080>)
uv run pyrenoia chat --demo
uv run pyrenoia chat --demo --ask "When was Voyager 1 launched?" --show-sources

# 3. Index & research your own Markdown notes
uv run pyrenoia index ./my_markdown_docs --use-embeddinggemma2
uv run pyrenoia chat --index data/index/my_markdown_docs

# 4. Optional: save defaults in ./pyrenoia.toml (or ~/.config/pyrenoia/config.toml)
cp configs/client.example.toml pyrenoia.toml

# 5. Verify repo hygiene, lint, and unit tests
uv run python scripts/check_hygiene.py
uv run ruff check src scripts tests
uv run pytest
```

### Reproducing Fine-Tuning & Export (`1×` `12 GB` GPU)

```bash
cp configs/sources.example.yaml configs/sources.local.yaml   # set hf_cache_dir or PYRENOIA_HF_CACHE
uv run python scripts/sync_datasets.py                       # download open-licensed datasets
uv run python scripts/build_wiki_kb.py --use-embeddinggemma2 # build 209k Simple Wiki hybrid KB
uv run python scripts/prepare_sft.py                         # build 21,821-row leak-free SFT + locked evals
uv run python scripts/train_sft.py --max-steps 1360          # 4-bit QLoRA SFT (~7.5 GiB peak VRAM)
uv run --extra export python scripts/export_gguf.py \
  --adapter runs/qwen3_4b_sft --out-dir runs/release_v1_1_0 \
  --stem pyrenoia-qwen3-4b-v1.1.0                            # exact dequant-nf4 merge -> Q8_0 / Q6_K / Q4_K_M
uv run python scripts/eval_release.py                        # 680-task locked audit + VRAM/tok/s report
```

## Documentation

- **[Fine-Tuning Study Guide](docs/STUDY_GUIDE.md):** End-to-end engineering walkthrough covering zero-vocab-surgery tool protocols, shortcut hygiene (`doc_id` leaks & `history_assistant` `-100` masking), `<|notes|>` compaction, QLoRA SFT + dual-adapter GRPO, and the exact `dequant-nf4` GGUF merge.
- **[Research Client & Deployment Guide](docs/CLIENT_GUIDE.md):** Installing, indexing local Markdown libraries, complete `pyrenoia.toml` & environment-variable reference, multi-turn slash commands, external `llama-server` setup (`systemd --user`, Bearer auth, CPU tuning), and VRAM troubleshooting.
- **[`pyrenoia-DSL` Language Reference](docs/DSL_REFERENCE.md):** Complete syntax, `let` bindings, `|>` pipelines, bounded recursion, SymPy symbolic bridge, `prove(...)` logic engine, and sandbox limits.
- **[Datasets & Licenses](docs/DATASETS.md):** Open-licensed Hugging Face manifests, procedural generators, and verification rules.
- **[Prior Research & References](docs/REFERENCES.md):** Bibliography linking papers directly to active `src/pyrenoia/` modules.

## Historical Archive (`v1.0.0`)

Earlier Epoch 1 phases of `pyrenoia` (originally developed as `coregrad`) explored training compact `33M–201M` `Outer-GRU` and UTF-8 byte-level `H-Net` models **100% from scratch** on a single `12 GB` GPU before pivoting to open-weights fine-tuning. The complete historical codebase, experiments monograph, and from-scratch plans are permanently archived in GitHub release **[`v1.0.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.0.0)**.

## Authors & AI Collaboration

- **Project Concept & Direction:** `domschl`
- **Architecture, Implementation & Planning:** Antigravity (Gemini, Google DeepMind) in collaboration with `domschl`

## License

`pyrenoia` source code, configs, documentation, and trained open-data artifacts are released under the **[MIT License](LICENSE)**. Upstream public datasets and base model weights retain their respective open licenses.
