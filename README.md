<p align="center">
  <img src="docs/assets/pyrenoia_banner.jpg" alt="pyrenoia — reasoning kernel" width="100%"/>
</p>

# pyrenoia

> **`pyrenoia`** *(Greek **πυρήν** [pyren] "stone, pit, kernel" + **διάνοια** [dianoia] "discursive reasoning" — literally **"reasoning kernel"**)*
>
> A compact, verifiable **cognitive core** fine-tuned from open-weights LLMs (`0.5B–4B`) on a single consumer GPU (`1×` RTX 4070 Ti, `12 GB` VRAM) for symbolic offloading, grounded local RAG, and calibrated abstention.

`pyrenoia` adapts compact, pretrained open-weights models—already endowed with broad language fluency and everyday world knowledge—into disciplined, locally runnable reasoning kernels. Instead of memorizing facts in weights, `pyrenoia` specializes the core around four pillars:

1. **Symbolic & Formal Offloading (`pyrenoia-DSL`):** Offload arithmetic, unit/rate equations, `let`-bindings, `|>` pipelines, SymPy algebra/calculus, and deterministic `prove(...)` deduction to a verified sandbox (`src/pyrenoia/tools/dsl.py`).
2. **Grounded Local RAG:** Hybrid `google/embeddinggemma-2` (`256d` MRL) + script-aware SQLite FTS5 BM25 retrieval over local Markdown libraries or `209k` Simple Wikipedia leads, enforcing strict `<|cite|>doc_id<|/cite|>` attribution (`0` hallucinated citations) and calibrated abstention when evidence is missing.
3. **Verifier-Gated SFT + On-Policy RLVR (GRPO):** Rapid LoRA / QLoRA / full-FT adaptation and verifiable reward optimization (process tool-routing + exact outcome + symmetric abstention) on a single `12 GB` GPU in hours rather than weeks.
4. **Locked Audit Harness:** Reproducible end-to-end verification across live Wikipedia research (`eval_real_research.py`), unseen-vocabulary `pyrenoia-DSL` (`eval_dsl.py`), Gate 2 retrieval/calc/abstention (`eval_gate2.py`), and OOD SQuAD v2 + GSM8K (`eval_ood.py`).

## Active Roadmap
- **[Plan 001 — Open-Weights Cognitive Core (`plan/001_finetune_plan.md`)](plan/001_finetune_plan.md):**
  - **Stage 1 (Done):** Unified HF/PEFT adapter + 11-model zero-shot sweep + 7-model LoRA bake-off; locked **`Qwen/Qwen3-4B-Instruct-2507`** (`100%` Gate 2 / DSL / Live Wiki, `90%` SQuAD EM, `80%` GSM8K).
  - **Stage 2 / 2.6 (Done):** Leak-free calibrated multi-turn, `<|notes|>` compaction & `smol-smoltalk` SFT on `Qwen/Qwen3-4B-Instruct-2507` (`100%` tool syntax & `0` hallucinated cites across 580 tasks; `100%` `pyrenoia-DSL`, `88%` SQuAD EM + `78%` SQuAD Unans, `70%` GSM8K, `100%` Chat/Compaction/Wiki Abstain, `87.5%` Wiki 2-hop+`calc`).
  - **Stage 3 (Done — Diagnostic):** On-policy verifiable GRPO (`Stages 3a–3d`, dual-adapter KL + interleaved SFT replay) exposed and led to fixing the `doc_id` prefix shortcut (`sqa_`/`squ_`) resolved in Stage 2.6.
  - **Stage 4 (Done):** Exact `dequant-nf4` QLoRA merge + `GGUF` (`Q6_K` / `Q4_K_M` / `Q8_0`) export + `LlamaServerAdapter` wired into `pyrenoia chat`; verified **`Q6_K`** at **`4.70 GiB` co-resident VRAM** (`115 tok/s` decode, `100%` tool syntax, `100%` `pyrenoia-DSL`, `99–100%` Gate 2, `86%/70%` SQuAD v2, `62%` GSM8K, `100%` Compaction/Chat, `0` hallucinated cites across 580 tasks) and **`Q4_K_M`** at **`4.05 GiB`** (`142 tok/s`, `74%` GSM8K, `0` hallucinations).

## Quickstart

```bash
# 1. Provision environment (Python 3.13/3.14 + PyTorch CUDA + Rich TUI)
uv sync --extra dev --extra retrieval

# 2. Configure local dataset cache (gitignored)
cp configs/sources.example.yaml configs/sources.local.yaml
# Edit configs/sources.local.yaml or export PYRENOIA_HF_CACHE=/path/to/hf-cache

# 3. Verify repo hygiene, lint, and unit tests
uv run python scripts/check_hygiene.py
uv run ruff check src scripts tests
uv run pytest

# 4. Index & query your own Markdown library with the Rich TUI research client
#    (auto-loads local v1.0.0 Q6_K GGUF via llama-server, or pass --checkpoint <file.gguf | http://127.0.0.1:8080 | hf-dir>)
uv run pyrenoia index ./my_markdown_docs --use-embeddinggemma2
uv run pyrenoia chat --index data/index/my_markdown_docs
# Or try the built-in 9-language demo library immediately:
uv run pyrenoia chat --demo --ask "When was Voyager 1 launched?" --show-sources

# 5. Run the locked evaluation suite on a checkpoint
TRITON_DEFAULT_FP_FUSION=1 uv run python scripts/eval_real_research.py --checkpoint <path>
TRITON_DEFAULT_FP_FUSION=1 uv run python scripts/eval_dsl.py --checkpoint <path>
TRITON_DEFAULT_FP_FUSION=1 uv run python scripts/eval_gate2.py --checkpoint <path>
TRITON_DEFAULT_FP_FUSION=1 uv run python scripts/eval_ood.py --checkpoint <path>
```

## Documentation
- **[Epoch 1 & Epoch 2 Project History](docs/EPOCH_HISTORY.md):** Complete narrative connecting Epoch 1 (from-scratch `12M–201M` research) and Epoch 2 (open-weights fine-tuning + harness co-design).
- **[`pyrenoia-DSL` Language Reference](docs/DSL_REFERENCE.md):** Complete syntax, `let` bindings, `|>` pipelines, bounded recursion, SymPy symbolic bridge, `prove(...)` logic engine, and sandbox limits.
- **[Local Research Guide](docs/LOCAL_RESEARCH_GUIDE.md):** Indexing and querying local Markdown libraries with hybrid `EmbeddingGemma 2` + BM25.
- **[Datasets & Licenses](docs/DATASETS.md):** Open-licensed dataset manifests and verification rules.
- **[Prior Research & References](docs/REFERENCES.md):** Bibliography linking papers directly to code modules.

## Project History (From-Scratch Research Archive)
Earlier phases of `pyrenoia` (originally developed as `coregrad`) explored training compact `33M–201M` `Outer-GRU` and UTF-8 byte-level `H-Net` models **100% from scratch** on `1×` RTX 4070 Ti (`12 GB` VRAM). While that track proved the `pyrenoia-DSL` (`100%`), hybrid `R@3` (`95%`), and zero-hallucination citation stack (`100%`), it hit the open-domain world-model ceiling (`13.5B` tokens vs. `2T–36T` tokens in modern pretrained bases), motivating our pivot to open-weights fine-tuning. See the **[From-Scratch Archive (`001–003`)](plan/archive_from_scratch/README.md)** and **[Research Experiments Monograph](docs/EXPERIMENTS.md)** for the complete historical record.

## Authors & AI Collaboration
- **Project Concept & Direction:** `domschl`
- **Architecture, Implementation & Planning:** Antigravity (Gemini, Google DeepMind) in collaboration with `domschl`

## License
`pyrenoia` source code, configs, documentation, and trained open-data artifacts are released under the **[MIT License](LICENSE)**. Upstream public datasets and base model weights retain their respective open licenses.
