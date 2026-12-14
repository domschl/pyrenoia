# From-Scratch Consumer-GPU Research Archive (`2025–2026`, Plans `001–003`)

This directory preserves the complete first phase of `pyrenoia` (originally `coregrad`), which investigated how far a **100% from-scratch cognitive core** could go on a single consumer GPU (`1×` RTX 4070 Ti, `12 GB` VRAM, ~1-week training runs).

## Honest Post-Mortem

**The goal of achieving a usable, non-confabulating open-domain cognitive core from scratch within these hardware boundaries ultimately failed.**

While our `33M–201M` Outer-GRU architectures (`PyrenoiaLM` / `PyrenoiaByteLM`) mastered symbolic tool syntax (`100.0%` across `842` calls in Stage 3.3), `pyrenoia-DSL` (`100.0%` at `65M`), hybrid local retrieval (`95.0%` `R@3`), and zero-hallucination citation (`100.0%` valid Wiki citations, `0` hallucinations), **even our `201M` (`13.5B`-token) model still confabulated basic conceptual explanations and dropped 1-hop facts** when reading or answering in free prose.

The root cause is the **pretraining-token / world-model wall**: `~10B–15B` tokens on `1×` `12 GB` GPU is `150×–2,500×` fewer tokens than modern compact open-weights models (`0.5B–3B`) trained on `2T–36T` tokens. Consequently, `pyrenoia` pivoted to fine-tuning compact open-weights bases while retaining the project's verified DSL, hybrid RAG, verifier-gated data, RLVR, and locked audit stack.

## Archived Plans

| Document | Scope & Outcome |
| --- | --- |
| [`001_plan.md`](001_plan.md) | Phases `0–5.4`: `12M–75M` BPE & tokenizer-free UTF-8 byte-level `PyrenoiaByteLM` + Entropy-Adaptive H-Net + `pyrenoia-DSL` + `9` languages / `6` scripts (`100%` Gate 2, `95.6%` DSL). |
| [`002_plan.md`](002_plan.md) | `65M` `4+[4×3]+4` Outer-GRU English BPE (`9.5B` tok, `0.7753` BPB, `100.0%` `160/160` DSL, `95.0%` live Wiki `R@3`, `100%` abstention) + Stage 2.5 `v3_semantic` SFT isolation (`0% → 75%` Wiki multihop+`calc`). |
| [`003_plan.md`](003_plan.md) | `201M` `4+[4×2]+8` Outer-GRU + `MTP(2)` + `EmbeddingGemma 2` (`256d`) latent alignment (`13.5B` tok, `0.8135` 5-domain BPB, `100.0%` valid tool syntax, `100.0%` valid Wiki cites, `95.0%` `R@3`, `62.5%` multihop+`calc` & word math) — confirmed the single-GPU from-scratch world-model ceiling. |
| [`dismissed_004_plan.md`](dismissed_004_plan.md) | Dismissed ontology-grounded micro-world draft, superseded by the pivot to open-weights fine-tuning (`../001_finetune_plan.md`). |

For the full empirical record, ablations, and benchmark tables, see [`docs/EXPERIMENTS.md`](../../docs/EXPERIMENTS.md).
