# Prior Research & Technical References

`pyrenoia` synthesizes proven ideas from open-weights LLM fine-tuning, tool-augmented reasoning, hybrid retrieval, and quantization into a compact, auditable codebase runnable on a single `12 GB` consumer GPU. Below is a reference map linking each paper directly to where it is implemented in [`src/pyrenoia/`](../src/pyrenoia/) and [`scripts/`](../scripts/).

*(For historical Epoch 1 from-scratch architecture references — `Outer-GRU`, `H-Net`, `Muon`, `WSD`, `MobileLLM`, and `FineWeb-2` scaling — see GitHub release [`v1.0.0`](https://github.com/domschl/pyrenoia/releases/tag/v1.0.0).)*

---

## 1. Cognitive Core Philosophy & Base Model

- **The "Cognitive Core" Thesis:** Karpathy, A. (2020–2025). [`micrograd`](https://github.com/karpathy/micrograd), [`nanoGPT`](https://github.com/karpathy/nanoGPT) — separating compact reasoning, language, and tool-orchestration machinery from world knowledge stored externally.
- **Qwen3:** Qwen Team (2025). *Qwen3 Technical Report* (`arXiv:2505.09388`). Base weights: `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0, `4.02B` params), wrapped in [`src/pyrenoia/hf/adapter.py`](../src/pyrenoia/hf/adapter.py) and [`src/pyrenoia/hf/llama_server.py`](../src/pyrenoia/hf/llama_server.py).

---

## 2. Parameter-Efficient Fine-Tuning & Quantization

- **LoRA (Low-Rank Adaptation):** Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022 (`arXiv:2106.09685`). Applied across `all-linear` projections (`r=32, alpha=64`) in `apply_text_lora()` ([`src/pyrenoia/hf/adapter.py`](../src/pyrenoia/hf/adapter.py)).
- **QLoRA & 4-Bit NF4 Double Quantization:** Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023 (`arXiv:2305.14314`). Used for `1×` `12 GB` GPU training (`7.48 GiB` peak VRAM) in [`src/pyrenoia/hf/sft.py`](../src/pyrenoia/hf/sft.py) and exact `dequant_NF4(W_0) + B@A` merging in [`scripts/export_gguf.py`](../scripts/export_gguf.py).
- **AdamW (Decoupled Weight Decay):** Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization.* ICLR 2019 (`arXiv:1711.05101`). Used in [`src/pyrenoia/hf/sft.py`](../src/pyrenoia/hf/sft.py) and [`src/pyrenoia/hf/grpo.py`](../src/pyrenoia/hf/grpo.py).
- **llama.cpp / GGUF K-Quants:** Gerganov, G., et al. (2023–2026). [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp). Powers `Q8_0` / `Q6_K` / `Q4_K_M` quantization (`scripts/export_gguf.py`) and local/external inference (`src/pyrenoia/hf/llama_server.py`).

---

## 3. Tool-Use, Symbolic Offloading & Verifiable RL

- **ReAct (Interleaved Reasoning & Tool Action):** Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023 (`arXiv:2210.03629`). Directly motivates the `<|think|>` → `<|call|>` → `<|result|>` loop in [`src/pyrenoia/tools/protocol.py`](../src/pyrenoia/tools/protocol.py) and [`src/pyrenoia/harness/runner.py`](../src/pyrenoia/harness/runner.py).
- **Toolformer:** Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Zettlemoyer, L., Cancedda, N., & Scialom, T. (2023). *Toolformer: Language Models Can Teach Themselves to Use Tools.* NeurIPS 2023 (`arXiv:2302.04761`). Motivates offloading arithmetic, symbolic algebra, and deduction to [`src/pyrenoia/tools/dsl.py`](../src/pyrenoia/tools/dsl.py).
- **GRPO / Reinforcement Learning with Verifiable Rewards (RLVR):**
  - Shao, Z., Wang, P., Zhu, Q., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (`arXiv:2402.03300`).
  - DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (`arXiv:2501.12948`).
  - Schulman, J. (2020). *Approximating KL Divergence* (`k3` unbiased non-negative estimator).
  - Implemented as dual-adapter KL-regularized GRPO with interleaved SFT replay in [`src/pyrenoia/hf/grpo.py`](../src/pyrenoia/hf/grpo.py) and [`scripts/train_grpo.py`](../scripts/train_grpo.py).

---

## 4. Working-Memory Context Compaction (`<|notes|>`)

- **MemGPT (OS-Style Working Memory Management):** Packer, C., Wooders, S., Lin, K., Fang, V., Patil, S. G., Stoica, I., & Gonzalez, J. E. (2023). *MemGPT: Towards LLMs as Operating Systems* (`arXiv:2310.08560`).
- **Chain of Agents:** Zhang, Y., Sun, R., Chen, Y., Pfister, T., Zhang, R., & Arik, S. Ö. (2024). *Chain of Agents: Large Language Models Collaborating on Long-Context Tasks* (`arXiv:2406.02818`).
- Implemented as history-aware mid-turn and between-turn `<|notes|>` compaction with citation auditing in [`src/pyrenoia/harness/compaction.py`](../src/pyrenoia/harness/compaction.py).

---

## 5. Hybrid Retrieval & Local Research (`src/pyrenoia/tools/retriever.py`)

- **Okapi BM25:** Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval, 3(4), 333–389. Implemented via script-aware SQLite FTS5 (`HybridMarkdownIndex`) and `InMemoryBM25Retriever`.
- **Reciprocal Rank Fusion (RRF):** Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR 2009. Fuses BM25 and dense vector rankings cleanly without score-scale calibration.
- **Matryoshka Representation Learning (MRL):** Kusupati, A., Bhatt, G., Rege, A., Wallingford, M., Sinha, A., Ramanujan, V., Howard-Snyder, W., Chen, K., Kakade, S., Jain, P., & Farhadi, A. (2022). *Matryoshka Representation Learning.* NeurIPS 2022 (`arXiv:2205.13147`). Truncates `768d` dense embeddings to `256d` for compact in-RAM retrieval.
- **EmbeddingGemma 2:** Google DeepMind (2026). *EmbeddingGemma 2: Unified and Efficient Multimodal Representations* (`arXiv:2610.37364`). Wrapped in `EmbeddingGemma2Embedder`.

---

## 6. Evaluation Benchmarks

- **SQuAD 2.0 (Extractive QA + Unanswerable Abstention):** Rajpurkar, P., Jia, R., & Liang, P. (2018). *Know What You Don't Know: Unanswerable Questions for SQuAD.* ACL 2018 (`arXiv:1806.03822`). Used in [`scripts/prepare_sft.py`](../scripts/prepare_sft.py) and [`scripts/eval_ood.py`](../scripts/eval_ood.py).
- **GSM8K:** Cobbe, K., Kosaraju, V., Bavarian, M., et al. (2021). *Training Verifiers to Solve Math Word Problems* (`arXiv:2110.14168`). Used in [`scripts/eval_ood.py`](../scripts/eval_ood.py).
- **SVAMP:** Patel, A., Bhattamishra, S., & Goyal, N. (2021). *Are NLP Models Really Able to Solve Simple Math Word Problems?* NAACL 2021 (`arXiv:2103.07191`). Used in [`src/pyrenoia/synthetic/calc_gen.py`](../src/pyrenoia/synthetic/calc_gen.py).
- **SmolTalk:** Ben Allal, L., Lozhkov, A., Bakouch, E., et al. (2025). *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model* (`arXiv:2502.02737`, `HuggingFaceTB/smol-smoltalk`). Anchors direct no-tool conversation in [`scripts/prepare_sft.py`](../scripts/prepare_sft.py).

---

## 7. Platonic Representations, Weight-Space Pruning & Latent Alignment

- **The Platonic Representation Hypothesis:** Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). *The Platonic Representation Hypothesis.* ICML 2024 (`arXiv:2405.07987`). Motivates viewing strong pretrained models as converging toward shared structural representations that can be compressed/projected rather than learned from zero.
- **Ingressing Minds:** Levin, M. (2026). *Ingressing Minds: Causal, Non-Physical Patterns In-Form Natural, Synthetic, and Hybrid Embodiments.* *Philosophies*, 11(5):161 ([`mdpi.com/2409-9287/11/5/161`](https://www.mdpi.com/2409-9287/11/5/161)). Philosophical inspiration for exploring minimal substrates capable of hosting deductive/causal patterns.
- **Platonic Reasoning:** Balestriero, R., & LeCun, Y. (2026). *Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data* ([`arXiv:2611.41696`](https://arxiv.org/abs/2611.41696)). Motivates separating shared latent structure from surface-level paired fine-tuning.
- **Minitron (Pruning & Distillation):** Muralidharan, S., Sreenivas, S. T., Joshi, R., et al. (2024). *Compact Language Models via Pruning and Knowledge Distillation.* NeurIPS 2024 (`arXiv:2407.14679`). Direct blueprint for Epoch 4's structured depth/MLP-width importance pruning followed by KL + hidden-state healing implemented in [`src/pyrenoia/transplant/`](../src/pyrenoia/transplant/).

---

## 8. Memorization vs. Reasoning Disentanglement & Conditional Memory

*Reading list curated from [@Arxiv_Daily](https://x.com/Arxiv_Daily/status/2136292404764569827).*

- **From Memorization to Reasoning (K-FAC Curvature Spectrum):** Merullo, J., Vatsavaya, S., Bushnaq, L., & Lewis, O. (2025). *From Memorization to Reasoning in the Spectrum of Loss Curvature.* Goodfire (`arXiv:2510.24256`). Primary method for Epoch 5 ([`plan/003_epoch5_spectral_reasoning_core_plan.md`](../plan/003_epoch5_spectral_reasoning_core_plan.md)): uses K-FAC curvature eigenbases of MLP weights to suppress memorization while preserving open-book reasoning.
- **Engram (Conditional Memory):** Dai, D., Zeng, W., Cheng, X., et al. (2026). *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models.* DeepSeek-AI & Peking University (`arXiv:2601.07372`). Inspiration for the planned Epoch 6 CPU-RAM hashed $N$-gram fluency graft.
- **Procedural Knowledge in Pretraining:** Ruis, L., et al. (2024). *Procedural Knowledge in Pretraining Drives Reasoning in Large Language Models.* ICLR 2025 (`arXiv:2411.12580`). Motivates calibrating K-FAC curvature on procedural reasoning + open-book QA rather than raw prose alone.
- **Mixture of Parrots:** Jelassi, S., et al. (2024). *Mixture of Parrots: Experts Improve Memorization More Than Reasoning.* ICLR 2025 (`arXiv:2410.19034`). Negative guardrail reinforcing offloading memorization to RAG rather than scaling MoE experts.
- **Hierarchical Memories:** Pouransari, H., Grangier, D., Thomas, C., Kirchhof, M., & Tuzel, O. (2025). *Pretraining with Hierarchical Memories: Separating Long-Tail and Common Knowledge.* Apple (`arXiv:2510.02375`). Architectural reference for dynamically fetched long-tail parametric memory blocks paired with a compact anchor model.
- **Memorization in Logical Reasoning:** Xie, C., et al. (2024). *On Memorization of Large Language Models in Logical Reasoning.* (`arXiv:2410.23123`). Evaluation guardrail motivating locked unseen holdouts and surface-perturbed logic checks.
