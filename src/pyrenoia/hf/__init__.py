"""Hugging Face & llama-server adapters for Epoch 3 teacher inference and distillation."""

from pyrenoia.hf.adapter import (
    HFGenerationResult,
    HFModelAdapter,
    apply_text_lora,
    load_hf_model_and_adapter,
)
from pyrenoia.hf.llama_server import (
    LlamaServerAdapter,
    is_gguf_or_server_target,
    resolve_llama_server_bin,
)

__all__ = [
    "HFGenerationResult",
    "HFModelAdapter",
    "LlamaServerAdapter",
    "apply_text_lora",
    "is_gguf_or_server_target",
    "load_hf_model_and_adapter",
    "resolve_llama_server_bin",
]
