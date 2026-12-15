"""Hugging Face / PEFT adapter package for pyrenoia."""

from pyrenoia.hf.adapter import (
    HFGenerationResult,
    HFModelAdapter,
    apply_text_lora,
    load_hf_model_and_adapter,
)
from pyrenoia.hf.grpo import (
    GRPOTask,
    HFGRPOConfig,
    score_grpo_task,
    train_hf_lora_grpo,
)
from pyrenoia.hf.llama_server import (
    LlamaServerAdapter,
    is_gguf_or_server_target,
)
from pyrenoia.hf.sft import (
    ChatSFTDataset,
    HFLoRASFTConfig,
    encode_chat_sft_example,
    train_hf_lora_sft,
    turns_to_chat_messages,
)

__all__ = [
    "ChatSFTDataset",
    "GRPOTask",
    "HFGRPOConfig",
    "HFGenerationResult",
    "HFLoRASFTConfig",
    "HFModelAdapter",
    "LlamaServerAdapter",
    "apply_text_lora",
    "encode_chat_sft_example",
    "is_gguf_or_server_target",
    "load_hf_model_and_adapter",
    "score_grpo_task",
    "train_hf_lora_grpo",
    "train_hf_lora_sft",
    "turns_to_chat_messages",
]
