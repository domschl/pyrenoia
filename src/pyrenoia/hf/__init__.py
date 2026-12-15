"""Hugging Face / PEFT adapter package for pyrenoia."""

from pyrenoia.hf.adapter import (
    HFGenerationResult,
    HFModelAdapter,
    apply_text_lora,
    load_hf_model_and_adapter,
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
    "HFGenerationResult",
    "HFLoRASFTConfig",
    "HFModelAdapter",
    "apply_text_lora",
    "encode_chat_sft_example",
    "load_hf_model_and_adapter",
    "train_hf_lora_sft",
    "turns_to_chat_messages",
]
