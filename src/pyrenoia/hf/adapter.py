"""Hugging Face / PEFT model adapter for pyrenoia's cognitive-core harness."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)


@dataclass(frozen=True)
class HFGenerationResult:
    """Result of one assistant generation turn."""

    text: str
    token_ids: list[int]
    prompt_tokens: int
    generated_tokens: int
    stopped_on: str | None = None


class _StopOnSubstrings(StoppingCriteria):
    """Stop generation as soon as newly generated text contains any target substring."""

    def __init__(self, tokenizer: Any, prompt_len: int, stop_strings: tuple[str, ...]) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.stop_strings = tuple(s for s in stop_strings if s)
        self.matched: str | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        if not self.stop_strings or input_ids.shape[1] <= self.prompt_len:
            return False
        # Decode only the generated tail (bounded to last 64 tokens for speed)
        tail_ids = input_ids[0, max(self.prompt_len, input_ids.shape[1] - 64) :].tolist()
        tail_text = self.tokenizer.decode(tail_ids, skip_special_tokens=False)
        for s in self.stop_strings:
            if s in tail_text:
                self.matched = s
                return True
        return False


def _is_multimodal_config(cfg: Any) -> bool:
    archs = getattr(cfg, "architectures", None) or []
    if any(str(a).endswith("ForConditionalGeneration") for a in archs):
        return True
    model_type = str(getattr(cfg, "model_type", "")).lower()
    return model_type in {"qwen3_5", "gemma4", "mistral3"}


def _freeze_non_text_towers(model: torch.nn.Module) -> None:
    """Freeze vision/audio/projector modules so text-only LoRA/eval never touches them."""
    non_text_prefixes = ("vision", "visual", "audio", "multi_modal_projector", "mm_projector")
    for name, param in model.named_parameters():
        parts = name.lower().split(".")
        if any(p.startswith(non_text_prefixes) for p in parts):
            param.requires_grad_(False)


def strip_non_text_towers(model: torch.nn.Module) -> int:
    """Remove unused vision/audio/projector submodules to reclaim VRAM in text-only mode."""
    removed = 0
    containers = [model]
    inner = getattr(model, "model", None)
    if isinstance(inner, torch.nn.Module):
        containers.append(inner)
    attr_names = (
        "visual",
        "vision_tower",
        "vision_model",
        "audio_tower",
        "audio_model",
        "multi_modal_projector",
        "mm_projector",
        "embed_vision",
        "embed_audio",
    )
    for container in containers:
        for attr in attr_names:
            if hasattr(container, attr) and getattr(container, attr) is not None:
                delattr(container, attr)
                removed += 1
    return removed


def offload_per_layer_embeddings(model: torch.nn.Module, target_device: torch.device) -> int:
    """Move frozen Gemma-4 Per-Layer Embeddings (PLE) to CPU to save ~4.7 GB VRAM."""
    moved = 0
    for name, mod in model.named_modules():
        if name.endswith("embed_tokens_per_layer"):
            mod.requires_grad_(False)
            mod.to("cpu")
            orig_forward = mod.forward

            def _cpu_ple_forward(
                input_ids: torch.Tensor,
                *,
                _orig: Any = orig_forward,
                _dev: torch.device = target_device,
            ) -> torch.Tensor:
                with torch.no_grad():
                    return _orig(input_ids.to("cpu")).to(_dev, non_blocking=True)

            mod.forward = _cpu_ple_forward  # type: ignore[method-assign]
            moved += 1
    return moved


def _load_tokenizer(model_id_or_path: str) -> Any:
    try:
        tok = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=False)
    except (OSError, ValueError, KeyError, TypeError):
        proc = AutoProcessor.from_pretrained(model_id_or_path, trust_remote_code=False)
        tok = getattr(proc, "tokenizer", proc)
    if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
        tok.pad_token_id = tok.eos_token_id
    return tok


class HFModelAdapter:
    """Unified generation & chat-template wrapper for Hugging Face / PEFT models."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        *,
        model_name: str,
        device: torch.device,
        max_seq_len: int = 4096,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.device = device
        self.max_seq_len = max_seq_len

    def eval(self) -> HFModelAdapter:
        self.model.eval()
        return self

    def train(self, mode: bool = True) -> HFModelAdapter:
        self.model.train(mode)
        return self

    def num_parameters(self, only_trainable: bool = False) -> int:
        if only_trainable:
            return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.model.parameters())

    def render_messages(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool = True,
    ) -> str:
        """Render chat messages using the model's native chat template (zero vocab surgery)."""
        if getattr(self.tokenizer, "chat_template", None):
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=add_generation_prompt,
                    )
                )
            except (ValueError, TypeError, RuntimeError):
                # Some templates disallow multiple system messages or specific roles; merge system if needed
                merged = _normalize_messages_for_template(messages)
                return str(
                    self.tokenizer.apply_chat_template(
                        merged,
                        tokenize=False,
                        add_generation_prompt=add_generation_prompt,
                    )
                )
        lines = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
        if add_generation_prompt:
            lines.append("Assistant:")
        return "\n".join(lines)

    @torch.no_grad()
    def generate_turn(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 40,
        stop_strings: tuple[str, ...] = ("<|/call|>",),
    ) -> HFGenerationResult:
        """Generate one assistant turn, stopping cleanly on EOS or any stop string."""
        self.model.eval()
        prompt_text = self.render_messages(messages, add_generation_prompt=True)
        enc = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=max(256, self.max_seq_len - max_new_tokens),
        )
        model_device = _infer_model_device(self.model, self.device)
        input_ids = enc["input_ids"].to(model_device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(model_device)

        prompt_len = int(input_ids.shape[1])
        stopper = _StopOnSubstrings(self.tokenizer, prompt_len, stop_strings)
        criteria = StoppingCriteriaList([stopper]) if stop_strings else None

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if attention_mask is not None:
            gen_kwargs["attention_mask"] = attention_mask
        if criteria is not None:
            gen_kwargs["stopping_criteria"] = criteria
        if temperature <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            if top_k > 0:
                gen_kwargs["top_k"] = top_k

        out_ids = self.model.generate(**gen_kwargs)
        gen_token_ids = out_ids[0, prompt_len:].tolist()
        text = self.tokenizer.decode(gen_token_ids, skip_special_tokens=True)

        stopped_on: str | None = None
        if stopper.matched is not None and stopper.matched in text:
            idx = text.find(stopper.matched)
            text = text[: idx + len(stopper.matched)]
            stopped_on = stopper.matched
        else:
            # Also check raw decode in case special-token stripping altered anything
            raw_text = self.tokenizer.decode(gen_token_ids, skip_special_tokens=False)
            for s in stop_strings:
                if s and s in raw_text:
                    idx = raw_text.find(s)
                    text = raw_text[: idx + len(s)]
                    stopped_on = s
                    break

        return HFGenerationResult(
            text=text.strip(),
            token_ids=gen_token_ids,
            prompt_tokens=prompt_len,
            generated_tokens=len(gen_token_ids),
            stopped_on=stopped_on,
        )


def _normalize_messages_for_template(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Collapse consecutive or secondary system messages into user turns if a template rejects them."""
    out: list[dict[str, str]] = []
    for idx, msg in enumerate(messages):
        role = msg["role"]
        if role == "system" and idx > 0:
            role = "user"
        if out and out[-1]["role"] == role:
            out[-1] = {"role": role, "content": out[-1]["content"] + "\n" + msg["content"]}
        else:
            out.append({"role": role, "content": msg["content"]})
    return out


def _infer_model_device(model: torch.nn.Module, fallback: torch.device) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return fallback


def load_hf_model_and_adapter(
    model_id_or_path: str | Path,
    *,
    adapter_path: str | Path | None = None,
    device: torch.device | None = None,
    load_in_4bit: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    max_seq_len: int = 4096,
) -> HFModelAdapter:
    """Load an open-weights HF model (pure-text or multimodal-native) + optional PEFT LoRA adapter."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_str = str(model_id_or_path)
    resolved_adapter: str | None = str(adapter_path) if adapter_path is not None else None

    # Auto-detect standalone PEFT adapter directory passed as primary path
    adapter_cfg_file = Path(model_str) / "adapter_config.json"
    if resolved_adapter is None and adapter_cfg_file.is_file():
        adapter_cfg = json.loads(adapter_cfg_file.read_text(encoding="utf-8"))
        base_id = adapter_cfg.get("base_model_name_or_path")
        if not base_id:
            raise ValueError(f"Adapter config {adapter_cfg_file} is missing base_model_name_or_path.")
        resolved_adapter = model_str
        model_str = str(base_id)

    cfg = AutoConfig.from_pretrained(model_str, trust_remote_code=False)
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": False,
        "dtype": dtype,
    }
    if load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        load_kwargs["device_map"] = "auto"

    if _is_multimodal_config(cfg):
        model = AutoModelForImageTextToText.from_pretrained(model_str, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_str, **load_kwargs)

    if not load_in_4bit:
        model = model.to(dev)

    _freeze_non_text_towers(model)
    tokenizer = _load_tokenizer(resolved_adapter or model_str)

    if resolved_adapter is not None:
        from peft import PeftModel

        strip_non_text_towers(model)
        if load_in_4bit and dev.type == "cuda":
            offload_per_layer_embeddings(model, dev)
        model = PeftModel.from_pretrained(model, resolved_adapter)
        if not load_in_4bit:
            model = model.to(dev)

    model.eval()
    return HFModelAdapter(
        model,
        tokenizer,
        model_name=Path(model_str).name if Path(model_str).exists() else model_str,
        device=dev,
        max_seq_len=max_seq_len,
    )


def apply_text_lora(
    adapter: HFModelAdapter,
    *,
    r: int = 32,
    alpha: int = 64,
    dropout: float = 0.05,
) -> HFModelAdapter:
    """Attach a text-backbone LoRA adapter (supports standard attention and hybrid DeltaNet models)."""
    from peft import LoraConfig, get_peft_model

    non_text_tokens = ("vision", "visual", "audio", "multi_modal_projector", "mm_projector", "lm_head", "embed")
    target_names: set[str] = set()
    for name, mod in adapter.model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            low = name.lower()
            if any(tok in low for tok in non_text_tokens):
                continue
            leaf = name.rsplit(".", 1)[-1]
            target_names.add(leaf)

    if not target_names:
        target_names = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}

    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=sorted(target_names),
    )
    adapter.model = get_peft_model(adapter.model, lora_cfg)
    return adapter
