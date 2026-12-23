"""Harness adapter wrapping StudentTransformer for run_harness_rollout()."""

from __future__ import annotations

from typing import Any

import torch

from pyrenoia.hf.adapter import HFGenerationResult
from pyrenoia.model.transformer import StudentTransformer


class StudentModelAdapter:
    """Adapter giving StudentTransformer the exact interface expected by run_harness_rollout."""

    def __init__(
        self,
        model: StudentTransformer,
        tokenizer: Any,
        *,
        model_name: str = "pyrenoia-student",
        device: torch.device | None = None,
        eos_token_id: int | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.device = device or next(model.parameters()).device
        self.max_seq_len = model.cfg.max_seq_len
        if eos_token_id is not None:
            self.eos_token_id: int | None = int(eos_token_id)
        else:
            tok_eos = getattr(tokenizer, "eos_token_id", None)
            self.eos_token_id = int(tok_eos) if tok_eos is not None else None

    def eval(self) -> StudentModelAdapter:
        self.model.eval()
        return self

    def train(self, mode: bool = True) -> StudentModelAdapter:
        self.model.train(mode)
        return self

    def num_parameters(self, only_trainable: bool = False) -> int:
        if only_trainable:
            return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return self.model.num_parameters(non_embedding=False)

    def render_messages(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool = True,
    ) -> str:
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
                pass
        lines = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
        if add_generation_prompt:
            lines.append("Assistant:")
        return "\n".join(lines)

    def _encode_ids(self, text: str) -> list[int]:
        enc = self.tokenizer.encode(text)
        # tokenizers.Tokenizer returns an Encoding object with .ids; HF tokenizers return list[int]
        if hasattr(enc, "ids"):
            return list(enc.ids)
        return list(enc)

    def _decode_ids(self, ids: list[int]) -> str:
        return str(self.tokenizer.decode(ids, skip_special_tokens=True))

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
        self.model.eval()
        prompt_text = self.render_messages(messages, add_generation_prompt=True)
        prompt_ids = self._encode_ids(prompt_text)
        max_prompt = max(1, self.max_seq_len - max_new_tokens)
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        out = inp
        gen_ids: list[int] = []
        stopped_on: str | None = None
        text = ""

        for _ in range(max_new_tokens):
            ctx = out[:, -self.max_seq_len :]
            logits, _ = self.model(ctx, return_logits=True)
            assert logits is not None
            next_logits = logits[:, -1, :]
            if temperature <= 0.0:
                next_id = int(torch.argmax(next_logits, dim=-1).item())
            else:
                scaled = next_logits.float() / temperature
                if 0 < top_k < scaled.size(-1):
                    vals, _ = torch.topk(scaled, k=top_k, dim=-1)
                    scaled = scaled.masked_fill(scaled < vals[:, -1:], float("-inf"))
                probs = torch.softmax(scaled, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())

            gen_ids.append(next_id)
            out = torch.cat(
                [out, torch.tensor([[next_id]], dtype=torch.long, device=self.device)],
                dim=1,
            )
            if self.eos_token_id is not None and next_id == self.eos_token_id:
                break
            if stop_strings:
                text = self._decode_ids(gen_ids)
                hit = next((s for s in stop_strings if s and s in text), None)
                if hit is not None:
                    text = text[: text.find(hit) + len(hit)]
                    stopped_on = hit
                    break

        if not text and gen_ids:
            text = self._decode_ids(gen_ids)

        return HFGenerationResult(
            text=text.strip(),
            token_ids=gen_ids,
            prompt_tokens=len(prompt_ids),
            generated_tokens=len(gen_ids),
            stopped_on=stopped_on,
        )
