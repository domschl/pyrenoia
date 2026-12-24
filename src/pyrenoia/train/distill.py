"""Online sparse top-k KL logit distillation from a frozen teacher model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class DistillConfig:
    """Configuration for online sparse top-k KL logit distillation."""

    teacher_model: str | None = None
    offline_cache: bool = False
    alpha: float = 0.5
    temperature: float = 2.0
    top_k: int = 32
    dtype: str = "bfloat16"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DistillConfig:
        valid_fields = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in data.items() if k in valid_fields})


def _resolve_dtype(name: str) -> torch.dtype:
    low = name.lower()
    if low in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if low in {"fp16", "float16"}:
        return torch.float16
    if low in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name!r}")


class OnlineLogitDistiller:
    """Computes memory-efficient top-k sparse KL divergence against a frozen teacher."""

    def __init__(
        self,
        cfg: DistillConfig,
        *,
        device: torch.device,
        teacher: nn.Module | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = _resolve_dtype(cfg.dtype)

        if teacher is not None:
            self.teacher = teacher.to(device=device, dtype=self.dtype)
        elif cfg.teacher_model:
            from transformers import AutoModelForCausalLM

            self.teacher = AutoModelForCausalLM.from_pretrained(
                cfg.teacher_model,
                dtype=self.dtype,
                trust_remote_code=False,
            ).to(device)
        else:
            raise ValueError("OnlineLogitDistiller requires either teacher_model or an injected teacher")

        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad_(False)

    def _teacher_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.teacher(input_ids=input_ids, use_cache=False)
        if hasattr(out, "logits"):
            return out.logits
        if isinstance(out, tuple):
            return out[0]
        return out

    def compute_kl_loss(
        self,
        input_ids: torch.Tensor,
        student_logits: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute shifted top-k KL(p_teacher || p_student) * T^2 without full-vocab fp32 copies.

        Args:
            input_ids: Full token batch (B, T). Teacher runs on input_ids[:, :-1].
            student_logits: Student logits for full sequence (B, T, V). Uses [:, :-1, :].
            labels: Optional labels (B, T) with -100 ignored at shifted positions labels[:, 1:].
        """
        t_temp = float(self.cfg.temperature)
        shift_input = input_ids[:, :-1]
        shift_student = student_logits[:, :-1, :]
        vocab_size = shift_student.size(-1)
        k = min(int(self.cfg.top_k), vocab_size)

        with torch.no_grad():
            t_logits = self._teacher_logits(shift_input)
            if t_logits.size(-1) != vocab_size:
                raise ValueError(
                    f"Teacher vocab size ({t_logits.size(-1)}) != student vocab size ({vocab_size})"
                )
            top_vals, top_idx = torch.topk(t_logits / t_temp, k=k, dim=-1)
            p_t = F.softmax(top_vals.float(), dim=-1)

        s_top = torch.gather(shift_student / t_temp, dim=-1, index=top_idx)
        log_p_s = F.log_softmax(s_top.float(), dim=-1)
        # KL(p_t || p_s) per token over top-k support
        kl_per_tok = torch.sum(p_t * (torch.log(p_t.clamp_min(1e-12)) - log_p_s), dim=-1)

        if labels is not None:
            mask = (labels[:, 1:] != -100).to(kl_per_tok.dtype)
            denom = mask.sum().clamp_min(1.0)
            kl_mean = (kl_per_tok * mask).sum() / denom
        else:
            kl_mean = kl_per_tok.mean()

        return kl_mean * (t_temp * t_temp)


def compute_offline_topk_kl(
    student_logits: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_val: torch.Tensor,
    *,
    temperature: float = 2.0,
    labels: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute shifted top-k KL(p_teacher || p_student) * T^2 from pre-cached teacher logits."""
    t_temp = float(temperature)
    shift_student = student_logits[:, :-1, :]
    p_t = F.softmax(topk_val.float() / t_temp, dim=-1)
    s_top = torch.gather(shift_student / t_temp, dim=-1, index=topk_idx)
    log_p_s = F.log_softmax(s_top.float(), dim=-1)
    kl_per_tok = torch.sum(p_t * (torch.log(p_t.clamp_min(1e-12)) - log_p_s), dim=-1)

    if labels is not None:
        mask = (labels[:, 1:] != -100).to(kl_per_tok.dtype)
        denom = mask.sum().clamp_min(1.0)
        kl_mean = (kl_per_tok * mask).sum() / denom
    else:
        kl_mean = kl_per_tok.mean()

    return kl_mean * (t_temp * t_temp)
