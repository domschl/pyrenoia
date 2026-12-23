"""Warmup-Stable-Decay (WSD) learning-rate schedule for adaptive curriculum rounds."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class WSDConfig:
    """WSD schedule configuration.

    - phase="plateau": linear warmup to 1.0 over warmup_steps, then constant 1.0 across
      all adaptive curriculum rounds.
    - phase="cooldown": cosine decay from 1.0 down to min_lr_ratio over cooldown_steps,
      with step measured relative to cooldown start.
    """

    phase: Literal["plateau", "cooldown"] = "plateau"
    peak_lr: float = 6e-4
    min_lr_ratio: float = 0.05
    warmup_steps: int = 200
    total_steps: int = 1000
    cooldown_steps: int = 200

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WSDConfig:
        valid_fields = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in data.items() if k in valid_fields})


def wsd_lr_multiplier(step: int, cfg: WSDConfig) -> float:
    """Return LR multiplier in [min_lr_ratio, 1.0] for the given step (0-indexed)."""
    if cfg.phase == "plateau":
        if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
            return float(step + 1) / float(cfg.warmup_steps)
        return 1.0

    if cfg.phase == "cooldown":
        if cfg.cooldown_steps <= 0:
            return cfg.min_lr_ratio
        progress = min(1.0, max(0.0, float(step) / float(cfg.cooldown_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine

    raise ValueError(f"Unknown WSD phase: {cfg.phase!r}")


def get_wsd_lr(step: int, cfg: WSDConfig) -> float:
    return cfg.peak_lr * wsd_lr_multiplier(step, cfg)
