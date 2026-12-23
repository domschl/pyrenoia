#!/usr/bin/env python3
"""Train an Epoch 3 compact dense GQA student with WSD plateau/cooldown and optional distillation."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from pyrenoia.config import load_yaml
from pyrenoia.model import StudentConfig
from pyrenoia.train import DistillConfig, TrainConfig, WSDConfig, train_student


def _config_from_yaml(path: Path) -> TrainConfig:
    raw = load_yaml(path)
    model_cfg = StudentConfig.from_dict(raw.get("model") or {})
    wsd_cfg = WSDConfig.from_dict(raw.get("wsd") or {})
    distill_cfg = DistillConfig.from_dict(raw.get("distill") or {})
    train_raw = raw.get("train") or {}
    return TrainConfig(
        model=model_cfg,
        wsd=wsd_cfg,
        distill=distill_cfg,
        shard_root=str(train_raw.get("shard_root", "data/shards")),
        domain_weights={k: float(v) for k, v in (raw.get("domain_weights") or {"edu-en": 1.0}).items()},
        out_dir=str(train_raw.get("out_dir", "runs/student_smoke")),
        tokenizer=str(train_raw.get("tokenizer", "data/tokenizer/tokenizer.json")),
        seq_len=int(train_raw.get("seq_len", 2048)),
        micro_batch_size=int(train_raw.get("micro_batch_size", 4)),
        grad_accum_steps=int(train_raw.get("grad_accum_steps", 4)),
        weight_decay=float(train_raw.get("weight_decay", 0.05)),
        grad_clip=float(train_raw.get("grad_clip", 1.0)),
        seed=int(train_raw.get("seed", 42)),
        compile_model=bool(train_raw.get("compile_model", False)),
        resume_from=train_raw.get("resume_from"),
        eval_every=int(train_raw.get("eval_every", 250)),
        eval_batches=int(train_raw.get("eval_batches", 16)),
        save_every=int(train_raw.get("save_every", 500)),
        log_every=int(train_raw.get("log_every", 10)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML training config path.")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--phase", choices=["plateau", "cooldown"], default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--cooldown-steps", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--teacher-model", type=str, default=None)
    parser.add_argument("--distill-alpha", type=float, default=None)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = _config_from_yaml(args.config)
    wsd = cfg.wsd
    if args.phase is not None:
        wsd = replace(wsd, phase=args.phase)
    if args.total_steps is not None:
        wsd = replace(wsd, total_steps=args.total_steps)
    if args.cooldown_steps is not None:
        wsd = replace(wsd, cooldown_steps=args.cooldown_steps)

    distill = cfg.distill
    if args.teacher_model is not None:
        distill = replace(distill, teacher_model=args.teacher_model)
    if args.distill_alpha is not None:
        distill = replace(distill, alpha=args.distill_alpha)

    cfg = replace(
        cfg,
        wsd=wsd,
        distill=distill,
        out_dir=args.out_dir or cfg.out_dir,
        resume_from=args.resume_from or cfg.resume_from,
        micro_batch_size=args.micro_batch_size or cfg.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps or cfg.grad_accum_steps,
        compile_model=cfg.compile_model or args.compile,
    )

    device = torch.device(args.device) if args.device else None
    summary = train_student(cfg, device=device)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
