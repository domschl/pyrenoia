#!/usr/bin/env python3
"""Orchestrate a full Stage 1 Go/No-Go arm: WSD plateau rounds -> cooldown -> locked holdout evals."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from pyrenoia.config import load_yaml
from pyrenoia.curriculum import (
    COGNITIVE_AXES,
    compute_adaptive_weights,
    evaluate_diagnostic_probes,
    generate_diagnostic_probes,
)
from pyrenoia.model import StudentConfig, StudentModelAdapter, StudentTransformer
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
        out_dir=str(train_raw.get("out_dir", "runs/stage1_arm")),
        tokenizer=str(train_raw.get("tokenizer", "data/tokenizer/tokenizer.json")),
        seq_len=int(train_raw.get("seq_len", 2048)),
        micro_batch_size=int(train_raw.get("micro_batch_size", 4)),
        grad_accum_steps=int(train_raw.get("grad_accum_steps", 4)),
        weight_decay=float(train_raw.get("weight_decay", 0.05)),
        grad_clip=float(train_raw.get("grad_clip", 1.0)),
        seed=int(train_raw.get("seed", 42)),
        compile_model=bool(train_raw.get("compile_model", False)),
        resume_from=train_raw.get("resume_from"),
        eval_every=int(train_raw.get("eval_every", 500)),
        eval_batches=int(train_raw.get("eval_batches", 16)),
        save_every=int(train_raw.get("save_every", 1000)),
        log_every=int(train_raw.get("log_every", 25)),
    )


def _load_tokenizer(path_or_id: str) -> Any:
    p = Path(path_or_id)
    if p.is_file() and p.suffix == ".json":
        return Tokenizer.from_file(str(p))
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path_or_id, trust_remote_code=False)


def _run_probes(
    ckpt_path: Path,
    tokenizer_ref: str,
    *,
    n_per_axis: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = StudentConfig.from_dict(ckpt["model_config"])
    model = StudentTransformer(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    tok = _load_tokenizer(tokenizer_ref)
    adapter = StudentModelAdapter(model, tok, model_name=ckpt_path.name, device=device)
    probes = generate_diagnostic_probes(n_per_axis=n_per_axis, seed=seed)
    return evaluate_diagnostic_probes(adapter, probes, max_new_tokens=96)


def _run_subprocess_eval(cmd: list[str], out_file: Path) -> dict[str, Any]:
    print(f"[eval] Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        print(f"[eval] WARNING: command exited with rc={res.returncode}", flush=True)
        return {"error": f"rc={res.returncode}"}
    if out_file.is_file():
        return json.loads(out_file.read_text(encoding="utf-8"))
    return {"status": "ok"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adaptive-rounds", type=int, default=1)
    parser.add_argument("--replay-ratio", type=float, default=0.60)
    parser.add_argument("--probe-n-per-axis", type=int, default=12)
    parser.add_argument("--skip-holdout-evals", action="store_true")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    base_cfg = _config_from_yaml(args.config)
    if args.out_dir:
        base_cfg = replace(base_cfg, out_dir=args.out_dir)

    out_root = Path(base_cfg.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_rounds = max(1, int(args.adaptive_rounds))
    total_plateau_steps = base_cfg.wsd.total_steps
    steps_per_round = max(1, total_plateau_steps // n_rounds)
    current_weights = dict(base_cfg.domain_weights)
    resume_ckpt: str | None = base_cfg.resume_from
    round_logs: list[dict[str, Any]] = []

    for r in range(n_rounds):
        target_step = total_plateau_steps if r == n_rounds - 1 else (r + 1) * steps_per_round
        round_dir = out_root / f"plateau_r{r + 1}"
        print(f"=== Plateau Round {r + 1}/{n_rounds} (target_step={target_step}) ===", flush=True)
        print(f"Weights: {json.dumps({k: round(v, 4) for k, v in current_weights.items()})}", flush=True)

        round_cfg = replace(
            base_cfg,
            wsd=replace(base_cfg.wsd, phase="plateau", total_steps=target_step),
            domain_weights=current_weights,
            out_dir=str(round_dir),
            resume_from=resume_ckpt,
        )
        metrics = train_student(round_cfg, device=device)
        resume_ckpt = str(round_dir / "latest.pt")
        log_entry: dict[str, Any] = {"round": r + 1, "weights": current_weights, "metrics": metrics}

        if r < n_rounds - 1:
            probe_report = _run_probes(
                Path(resume_ckpt),
                base_cfg.tokenizer,
                n_per_axis=args.probe_n_per_axis,
                seed=1000 + (r + 1) * 100,
                device=device,
            )
            (round_dir / "diagnostic_probes.json").write_text(
                json.dumps(probe_report, indent=2), encoding="utf-8"
            )
            log_entry["probe_axis_scores"] = probe_report["axis_scores"]
            log_entry["probe_mean"] = probe_report["mean_score"]
            anchor_domains = {k: v for k, v in current_weights.items() if k not in COGNITIVE_AXES}
            anchor_sum = min(0.95, max(0.0, sum(anchor_domains.values())))
            prev_axes = {k: v for k, v in current_weights.items() if k in COGNITIVE_AXES} or None
            new_axes = compute_adaptive_weights(
                probe_report["axis_scores"],
                prev_weights=prev_axes,
                replay_ratio=args.replay_ratio,
            )
            axis_scale = 1.0 - anchor_sum
            current_weights = {
                **anchor_domains,
                **{k: v * axis_scale for k, v in new_axes.items()},
            }
            print(f"[round {r + 1}] probe mean={probe_report['mean_score']:.3f}", flush=True)

        round_logs.append(log_entry)

    # Branch into WSD cooldown
    cool_dir = out_root / "cooldown"
    print(f"=== WSD Cooldown ({base_cfg.wsd.cooldown_steps} steps) ===", flush=True)
    cool_cfg = replace(
        base_cfg,
        wsd=replace(base_cfg.wsd, phase="cooldown"),
        domain_weights=current_weights,
        out_dir=str(cool_dir),
        resume_from=resume_ckpt,
    )
    cool_metrics = train_student(cool_cfg, device=device)
    final_ckpt = cool_dir / "latest.pt"

    summary: dict[str, Any] = {
        "config": str(args.config),
        "adaptive_rounds": n_rounds,
        "rounds": round_logs,
        "cooldown_metrics": cool_metrics,
        "final_checkpoint": str(final_ckpt),
    }

    if not args.skip_holdout_evals:
        eval_dir = out_root / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        py = sys.executable

        # 1. Fresh unseen diagnostic probes (seed=9999)
        unseen_probes = _run_probes(
            final_ckpt,
            base_cfg.tokenizer,
            n_per_axis=args.probe_n_per_axis,
            seed=9999,
            device=device,
        )
        (eval_dir / "unseen_probes.json").write_text(json.dumps(unseen_probes, indent=2), encoding="utf-8")
        summary["unseen_probes"] = {
            "mean_score": unseen_probes["mean_score"],
            "axis_scores": unseen_probes["axis_scores"],
        }

        # 2. Locked unseen holdouts
        summary["eval_dsl"] = _run_subprocess_eval(
            [py, "scripts/eval_dsl.py", "--checkpoint", str(final_ckpt), "--out", str(eval_dir / "dsl.json")],
            eval_dir / "dsl.json",
        )
        summary["eval_gate2"] = _run_subprocess_eval(
            [py, "scripts/eval_gate2.py", "--checkpoint", str(final_ckpt), "--out", str(eval_dir / "gate2.json")],
            eval_dir / "gate2.json",
        )
        summary["eval_ood"] = _run_subprocess_eval(
            [py, "scripts/eval_ood.py", "--checkpoint", str(final_ckpt), "--out", str(eval_dir / "ood.json")],
            eval_dir / "ood.json",
        )

    summary_path = out_root / "arm_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote arm summary -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
