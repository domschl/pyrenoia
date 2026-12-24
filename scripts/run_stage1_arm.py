#!/usr/bin/env python3
"""Orchestrate a full Stage 1 Go/No-Go arm: WSD plateau rounds -> cooldown -> locked holdout evals."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

from pyrenoia.config import load_yaml
from pyrenoia.curriculum import (
    COGNITIVE_AXES,
    combine_two_stage_scores,
    compute_adaptive_weights,
    evaluate_diagnostic_probes,
    generate_diagnostic_probes,
)
from pyrenoia.model import StudentConfig, StudentModelAdapter, StudentTransformer
from pyrenoia.train import DistillConfig, PackedShardDataset, TrainConfig, WSDConfig, train_student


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


@torch.no_grad()
def _eval_per_axis_val_loss(
    model: StudentTransformer,
    shard_root: str | Path,
    *,
    vocab_size: int,
    seq_len: int,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    seed: int = 777,
) -> dict[str, float]:
    """Evaluate per-axis validation cross-entropy loss (fast continuous early-stage sensor)."""
    model.eval()
    use_bf16 = device.type == "cuda"
    rng = np.random.default_rng(seed)
    root = Path(shard_root)
    losses: dict[str, float] = {}
    for axis in COGNITIVE_AXES:
        axis_dir = root / axis
        if not axis_dir.is_dir():
            continue
        try:
            ds = PackedShardDataset(axis_dir, split="val", vocab_size=vocab_size)
        except FileNotFoundError:
            continue
        total = 0.0
        for _ in range(eval_batches):
            batch = ds.sample_sequences(batch_size, seq_len, rng)[:, :seq_len].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(batch, labels=batch, return_logits=False)
            assert loss is not None
            total += float(loss.item())
        losses[axis] = total / float(max(1, eval_batches))
    return losses


def _run_sensor(
    ckpt_path: Path,
    tokenizer_ref: str,
    *,
    n_per_axis: int,
    seed: int,
    device: torch.device,
    two_stage: bool = False,
    shard_root: str | Path | None = None,
    vocab_size: int = 16384,
    seq_len: int = 2048,
    batch_size: int = 4,
    eval_batches: int = 8,
) -> tuple[dict[str, Any], dict[str, float] | None]:
    """Load checkpoint once and run diagnostic probes + optional per-axis val_loss sensor."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = StudentConfig.from_dict(ckpt["model_config"])
    model = StudentTransformer(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    axis_val_losses: dict[str, float] | None = None
    if two_stage and shard_root is not None:
        axis_val_losses = _eval_per_axis_val_loss(
            model,
            shard_root,
            vocab_size=vocab_size,
            seq_len=seq_len,
            batch_size=batch_size,
            eval_batches=eval_batches,
            device=device,
            seed=seed,
        )

    tok = _load_tokenizer(tokenizer_ref)
    adapter = StudentModelAdapter(model, tok, model_name=ckpt_path.name, device=device)
    probes = generate_diagnostic_probes(n_per_axis=n_per_axis, seed=seed)
    probe_report = evaluate_diagnostic_probes(adapter, probes, max_new_tokens=96)
    return probe_report, axis_val_losses


def _run_probes(
    ckpt_path: Path,
    tokenizer_ref: str,
    *,
    n_per_axis: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    probe_report, _ = _run_sensor(
        ckpt_path, tokenizer_ref, n_per_axis=n_per_axis, seed=seed, device=device, two_stage=False
    )
    return probe_report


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
    parser.add_argument("--two-stage-sensor", action="store_true", help="Blend early val_loss/progress with late probes.")
    parser.add_argument("--max-axis-weight", type=float, default=None, help="Optional upper cap per cognitive axis (defaults to 0.20 with --two-stage-sensor).")
    parser.add_argument("--sensor-val-batches", type=int, default=8)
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
    prev_axis_val_losses: dict[str, float] | None = None
    effective_max_weight = (
        args.max_axis_weight
        if args.max_axis_weight is not None
        else (0.20 if args.two_stage_sensor else None)
    )
    train_wall_s = 0.0
    sensor_wall_s = 0.0
    eval_wall_s = 0.0
    t_wall_start = time.perf_counter()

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
            seed=base_cfg.seed + r * 1009,
        )
        t_tr = time.perf_counter()
        metrics = train_student(round_cfg, device=device)
        train_wall_s += time.perf_counter() - t_tr
        resume_ckpt = str(round_dir / "latest.pt")
        log_entry: dict[str, Any] = {"round": r + 1, "weights": current_weights, "metrics": metrics}

        if r < n_rounds - 1:
            t_sn = time.perf_counter()
            probe_report, axis_val_losses = _run_sensor(
                Path(resume_ckpt),
                base_cfg.tokenizer,
                n_per_axis=args.probe_n_per_axis,
                seed=1000 + (r + 1) * 100,
                device=device,
                two_stage=args.two_stage_sensor,
                shard_root=base_cfg.shard_root,
                vocab_size=base_cfg.model.vocab_size,
                seq_len=base_cfg.seq_len,
                batch_size=base_cfg.micro_batch_size,
                eval_batches=args.sensor_val_batches,
            )
            dt_sn = time.perf_counter() - t_sn
            sensor_wall_s += dt_sn
            (round_dir / "diagnostic_probes.json").write_text(
                json.dumps(probe_report, indent=2), encoding="utf-8"
            )
            effective_scores, gamma = combine_two_stage_scores(
                probe_report["axis_scores"],
                axis_val_losses if args.two_stage_sensor else None,
                prev_axis_val_losses=prev_axis_val_losses if args.two_stage_sensor else None,
            )
            if axis_val_losses is not None:
                prev_axis_val_losses = dict(axis_val_losses)
            log_entry["probe_axis_scores"] = probe_report["axis_scores"]
            log_entry["probe_mean"] = probe_report["mean_score"]
            log_entry["sensor_gamma"] = gamma
            log_entry["sensor_s"] = round(dt_sn, 2)
            if axis_val_losses is not None:
                log_entry["axis_val_losses"] = {k: round(v, 4) for k, v in axis_val_losses.items()}
                log_entry["effective_scores"] = {k: round(v, 4) for k, v in effective_scores.items()}

            anchor_domains = {k: v for k, v in current_weights.items() if k not in COGNITIVE_AXES}
            anchor_sum = min(0.95, max(0.0, sum(anchor_domains.values())))
            prev_axes = {k: v for k, v in current_weights.items() if k in COGNITIVE_AXES} or None
            new_axes = compute_adaptive_weights(
                effective_scores,
                prev_weights=prev_axes,
                replay_ratio=args.replay_ratio,
                max_weight=effective_max_weight,
            )
            axis_scale = 1.0 - anchor_sum
            current_weights = {
                **anchor_domains,
                **{k: v * axis_scale for k, v in new_axes.items()},
            }
            print(
                f"[round {r + 1}] probe mean={probe_report['mean_score']:.3f} | "
                f"gamma={gamma:.2f} | sensor={dt_sn:.1f}s",
                flush=True,
            )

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
        seed=base_cfg.seed + 9999,
    )
    t_cd = time.perf_counter()
    cool_metrics = train_student(cool_cfg, device=device)
    train_wall_s += time.perf_counter() - t_cd
    final_ckpt = cool_dir / "latest.pt"

    summary: dict[str, Any] = {
        "config": str(args.config),
        "adaptive_rounds": n_rounds,
        "two_stage_sensor": args.two_stage_sensor,
        "replay_ratio": args.replay_ratio,
        "rounds": round_logs,
        "cooldown_metrics": cool_metrics,
        "final_checkpoint": str(final_ckpt),
    }

    if not args.skip_holdout_evals:
        t_ev = time.perf_counter()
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
        eval_wall_s += time.perf_counter() - t_ev

    total_wall_s = time.perf_counter() - t_wall_start
    summary["timing"] = {
        "train_wall_s": round(train_wall_s, 2),
        "sensor_wall_s": round(sensor_wall_s, 2),
        "eval_wall_s": round(eval_wall_s, 2),
        "total_train_plus_sensor_s": round(train_wall_s + sensor_wall_s, 2),
        "total_wall_s": round(total_wall_s, 2),
    }

    summary_path = out_root / "arm_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote arm summary -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
