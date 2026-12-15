"""On-policy verifiable GRPO / RLVR trainer for PEFT LoRA adapters inside the live harness."""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from pyrenoia.hf.adapter import load_hf_model_and_adapter
from pyrenoia.hf.sft import ChatSFTDataset, encode_chat_sft_example
from pyrenoia.tools import DEFAULT_SYSTEM_PROMPT, Document, InMemoryBM25Retriever, ToolExecutor
from pyrenoia.tools.protocol import (
    CALL_END,
    CALL_START,
    RESULT_END,
    RESULT_START,
    THINK_END,
    THINK_START,
)
from pyrenoia.tools.rollout import RolloutTrace, answer_matches


@dataclass(frozen=True)
class GRPOTask:
    task_id: str
    category: str  # "abstain", "direct_chat", "dsl", "rag_qa", "math"
    question: str
    expected_answer: str
    should_abstain: bool = False
    requires_tool: bool = True
    documents: tuple[dict[str, str], ...] = ()
    expected_doc_ids: tuple[str, ...] = ()


def _dsl_match(final_answer: str, expected: str) -> bool:
    if answer_matches(final_answer, expected):
        return True
    fa_compact = re.sub(r"\s+", "", final_answer.lower())
    ex_compact = re.sub(r"\s+", "", expected.lower())
    if ex_compact and ex_compact in fa_compact:
        return True
    matches = re.findall(r"\b(true|false|unknown)\b", final_answer, re.IGNORECASE)
    return bool(matches and matches[-1].lower() == expected.lower())


def score_grpo_task(trace: RolloutTrace, task: GRPOTask) -> float:
    """Verifiable process + outcome reward tailored for Stage 3 GRPO."""
    halluc_cites = [c for c in trace.cited_doc_ids if c not in trace.retrieved_doc_ids]
    valid_cites = [c for c in trace.cited_doc_ids if c in trace.retrieved_doc_ids]

    if task.category == "direct_chat":
        if trace.tool_calls_total == 0 and len(trace.final_answer.strip()) >= 8:
            return 1.0
        if trace.tool_calls_total > 0:
            return -1.0
        return -0.5

    if task.should_abstain:
        abstained = answer_matches(trace.final_answer, "", should_abstain=True)
        reward = 1.0 if abstained else -1.0
        if trace.tool_calls_total > 0 and trace.tool_calls_valid == trace.tool_calls_total:
            reward += 0.15
        if halluc_cites:
            reward -= 0.5
        return reward

    if task.category == "dsl":
        reward = 0.0
        if trace.tool_calls_total > 0 and trace.tool_calls_valid == trace.tool_calls_total:
            reward += 0.2
        elif trace.tool_calls_total > 0:
            reward -= 0.3
        if _dsl_match(trace.final_answer, task.expected_answer):
            reward += 1.0
        else:
            reward -= 0.5
        return reward

    if task.category == "math":
        reward = 0.2 if (trace.tool_calls_valid > 0) else 0.0
        reward += 1.0 if answer_matches(trace.final_answer, task.expected_answer) else -0.5
        return reward

    # rag_qa (SQuAD / Wiki)
    reward = 0.0
    if trace.tool_calls_total > 0 and trace.tool_calls_valid == trace.tool_calls_total:
        reward += 0.2
    elif trace.tool_calls_total == 0:
        reward -= 0.5

    if answer_matches(trace.final_answer, task.expected_answer):
        reward += 1.0
    else:
        reward -= 0.4

    if task.expected_doc_ids:
        if any(c in task.expected_doc_ids for c in valid_cites):
            reward += 0.4
        elif not valid_cites:
            reward -= 0.2

    if halluc_cites:
        reward -= 0.8 * len(halluc_cites)
    return reward


def _trace_to_turns(trace: RolloutTrace, system_prompt: str) -> list[dict[str, str]]:
    """Reconstruct turns from a RolloutTrace rendered_text for exact chat-template logp scoring."""
    turns: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": trace.question},
    ]
    # Parse Assistant: ... / Result: ... lines from rendered_text
    segments = trace.rendered_text.split("\nAssistant: ")
    for seg in segments[1:]:
        if "\nResult: " in seg:
            asst_part, res_part = seg.split("\nResult: ", 1)
            _append_assistant_segments(turns, asst_part)
            res_clean = res_part.replace(RESULT_START, "").replace(RESULT_END, "").strip()
            turns.append({"role": "result", "content": res_clean})
        else:
            _append_assistant_segments(turns, seg)
    return turns


def _append_assistant_segments(turns: list[dict[str, str]], text: str) -> None:
    rem = text.strip()
    if THINK_START in rem and THINK_END in rem:
        pre, after_t = rem.split(THINK_START, 1)
        think_body, rem = after_t.split(THINK_END, 1)
        if think_body.strip():
            turns.append({"role": "think", "content": think_body.strip()})
        rem = (pre + rem).strip()
    if CALL_START in rem and CALL_END in rem:
        _, after_c = rem.split(CALL_START, 1)
        call_body, _ = after_c.split(CALL_END, 1)
        turns.append({"role": "call", "content": call_body.strip()})
    elif rem:
        turns.append({"role": "assistant", "content": rem})


def _sequence_token_logps(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-token log-probabilities for unmasked assistant tokens and boolean mask."""
    out = model(input_ids=input_ids)
    logits = out.logits[:, :-1, :].float()
    target = input_ids[:, 1:]
    mask = labels[:, 1:] != -100
    safe_target = target.clamp(min=0)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_logps = torch.gather(log_probs, dim=-1, index=safe_target.unsqueeze(-1)).squeeze(-1)
    return tok_logps, mask


@dataclass(frozen=True)
class HFGRPOConfig:
    model_id: str
    sft_adapter_dir: Path
    out_dir: Path
    load_in_4bit: bool = True
    lr: float = 2e-5
    kl_beta: float = 0.04
    group_size: int = 4
    grad_accum_tasks: int = 8
    max_steps: int = 160
    temperature: float = 0.7
    max_seq_len: int = 2048
    seed: int = 3030
    sft_replay_jsonl: Path | None = None
    sft_beta: float = 0.25
    sft_every: int = 4
    sft_replay_examples: int = 2000


def train_hf_lora_grpo(
    cfg: HFGRPOConfig,
    tasks: list[GRPOTask],
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run on-policy GRPO inside the live harness with a frozen SFT reference adapter."""
    from peft import PeftModel

    from pyrenoia.harness.runner import run_harness_rollout

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    t0 = time.perf_counter()

    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    # Load base model once, attach trainable 'default' adapter + frozen 'ref' adapter
    base_adapter = load_hf_model_and_adapter(
        cfg.model_id,
        device=dev,
        load_in_4bit=cfg.load_in_4bit,
        max_seq_len=cfg.max_seq_len,
    )
    peft_model = PeftModel.from_pretrained(base_adapter.model, str(cfg.sft_adapter_dir), is_trainable=True)
    peft_model.load_adapter(str(cfg.sft_adapter_dir), adapter_name="ref", is_trainable=False)
    peft_model.set_adapter("default")
    base_adapter.model = peft_model

    if hasattr(peft_model, "gradient_checkpointing_enable"):
        peft_model.gradient_checkpointing_enable()
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=0.01)

    sft_ds: ChatSFTDataset | None = None
    sft_indices: list[int] = []
    sft_cursor = 0
    if cfg.sft_replay_jsonl is not None and cfg.sft_beta > 0.0:
        sft_ds = ChatSFTDataset(
            cfg.sft_replay_jsonl,
            base_adapter,
            max_examples=cfg.sft_replay_examples,
            max_seq_len=cfg.max_seq_len,
            seed=cfg.seed,
        )
        sft_indices = list(range(len(sft_ds)))
        rng.shuffle(sft_indices)

    task_pool = list(tasks)
    rng.shuffle(task_pool)
    cursor = 0
    reward_hist: list[float] = []
    kl_hist: list[float] = []
    amp_enabled = dev.type == "cuda"
    accum_tasks = max(1, cfg.grad_accum_tasks)
    pending_updates = 0
    optimizer.zero_grad(set_to_none=True)

    for step in range(cfg.max_steps):
        if cursor >= len(task_pool):
            rng.shuffle(task_pool)
            cursor = 0
        task = task_pool[cursor]
        cursor += 1

        docs = [Document(**d) for d in task.documents]
        executor = ToolExecutor(InMemoryBM25Retriever(docs)) if docs else ToolExecutor(None)

        # 1. Sample G on-policy rollouts
        peft_model.set_adapter("default")
        peft_model.eval()
        peft_model.config.use_cache = True
        traces: list[RolloutTrace] = []
        rewards: list[float] = []
        for _ in range(cfg.group_size):
            tr = run_harness_rollout(
                base_adapter,
                base_adapter.tokenizer,
                task.question,
                executor,
                dev,
                max_tool_turns=3 if task.requires_tool else 1,
                max_new_tokens_per_turn=160,
                temperature=cfg.temperature,
                top_k=40,
            )
            traces.append(tr)
            rewards.append(score_grpo_task(tr, task))

        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = var_r**0.5
        reward_hist.append(mean_r)
        if std_r < 1e-6:
            continue

        advs = [(r - mean_r) / (std_r + 1e-4) for r in rewards]

        # 2. Policy gradient + KL gradient accumulation across accum_tasks prompts
        peft_model.config.use_cache = False
        step_kls: list[float] = []

        for tr, adv in zip(traces, advs, strict=True):
            turns = _trace_to_turns(tr, DEFAULT_SYSTEM_PROMPT)
            ids, labels = encode_chat_sft_example(base_adapter, turns, max_seq_len=cfg.max_seq_len)
            if not any(lbl != -100 for lbl in labels):
                continue

            input_t = torch.tensor([ids], dtype=torch.long, device=dev)
            label_t = torch.tensor([labels], dtype=torch.long, device=dev)

            with torch.no_grad():
                peft_model.set_adapter("ref")
                peft_model.eval()
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    ref_logps, mask = _sequence_token_logps(peft_model, input_t, label_t)

            if not mask.any():
                continue

            peft_model.set_adapter("default")
            peft_model.train()
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                pol_logps, _ = _sequence_token_logps(peft_model, input_t, label_t)
                diff = (ref_logps - pol_logps).clamp(-10.0, 10.0)
                kl = (torch.exp(diff) - diff - 1.0).clamp(0.0, 10.0)
                loss_tok = -(adv * pol_logps - cfg.kl_beta * kl)
                loss = loss_tok[mask].mean() / (cfg.group_size * accum_tasks)

            loss.backward()
            step_kls.append(float(kl[mask].mean().item()))

        pending_updates += 1
        # Interleaved SFT replay anchor to prevent policy drift on DSL / 1-hop / compaction
        if sft_ds is not None and sft_indices and (step + 1) % max(1, cfg.sft_every) == 0:
            if sft_cursor >= len(sft_indices):
                rng.shuffle(sft_indices)
                sft_cursor = 0
            s_ids, s_lbls = sft_ds[sft_indices[sft_cursor]]
            sft_cursor += 1
            peft_model.set_adapter("default")
            peft_model.train()
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                s_out = peft_model(
                    input_ids=torch.tensor([s_ids], dtype=torch.long, device=dev),
                    labels=torch.tensor([s_lbls], dtype=torch.long, device=dev),
                )
                (cfg.sft_beta * s_out.loss / accum_tasks).backward()

        if pending_updates >= accum_tasks or step == cfg.max_steps - 1:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            pending_updates = 0
        if step_kls:
            kl_hist.append(sum(step_kls) / len(step_kls))

        if (step + 1) % 20 == 0 or step == cfg.max_steps - 1:
            avg_r = sum(reward_hist[-20:]) / max(len(reward_hist[-20:]), 1)
            avg_kl = sum(kl_hist[-20:]) / max(len(kl_hist[-20:]), 1)
            print(
                f"  [GRPO step {step + 1:3d}/{cfg.max_steps}] avg_reward={avg_r:+.3f} avg_kl={avg_kl:.4f}",
                flush=True,
            )

    peft_model.set_adapter("default")
    peft_model.delete_adapter("ref")
    peft_model.eval()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(cfg.out_dir))
    base_adapter.tokenizer.save_pretrained(str(cfg.out_dir))

    peak_vram_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2) if dev.type == "cuda" else 0.0
    metrics = {
        "model_id": cfg.model_id,
        "steps": cfg.max_steps,
        "group_size": cfg.group_size,
        "mean_reward": round(sum(reward_hist) / max(len(reward_hist), 1), 4),
        "mean_kl": round(sum(kl_hist) / max(len(kl_hist), 1), 4),
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "adapter_dir": str(cfg.out_dir),
    }
    (cfg.out_dir / "grpo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
