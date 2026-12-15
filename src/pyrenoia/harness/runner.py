"""Unified research harness rollout loop for both HF/PEFT and legacy coregrad checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from pyrenoia.harness.compaction import compact_messages_with_agent, estimate_message_tokens
from pyrenoia.harness.sources import LocalRetrieverSource, SourceRegistry
from pyrenoia.hf.adapter import HFModelAdapter, load_hf_model_and_adapter
from pyrenoia.hf.llama_server import LlamaServerAdapter, is_gguf_or_server_target
from pyrenoia.model import PyrenoiaByteLM, PyrenoiaLM, load_checkpoint_model_and_tokenizer
from pyrenoia.tools import (
    DEFAULT_SYSTEM_PROMPT,
    ToolExecutor,
    extract_citations,
    extract_tool_calls,
    strip_think_blocks,
)
from pyrenoia.tools.protocol import CALL_END, CALL_START, RESULT_END, RESULT_START
from pyrenoia.tools.rollout import RolloutTrace, run_agent_rollout

_ONE_SHOT_ADDENDUM = (
    "\n\nFormat example:\n"
    "User: What is 12 * 15?\n"
    "Assistant: <|think|>Compute 12 * 15 via calc.<|/think|><|call|>calc(expr=\"12 * 15\")<|/call|>\n"
    "User: <|result|>180<|/result|>\n"
    "Assistant: 180"
)


def is_legacy_checkpoint_path(target: str | Path) -> bool:
    p = Path(target)
    return p.is_file() and p.suffix == ".pt"


def load_any_model(
    model_or_checkpoint: str | Path,
    *,
    device: torch.device | None = None,
    tokenizer_path: Path | None = None,
    adapter_path: str | Path | None = None,
    load_in_4bit: bool = False,
    max_seq_len: int = 4096,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load a legacy .pt checkpoint, local GGUF / llama-server target, or HF / PEFT model."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if is_legacy_checkpoint_path(model_or_checkpoint):
        model, tokenizer, meta = load_checkpoint_model_and_tokenizer(
            Path(model_or_checkpoint),
            dev,
            tokenizer_path=tokenizer_path,
        )
        model.eval()
        return model, tokenizer, meta

    if is_gguf_or_server_target(model_or_checkpoint):
        adapter = LlamaServerAdapter(
            model_or_checkpoint,
            max_seq_len=max_seq_len,
            n_gpu_layers=99 if dev.type == "cuda" else 0,
        )
        meta = {
            "backend": "llama_server",
            "model_name": adapter.model_name,
            "params": adapter.num_parameters(),
            "base_url": adapter.base_url,
        }
        return adapter, None, meta

    adapter = load_hf_model_and_adapter(
        model_or_checkpoint,
        adapter_path=adapter_path,
        device=dev,
        load_in_4bit=load_in_4bit,
        max_seq_len=max_seq_len,
    )
    meta = {
        "backend": "hf",
        "model_name": adapter.model_name,
        "params": adapter.num_parameters(),
    }
    return adapter, adapter.tokenizer, meta


def run_harness_rollout(
    model_or_adapter: PyrenoiaLM | PyrenoiaByteLM | HFModelAdapter | LlamaServerAdapter,
    tokenizer: Any,
    question: str,
    executor: ToolExecutor | None,
    device: torch.device,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    source_registry: SourceRegistry | None = None,
    max_tool_turns: int = 4,
    max_new_tokens_per_turn: int = 200,
    temperature: float = 0.0,
    top_k: int = 40,
    compact_threshold_tokens: int | None = None,
    one_shot_example: bool = False,
) -> RolloutTrace:
    """Execute a multi-turn tool-using rollout in the unified research harness."""
    effective_executor = executor
    if effective_executor is None and source_registry is not None:
        effective_executor = ToolExecutor(source_registry)
    elif (
        effective_executor is not None
        and source_registry is not None
        and effective_executor.retriever is not None
        and not source_registry.source_names
    ):
        source_registry.register(LocalRetrieverSource(effective_executor.retriever))
        effective_executor = ToolExecutor(source_registry)

    if not isinstance(model_or_adapter, (HFModelAdapter, LlamaServerAdapter)):
        return run_agent_rollout(
            model_or_adapter,
            tokenizer,
            question,
            effective_executor,
            device,
            system_prompt=system_prompt,
            max_tool_turns=max_tool_turns,
            max_new_tokens_per_turn=max_new_tokens_per_turn,
            temperature=temperature,
            top_k=top_k,
        )

    sys_text = system_prompt + (_ONE_SHOT_ADDENDUM if one_shot_example else "")
    messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": question},
    ]
    transcript_parts: list[str] = [f"System: {sys_text}", f"User: {question}"]
    raw_calls: list[str] = []
    valid_calls = 0
    retrieved_docs: set[str] = set()
    last_assistant_text = ""

    for _ in range(max_tool_turns + 1):
        gen = model_or_adapter.generate_turn(
            messages,
            max_new_tokens=max_new_tokens_per_turn,
            temperature=temperature,
            top_k=top_k,
            stop_strings=(CALL_END,),
        )
        last_assistant_text = gen.text
        messages.append({"role": "assistant", "content": gen.text})
        transcript_parts.append(f"Assistant: {gen.text}")

        calls = extract_tool_calls(gen.text)
        if not calls or effective_executor is None:
            break

        call_str = calls[-1]
        raw_calls.append(call_str)
        exec_res = effective_executor.execute_raw(call_str)
        if exec_res.ok:
            valid_calls += 1
            retrieved_docs.update(exec_res.retrieved_doc_ids)

        res_block = f"{RESULT_START}{exec_res.output}{RESULT_END}"
        messages.append({"role": "user", "content": res_block})
        transcript_parts.append(f"Result: {res_block}")

        if (
            compact_threshold_tokens is not None
            and estimate_message_tokens(messages, tokenizer) >= compact_threshold_tokens
        ):
            messages, notes_block = compact_messages_with_agent(
                model_or_adapter,
                messages,
                temperature=temperature,
            )
            transcript_parts.append(f"Compaction: {notes_block}")

    final_clean = strip_think_blocks(last_assistant_text)
    for tok in (CALL_START, CALL_END):
        final_clean = final_clean.replace(tok, "")
    final_clean = final_clean.strip()
    cited = extract_citations(last_assistant_text)

    rendered = "\n".join(transcript_parts)
    return RolloutTrace(
        question=question,
        full_ids=[],
        assistant_mask=[],
        rendered_text=rendered,
        final_answer=final_clean,
        tool_calls_raw=raw_calls,
        tool_calls_valid=valid_calls,
        tool_calls_total=len(raw_calls),
        retrieved_doc_ids=retrieved_docs,
        cited_doc_ids=cited,
    )
