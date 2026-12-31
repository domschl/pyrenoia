"""Unified research harness rollout loop for HF/PEFT models and local GGUF / llama-server."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from pyrenoia.harness.compaction import compact_messages_with_agent, estimate_message_tokens
from pyrenoia.harness.sources import LocalRetrieverSource, SourceRegistry
from pyrenoia.hf.adapter import HFModelAdapter, load_hf_model_and_adapter
from pyrenoia.hf.llama_server import LlamaServerAdapter, is_gguf_or_server_target
from pyrenoia.tools import (
    DEFAULT_SYSTEM_PROMPT,
    ToolExecutor,
    extract_citations,
    extract_tool_calls,
    strip_think_blocks,
)
from pyrenoia.tools.protocol import CALL_END, CALL_START, RESULT_END, RESULT_START
from pyrenoia.tools.rollout import RolloutTrace, answer_matches

_ONE_SHOT_ADDENDUM = (
    "\n\nFormat example:\n"
    "User: What is 12 * 15?\n"
    "Assistant: <|think|>Compute 12 * 15 via calc.<|/think|><|call|>calc(expr=\"12 * 15\")<|/call|>\n"
    "User: <|result|>180<|/result|>\n"
    "Assistant: 180"
)

_THOROUGH_RETRY_NUDGE = (
    "Only one search phrasing was tried. Before concluding the information is absent, "
    "try a different angle: rephrase with synonyms or broader entity terms, check list_docs(filter=...), "
    "or read(doc_id, start=...) more of a promising document. "
    "If the documents still do not contain the answer, state that clearly without guessing."
)


def _load_student_pt(
    ckpt_path: Path,
    device: torch.device,
    *,
    tokenizer_override: str | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    from tokenizers import Tokenizer

    from pyrenoia.model import StudentConfig, StudentModelAdapter, StudentTransformer

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = StudentConfig.from_dict(ckpt["model_config"])
    model = StudentTransformer(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    tok_ref = tokenizer_override or str(ckpt.get("tokenizer", "data/tokenizer/tokenizer.json"))
    tok_path = Path(tok_ref)
    if tok_path.is_file() and tok_path.suffix == ".json":
        tokenizer: Any = Tokenizer.from_file(str(tok_path))
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tok_ref, trust_remote_code=False)

    adapter = StudentModelAdapter(model, tokenizer, model_name=ckpt_path.name, device=device)
    meta = {
        "backend": "student_pt",
        "model_name": ckpt_path.name,
        "params": model.num_parameters(non_embedding=False),
        "non_emb_params": model.num_parameters(non_embedding=True),
        "tokenizer": tok_ref,
    }
    return adapter, tokenizer, meta


def _load_engram_core(
    ckpt_dir: Path,
    device: torch.device,
    max_seq_len: int,
) -> tuple[HFModelAdapter, Any, dict[str, Any]]:
    import json

    from transformers import AutoTokenizer, Qwen3ForCausalLM

    from pyrenoia.config import load_local_paths
    from pyrenoia.transplant.engram import (
        EngramBridge,
        EngramGraftedQwen3,
        GGUFEngramTable,
        InMemoryEngramTable,
    )
    from pyrenoia.transplant.prune import count_qwen3_params
    from pyrenoia.transplant.spectral_compress import apply_low_rank_compression

    manifest = json.loads((ckpt_dir / "engram_core.json").read_text(encoding="utf-8"))
    base_model = str(manifest["base_model"])
    mlp_ratio = float(manifest.get("mlp_param_ratio", 0.50))
    raw_per_layer = manifest.get("per_layer_mlp_ratios")
    per_layer_ratios: dict[int, float] | list[float] | None = None
    if isinstance(raw_per_layer, list):
        per_layer_ratios = [float(x) for x in raw_per_layer]
    elif isinstance(raw_per_layer, dict):
        per_layer_ratios = {int(k): float(v) for k, v in raw_per_layer.items()}
    insert_layer = int(manifest.get("insert_layer", 1))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tok_src = str(ckpt_dir) if (ckpt_dir / "tokenizer.json").is_file() else base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=False)

    if (ckpt_dir / "config.json").is_file():
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(ckpt_dir)
        model = Qwen3ForCausalLM(cfg).to(dtype=dtype)
    else:
        model = Qwen3ForCausalLM.from_pretrained(base_model, torch_dtype=dtype)

    apply_low_rank_compression(
        model,
        mlp_param_ratio=mlp_ratio,
        per_layer_ratios=per_layer_ratios,
        method="plain_svd",
        device="cpu",
    )
    core_sd = torch.load(ckpt_dir / "core_state_dict.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(core_sd)
    model = model.to(device)
    model.eval()

    if manifest.get("in_memory_test"):
        engram_table: Any = InMemoryEngramTable(
            ngram_size=int(manifest.get("ngram_size", 3)),
            heads_per_ngram=int(manifest.get("heads_per_ngram", 2)),
            head_dim=int(manifest.get("head_dim", 8)),
            head_vocab_size=int(manifest.get("head_vocab_size", 64)),
        )
    else:
        relpath = manifest.get("engram_gguf_relpath")
        if relpath:
            gguf_dir = load_local_paths().gguf_dir
            if gguf_dir is None:
                raise ValueError("gguf_dir must be configured in configs/sources.local.yaml")
            engram_path = gguf_dir / relpath
        else:
            engram_path = Path(str(manifest["engram_gguf"])).expanduser()
        engram_table = GGUFEngramTable(engram_path, tokenizer)

    bridge = EngramBridge(
        engram_dim=engram_table.engram_dim,
        hidden_size=int(model.config.hidden_size),
        conv_kernel=int(manifest.get("conv_kernel", 4)),
    )
    bridge_sd = torch.load(
        ckpt_dir / "bridge_state_dict.pt", map_location="cpu", weights_only=True
    )
    bridge.load_state_dict(bridge_sd)
    bridge = bridge.to(device=device, dtype=dtype)
    bridge.eval()

    grafted = EngramGraftedQwen3(model, engram_table, bridge, insert_layer=insert_layer)

    total_p, non_emb_p = count_qwen3_params(model)
    adapter = HFModelAdapter(
        model,
        tokenizer,
        model_name=ckpt_dir.name,
        device=device,
        max_seq_len=max_seq_len,
    )
    # Keep a strong reference on the adapter (not on model, to avoid an nn.Module cycle)
    adapter._engram_grafted = grafted  # type: ignore[attr-defined]
    meta = {
        "backend": "engram_core",
        "model_name": ckpt_dir.name,
        "params": total_p,
        "non_emb_params": non_emb_p,
        "insert_layer": insert_layer,
    }
    return adapter, tokenizer, meta


def load_any_model(
    model_or_checkpoint: str | Path,
    *,
    device: torch.device | None = None,
    adapter_path: str | Path | None = None,
    load_in_4bit: bool = False,
    max_seq_len: int = 4096,
    n_gpu_layers: int | None = None,
    threads: int | None = None,
    api_key: str | None = None,
    cache_prompt: bool = True,
    request_timeout_s: float = 120.0,
) -> tuple[HFModelAdapter | LlamaServerAdapter | Any, Any, dict[str, Any]]:
    """Load a local .pt student, engram_core dir, GGUF / llama-server target, or HF/PEFT model."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(model_or_checkpoint)
    if ckpt_path.is_dir() and (ckpt_path / "engram_core.json").is_file():
        return _load_engram_core(ckpt_path, dev, max_seq_len)
    if ckpt_path.is_file() and ckpt_path.suffix == ".pt":
        return _load_student_pt(ckpt_path, dev)

    if is_gguf_or_server_target(model_or_checkpoint):
        ngl = (99 if dev.type == "cuda" else 0) if n_gpu_layers is None else int(n_gpu_layers)
        adapter = LlamaServerAdapter(
            model_or_checkpoint,
            max_seq_len=max_seq_len,
            n_gpu_layers=ngl,
            threads=threads,
            api_key=api_key,
            cache_prompt=cache_prompt,
            request_timeout_s=request_timeout_s,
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
    model_or_adapter: HFModelAdapter | LlamaServerAdapter,
    tokenizer: Any,
    question: str,
    executor: ToolExecutor | None,
    device: torch.device,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    history: list[dict[str, str]] | None = None,
    prior_retrieved_doc_ids: set[str] | None = None,
    source_registry: SourceRegistry | None = None,
    max_tool_turns: int = 4,
    max_new_tokens_per_turn: int = 200,
    temperature: float = 0.0,
    top_k: int = 40,
    compact_threshold_tokens: int | None = None,
    one_shot_example: bool = False,
    thorough: bool = False,
) -> RolloutTrace:
    """Execute a multi-turn tool-using rollout in the unified research harness."""
    _ = device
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
        effective_executor = ToolExecutor(source_registry, default_search_k=effective_executor.default_search_k)

    sys_text = system_prompt + (_ONE_SHOT_ADDENDUM if one_shot_example else "")
    messages: list[dict[str, str]] = [{"role": "system", "content": sys_text}]
    if history:
        for msg in history:
            role = str(msg.get("role", ""))
            content = str(msg.get("content", ""))
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
    active_user_index = len(messages)
    messages.append({"role": "user", "content": question})

    transcript_parts: list[str] = [f"System: {sys_text}", f"User: {question}"]
    raw_calls: list[str] = []
    valid_calls = 0
    search_calls = 0
    retrieved_docs: set[str] = set(prior_retrieved_doc_ids) if prior_retrieved_doc_ids else set()
    last_assistant_text = ""
    thorough_nudged = False

    max_steps = max_tool_turns + 1
    for step_idx in range(max_steps):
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
            # Optional thorough-mode gate: if the model abstains after at most 1 search call
            # and we have budget for another search + synthesis turn, nudge one alternative avenue.
            can_retry = (
                thorough
                and not thorough_nudged
                and effective_executor is not None
                and effective_executor.retriever is not None
                and search_calls <= 1
                and (max_steps - 1 - step_idx) >= 2
                and answer_matches(strip_think_blocks(gen.text), "", should_abstain=True)
            )
            if can_retry:
                thorough_nudged = True
                messages.append({"role": "user", "content": _THOROUGH_RETRY_NUDGE})
                transcript_parts.append(f"ThoroughRetry: {_THOROUGH_RETRY_NUDGE}")
                continue
            break

        call_str = calls[-1]
        raw_calls.append(call_str)
        exec_res = effective_executor.execute_raw(call_str)
        if exec_res.ok:
            valid_calls += 1
            retrieved_docs.update(exec_res.retrieved_doc_ids)
            if exec_res.tool_name == "search":
                search_calls += 1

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
                current_user_index=active_user_index,
                temperature=temperature,
            )
            active_user_index = 1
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
        thorough_retried=thorough_nudged,
    )


def append_session_turn(
    history: list[dict[str, str]],
    question: str,
    trace: RolloutTrace,
) -> None:
    """Append a completed turn to session history, keeping only user prompt + concise cited answer."""
    answer = trace.final_answer.strip()
    if not answer:
        return
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
