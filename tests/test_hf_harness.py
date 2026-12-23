"""Unit tests for Stage 1.1 HFModelAdapter, SourceRegistry, <|notes|> compaction, and harness."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from pyrenoia.harness import (
    LocalRetrieverSource,
    SourceRegistry,
    run_harness_rollout,
    verify_compaction_citations,
)
from pyrenoia.hf import (
    HFGenerationResult,
    HFModelAdapter,
    LlamaServerAdapter,
    apply_text_lora,
    is_gguf_or_server_target,
    resolve_llama_server_bin,
)
from pyrenoia.tools import Document, InMemoryBM25Retriever, ToolExecutor


@dataclass
class _StubConfig:
    vocab_size: int = 32


class _ToyMultimodalTextModel(nn.Module):
    """Minimal module mimicking text + frozen vision tower for LoRA target filtering."""

    def __init__(self) -> None:
        super().__init__()
        self.config = _StubConfig()
        self.embed_tokens = nn.Embedding(32, 16)
        self.q_proj = nn.Linear(16, 16, bias=False)
        self.in_proj_qkv = nn.Linear(16, 48, bias=False)
        self.vision_tower = nn.Linear(16, 16, bias=False)
        self.lm_head = nn.Linear(16, 32, bias=False)

    def forward(self, input_ids: torch.Tensor, **kwargs: object) -> torch.Tensor:
        return self.lm_head(self.q_proj(self.embed_tokens(input_ids)))

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs: object) -> dict[str, object]:
        return {"input_ids": input_ids}


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    chat_template = "stub"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        parts = [f"[{m['role']}] {m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("[assistant]")
        return "\n".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))


class _ScriptedHFAdapter(HFModelAdapter):
    """Deterministic scripted HFModelAdapter for testing multi-turn harness & compaction."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(
            _ToyMultimodalTextModel(),
            _FakeTokenizer(),
            model_name="stub-hf-model",
            device=torch.device("cpu"),
        )
        self._responses = list(responses)
        self.seen_messages: list[list[dict[str, str]]] = []

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 40,
        stop_strings: tuple[str, ...] = ("<|/call|>",),
    ) -> HFGenerationResult:
        self.seen_messages.append([dict(m) for m in messages])
        if not self._responses:
            raise AssertionError("No more scripted responses available")
        text = self._responses.pop(0)
        stopped = next((s for s in stop_strings if s and s in text), None)
        return HFGenerationResult(
            text=text,
            token_ids=[2, 3, 4],
            prompt_tokens=10,
            generated_tokens=3,
            stopped_on=stopped,
        )


def test_hf_adapter_render_messages_and_text_lora() -> None:
    model = _ToyMultimodalTextModel()
    tok = _FakeTokenizer()
    adapter = HFModelAdapter(model, tok, model_name="toy", device=torch.device("cpu"))

    rendered = adapter.render_messages(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        add_generation_prompt=True,
    )
    assert "[system] sys" in rendered
    assert "[user] hi" in rendered
    assert rendered.endswith("[assistant]")

    apply_text_lora(adapter, r=4, alpha=8, dropout=0.0)
    trainable_names = [n for n, p in adapter.model.named_parameters() if p.requires_grad]
    assert any("q_proj" in n and "lora_" in n for n in trainable_names)
    assert any("in_proj_qkv" in n and "lora_" in n for n in trainable_names)
    assert not any("vision_tower" in n for n in trainable_names)


def test_source_registry_routes_multiple_sources() -> None:
    src_a = LocalRetrieverSource(
        InMemoryBM25Retriever([Document(doc_id="a1", title="Alpha", text="Alpha energy is 42 MeV.")]),
        name="alpha",
    )
    src_b = LocalRetrieverSource(
        InMemoryBM25Retriever([Document(doc_id="b1", title="Beta", text="Beta mass is 99 kg.")]),
        name="beta",
    )
    registry = SourceRegistry([src_a, src_b])

    assert registry.source_names == ["alpha", "beta"]
    hits = registry.search("Beta mass", k=2)
    assert hits and hits[0].doc_id == "b1"
    assert "99 kg" in str(registry.read("b1")["text"])
    assert "error" in registry.read("missing_doc")
    assert len(registry.list_docs(limit=10)) == 2


def test_harness_rollout_tools_citations_and_compaction() -> None:
    docs = [
        Document(
            doc_id="d_paris",
            title="Eiffel Tower",
            text="The Eiffel Tower in Paris has a height of 330 meters including antennas.",
        ),
    ]
    registry = SourceRegistry([LocalRetrieverSource(InMemoryBM25Retriever(docs), name="wiki")])

    scripted = _ScriptedHFAdapter(
        [
            "<|think|>Look up Eiffel Tower height.<|/think|><|call|>search(query='Eiffel Tower height', k=1)<|/call|>",
            "<|notes|>Eiffel Tower height is 330 meters <|cite|>d_paris<|/cite|>.<|/notes|>",
            "<|think|>Double the height.<|/think|><|call|>calc(expr='330 * 2')<|/call|>",
            "<|notes|>Eiffel Tower height 330 m <|cite|>d_paris<|/cite|>; doubled is 660.<|/notes|>",
            "Double the Eiffel Tower height is 660 meters <|cite|>d_paris<|/cite|>.",
        ]
    )

    tr = run_harness_rollout(
        scripted,
        scripted.tokenizer,
        "What is twice the height of the Eiffel Tower?",
        ToolExecutor(registry),
        torch.device("cpu"),
        source_registry=registry,
        max_tool_turns=4,
        compact_threshold_tokens=5,
        one_shot_example=True,
    )

    assert tr.tool_calls_total == 2
    assert tr.tool_calls_valid == 2
    assert "d_paris" in tr.retrieved_doc_ids
    assert tr.cited_doc_ids == ["d_paris"]
    assert "660 meters" in tr.final_answer
    assert "Format example:" in scripted.seen_messages[0][0]["content"]
    assert "Compaction: <|notes|>" in tr.rendered_text

    notes_section = tr.rendered_text.rsplit("Compaction:", 1)[-1]
    valid, halluc = verify_compaction_citations(notes_section, tr.retrieved_doc_ids)
    assert "d_paris" in valid
    assert halluc == []


def test_llama_server_adapter_http_rollout_and_stop_reattach() -> None:
    assert is_gguf_or_server_target("http://127.0.0.1:8080")
    assert not is_gguf_or_server_target("Qwen/Qwen3-4B-Instruct-2507")

    # Simulate llama-server omitting the matched stop string "<|/call|>" from content
    turns = [
        {"content": '<|think|>Compute.<|/think|><|call|>calc(expr="6 * 7")', "stopping_word": "<|/call|>"},
        {"content": "42", "stopping_word": ""},
    ]

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "pyrenoia-mock.gguf", "meta": {"n_params": 4_022_000_000}}]})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body.encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            reply = turns.pop(0)
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": reply["content"]},
                            "stopping_word": reply["stopping_word"],
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6},
                    "timings": {"predicted_per_second": 95.0},
                }
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))

    server = HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        adapter = LlamaServerAdapter(f"http://127.0.0.1:{port}")
        assert adapter.model_name == "pyrenoia-mock.gguf"
        assert adapter.num_parameters() == 4_022_000_000
        trace = run_harness_rollout(
            adapter,
            None,
            "What is 6 * 7?",
            ToolExecutor(None),
            torch.device("cpu"),
            max_tool_turns=2,
        )
        assert trace.tool_calls_valid == 1
        assert trace.final_answer == "42"
        assert adapter.last_timings.get("predicted_per_second") == 95.0
    finally:
        server.shutdown()
        server.server_close()


def test_resolve_llama_server_bin(tmp_path: Path) -> None:
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    assert resolve_llama_server_bin(fake_bin) == str(fake_bin)
    with pytest.raises(FileNotFoundError, match="not found"):
        resolve_llama_server_bin(tmp_path / "missing-llama-server")
