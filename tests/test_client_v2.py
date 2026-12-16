"""Stage 2 unit tests: TOML config precedence, multi-turn history & compaction, thorough retry, diversity, and external server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
import torch

from pyrenoia.app.cli import append_session_turn
from pyrenoia.config import load_client_config
from pyrenoia.harness import compact_history_with_agent, run_harness_rollout
from pyrenoia.hf import HFGenerationResult, HFModelAdapter, LlamaServerAdapter
from pyrenoia.tools import Document, HybridMarkdownIndex, InMemoryBM25Retriever, ToolExecutor


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    chat_template = "stub"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))


class _ScriptedAdapter(HFModelAdapter):
    def __init__(self, responses: list[str]) -> None:
        super().__init__(
            torch.nn.Linear(2, 2),
            _FakeTokenizer(),
            model_name="scripted-v2",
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
        assert self._responses, "Ran out of scripted responses"
        text = self._responses.pop(0)
        stopped = next((s for s in stop_strings if s and s in text), None)
        return HFGenerationResult(
            text=text,
            token_ids=[1, 2],
            prompt_tokens=10,
            generated_tokens=2,
            stopped_on=stopped,
        )


def test_client_config_precedence_and_redaction(tmp_path: Path) -> None:
    user_cfg = tmp_path / "user.toml"
    user_cfg.write_text(
        """
[server]
url = "http://127.0.0.1:8080"
ctx_size = 8192
api_key = "user-secret"

[retrieval]
search_k = 5
max_chunks_per_doc = 1

[client]
max_tool_turns = 7
thorough = true
compact_tokens = 3000
""",
        encoding="utf-8",
    )
    proj_cfg = tmp_path / "pyrenoia.toml"
    proj_cfg.write_text(
        """
[server]
ctx_size = 6144
threads = 6

[client]
max_tool_turns = 8
""",
        encoding="utf-8",
    )

    cfg = load_client_config(
        user_config_path=user_cfg,
        project_config_path=proj_cfg,
        env={"PYRENOIA_THREADS": "12", "PYRENOIA_THOROUGH": "false"},
        cli_overrides={"max_tool_turns": 5, "compact_tokens": 0},
        cwd=tmp_path,
    )
    assert cfg.checkpoint == "http://127.0.0.1:8080"
    assert cfg.ctx_size == 6144  # project overrides user
    assert cfg.threads == 12  # env overrides project
    assert cfg.thorough is False  # env overrides user
    assert cfg.max_tool_turns == 5  # CLI overrides project
    assert cfg.compact_tokens is None  # 0 disables compaction
    assert cfg.search_k == 5
    assert cfg.max_chunks_per_doc == 1
    assert cfg.api_key == "user-secret"
    assert cfg.to_display_dict()["api_key"] == "***"
    assert len(cfg.config_sources) >= 4

    with pytest.raises(FileNotFoundError):
        load_client_config(config_path=tmp_path / "missing.toml", user_config_path=tmp_path / "no_user.toml")


def test_multiturn_history_propagation_and_result_pruning() -> None:
    docs = [
        Document(
            doc_id="d_v1",
            title="Voyager 1",
            text="Voyager 1 was launched on September 5, 1977 and crossed the heliopause in August 2012 at 121 AU.",
        ),
    ]
    executor = ToolExecutor(InMemoryBM25Retriever(docs))
    adapter = _ScriptedAdapter(
        [
            '<|think|>Search launch date.<|/think|><|call|>search(query="Voyager 1 launch", k=1)<|/call|>',
            "Voyager 1 was launched on September 5, 1977 <|cite|>d_v1<|/cite|>.",
            '<|think|>Follow-up refers to Voyager 1.<|/think|><|call|>search(query="Voyager 1 heliopause", k=1)<|/call|>',
            "It crossed the heliopause in August 2012 at 121 AU <|cite|>d_v1<|/cite|>.",
        ]
    )

    history: list[dict[str, str]] = []
    session_docs: set[str] = set()

    t1 = run_harness_rollout(adapter, adapter.tokenizer, "When was Voyager 1 launched?", executor, torch.device("cpu"), history=history)
    session_docs.update(t1.retrieved_doc_ids)
    append_session_turn(history, "When was Voyager 1 launched?", t1)

    t2 = run_harness_rollout(
        adapter,
        adapter.tokenizer,
        "And when did it cross the heliopause?",
        executor,
        torch.device("cpu"),
        history=history,
        prior_retrieved_doc_ids=session_docs,
    )

    # Turn 2's initial prompt must include Turn 1 Q&A, WITHOUT raw <|result|> JSON from Turn 1
    t2_initial_msgs = adapter.seen_messages[2]
    assert [m["role"] for m in t2_initial_msgs] == ["system", "user", "assistant", "user"]
    assert t2_initial_msgs[1]["content"] == "When was Voyager 1 launched?"
    assert "September 5, 1977" in t2_initial_msgs[2]["content"]
    assert "<|result|>" not in t2_initial_msgs[2]["content"]
    assert t2_initial_msgs[3]["content"] == "And when did it cross the heliopause?"
    assert "d_v1" in t2.retrieved_doc_ids
    assert "121 AU" in t2.final_answer


def test_multiturn_compaction_preserves_active_followup_question() -> None:
    docs = [
        Document(doc_id="d_m", title="Mercury Element", text="Mercury is a chemical element with melting point -38.83 C."),
    ]
    executor = ToolExecutor(InMemoryBM25Retriever(docs))
    adapter = _ScriptedAdapter(
        [
            '<|think|>Search element Mercury.<|/think|><|call|>search(query="Mercury melting point", k=1)<|/call|>',
            "<|notes|>Mercury (element) has melting point -38.83 C <|cite|>d_m<|/cite|>.<|/notes|>",
            "Its melting point is -38.83 C <|cite|>d_m<|/cite|>.",
        ]
    )
    history = [
        {"role": "user", "content": "Tell me about Mercury."},
        {"role": "assistant", "content": "Mercury is the innermost planet in the Solar System."},
    ]
    tr = run_harness_rollout(
        adapter,
        adapter.tokenizer,
        "I meant the element, not the planet—what is its melting point?",
        executor,
        torch.device("cpu"),
        history=history,
        compact_threshold_tokens=5,
    )
    assert "-38.83 C" in tr.final_answer
    # Post-compaction synthesis call must preserve the ACTIVE follow-up question, NOT the old turn 1 question
    post_compact_msgs = adapter.seen_messages[2]
    assert post_compact_msgs[1]["content"] == "I meant the element, not the planet—what is its melting point?"
    assert "<|notes|>" in post_compact_msgs[2]["content"]

    # Also test between-turn history compaction helper
    h_adapter = _ScriptedAdapter(["<|notes|>User asked about Mercury element (-38.83 C) <|cite|>d_m<|/cite|>.<|/notes|>"])
    comp_hist, notes = compact_history_with_agent(h_adapter, "sys", history)
    assert len(comp_hist) == 2
    assert [m["role"] for m in comp_hist] == ["user", "assistant"]
    assert "-38.83 C" in notes


def test_thorough_retry_gate_nudges_once_and_never_loops() -> None:
    docs = [
        Document(doc_id="d_pen", title="Alexander Fleming", text="Alexander Fleming discovered penicillin in 1928."),
    ]
    executor = ToolExecutor(InMemoryBM25Retriever(docs))

    # Case A: premature abstention after 1 search -> thorough nudges -> model reformulates & succeeds
    adapter_recover = _ScriptedAdapter(
        [
            '<|call|>search(query="antibiotic mold inventor", k=2)<|/call|>',
            "I could not find this information in the provided documents.",
            '<|call|>search(query="penicillin 1928", k=2)<|/call|>',
            "Alexander Fleming discovered penicillin in 1928 <|cite|>d_pen<|/cite|>.",
        ]
    )
    tr_ok = run_harness_rollout(
        adapter_recover,
        adapter_recover.tokenizer,
        "Who discovered the famous 1928 antibiotic mold?",
        executor,
        torch.device("cpu"),
        max_tool_turns=6,
        thorough=True,
    )
    assert tr_ok.thorough_retried is True
    assert tr_ok.tool_calls_valid == 2
    assert "Alexander Fleming" in tr_ok.final_answer

    # Case B: unanswerable even after retry -> nudges AT MOST ONCE and terminates cleanly
    adapter_abs = _ScriptedAdapter(
        [
            '<|call|>search(query="Mars subway", k=2)<|/call|>',
            "I could not find this information in the provided documents.",
            '<|call|>list_docs(filter="")<|/call|>',
            "The retrieved documents do not contain the answer to this question.",
        ]
    )
    tr_abs = run_harness_rollout(
        adapter_abs,
        adapter_abs.tokenizer,
        "When did the Mars subway open?",
        executor,
        torch.device("cpu"),
        max_tool_turns=6,
        thorough=True,
    )
    assert tr_abs.thorough_retried is True
    assert tr_abs.rendered_text.count("ThoroughRetry:") == 1
    assert "do not contain" in tr_abs.final_answer

    # Case C: thorough=False does NOT retry
    adapter_off = _ScriptedAdapter(
        [
            '<|call|>search(query="Mars subway", k=2)<|/call|>',
            "I could not find this information in the provided documents.",
        ]
    )
    tr_off = run_harness_rollout(
        adapter_off,
        adapter_off.tokenizer,
        "When did the Mars subway open?",
        executor,
        torch.device("cpu"),
        max_tool_turns=6,
        thorough=False,
    )
    assert tr_off.thorough_retried is False
    assert tr_off.tool_calls_total == 1


def test_hybrid_index_max_chunks_per_doc_and_total_chars(tmp_path: Path) -> None:
    md_dir = tmp_path / "docs"
    md_dir.mkdir()
    # Long doc with 3 chunks all matching "telescope"
    long_body = "\n\n".join(
        [f"Section {i}: The Hubble space telescope captures deep optical astronomy images. " * 14 for i in range(4)]
    )
    (md_dir / "hubble.md").write_text(f"# Hubble Telescope\n\n{long_body}\n", encoding="utf-8")
    (md_dir / "webb.md").write_text(
        "# James Webb Telescope\n\nThe James Webb space telescope observes infrared astronomy targets.\n",
        encoding="utf-8",
    )

    idx = HybridMarkdownIndex(tmp_path / "idx", embedder=None, max_chunks_per_doc=1)
    try:
        idx.index_markdown_directory(md_dir, chunk_chars=500, overlap_chars=50)
        hits = idx.search("space telescope astronomy", k=2)
        assert len(hits) == 2
        assert len({h.doc_id for h in hits}) == 2  # Diversity cap prevented 2 chunks from same doc
        for h in hits:
            assert h.total_chars is not None and h.total_chars >= h.end
            compact = h.to_compact_dict()
            assert compact["total_chars"] == h.total_chars
    finally:
        idx.close()


def test_llama_server_adapter_auth_cache_prompt_and_health_errors() -> None:
    seen_headers: list[str] = []
    seen_payloads: list[dict[str, Any]] = []

    class _AuthHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _check_auth(self) -> bool:
            auth = self.headers.get("Authorization", "")
            seen_headers.append(auth)
            if auth != "Bearer secret123":
                self.send_response(401)
                self.end_headers()
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if self.path == "/health":
                self.wfile.write(b'{"status":"ok"}')
            else:
                self.wfile.write(json.dumps({"data": [{"id": "ext-qwen3.gguf", "meta": {"n_params": 4_000_000_000}}]}).encode())

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            resp = json.dumps(
                {
                    "choices": [{"message": {"role": "assistant", "content": "Hello!"}}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 2},
                }
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(resp.encode("utf-8"))

    server = HTTPServer(("127.0.0.1", 0), _AuthHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Missing/wrong key -> clear PermissionError
        with pytest.raises(PermissionError, match="rejected credentials"):
            LlamaServerAdapter(f"http://127.0.0.1:{port}", api_key="wrong")

        # Correct key -> succeeds and sends cache_prompt=True
        adapter = LlamaServerAdapter(f"http://127.0.0.1:{port}", api_key="secret123", cache_prompt=True)
        assert adapter.model_name == "ext-qwen3.gguf"
        res = adapter.generate_turn([{"role": "user", "content": "Hi"}], stop_strings=())
        assert res.text == "Hello!"
        assert seen_payloads[-1].get("cache_prompt") is True
        assert all(h == "Bearer secret123" for h in seen_headers[-3:])
    finally:
        server.shutdown()
        server.server_close()

    # Closed port -> clear ConnectionError
    with pytest.raises(ConnectionError, match="Could not connect"):
        LlamaServerAdapter(f"http://127.0.0.1:{port}")
