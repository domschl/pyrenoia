"""Unit tests for Epoch 3 Stage 1.2 curriculum axes, probes, verifier, dedup, generator, and shard packer."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from pyrenoia.curriculum import (
    COGNITIVE_AXES,
    SeededLlamaGenerator,
    TextDeduplicator,
    compute_adaptive_weights,
    evaluate_diagnostic_probes,
    generate_diagnostic_probes,
    generate_tier_a_axis_texts,
    pack_texts_to_shards,
    score_probe_response,
    verify_record,
)
from pyrenoia.hf import HFGenerationResult
from pyrenoia.train import PackedShardDataset


class _SimpleTok:
    eos_token_id = 1

    def encode(self, text: str) -> list[int]:
        return [min(100, (ord(c) % 90) + 2) for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)


class _ScriptedProbeAdapter:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        stop_strings: tuple[str, ...] = (),
    ) -> HFGenerationResult:
        text = self._responses.pop(0) if self._responses else ""
        return HFGenerationResult(text=text, token_ids=[], prompt_tokens=5, generated_tokens=5)


def test_compute_adaptive_weights_replay_and_weakness() -> None:
    scores = {axis: 0.9 for axis in COGNITIVE_AXES}
    scores["formal_logic"] = 0.1
    scores["symbolic_dsl"] = 0.2

    weights = compute_adaptive_weights(scores, replay_ratio=0.60, power=1.5, min_weight=0.04)
    assert math.isclose(sum(weights.values()), 1.0, rel_tol=1e-6)
    assert all(w >= 0.04 - 1e-9 for w in weights.values())
    assert weights["formal_logic"] > weights["symbolic_dsl"] > weights["extract_1hop"]


def test_generate_and_evaluate_diagnostic_probes() -> None:
    probes_a = generate_diagnostic_probes(n_per_axis=2, seed=101)
    probes_b = generate_diagnostic_probes(n_per_axis=2, seed=202)
    assert len(probes_a) == len(COGNITIVE_AXES) * 2
    assert probes_a[0].prompt != probes_b[0].prompt or probes_a[2].prompt != probes_b[2].prompt

    responses = [
        ("I cannot determine this from the passage." if p.should_abstain else p.expected_answer)
        for p in probes_a
    ]
    adapter = _ScriptedProbeAdapter(responses)
    report = evaluate_diagnostic_probes(adapter, probes_a)
    assert math.isclose(report["mean_score"], 1.0)
    assert report["n_probes"] == len(probes_a)
    assert all(math.isclose(v, 1.0) for v in report["axis_scores"].values())

    assert not score_probe_response("His favorite color is blue.", probes_a[-1])
    # Prompt echoing must score False across every axis
    for probe in probes_a:
        assert not score_probe_response(probe.prompt, probe), f"Echo passed on axis {probe.axis}"
        assert not score_probe_response(f"{probe.prompt} extra noise", probe), (
            f"Noisy echo passed on axis {probe.axis}"
        )


def test_verify_record_and_deduplicator() -> None:
    valid = (
        "<|think|>Multiply 6 by 7.<|/think|>"
        '<|call|>calc(expr="6 * 7")<|/call|>'
        "<|result|>42<|/result|>"
        "The answer is 42 <|cite|>d123<|/cite|>."
    )
    ok, reason = verify_record(valid, retrieved_doc_ids={"d123"})
    assert ok and reason == "ok"

    ok_hal, reason_hal = verify_record(valid, retrieved_doc_ids={"d999"})
    assert not ok_hal and "hallucinated_cite" in reason_hal

    ok_unbal, reason_unbal = verify_record("<|think|>unclosed thought with enough characters here")
    assert not ok_unbal and "unbalanced_tags" in reason_unbal

    ok_bad_dsl, reason_bad_dsl = verify_record('Please run <|call|>calc(expr="1 / 0")<|/call|> now.')
    assert not ok_bad_dsl and "dsl_error" in reason_bad_dsl

    dedup = TextDeduplicator(jaccard_threshold=0.80)
    kept = dedup.filter_unique(
        [
            "Evaporation occurs when liquid water absorbs heat and turns into water vapor.",
            "evaporation occurs when liquid water absorbs heat and turns into water vapor.",
            "Friction slows moving objects when two rough surfaces slide against each other.",
        ]
    )
    assert len(kept) == 2


@pytest.mark.parametrize("vocab_size", [16384, 151936])
def test_tier_a_all_axes_and_pack_shards(tmp_path: Path, vocab_size: int) -> None:
    tok = _SimpleTok()
    for i, axis in enumerate(COGNITIVE_AXES):
        texts = generate_tier_a_axis_texts(axis, count=6, seed=10 + i)
        assert len(texts) >= 4, f"Too few Tier A texts for axis {axis}"
        meta = pack_texts_to_shards(
            texts,
            tmp_path / axis,
            tok,
            vocab_size=vocab_size,
            val_fraction=0.2,
            seed=i,
        )
        assert meta["tokens_train"] > 0
        ds = PackedShardDataset(tmp_path / axis, split="train", vocab_size=vocab_size)
        assert ds.total_tokens == meta["tokens_train"]


def test_pack_texts_to_shards_append(tmp_path: Path) -> None:
    tok = _SimpleTok()
    axis_dir = tmp_path / "append_axis"
    m1 = pack_texts_to_shards(
        ["first document alpha beta", "second document gamma delta"],
        axis_dir,
        tok,
        vocab_size=16384,
        val_fraction=0.5,
        seed=1,
    )
    assert (axis_dir / "train_0000.bin").is_file()
    assert (axis_dir / "val_0000.bin").is_file()
    orig_val_bytes = (axis_dir / "val_0000.bin").read_bytes()

    m2 = pack_texts_to_shards(
        ["third document epsilon zeta"],
        axis_dir,
        tok,
        vocab_size=16384,
        append=True,
        seed=2,
    )
    assert (axis_dir / "train_0001.bin").is_file()
    assert (axis_dir / "val_0000.bin").read_bytes() == orig_val_bytes
    assert m2["tokens_train"] > m1["tokens_train"]
    ds = PackedShardDataset(axis_dir, split="train", vocab_size=16384)
    assert ds.total_tokens == m2["tokens_train"]


def test_format_turns_as_text_matches_harness_lockstep() -> None:
    from pyrenoia.curriculum import format_turns_as_text
    from pyrenoia.tools.protocol import Turn

    turns = [
        Turn(role="system", content="sys"),
        Turn(role="user", content="2+2?"),
        Turn(role="think", content="compute"),
        Turn(role="call", content='calc(expr="2+2")'),
        Turn(role="result", content="4"),
        Turn(role="assistant", content="4"),
    ]
    rendered = format_turns_as_text(turns)
    lines = rendered.splitlines()
    assert lines == [
        "<|system|>sys<|/system|>",
        "<|user|>2+2?<|/user|>",
        '<|assistant|><|think|>compute<|/think|><|call|>calc(expr="2+2")<|/call|><|/assistant|>',
        "<|user|><|result|>4<|/result|><|/user|>",
        "<|assistant|>4<|/assistant|>",
    ]

    class _MockChatTok:
        chat_template = "mock"

        def __init__(self) -> None:
            self.called_with: list[dict[str, str]] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
        ) -> str:
            assert not tokenize and not add_generation_prompt
            self.called_with = messages
            return "||".join(f"{m['role']}:{m['content']}" for m in messages)

    mock_tok = _MockChatTok()
    chat_rendered = format_turns_as_text(turns, tokenizer=mock_tok)
    assert len(mock_tok.called_with) == 5
    assert chat_rendered.startswith("system:sys||user:2+2?||assistant:<|think|>compute<|/think|>")


def test_combine_two_stage_scores() -> None:
    from pyrenoia.curriculum import combine_two_stage_scores

    zero_probes = {a: 0.0 for a in COGNITIVE_AXES}
    val_losses = {a: 1.0 for a in COGNITIVE_AXES}
    val_losses["symbolic_dsl"] = 3.0
    val_losses["epistemic"] = 2.0

    # Early phase: probe_mean=0.0 -> gamma=0.0, pure val_loss mastery (higher loss -> lower score)
    combined_early, gamma_early = combine_two_stage_scores(zero_probes, val_losses)
    assert math.isclose(gamma_early, 0.0)
    assert combined_early["symbolic_dsl"] < combined_early["epistemic"] < combined_early["extract_1hop"]

    # Transition regime: probe_mean=0.12 -> 0 < gamma < 1
    mid_probes = {a: 0.12 for a in COGNITIVE_AXES}
    _, gamma_mid = combine_two_stage_scores(mid_probes, val_losses)
    assert 0.0 < gamma_mid < 1.0

    # Late phase: probe_mean >= 0.25 -> gamma=1.0, exact probe scores
    high_probes = {a: 0.40 for a in COGNITIVE_AXES}
    high_probes["formal_logic"] = 0.80
    combined_late, gamma_late = combine_two_stage_scores(high_probes, val_losses)
    assert math.isclose(gamma_late, 1.0)
    assert math.isclose(combined_late["formal_logic"], 0.80)

    # Marginal Learning Progress: fast-dropping axis prioritized over flat high-entropy axis
    prev_losses = {a: 2.0 for a in COGNITIVE_AXES}
    prev_losses["syntax_semantics"] = 3.0
    curr_losses = {a: 1.98 for a in COGNITIVE_AXES}
    curr_losses["syntax_semantics"] = 2.98  # flat high-entropy prose
    curr_losses["formal_logic"] = 1.20  # fast learning progress
    combined_mlp, gamma_mlp = combine_two_stage_scores(zero_probes, curr_losses, prev_losses)
    assert math.isclose(gamma_mlp, 0.0)
    assert combined_mlp["formal_logic"] < combined_mlp["syntax_semantics"]

    # Bounded adaptive weights stay within [min_weight, max_weight] and sum to 1.0
    capped = compute_adaptive_weights(
        {**{a: 0.99 for a in COGNITIVE_AXES}, "symbolic_dsl": 0.0},
        replay_ratio=0.0,
        min_weight=0.05,
        max_weight=0.20,
    )
    assert math.isclose(sum(capped.values()), 1.0, rel_tol=1e-6)
    assert all(0.05 - 1e-6 <= w <= 0.20 + 1e-6 for w in capped.values())


def test_seeded_llama_generator_concurrent_mock() -> None:
    replies = [
        "Evaporation turns liquid water into vapor when heated. Q: Why? A: Added thermal energy.",
        "too short",
        "Friction resists sliding motion between surfaces and creates heat. Q: Effect? A: Slows motion.",
    ]
    lock = threading.Lock()

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
                return
            if self.path == "/v1/models":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"data":[{"id":"mock-teacher"}]}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with lock:
                text = replies.pop(0) if replies else "too short"
            body = json.dumps(
                {
                    "choices": [{"message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 12},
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
        gen = SeededLlamaGenerator(f"http://127.0.0.1:{port}", concurrency=2)
        seeds = [{"topic": "evaporation"}, {"topic": "noise"}, {"topic": "friction"}]
        out = gen.generate_batch("syntax_semantics", seeds)
        assert len(out) == 2
    finally:
        server.shutdown()
        server.server_close()
