"""Unit tests for pyrenoia tool protocol, safe_calc, hybrid retrieval, and synthetic generators."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from pyrenoia.eval.suite import build_locked_dsl_eval_tasks, build_locked_gate2_eval_tasks
from pyrenoia.synthetic import (
    convert_gsm8k_row,
    generate_calc_tasks,
    generate_dsl_tasks,
    generate_retrieval_tasks,
)
from pyrenoia.synthetic.public_tools import _build_search_query, _is_self_contained_question
from pyrenoia.synthetic.retrieval_gen import EVAL_SURNAMES, TRAIN_SURNAMES
from pyrenoia.tools import (
    HybridMarkdownIndex,
    InMemoryBM25Retriever,
    ToolExecutor,
    extract_peak_excerpt,
    format_tool_call,
    parse_tool_call,
    safe_calc,
    safe_dsl,
    validate_tool_call,
)
from pyrenoia.tools.rollout import RolloutTrace, answer_matches, score_rollout_reward


class _MockEmbedder:
    dim = 8

    def _embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t.lower().encode("utf-8"):
                vecs[i, ch % self.dim] += 1.0
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        return vecs / norms

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)


def test_safe_calc_and_security_guards() -> None:
    assert safe_calc("1979 - 1962") == "17"
    assert safe_calc("round(sqrt(3**2 + 4**2), 2)") == "5"
    assert safe_calc("round(100 * (1 + 15/100), 2)") == "115"
    with pytest.raises(ValueError):
        safe_calc("__import__('os').system('echo nope')")
    with pytest.raises(ValueError):
        safe_calc("2 ** 100000")


def test_tool_protocol_parsing_and_validation() -> None:
    assert format_tool_call("lookup", name="Ada", limit=5) == 'lookup(name="Ada", limit=5)'
    call = parse_tool_call('search(query="Darwin 1859", k=3)')
    ok, msg = validate_tool_call(call)
    assert ok, msg
    assert call.name == "search" and call.args["k"] == 3

    bad = parse_tool_call("unknown_tool(x=1)")
    ok_bad, _ = validate_tool_call(bad)
    assert not ok_bad


def test_hybrid_markdown_index_bm25_and_rrf(tmp_path: Path) -> None:
    md_dir = tmp_path / "books"
    md_dir.mkdir()
    (md_dir / "optics.md").write_text(
        "# Optics Notes\n\nIn a vacuum, the speed of light is 299792458 m/s, and glass prisms disperse white light into its constituent spectrum of colors.\n",
        encoding="utf-8",
    )
    (md_dir / "botany.md").write_text(
        "# Alpine Botany\n\nHigh-altitude mosses survive the freezing winter months through desiccation and cellular protection mechanisms that have evolved over millennia.\n",
        encoding="utf-8",
    )

    idx = HybridMarkdownIndex(tmp_path / "index", embedder=_MockEmbedder())
    try:
        idx.index_markdown_directory(md_dir)
        stats = idx.index_markdown_directory(md_dir)
        assert stats["docs"] == 2
        assert stats["has_vectors"] == 1
        hits = idx.search("speed of light vacuum prism", k=2)
        assert len(hits) >= 1
        assert hits[0].title == "Optics Notes"
        page = idx.read(hits[0].doc_id, start=0, length=200)
        assert "299792458" in str(page["text"])
        listed = idx.list_docs("Botany")
        assert len(listed) == 1
    finally:
        idx.close()

    long_txt = ("alpha beta " * 100) + "target quantum prism 1859 " + ("gamma delta " * 100)
    excerpt = extract_peak_excerpt(long_txt, "prism 1859", max_chars=200)
    assert "1859" in excerpt


def test_synthetic_generators_disjoint_and_executable() -> None:
    assert set(TRAIN_SURNAMES).isdisjoint(set(EVAL_SURNAMES))

    calc_tasks = generate_calc_tasks(24, seed=7, varied=True)
    exec_calc = ToolExecutor(None)
    for task in calc_tasks:
        calls = [t.content for t in task.turns if t.role == "call"]
        assert len(calls) >= 1
        for c in calls:
            res = exec_calc.execute_raw(c)
            assert res.ok, res.output

    dsl_tasks = generate_dsl_tasks(24, seed=88, varied=True)
    for td in dsl_tasks:
        assert safe_dsl(td.dsl_expr) == td.expected_answer

    ret_tasks = generate_retrieval_tasks(16, seed=9, split="eval", varied=True)
    for task in ret_tasks:
        ex = ToolExecutor(InMemoryBM25Retriever(task.documents))
        calls = [t.content for t in task.turns if t.role == "call"]
        assert len(calls) >= 1
        for c in calls:
            res = ex.execute_raw(c)
            assert res.ok, res.output


def test_public_tools_no_title_leak_and_no_gsm8k_pre_calc_answer_leak() -> None:
    q = "Why did John Harrison have to wait until 1773 for his longitude prize?"
    sq = _build_search_query(q)
    assert "John" in sq and "Harrison" in sq and "1773" in sq
    assert "Wikipedia" not in sq

    assert _is_self_contained_question("Marie Curie", "Where was Marie Curie born?")
    assert not _is_self_contained_question("Tucson, Arizona", "What is the population of the city?")

    gsm_turns = convert_gsm8k_row(
        "Natalia sold 48 clips in April and half as many in May. Total?",
        "May: 48/2 = <<48/2=24>>24.\nTotal: 48+24 = <<48+24=72>>72.\n#### 72",
    )
    assert gsm_turns is not None
    gsm_calls = [t.content for t in gsm_turns if t.role == "call"]
    assert gsm_calls == ['calc(expr="48/2")', 'calc(expr="48+24")']

    seen_result_24 = False
    for t in gsm_turns:
        if t.role == "result" and t.content == "24":
            seen_result_24 = True
        if t.role == "think" and not seen_result_24:
            assert "24" not in t.content


def test_rollout_reward_and_locked_eval_builders(tmp_path: Path) -> None:
    good_trace = RolloutTrace(
        question="Year?",
        full_ids=[],
        assistant_mask=[],
        rendered_text="",
        final_answer="Published in 1859 <|cite|>d001<|/cite|>.",
        tool_calls_raw=['search(query="Year", k=3)'],
        tool_calls_valid=1,
        tool_calls_total=1,
        retrieved_doc_ids={"d001"},
        cited_doc_ids=["d001"],
    )
    assert score_rollout_reward(good_trace, expected_answer="1859", expected_doc_ids=("d001",)) == pytest.approx(0.9)
    bad_cite = RolloutTrace(**{**asdict(good_trace), "cited_doc_ids": ["d999"]})
    assert score_rollout_reward(bad_cite, expected_answer="1859", expected_doc_ids=("d001",)) < 0.3
    assert answer_matches("I could not find this in the documents.", "could not find", should_abstain=True)

    g2_path = build_locked_gate2_eval_tasks(tmp_path / "gate2.json", n_calc=4, n_retrieval=4)
    dsl_path = build_locked_dsl_eval_tasks(tmp_path / "dsl.json", n_per_level=2)
    assert g2_path.is_file()
    assert dsl_path.is_file()
