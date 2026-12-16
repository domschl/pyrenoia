"""Unit tests for PEFT/HF GRPO verifiable process + outcome rewards and trace reconstruction."""

from __future__ import annotations

from pyrenoia.hf.grpo import GRPOTask, _trace_to_turns, score_grpo_task
from pyrenoia.tools.rollout import RolloutTrace


def test_grpo_rag_qa_citation_and_hallucination_penalties() -> None:
    task = GRPOTask(
        task_id="rag_1",
        category="rag_qa",
        question="In what year was Marie Curie born?",
        expected_answer="1867",
        expected_doc_ids=("d1001",),
        requires_tool=True,
    )
    good = RolloutTrace(
        question=task.question,
        rendered_text="",
        full_ids=[],
        assistant_mask=[],
        final_answer="Marie Curie was born in 1867 <|cite|>d1001<|/cite|>.",
        tool_calls_raw=['search(query="Marie Curie born", k=3)'],
        tool_calls_valid=1,
        tool_calls_total=1,
        retrieved_doc_ids={"d1001"},
        cited_doc_ids=["d1001"],
    )
    halluc = RolloutTrace(
        question=task.question,
        rendered_text="",
        full_ids=[],
        assistant_mask=[],
        final_answer="Marie Curie was born in 1867 <|cite|>d9999<|/cite|>.",
        tool_calls_raw=['search(query="Marie Curie born", k=3)'],
        tool_calls_valid=1,
        tool_calls_total=1,
        retrieved_doc_ids={"d1001"},
        cited_doc_ids=["d9999"],
    )
    assert score_grpo_task(good, task) > 1.5
    assert score_grpo_task(good, task) > score_grpo_task(halluc, task)


def test_grpo_dsl_and_math_rewards() -> None:
    dsl_task = GRPOTask(
        task_id="dsl_1",
        category="dsl",
        question="Compute 12 * 15.",
        expected_answer="180",
        requires_tool=True,
    )
    good = RolloutTrace(
        question=dsl_task.question,
        rendered_text="",
        full_ids=[],
        assistant_mask=[],
        final_answer="180",
        tool_calls_raw=['calc(expr="12 * 15")'],
        tool_calls_valid=1,
        tool_calls_total=1,
        retrieved_doc_ids=set(),
        cited_doc_ids=[],
    )
    wrong = RolloutTrace(
        question=dsl_task.question,
        rendered_text="",
        full_ids=[],
        assistant_mask=[],
        final_answer="170",
        tool_calls_raw=['calc(expr="12 * 15")'],
        tool_calls_valid=1,
        tool_calls_total=1,
        retrieved_doc_ids=set(),
        cited_doc_ids=[],
    )
    assert score_grpo_task(good, dsl_task) > score_grpo_task(wrong, dsl_task)


def test_trace_to_turns_roundtrip() -> None:
    tr = RolloutTrace(
        question="What is 2+2?",
        full_ids=[],
        assistant_mask=[],
        rendered_text=(
            'System: sys\nUser: What is 2+2?\n'
            'Assistant: <|think|>Compute.<|/think|><|call|>calc(expr="2+2")<|/call|>\n'
            'Result: <|result|>4<|/result|>\n'
            'Assistant: 4'
        ),
        final_answer="4",
        tool_calls_raw=['calc(expr="2+2")'],
        tool_calls_valid=1,
        tool_calls_total=1,
        retrieved_doc_ids=set(),
        cited_doc_ids=[],
    )
    turns = _trace_to_turns(tr, "sys")
    assert [t["role"] for t in turns] == ["system", "user", "think", "call", "result", "assistant"]
    assert turns[3]["content"] == 'calc(expr="2+2")'
    assert turns[4]["content"] == "4"
    assert turns[5]["content"] == "4"
