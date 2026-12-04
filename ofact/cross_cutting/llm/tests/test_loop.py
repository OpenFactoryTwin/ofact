# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the tool registry and the bounded agent loop (ADR 0044, T-0213).

Usage example:
    pytest -q ofact/cross_cutting/llm/tests/test_loop.py
"""

from dataclasses import dataclass

from ofact.cross_cutting.llm.model import (
    AssistantReply,
    ScriptedLLM,
    Tool,
    ToolCall,
)
from ofact.cross_cutting.llm.loop import (
    SYSTEM_PROMPT,
    LoopLimits,
    run_assistant,
)
from ofact.cross_cutting.llm.registry import ToolRegistry

_SEARCH = Tool("search_docs", "Search the docs.")
_PROPOSE = Tool("propose_adaption", "Propose a StateModel adaption.")


@dataclass
class _Proposal:
    name: str
    applied: bool = False

    def to_dict(self):
        return {"kind": "new_resource", "name": self.name}


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(_SEARCH, lambda query: {"section": f"glossary: {query}"})
    registry.register(_PROPOSE, lambda name: _Proposal(name), read_only=False)
    return registry


def _call(tool_name, **arguments):
    return AssistantReply(
        tool_calls=(ToolCall(f"c_{tool_name}", tool_name, arguments),)
    )


def test_answer_without_tools_needs_one_step():
    answer = run_assistant(
        ScriptedLLM([AssistantReply(text="Hello")]), _registry(), "Hi"
    )
    assert (answer.text, answer.steps, answer.trace) == ("Hello", 1, [])


def test_tool_result_reaches_the_llm_and_the_trace():
    llm = ScriptedLLM([_call("search_docs", query="Order"), AssistantReply(text="ok")])
    answer = run_assistant(llm, _registry(), "What is an Order?")
    assert answer.trace[0].name == "search_docs"
    assert "glossary: Order" in llm.requests[1][0][-1]["content"]
    assert answer.text == "ok"


def test_write_tool_gives_a_proposal_that_is_not_applied():
    llm = ScriptedLLM([_call("propose_adaption", name="dtg2"), AssistantReply(text="")])
    answer = run_assistant(llm, _registry(), "Add a printer")
    assert [p.name for p in answer.proposals] == ["dtg2"]
    assert not answer.proposals[0].applied
    assert answer.trace[0].result.startswith("Proposal created")


def test_tool_error_is_reported_to_the_llm_not_raised():
    llm = ScriptedLLM([_call("search_docs", wrong="x"), AssistantReply(text="sorry")])
    answer = run_assistant(llm, _registry(), "?")
    assert answer.trace[0].error and answer.trace[0].result.startswith("Error")
    assert answer.text == "sorry"


def test_unknown_tool_is_an_error_result():
    llm = ScriptedLLM([_call("delete_all"), AssistantReply(text="done")])
    assert run_assistant(llm, _registry(), "?").trace[0].error


def test_loop_stops_at_max_steps():
    llm = ScriptedLLM([_call("search_docs", query="x")] * 10)
    answer = run_assistant(llm, _registry(), "?", limits=LoopLimits(max_steps=3))
    assert (answer.stopped_by, answer.steps) == ("steps", 3)


def _clock(*ticks):
    """Fake clock: the given ticks, then the last one again."""
    values = list(ticks)
    return lambda: values.pop(0) if len(values) > 1 else values[0]


def test_loop_stops_at_the_time_budget():
    # first request 100 s → budget capped at the ceiling of 50 s
    llm = ScriptedLLM([_call("search_docs", query="x")] * 5)
    answer = run_assistant(
        llm,
        _registry(),
        "?",
        limits=LoopLimits(max_seconds=10, ceiling_seconds=50),
        clock=_clock(0.0, 0.0, 100.0),
    )
    assert answer.stopped_by == "seconds" and answer.steps == 1


def test_a_fast_llm_keeps_the_base_budget():
    limits = LoopLimits(max_steps=6, max_seconds=90, ceiling_seconds=300)
    assert limits.budget(first_request_seconds=2) == 90


def test_a_slow_llm_gets_a_larger_budget_up_to_the_ceiling():
    limits = LoopLimits(max_steps=6, max_seconds=90, ceiling_seconds=300)
    assert limits.budget(first_request_seconds=30) == 180
    assert limits.budget(first_request_seconds=80) == 300


def test_the_budget_follows_the_first_request():
    llm = ScriptedLLM([_call("search_docs", query="x"), AssistantReply(text="ok")])
    answer = run_assistant(
        llm,
        _registry(),
        "?",
        limits=LoopLimits(max_steps=6, max_seconds=90, ceiling_seconds=300),
        clock=_clock(0.0, 0.0, 30.0, 60.0, 60.0),
    )
    assert answer.budget_seconds == 180 and answer.text == "ok"


def test_a_stop_names_the_prepared_proposals():
    llm = ScriptedLLM([_call("propose_adaption", name="dtg2")] * 5)
    answer = run_assistant(llm, _registry(), "?", limits=LoopLimits(max_steps=1))
    assert answer.stopped_by == "steps" and "1 proposal(s) were prepared" in answer.text


def test_loop_stops_at_max_tokens():
    registry = ToolRegistry()
    registry.register(_SEARCH, lambda query: "x" * 4000)
    llm = ScriptedLLM([_call("search_docs", query="x")] * 10)
    answer = run_assistant(llm, registry, "?", limits=LoopLimits(max_tokens=1500))
    assert answer.stopped_by == "tokens"


def test_long_tool_results_are_cut():
    registry = ToolRegistry()
    registry.register(_SEARCH, lambda query: "y" * 10_000)
    llm = ScriptedLLM([_call("search_docs", query="x"), AssistantReply(text="ok")])
    answer = run_assistant(llm, registry, "?", limits=LoopLimits(max_result_chars=100))
    assert len(answer.trace[0].result) == 100


def test_page_context_and_english_prompt_are_sent():
    llm = ScriptedLLM([AssistantReply(text="ok")])
    run_assistant(llm, _registry(), "?", context="page: Scenario Analytics")
    system = llm.requests[0][0][0]["content"]
    assert system.startswith(SYSTEM_PROMPT) and "Scenario Analytics" in system
    assert "English" in SYSTEM_PROMPT
