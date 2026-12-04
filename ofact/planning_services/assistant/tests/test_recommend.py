# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests recommendations as confirmable proposals (ADR 0044, T-0219).

The LLM is a stub: it reads a fact and proposes a measure; the code holds no
project-specific rule — it only validates and returns the proposal.

Usage example:
    pytest -q ofact/planning_services/assistant/tests/test_recommend.py
"""

import pytest

from ofact.cross_cutting.llm.loop import run_assistant
from ofact.cross_cutting.llm.model import (
    AssistantReply,
    ScriptedLLM,
    Tool,
    ToolCall,
)
from ofact.cross_cutting.llm.registry import ToolRegistry
from ofact.paths import ROOT_DIR
from ofact.planning_services.assistant.recommend import (
    RECOMMEND_RULES,
    register_recommend_tools,
)
from ofact.twin.repository_services.persistence import deserialize_state_model

_FACTORY = ROOT_DIR / "projects/t_shirt/models/state/t_shirt_factory.xlsx"
_FACT = {
    "resources": [
        {"resource": "Direct to Garment Printer", "utilization_percent": 93.0}
    ]
}


@pytest.fixture(scope="module")
def state_model():
    return deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )


@pytest.fixture
def registry(state_model) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        Tool("utilization", "Utilization per Resource."), lambda column: _FACT
    )
    register_recommend_tools(registry, lambda: state_model)
    return registry


def _call(tool_name, **arguments) -> AssistantReply:
    return AssistantReply(
        tool_calls=(ToolCall(f"c_{tool_name}", tool_name, arguments),)
    )


def _propose(**parameters) -> AssistantReply:
    return _call("propose_adaption", kind="new_resource", parameters=parameters)


def test_recommend_rules_reach_the_system_prompt(registry):
    llm = ScriptedLLM([AssistantReply(text="ok")])
    run_assistant(llm, registry, "?")
    assert RECOMMEND_RULES in llm.requests[0][0][0]["content"]


def test_bottleneck_in_the_facts_becomes_a_proposal_for_that_resource(
    registry, state_model
):
    before = len(state_model.get_all_resources())
    llm = ScriptedLLM(
        [
            _call("utilization", column="S1"),
            _propose(template="Direct to Garment Printer"),
            AssistantReply(text="The DTG printer is 93 % busy: add a second one."),
        ]
    )
    answer = run_assistant(llm, registry, "What should I change in S1?")
    assert [p.to_dict() for p in answer.proposals] == [
        {
            "kind": "new_resource",
            "name": "dtg_printer2_ws",
            "template": "dtg_printer_ws",
        }
    ]
    assert len(state_model.get_all_resources()) == before  # proposed, not applied


def test_unknown_resource_is_an_error_for_the_llm_not_a_proposal(registry):
    llm = ScriptedLLM(
        [
            _propose(template="laser cutter"),
            AssistantReply(text="-"),
        ]
    )
    answer = run_assistant(llm, registry, "?")
    assert answer.proposals == [] and answer.trace[0].error
    assert "laser cutter" in answer.trace[0].result


def test_validation_findings_are_an_error(registry):
    llm = ScriptedLLM(
        [
            _propose(template="dtg_printer_ws", name="dtg_printer_ws"),
            AssistantReply(text="-"),
        ]
    )
    answer = run_assistant(llm, registry, "?")
    assert answer.proposals == [] and answer.trace[0].error


def test_without_a_current_state_model_nothing_is_proposed():
    registry = ToolRegistry()
    register_recommend_tools(registry, lambda: None)
    result = registry.call(
        ToolCall(
            "c1",
            "propose_adaption",
            {"kind": "new_resource", "parameters": {"template": "dtg_printer_ws"}},
        )
    )
    assert result.error and "no current StateModel" in result.content


def test_the_proposal_tool_is_a_write_tool(registry):
    assert not registry.is_read_only("propose_adaption")
