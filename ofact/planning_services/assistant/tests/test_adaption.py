# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the Act tools of the assistant (ADR 0044, T-0220).

Usage example:
    pytest -q ofact/planning_services/assistant/tests/test_adaption.py
"""

import pytest

from ofact.cross_cutting.llm.loop import run_assistant
from ofact.cross_cutting.llm.model import (
    AssistantReply,
    ScriptedLLM,
    ToolCall,
)
from ofact.cross_cutting.llm.registry import ToolRegistry
from ofact.paths import ROOT_DIR
from ofact.planning_services.assistant.adaption import (
    ACT_RULES,
    register_adaption_tools,
)
from ofact.twin.repository_services.persistence import deserialize_state_model

_FACTORY = ROOT_DIR / "projects/t_shirt/models/state/t_shirt_factory.xlsx"


@pytest.fixture(scope="module")
def state_model():
    return deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )


@pytest.fixture
def registry(state_model) -> ToolRegistry:
    registry = ToolRegistry()
    register_adaption_tools(registry, lambda: state_model)
    return registry


def _propose(registry, kind, **parameters):
    return registry.call(
        ToolCall("c1", "propose_adaption", {"kind": kind, "parameters": parameters})
    )


def test_kinds_are_listed_read_only_with_their_schema(registry):
    result = registry.call(ToolCall("c1", "list_adaption_kinds", {}))
    assert registry.is_read_only("list_adaption_kinds")
    assert '"kind": "new_resource"' in result.content
    assert '"required": ["name"]' in result.content


def test_llm_picks_a_kind_and_fills_it(registry, state_model):
    before = len(state_model.get_all_resources())
    llm = ScriptedLLM(
        [
            AssistantReply(tool_calls=(ToolCall("c1", "list_adaption_kinds", {}),)),
            AssistantReply(
                tool_calls=(
                    ToolCall(
                        "c2",
                        "propose_adaption",
                        {
                            "kind": "new_resource",
                            "parameters": {"template": "Screen Printer"},
                        },
                    ),
                )
            ),
            AssistantReply(text="Proposed a second screen printer."),
        ]
    )
    answer = run_assistant(llm, registry, "Add another screen printer")
    assert answer.proposals[0].to_dict()["template"] == "screen_printer_ws"
    assert len(state_model.get_all_resources()) == before  # not applied


def test_act_rules_reach_the_system_prompt(registry):
    llm = ScriptedLLM([AssistantReply(text="ok")])
    run_assistant(llm, registry, "?")
    assert ACT_RULES in llm.requests[0][0][0]["content"]


def test_unknown_kind_is_an_error(registry):
    result = _propose(registry, "teleport", name="x")
    assert result.error and "list_adaption_kinds" in result.content


def test_unknown_parameter_is_an_error(registry):
    result = _propose(registry, "new_resource", template="dtg_printer_ws", colour="red")
    assert result.error and "colour" in result.content


def test_findings_are_an_error(registry):
    result = _propose(
        registry, "new_resource", name="x_ws"
    )  # no template, no attributes
    assert result.error and "without template required" in result.content
