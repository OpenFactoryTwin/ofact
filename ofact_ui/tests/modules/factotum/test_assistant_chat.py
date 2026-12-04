# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the assistant behind the Factotum chat (ADR 0044, T-0214).

The LLM is a stub; the current StateModel is the hand-made t_shirt factory.

Usage example:
    pytest -q ofact_ui/tests/modules/factotum/test_assistant_chat.py
"""

from pathlib import Path

import pytest

from ofact.cross_cutting.llm.model import (
    AssistantReply,
    ScriptedLLM,
)
from ofact.cross_cutting.llm.loop import TraceEntry
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.factotum.agent import assistant_reply, page_context
from ofact_ui.modules.factotum.panel import chat_window, sources_list, trace_details
from ofact_ui.modules.shared import current_state_model

_FACTORY = (
    Path(__file__).resolve().parents[4]
    / "projects/t_shirt/models/state/t_shirt_factory.xlsx"
)


@pytest.fixture
def current():
    state_model = deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )
    current_state_model.set_current(state_model, "t_shirt_factory", _FACTORY)
    yield state_model
    current_state_model.clear()


def _ids(component) -> set:
    found = {getattr(component, "id", None)}
    children = getattr(component, "children", None)
    for child in children if isinstance(children, list) else [children]:
        if child is not None and not isinstance(child, str):
            found |= _ids(child)
    return found


class _FailingLLM:
    def complete_with_tools(self, messages, tools, **kwargs):
        raise ConnectionError("endpoint down")


def test_page_context_names_page_and_current_state_model(current):
    context = page_context({"path": "/scenario-analytics", "title": "OFacT"})
    assert "/scenario-analytics" in context
    assert "t_shirt_factory" in context
    assert f"{len(current.get_all_resources())} Resources" in context


def test_page_context_without_state_model():
    current_state_model.clear()
    assert "none loaded" in page_context()


def test_assistant_gets_question_context_and_history(current):
    llm = ScriptedLLM([AssistantReply(text="An Order is ...")])
    history = [{"role": "user", "text": "hi"}, {"role": "agent", "text": "hello"}]
    answer, trace, _, _ = assistant_reply("What is an Order?", history, llm=llm)
    messages = llm.requests[0][0]
    assert answer == "An Order is ..." and trace == []
    assert "t_shirt_factory" in messages[0]["content"]
    assert [m["role"] for m in messages[1:]] == ["user", "assistant", "user"]


def test_without_llm_the_deterministic_replies_stay():
    assert assistant_reply("hi", [], llm=_NoTools()) is None


class _NoTools:
    def complete(self, messages, **kwargs):
        return "text only"


def test_unreachable_llm_gives_a_message_not_an_error(current):
    answer, trace, _, _ = assistant_reply("?", [], llm=_FailingLLM())
    assert "not reachable" in answer and trace == []


def test_trace_is_collapsible():
    details = trace_details([TraceEntry("search_docs", {"query": "Order"}, "...")])
    assert details.children[0].children == "1 tool call(s)"


def test_chat_window_has_the_page_store():
    assert "factotum-store-page" in _ids(chat_window())


def test_without_llm_the_docs_are_searched_directly():
    from ofact_ui.modules.factotum.agent import respond

    answer = respond("What is a Process Execution?", [])
    assert answer.startswith("Dazu steht in der Dokumentation")
    assert "12-glossary.md § Process Execution" in answer


def test_assistant_answer_carries_its_sources(current):
    from ofact.cross_cutting.llm.model import ToolCall

    llm = ScriptedLLM(
        [
            AssistantReply(
                tool_calls=(ToolCall("c1", "search_docs", {"query": "Resource"}),)
            ),
            AssistantReply(text="See 12-glossary.md."),
        ]
    )
    _, trace, sources, _ = assistant_reply("What is a Resource?", [], llm=llm)
    assert trace[0].name == "search_docs"
    assert any(s.path.endswith("12-glossary.md") for s in sources)


def test_sources_are_listed_under_the_answer():
    from ofact.cross_cutting.llm.registry import Source

    block = sources_list([Source("docs/architecture/12-glossary.md", "Resource")])
    assert block.children[1].children[0].children == (
        "docs/architecture/12-glossary.md § Resource"
    )


def test_a_recommended_measure_is_confirmed_through_the_card(current):
    from ofact.cross_cutting.llm.model import ToolCall
    from ofact_ui.modules.factotum.agent import apply_adaption

    llm = ScriptedLLM(
        [
            AssistantReply(
                tool_calls=(
                    ToolCall(
                        "c1",
                        "propose_adaption",
                        {
                            "kind": "new_resource",
                            "parameters": {"template": "dtg_printer_ws"},
                        },
                    ),
                )
            ),
            AssistantReply(text="A second DTG printer relieves the bottleneck."),
        ]
    )
    _, _, _, payloads = assistant_reply("What should I change?", [], llm=llm)
    assert payloads == [
        {
            "kind": "new_resource",
            "name": "dtg_printer2_ws",
            "template": "dtg_printer_ws",
        }
    ]
    payload = payloads[0]
    assert apply_adaption(payload).startswith("Übernommen: dtg_printer2_ws")
