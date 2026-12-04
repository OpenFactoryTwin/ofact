# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the LLM boundary of the Factotum assistant (ADR 0044, T-0212).

No network: the OpenAI client and text-only clients are replaced at the boundary.

Usage example:
    pytest -q ofact/cross_cutting/llm/tests/test_model.py
"""

import json
from types import SimpleNamespace

import pytest

from ofact.cross_cutting.llm.model import (
    AssistantReply,
    JsonToolFallback,
    ScriptedLLM,
    Tool,
    ToolCall,
    assistant_message,
    tool_result_message,
)
from ofact.cross_cutting.llm.client import FhGenieClient

_SEARCH = Tool(
    "search_docs",
    "Search the docs.",
    {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
)


class _TextClient:
    """Text-only client boundary: returns a fixed answer, records the messages."""

    def __init__(self, answer: str):
        self.answer = answer
        self.messages = None

    def complete(self, messages, **kwargs):
        self.messages = messages
        return self.answer


def _openai_stub(message):
    created = {}

    def create(**kwargs):
        created.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return client, created


def _fhgenie(client, model="nvidia/GLM-5.3-NVFP4") -> FhGenieClient:
    instance = object.__new__(FhGenieClient)
    instance._client = client
    instance._model_text = model
    instance._extra_body = {}
    return instance


def test_tool_in_openai_format():
    assert _SEARCH.as_openai()["function"]["name"] == "search_docs"


def test_fallback_reads_tool_calls_from_json():
    client = _TextClient(
        'Sure: {"tool_calls": [{"name": "search_docs", "arguments": {"query": "Order"}}]}'
    )
    reply = JsonToolFallback(client).complete_with_tools(
        [{"role": "user", "content": "What is an Order?"}], [_SEARCH]
    )
    assert reply.tool_calls == (ToolCall("call_0", "search_docs", {"query": "Order"}),)
    assert "search_docs" in client.messages[0]["content"]


def test_fallback_reads_an_answer():
    reply = JsonToolFallback(
        _TextClient('{"answer": "An Order is ..."}')
    ).complete_with_tools([{"role": "user", "content": "?"}], [_SEARCH])
    assert (reply.text, reply.tool_calls) == ("An Order is ...", ())


def test_fallback_without_json_takes_the_text():
    reply = JsonToolFallback(_TextClient("plain text")).complete_with_tools(
        [], [_SEARCH]
    )
    assert reply.text == "plain text"


def test_fallback_ignores_unknown_tools():
    client = _TextClient('{"tool_calls": [{"name": "delete_all", "arguments": {}}]}')
    assert JsonToolFallback(client).complete_with_tools([], [_SEARCH]).tool_calls == ()


def test_fallback_turns_tool_results_into_plain_messages():
    call = ToolCall("call_0", "search_docs", {"query": "Order"})
    history = [
        {"role": "user", "content": "?"},
        assistant_message(AssistantReply(tool_calls=(call,))),
        tool_result_message(call, "glossary: Order ..."),
    ]
    client = _TextClient('{"answer": "ok"}')
    JsonToolFallback(client).complete_with_tools(history, [_SEARCH])
    roles = [m["role"] for m in client.messages]
    assert "tool" not in roles and client.messages[-1]["content"].startswith(
        "Tool result"
    )


def test_native_tool_calls_are_parsed(monkeypatch):
    monkeypatch.setenv("llm_tool_calls", "native")
    call = SimpleNamespace(
        id="c1",
        function=SimpleNamespace(name="search_docs", arguments='{"query": "KPI"}'),
    )
    client, created = _openai_stub(SimpleNamespace(content=None, tool_calls=[call]))
    reply = _fhgenie(client).complete_with_tools(
        [{"role": "user", "content": "?"}], [_SEARCH]
    )
    assert reply.tool_calls == (ToolCall("c1", "search_docs", {"query": "KPI"}),)
    assert created["tools"][0]["function"]["name"] == "search_docs"


def test_auto_mode_is_native_only_for_verified_models(monkeypatch):
    monkeypatch.delenv("llm_tool_calls", raising=False)
    client = _fhgenie(None, model="Qwen/Qwen3-Coder-Next-FP8")
    assert client.tool_call_mode() == "json"
    assert client.tool_call_mode("nvidia/GLM-5.3-NVFP4") == "native"


@pytest.mark.parametrize("mode", ["native", "json"])
def test_mode_can_be_forced(monkeypatch, mode):
    monkeypatch.setenv("llm_tool_calls", mode)
    assert _fhgenie(None).tool_call_mode() == mode


def test_scripted_llm_replays_and_records():
    llm = ScriptedLLM([AssistantReply(text="one")])
    assert (
        llm.complete_with_tools([{"role": "user", "content": "x"}], [_SEARCH]).text
        == "one"
    )
    assert llm.complete_with_tools([], []).text.startswith("(no scripted reply")
    assert json.dumps(llm.requests[0][0]).count("x") == 1
