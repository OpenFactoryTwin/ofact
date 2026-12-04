# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file pins the configuration behaviour of the LLM client before its move (E-028).

Characterisation tests (T-0264): model selection from the environment, request options,
vision routing, native tool calls and the client factory — offline, with a stubbed SDK
and without reading the ``.env`` (``_load_env`` is disabled, variables are set).

Usage example:
    pytest -q ofact/cross_cutting/llm/tests/test_client_characterisation.py
"""

import json
from types import SimpleNamespace

import pytest

import ofact.cross_cutting.llm.client as llm_client
from ofact.cross_cutting.llm.model import Tool
from ofact.cross_cutting.llm.client import FhGenieClient

_VARIABLES = (
    "api_key",
    "model_text",
    "model_vision",
    "llm_models",
    "llm_extra_body",
    "llm_disable_thinking",
    "llm_reasoning_effort",
    "llm_max_tokens",
    "llm_tool_calls",
)


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setattr(llm_client, "_load_env", lambda: None)
    for name in _VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("api_key", "unit-test-key")
    llm_client.get_llm_client.cache_clear()
    yield monkeypatch
    llm_client.get_llm_client.cache_clear()


class _Completions:
    def __init__(self, message):
        self.message = message
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=self.message, finish_reason="stop")],
            usage=SimpleNamespace(total_tokens=1),
        )


def _client(message=None) -> tuple[FhGenieClient, _Completions]:
    completions = _Completions(message or SimpleNamespace(content="ok"))
    client = FhGenieClient()
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def test_default_text_model_comes_from_the_environment(environment):
    assert llm_client.default_text_model() == llm_client._DEFAULT_MODEL_TEXT
    environment.setenv("model_text", "text-model")
    assert llm_client.default_text_model() == "text-model"


def test_available_models_lists_configured_and_role_models_once(environment):
    environment.setenv("llm_models", "a, text-model ,b")
    environment.setenv("model_text", "text-model")
    environment.setenv("model_vision", "vision-model")
    assert llm_client.available_models() == ["a", "text-model", "b", "vision-model"]


def test_invalid_extra_body_is_ignored(environment):
    environment.setenv("llm_extra_body", "{not json")
    assert FhGenieClient()._extra_body == {}


def test_disabled_thinking_is_merged_into_the_extra_body(environment):
    environment.setenv("llm_extra_body", '{"chat_template_kwargs": {"x": 1}, "y": 2}')
    environment.setenv("llm_disable_thinking", "yes")
    assert FhGenieClient()._extra_body == {
        "chat_template_kwargs": {"x": 1, "enable_thinking": False},
        "y": 2,
    }


def test_an_image_request_goes_to_the_vision_model(environment):
    environment.setenv("model_text", "text-model")
    environment.setenv("model_vision", "vision-model")
    client, completions = _client()
    image = [{"type": "image_url", "image_url": {"url": "data:"}}]
    client.complete([{"role": "user", "content": image}])
    client.complete([{"role": "user", "content": "text"}])
    assert [c["model"] for c in completions.calls] == ["vision-model", "text-model"]


def test_without_vision_model_images_go_to_the_text_model(environment):
    environment.setenv("model_text", "text-model")
    client, completions = _client()
    image = [{"type": "image_url", "image_url": {"url": "data:"}}]
    client.complete([{"role": "user", "content": image}])
    assert completions.calls[0]["model"] == "text-model"


def test_reasoning_effort_and_max_tokens_are_sent(environment):
    environment.setenv("llm_reasoning_effort", "low")
    environment.setenv("llm_max_tokens", "256")
    client, completions = _client()
    client.complete([{"role": "user", "content": "hi"}])
    assert completions.calls[0]["reasoning_effort"] == "low"
    assert completions.calls[0]["max_tokens"] == 256


def test_native_tool_calls_are_parsed_and_bad_arguments_become_empty(environment):
    environment.setenv("llm_tool_calls", "native")
    calls = [
        SimpleNamespace(
            id="c1", function=SimpleNamespace(name="search", arguments='{"q": "x"}')
        ),
        SimpleNamespace(id="c2", function=SimpleNamespace(name="other", arguments="{")),
    ]
    client, completions = _client(SimpleNamespace(content=None, tool_calls=calls))
    reply = client.complete_with_tools(
        [{"role": "user", "content": "?"}], [Tool("search", "Search.")]
    )
    assert [(c.name, c.arguments) for c in reply.tool_calls] == [
        ("search", {"q": "x"}),
        ("other", {}),
    ]
    assert completions.calls[0]["tools"][0]["function"]["name"] == "search"
    assert json.dumps(completions.calls[0]["tools"])


def test_without_api_key_there_is_no_client(environment):
    environment.delenv("api_key")
    assert llm_client.get_llm_client() is None
