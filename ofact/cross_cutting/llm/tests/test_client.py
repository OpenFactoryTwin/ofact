# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the offline test module for the LLM client.

Usage example: ``pytest ofact/cross_cutting/llm/tests/test_client.py``
runs the ``complete()`` contract (content, allowlist stripping, debug prints)
against a stubbed SDK client, and pins the bounded request timeout, without any
network access.
"""

from types import SimpleNamespace

import pytest

from ofact.cross_cutting.llm.client import FhGenieClient


def _fake_sdk_response(content: str) -> SimpleNamespace:
    """Build the small response surface ``complete()`` reads."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(total_tokens=42),
    )


class _FakeCompletions:
    """Stand-in for ``openai.resources.chat.completions``."""

    def __init__(self, response=None, error=None):
        self._response = response
        self._error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._response


def _client_with_fake(monkeypatch, completions: _FakeCompletions) -> FhGenieClient:
    monkeypatch.setenv("api_key", "unit-test-key")
    client = FhGenieClient()
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client


def test_client_sets_bounded_request_timeout(monkeypatch):
    monkeypatch.setenv("api_key", "unit-test-key")

    client = FhGenieClient()

    assert client._client.timeout == 120.0


def test_complete_returns_content_and_prints_envelope(monkeypatch, capsys):
    fake = _FakeCompletions(response=_fake_sdk_response('{"a": "b"}'))
    client = _client_with_fake(monkeypatch, fake)
    messages = [{"role": "user", "content": "hello"}]

    result = client.complete(messages, temperature=0.0)

    out = capsys.readouterr().out
    assert result == '{"a": "b"}'
    assert "[llm] request" in out
    assert "[llm] response" in out
    assert "status=ok" in out
    assert "finish=stop" in out
    assert "tokens=42" in out


def test_complete_prints_error_and_reraises(monkeypatch, capsys):
    fake = _FakeCompletions(error=RuntimeError("boom"))
    client = _client_with_fake(monkeypatch, fake)

    with pytest.raises(RuntimeError, match="boom"):
        client.complete([{"role": "user", "content": "x"}])

    out = capsys.readouterr().out
    assert "[llm] error" in out
    assert "RuntimeError" in out
    assert "boom" in out


def test_complete_strips_response_format_outside_allowlist(monkeypatch):
    fake = _FakeCompletions(response=_fake_sdk_response("ok"))
    client = _client_with_fake(monkeypatch, fake)

    client.complete(
        [{"role": "user", "content": "x"}],
        model="some/other-model",
        response_format={"type": "json_object"},
    )

    assert fake.calls[0]["model"] == "some/other-model"
    assert fake.calls[0]["response_format"] is None


def test_complete_keeps_response_format_for_allowlisted_model(monkeypatch):
    fake = _FakeCompletions(response=_fake_sdk_response("ok"))
    client = _client_with_fake(monkeypatch, fake)

    client.complete(
        [{"role": "user", "content": "x"}],
        model="Qwen/Qwen3-Coder-Next-FP8",
        response_format={"type": "json_object"},
    )

    assert fake.calls[0]["response_format"] == {"type": "json_object"}
