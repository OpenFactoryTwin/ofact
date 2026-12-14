# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the error messages of a failed LLM call in propose_integration.

Usage example:
    pytest -q ofact/env/data_integration/tests/integration_assistant/test_propose_integration_errors.py
"""

import pytest

from ofact.env.data_integration.integration_assistant.capabilities.agent_tools import (
    propose_integration,
)
from ofact.env.data_integration.tests.integration_assistant.fixtures import (
    event_log_summary,
)


class _StatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"Error code: {status_code}")
        self.status_code = status_code


class APIConnectionError(Exception):
    pass


class _FailingClient:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def complete(self, messages, **kwargs) -> str:
        raise self._exc


def _failure_message(exc: Exception) -> str:
    with pytest.raises(RuntimeError) as raised:
        propose_integration(event_log_summary(), _FailingClient(exc))
    return str(raised.value)


def test_rejected_api_key_is_named():
    message = _failure_message(_StatusError(401))
    assert "API key was rejected - check api_key in .env (HTTP 401)" in message


def test_unknown_model_is_named():
    message = _failure_message(_StatusError(404))
    assert "model or endpoint not found" in message
    assert "(HTTP 404)" in message


def test_server_failure_is_named():
    assert "LLM server failed - retry later (HTTP 503)" in _failure_message(
        _StatusError(503)
    )


def test_unreachable_endpoint_is_named():
    message = _failure_message(APIConnectionError("Connection error."))
    assert "LLM endpoint is unreachable" in message


def test_openai_status_error_keeps_its_cause():
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    request = httpx.Request("POST", "https://llm.invalid/v1/chat/completions")
    response = httpx.Response(401, request=request)
    error = openai.AuthenticationError("Invalid key", response=response, body=None)

    message = _failure_message(error)

    assert "API key was rejected" in message
    assert "[AuthenticationError: Invalid key]" in message
