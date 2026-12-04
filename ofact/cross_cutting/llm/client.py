# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the shared LLM client of the Assistants — one process-wide instance.

Reads model roles from .env and returns None when no api_key is configured,
so every caller silently degrades to the deterministic path (NF-1).

Optional .env settings (all with safe defaults):
    llm_models           comma-separated models offered in the review dialogs,
                         e.g. "Qwen/Qwen3-Coder-Next-FP8,nvidia/GLM-5.3-NVFP4"
                         (model_text, and model_vision if set, are always offered)
    model_vision         model for requests with images; optional — without
                         it image requests go to model_text
    llm_timeout          seconds per attempt (default 120)
    llm_max_retries      extra attempts after a failure (default 1; the SDK
                         default of 2 turned one hung 120 s request into 6 min)
    llm_disable_thinking "1" asks reasoning models (GLM, Qwen3, ...) to answer
                         without a thinking phase (vLLM ``chat_template_kwargs``);
                         only if the endpoint supports it (default off)
    llm_reasoning_effort "low" / "medium" / "high" (OpenAI parameter; optional)
    llm_max_tokens       upper bound for thinking + answer per request (optional)
    llm_parallel_requests  LLM blocks sent at the same time by the value
                         grouping dialog (default 4; 1 = one after another)
    llm_extra_body       JSON merged into every request body, e.g.
                         {"thinking": {"type": "disabled"}} (optional)
    llm_tool_calls       "native" (OpenAI tool calls), "json" (tools described in
                         the prompt, JSON answer) or "auto" (default): native for
                         models known to support it, else json (ADR 0044)

check_llm.py (repo root) measures which of these the endpoint honours.

Example: get_llm_client().complete([{"role": "user", "content": "hi"}])
"""

from __future__ import annotations

import json
import logging
import os
import time
from functools import lru_cache
from typing import Optional

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_TEXT = "Qwen/Qwen3-Coder-Next-FP8"


def _load_env() -> None:
    """Load .env once more if python-dotenv is installed (idempotent)."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def default_text_model() -> str:
    """The model used when a caller names none (``model_text``)."""
    _load_env()
    return os.getenv("model_text", _DEFAULT_MODEL_TEXT)


def available_models() -> list[str]:
    """Models offered for selection: ``llm_models``, ``model_text`` and, if
    set, ``model_vision`` (no built-in fallback names).

    Example (.env): ``llm_models=Qwen/Qwen3-Coder-Next-FP8,nvidia/GLM-5.3-NVFP4``
    """
    _load_env()
    configured = [
        name.strip() for name in os.getenv("llm_models", "").split(",") if name.strip()
    ]
    roles = [default_text_model(), os.getenv("model_vision", "")]
    return list(dict.fromkeys(name for name in configured + roles if name))


class FhGenieClient:
    """Routes text/vision by message content; strips unsupported response_format."""

    # models whose native tool calls were verified on the endpoint (E-024 T-0212 probe,
    # 2026-11-23: finish_reason "tool_calls", arguments as JSON)
    _TOOL_CALL_ALLOWLIST: frozenset = frozenset({"nvidia/GLM-5.3-NVFP4"})

    _STRUCTURED_OUTPUT_ALLOWLIST = frozenset(
        {
            "Qwen/Qwen3-Coder-Next-FP8",
            "MiniMaxAI/MiniMax-M2.5",
        }
    )

    def __init__(self) -> None:
        import openai

        self._model_text = os.getenv("model_text", _DEFAULT_MODEL_TEXT)
        # no vision model configured: image requests go to the text model
        self._model_vision = os.getenv("model_vision") or self._model_text
        # 120 s instead of the 600 s SDK default: a hung request fails the pass
        # fast; each retry repeats the full timeout, so worst case per request
        # is timeout * (max_retries + 1).
        self._timeout = float(os.getenv("llm_timeout", "120"))
        self._max_retries = int(os.getenv("llm_max_retries", "1"))
        self._disable_thinking = os.getenv("llm_disable_thinking", "0").strip() in (
            "1",
            "true",
            "yes",
        )
        self._reasoning_effort = os.getenv("llm_reasoning_effort", "").strip() or None
        max_tokens = os.getenv("llm_max_tokens", "").strip()
        self._max_tokens = int(max_tokens) if max_tokens else None
        raw_extra = os.getenv("llm_extra_body", "").strip()
        try:
            self._extra_body = json.loads(raw_extra) if raw_extra else {}
        except json.JSONDecodeError:
            logger.warning("llm_extra_body is not valid JSON — ignored: %r", raw_extra)
            self._extra_body = {}
        if self._disable_thinking:
            self._extra_body = {
                **self._extra_body,
                "chat_template_kwargs": {
                    **self._extra_body.get("chat_template_kwargs", {}),
                    "enable_thinking": False,
                },
            }
        self._client = openai.OpenAI(
            api_key=os.environ["api_key"],
            base_url=os.getenv("api_endpoint", "https://fhgenie.fraunhofer.de/v1"),
            timeout=self._timeout,
            max_retries=self._max_retries,
        )

    @staticmethod
    def _is_vision_request(messages: list[dict]) -> bool:
        """True if any message carries an image_url content block."""
        return any(
            isinstance(m.get("content"), list)
            and any(
                isinstance(c, dict) and c.get("type") == "image_url"
                for c in m["content"]
            )
            for m in messages
        )

    def complete(self, messages: list[dict], **kwargs) -> str:
        model = kwargs.get(
            "model",
            self._model_vision
            if self._is_vision_request(messages)
            else self._model_text,
        )
        response_format = kwargs.get("response_format")
        if model not in self._STRUCTURED_OUTPUT_ALLOWLIST:
            response_format = None
        # Debug prints for the E-009 gold probe — visible pre-logging-setup
        print(
            f"[llm] request  model={model}  messages={len(messages)}"
            f"  chars={sum(len(str(m.get('content'))) for m in messages)}"
            f"  temperature={kwargs.get('temperature')}"
            f"  timeout={self._timeout:.0f}s x{self._max_retries + 1}"
            f"{'  thinking=off' if self._disable_thinking else ''}"
            f"{f'  effort={self._reasoning_effort}' if self._reasoning_effort else ''}"
            f"{f'  max_tokens={self._max_tokens}' if self._max_tokens else ''}"
            f"{f'  extra_body={self._extra_body}' if self._extra_body else ''}"
        )
        started = time.monotonic()
        try:
            optional = {}
            if self._reasoning_effort:
                optional["reasoning_effort"] = self._reasoning_effort
            if self._max_tokens:
                optional["max_tokens"] = self._max_tokens
            resp = self._client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=kwargs.get("temperature", 0.2),
                response_format=response_format,
                extra_body=self._extra_body or None,
                **optional,
            )
        except Exception as exc:
            print(
                f"[llm] error  model={model}"
                f"  after={time.monotonic() - started:.1f}s  {type(exc).__name__}:"
                f" {exc}"
            )
            raise
        elapsed = time.monotonic() - started
        content = resp.choices[0].message.content
        print(
            f"[llm] response  model={model}  after={elapsed:.1f}s  status=ok"
            f"  chars={len(content or '')}"
            f"  finish={getattr(resp.choices[0], 'finish_reason', None)}"
            f"  tokens={getattr(getattr(resp, 'usage', None), 'total_tokens', None)}"
        )
        return content

    def tool_call_mode(self, model: Optional[str] = None) -> str:
        """``native`` or ``json`` for :meth:`complete_with_tools` (``llm_tool_calls``).

        Args:
            model: The model of the request; default ``model_text``.
        """
        mode = os.getenv("llm_tool_calls", "auto").strip().lower()
        if mode in ("native", "json"):
            return mode
        return (
            "native"
            if (model or self._model_text) in self._TOOL_CALL_ALLOWLIST
            else "json"
        )

    def complete_with_tools(self, messages: list[dict], tools: list, **kwargs):
        """One assistant turn with tools (ADR 0044): native tool calls or the JSON fallback.

        Args:
            messages: Chat messages (OpenAI format, incl. tool results).
            tools: ``assistant.llm.Tool`` objects.

        Returns:
            An ``assistant.llm.AssistantReply``.
        """
        from ofact.cross_cutting.llm.model import (
            AssistantReply,
            JsonToolFallback,
            ToolCall,
        )

        model = kwargs.get("model", self._model_text)
        if self.tool_call_mode(model) == "json":
            return JsonToolFallback(self).complete_with_tools(messages, tools, **kwargs)
        resp = self._client.chat.completions.create(
            model=model,
            messages=messages,
            tools=[tool.as_openai() for tool in tools],
            temperature=kwargs.get("temperature", 0.2),
            extra_body=self._extra_body or None,
        )
        message = resp.choices[0].message
        calls = []
        for call in getattr(message, "tool_calls", None) or []:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            calls.append(ToolCall(call.id, call.function.name, arguments))
        return AssistantReply(text=message.content, tool_calls=tuple(calls))


@lru_cache(maxsize=1)
def get_llm_client() -> Optional[FhGenieClient]:
    """Process-wide client, or None when the environment has no api_key."""
    _load_env()
    if not os.getenv("api_key"):
        logger.info("LLM: no api_key found — LLM disabled, deterministic only.")
        return None
    try:
        return FhGenieClient()
    except Exception as exc:
        logger.warning("LLM unavailable (%s) — deterministic only.", exc)
        return None
