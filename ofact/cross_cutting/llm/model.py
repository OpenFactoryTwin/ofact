# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the LLM boundary of the Assistants with tool calls (ADR 0044, T-0212).

A client implements ``complete_with_tools(messages, tools) -> AssistantReply``: the reply
carries an answer text and / or tool calls. ``JsonToolFallback`` adds tool calls to any
text-only client (``complete(messages) -> str``) by describing the tools in the prompt and
reading a JSON answer; ``ScriptedLLM`` is the deterministic stub for tests.

Usage example:
    search = Tool("search_docs", "Search the docs.", {"type": "object",
                  "properties": {"query": {"type": "string"}}, "required": ["query"]})
    reply = JsonToolFallback(get_llm_client()).complete_with_tools(messages, [search])
    for call in reply.tool_calls:
        print(call.name, call.arguments)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol


@dataclass(frozen=True)
class Tool:
    """A function the LLM may call.

    Attributes:
        name: Unique tool name.
        description: What the tool does, for the LLM.
        parameters: JSON schema of the arguments (an "object" schema).
    """

    name: str
    description: str
    parameters: dict = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )

    def as_openai(self) -> dict:
        """The tool in the OpenAI ``tools`` format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ToolCall:
    """One call of a tool requested by the LLM."""

    id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class AssistantReply:
    """Answer text and / or tool calls of one LLM turn."""

    text: Optional[str] = None
    tool_calls: tuple[ToolCall, ...] = ()


class ToolCallingLLM(Protocol):
    """The LLM boundary of the assistant."""

    def complete_with_tools(
        self, messages: list[dict], tools: list[Tool], **kwargs: Any
    ) -> AssistantReply:
        """One LLM turn with the tools offered."""


def assistant_message(reply: AssistantReply) -> dict:
    """The assistant turn as a chat message (OpenAI format)."""
    message: dict = {"role": "assistant", "content": reply.text or ""}
    if reply.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments),
                },
            }
            for call in reply.tool_calls
        ]
    return message


def tool_result_message(call: ToolCall, content: str) -> dict:
    """The result of a tool call as a chat message (OpenAI format)."""
    return {"role": "tool", "tool_call_id": call.id, "content": content}


# ── JSON fallback for text-only clients ───────────────────────────────────────

_FALLBACK_PROMPT = (
    "You can call tools. Tools (name, description, JSON schema of the arguments):\n"
    "{tools}\n"
    "Answer with JSON only, either "
    '{{"tool_calls": [{{"name": <tool>, "arguments": {{...}}}}]}} to call tools, or '
    '{{"answer": <text>}} when you can answer.'
)


def _json_block(text: str) -> str:
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    return match.group(0) if match else (text or "")


def _plain(messages: list[dict]) -> list[dict]:
    """Messages without tool roles: tool results become user messages."""
    plain = []
    for message in messages:
        if message.get("role") == "tool":
            plain.append(
                {
                    "role": "user",
                    "content": f"Tool result: {message.get('content', '')}",
                }
            )
        elif message.get("tool_calls"):
            calls = [
                {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                for c in message["tool_calls"]
            ]
            plain.append(
                {"role": "assistant", "content": json.dumps({"tool_calls": calls})}
            )
        else:
            plain.append(
                {"role": message["role"], "content": message.get("content", "")}
            )
    return plain


class JsonToolFallback:
    """Tool calls for a text-only client through a JSON answer protocol."""

    def __init__(self, client: Any) -> None:
        """Wrap a client with ``complete(messages, **kwargs) -> str``."""
        self._client = client

    def complete_with_tools(
        self, messages: list[dict], tools: list[Tool], **kwargs: Any
    ) -> AssistantReply:
        description = "\n".join(
            f"- {t.name}: {t.description} Schema: {json.dumps(t.parameters)}"
            for t in tools
        )
        system = {
            "role": "system",
            "content": _FALLBACK_PROMPT.format(tools=description),
        }
        text = self._client.complete([system, *_plain(messages)], **kwargs)
        try:
            data = json.loads(_json_block(text))
        except (ValueError, TypeError):
            return AssistantReply(text=text)  # no JSON: take the text as the answer
        if not isinstance(data, dict):
            return AssistantReply(text=text)
        known = {t.name for t in tools}
        calls = tuple(
            ToolCall(
                id=f"call_{index}",
                name=call.get("name"),
                arguments=call.get("arguments") or {},
            )
            for index, call in enumerate(data.get("tool_calls") or [])
            if isinstance(call, dict) and call.get("name") in known
        )
        return AssistantReply(text=data.get("answer"), tool_calls=calls)


# ── stub for tests ────────────────────────────────────────────────────────────


class ScriptedLLM:
    """Deterministic stub: returns the scripted replies in order and records the requests."""

    def __init__(self, replies: list[AssistantReply]) -> None:
        self._replies = list(replies)
        self.requests: list[tuple[list[dict], list[Tool]]] = []

    def complete_with_tools(
        self, messages: list[dict], tools: list[Tool], **kwargs: Any
    ) -> AssistantReply:
        self.requests.append((list(messages), list(tools)))
        if not self._replies:
            return AssistantReply(text="(no scripted reply left)")
        return self._replies.pop(0)
