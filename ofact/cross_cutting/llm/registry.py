# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the tool registry of the Assistants (ADR 0044, T-0213).

A tool is an LLM-facing ``Tool`` plus a handler. Read-only tools return facts; write tools
return a proposal (ADR 0043) and never apply anything — the loop collects the proposals
for the user's confirmation.

Usage example:
    registry = ToolRegistry()
    registry.register(Tool("search_docs", "Search the docs.", schema), search_docs)
    result = registry.call(ToolCall("c1", "search_docs", {"query": "Order"}))
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ofact.cross_cutting.llm.model import Tool, ToolCall


@dataclass(frozen=True)
class Source:
    """A cited place in the docs (or another source) a tool result rests on."""

    path: str
    heading: str = ""


@dataclass(frozen=True)
class RegisteredTool:
    """A tool with its handler.

    Attributes:
        tool: Name, description and JSON schema for the LLM.
        handler: Called with the arguments as keywords.
        read_only: False for tools whose result is a proposal to confirm.
        cite: Optional; returns the sources of a result (a tool that cites).
    """

    tool: Tool
    handler: Callable[..., Any]
    read_only: bool = True
    cite: Optional[Callable[[Any], list[Source]]] = None


@dataclass(frozen=True)
class ToolResult:
    """The outcome of one tool call."""

    content: str
    proposal: Any = None
    error: bool = False
    sources: tuple[Source, ...] = ()
    cites: bool = False


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


class ToolRegistry:
    """The tools offered to the LLM, by name."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}
        self._instructions: list[str] = []

    def register(
        self,
        tool: Tool,
        handler: Callable[..., Any],
        read_only: bool = True,
        cite: Optional[Callable[[Any], list[Source]]] = None,
    ) -> None:
        """Add a tool; a second tool with the same name replaces the first."""
        self._tools[tool.name] = RegisteredTool(tool, handler, read_only, cite)

    def add_instructions(self, text: str) -> None:
        """Add rules for the LLM that belong to registered tools (system prompt)."""
        if text not in self._instructions:
            self._instructions.append(text)

    def instructions(self) -> str:
        """The rules of all capabilities, one paragraph each."""
        return "\n\n".join(self._instructions)

    def tools(self) -> list[Tool]:
        """The tools in registration order."""
        return [registered.tool for registered in self._tools.values()]

    def is_read_only(self, name: str) -> bool:
        """True if the tool only reads (unknown tools count as read-only)."""
        registered = self._tools.get(name)
        return registered is None or registered.read_only

    def call(self, call: ToolCall) -> ToolResult:
        """Run a tool call; errors are returned as text for the LLM, never raised."""
        registered = self._tools.get(call.name)
        if registered is None:
            return ToolResult(f"Error: unknown tool '{call.name}'.", error=True)
        try:
            value = registered.handler(**call.arguments)
        except Exception as exc:  # the LLM gets the error and may retry
            return ToolResult(f"Error: {type(exc).__name__}: {exc}", error=True)
        if registered.read_only:
            sources = tuple(registered.cite(value)) if registered.cite else ()
            return ToolResult(
                _as_text(value), sources=sources, cites=registered.cite is not None
            )
        return ToolResult(
            "Proposal created; it is shown to the user for confirmation: "
            + _as_text(getattr(value, "to_dict", lambda: value)()),
            proposal=value,
        )
