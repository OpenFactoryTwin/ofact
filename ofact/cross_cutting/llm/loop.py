# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the bounded Assistant Loop (ADR 0044, T-0213; ADR 0046 location).

The LLM is called with the registered tools until it answers without tool calls or a
limit (steps, estimated tokens, seconds) is reached. Every tool call is traced; proposals
of write tools are collected, never applied.

Usage example:
    answer = run_assistant(llm, registry, "What is an Order?", context="page: Factotum")
    print(answer.text, [entry.name for entry in answer.trace])
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ofact.cross_cutting.llm.model import (
    ToolCallingLLM,
    assistant_message,
    tool_result_message,
)
from ofact.cross_cutting.llm.registry import Source, ToolRegistry

SYSTEM_PROMPT = (
    "You are the Factotum, the assistant of the OFacT digital twin software. "
    "Answer in English, concisely. Use the tools to look up facts; do not invent numbers, "
    "terms or features. Use only the terms of the OFacT glossary. Changes to the model are "
    "only proposed through write tools; the user confirms them."
)


@dataclass(frozen=True)
class LoopLimits:
    """Upper bounds of one assistant answer.

    Attributes:
        max_steps: LLM calls per answer.
        max_tokens: Estimated context size (characters / 4) before the loop stops.
        max_seconds: Base wall-clock time per answer (the budget's minimum).
        ceiling_seconds: Maximum wall-clock time per answer.
        max_result_chars: Tool results are cut to this length.

    The time budget follows the speed of the LLM (T-0227): after the first request it is
    that request's duration × ``max_steps``, at least ``max_seconds`` and at most
    ``ceiling_seconds``.
    """

    max_steps: int = 6
    max_tokens: int = 24_000
    max_seconds: float = 90.0
    ceiling_seconds: float = 300.0
    max_result_chars: int = 4_000

    def budget(self, first_request_seconds: float) -> float:
        """Time budget of an answer once the first request took the given seconds."""
        adaptive = first_request_seconds * self.max_steps
        return min(self.ceiling_seconds, max(self.max_seconds, adaptive))


@dataclass(frozen=True)
class TraceEntry:
    """One tool call of an answer."""

    name: str
    arguments: dict
    result: str
    error: bool = False


NOT_FOUND = "No source was found in the OFacT documentation for this question."


@dataclass
class AssistantAnswer:
    """The answer text, the trace of tool calls, the proposals and the sources."""

    text: str
    trace: list[TraceEntry] = field(default_factory=list)
    proposals: list[Any] = field(default_factory=list)
    stopped_by: Optional[str] = None
    steps: int = 0
    budget_seconds: Optional[float] = None
    sources: list[Source] = field(default_factory=list)
    searched: bool = False

    def cited_sources(self) -> list[Source]:
        """Sources named in the answer (file name or heading), else all consulted."""
        text = self.text.lower()
        cited = [
            s
            for s in self.sources
            if s.path.rsplit("/", 1)[-1].lower() in text
            or (s.heading and s.heading.lower() in text)
        ]
        return cited or list(self.sources)


def _estimated_tokens(messages: list[dict]) -> int:
    return sum(len(str(m.get("content") or "")) for m in messages) // 4


_STOP_TEXT = {
    "steps": "I stopped after the maximum number of steps without a final answer.",
    "tokens": "I stopped because the collected context became too large.",
    "seconds": "I stopped because the answer took too long.",
}


def run_assistant(
    llm: ToolCallingLLM,
    registry: ToolRegistry,
    question: str,
    context: str = "",
    history: Optional[list[dict]] = None,
    limits: LoopLimits = LoopLimits(),
    clock: Callable[[], float] = time.monotonic,
) -> AssistantAnswer:
    """Answer a question with tools, within the limits.

    Args:
        llm: The LLM boundary.
        registry: The tools offered.
        question: The user's message.
        context: Page context (page, project, models) as text.
        history: Earlier chat turns (role / content).
        limits: Upper bounds of the loop.
        clock: Time source in seconds (replaced in tests).

    Returns:
        The answer; ``stopped_by`` names the limit that ended the loop, if any.
    """
    instructions = registry.instructions()
    system = (
        SYSTEM_PROMPT
        + (f"\n\n{instructions}" if instructions else "")
        + (f"\n\nCurrent page context:\n{context}" if context else "")
    )
    messages = [
        {"role": "system", "content": system},
        *(history or []),
        {"role": "user", "content": question},
    ]
    answer = AssistantAnswer(text="", budget_seconds=limits.max_seconds)
    started = clock()
    while True:
        if answer.steps >= limits.max_steps:
            answer.stopped_by = "steps"
        elif _estimated_tokens(messages) > limits.max_tokens:
            answer.stopped_by = "tokens"
        elif clock() - started > answer.budget_seconds:
            answer.stopped_by = "seconds"
        if answer.stopped_by:
            answer.text = _STOP_TEXT[answer.stopped_by]
            if answer.proposals:  # prepared proposals stay; say so (T-0227)
                answer.text += (
                    f" {len(answer.proposals)} proposal(s) were prepared; "
                    "see the card(s) below."
                )
            return answer
        reply = llm.complete_with_tools(messages, registry.tools())
        if answer.steps == 0:  # the first request sets the time budget (T-0227)
            answer.budget_seconds = limits.budget(clock() - started)
        answer.steps += 1
        if not reply.tool_calls:
            answer.text = reply.text or ""
            # a search without any source must not end in an unsourced answer
            if answer.searched and not answer.sources and NOT_FOUND not in answer.text:
                answer.text = (answer.text + "\n\n" + NOT_FOUND).strip()
            return answer
        messages.append(assistant_message(reply))
        for call in reply.tool_calls:
            result = registry.call(call)
            content = result.content[: limits.max_result_chars]
            answer.trace.append(
                TraceEntry(call.name, call.arguments, content, result.error)
            )
            if result.proposal is not None:
                answer.proposals.append(result.proposal)
            answer.searched = answer.searched or result.cites
            answer.sources.extend(s for s in result.sources if s not in answer.sources)
            messages.append(tool_result_message(call, content))
