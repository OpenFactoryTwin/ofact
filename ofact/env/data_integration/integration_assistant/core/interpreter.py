# SPDX-License-Identifier: Apache-2.0
"""
Understand phase: Interpreter ABC and InterpreterRegistry.

Determinism is a property of the concrete Interpreter, NOT the architecture.
Multiple interpreters can be registered per ContentType to form a fallback chain.
"""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ofact.env.data_integration.integration_assistant.core.classification import (
        ContentClassification,
        ContentType,
    )
    from ofact.env.data_integration.integration_assistant.core.proposal_base import (
        Proposal,
    )
    from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
        SourceSummary,
    )

logger = logging.getLogger(__name__)


class Interpreter:
    """
    Understand phase contract.

    Transforms a SourceSummary into a Proposal.
    Raise any exception to signal that the next interpreter in the chain
    should be tried (fallback mechanism).
    """

    def interpret(
        self,
        summary: "SourceSummary",
        classification: "ContentClassification",
        **kwargs: Any,
    ) -> "Proposal":
        """
        Interpret the source and return a Proposal.

        Raise to trigger the fallback to the next registered interpreter.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement interpret().")


class InterpreterRegistry:
    """
    Routes a ContentType to an ordered list of Interpreter instances.

    Registration order defines priority: first registered = highest priority.
    Multiple registrations for the same type form a fallback chain.

    Usage:
        registry = (
            InterpreterRegistry()
            .register(ContentType.STRUCTURED_MAPPING, DeterministicInterpreter())
            .register(ContentType.STRUCTURED_MAPPING, LLMInterpreter(client))
        )
    """

    def __init__(self) -> None:
        self._by_type: dict["ContentType", list[Interpreter]] = {}

    def register(
        self,
        content_type: "ContentType",
        interpreter: Interpreter,
    ) -> "InterpreterRegistry":
        """Register an interpreter (appended = lowest priority for this type)."""
        self._by_type.setdefault(content_type, []).append(interpreter)
        return self

    def get(self, content_type: "ContentType") -> list[Interpreter]:
        """Return all interpreters for *content_type* in priority order."""
        return list(self._by_type.get(content_type, []))

    def registered_types(self) -> list["ContentType"]:
        """All ContentTypes with at least one registered interpreter."""
        return list(self._by_type.keys())
