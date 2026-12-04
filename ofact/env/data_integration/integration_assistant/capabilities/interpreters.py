# SPDX-License-Identifier: Apache-2.0
"""
Concrete Classifier and Interpreter implementations for the Data Integration Assistant pipeline.

These are the first-party implementations for STRUCTURED_MAPPING content.
They wrap the existing DeterministicMappingHandler and LLM proposal logic
as pluggable Interpreter instances — no logic is duplicated.

Adding a new capability (e.g. ProcessNarrativeInterpreter) follows the same
pattern: implement Interpreter.interpret() and register it in the registry.
"""

from __future__ import annotations

import logging
from typing import Any

from ofact.env.data_integration.integration_assistant.core.classification import (
    ContentClassification,
    ContentType,
    Classifier,
)
from ofact.env.data_integration.integration_assistant.core.interpreter import (
    Interpreter,
)
from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
    SourceModality,
    SourceSummary,
)

logger = logging.getLogger(__name__)


# ── Classifier ────────────────────────────────────────────────────────────────


class StructuredClassifier(Classifier):
    """
    Deterministic content classifier based on SourceModality.

    STRUCTURED  → ContentType.STRUCTURED_MAPPING  (conf=0.95)
    DOCUMENT    → ContentType.PROCESS_NARRATIVE   (conf=0.65, user can override)
    IMAGE       → ContentType.RESOURCE_DRAWING    (conf=0.60, reserved)
    other       → ContentType.UNKNOWN
    """

    def classify(self, summary: SourceSummary) -> ContentClassification:
        if not summary.is_ok:
            return ContentClassification(
                content_type=ContentType.UNKNOWN,
                confidence=0.0,
                rationale=f"Source extraction error: {summary.error}",
            )

        if summary.modality == SourceModality.STRUCTURED:
            return ContentClassification(
                content_type=ContentType.STRUCTURED_MAPPING,
                confidence=0.95,
                rationale="Structured (tabular) source → STRUCTURED_MAPPING.",
            )
        elif summary.modality == SourceModality.DOCUMENT:
            return ContentClassification(
                content_type=ContentType.PROCESS_NARRATIVE,
                confidence=0.65,
                rationale=(
                    "Document source → PROCESS_NARRATIVE "
                    "(user can override via classification.override())."
                ),
            )
        elif summary.modality == SourceModality.IMAGE:
            return ContentClassification(
                content_type=ContentType.RESOURCE_DRAWING,
                confidence=0.60,
                rationale="Image source → RESOURCE_DRAWING (reserved — no interpreter yet).",
            )
        else:
            return ContentClassification(
                content_type=ContentType.UNKNOWN,
                confidence=0.0,
                rationale=f"Unknown modality: {summary.modality!r}.",
            )


# ── Concrete Interpreters ─────────────────────────────────────────────────────


class StructuredDeterministicInterpreter(Interpreter):
    """
    Wraps DeterministicMappingHandler as a pluggable Interpreter.

    For: ContentType.STRUCTURED_MAPPING
    Raises ValueError when handler confidence < threshold → triggers fallback
    to the next interpreter in the registry chain.
    """

    def __init__(
        self,
        patterns: Any = None,
        min_type_confidence: float = 0.45,
    ) -> None:
        from ofact.env.data_integration.integration_assistant.capabilities.deterministic_handler import (
            DeterministicMappingHandler,
        )

        self._handler = DeterministicMappingHandler(patterns=patterns)
        self._min_conf = min_type_confidence

    def interpret(
        self,
        summary: SourceSummary,
        classification: ContentClassification,
        **kwargs: Any,
    ):
        proposal = self._handler.match(summary, min_type_confidence=self._min_conf)
        if proposal is None:
            raise ValueError(
                f"StructuredDeterministicInterpreter: confidence below threshold "
                f"({self._min_conf:.0%}) for '{summary.source_path}'."
            )
        return proposal


class StructuredLLMInterpreter(Interpreter):
    """
    Wraps propose_integration() + build_integration_proposal() as a pluggable Interpreter.

    For: ContentType.STRUCTURED_MAPPING
    Used as fallback when StructuredDeterministicInterpreter raises.
    Requires an LLMClientProtocol-compatible client.
    """

    def __init__(self, llm_client: Any) -> None:
        self._llm_client = llm_client

    def interpret(
        self,
        summary: SourceSummary,
        classification: ContentClassification,
        **kwargs: Any,
    ):
        from ofact.env.data_integration.integration_assistant.capabilities.agent_tools import (
            build_integration_proposal,
            propose_integration,
        )

        col_proposals, meta = propose_integration(summary, self._llm_client, **kwargs)
        return build_integration_proposal(summary, col_proposals, **meta)
