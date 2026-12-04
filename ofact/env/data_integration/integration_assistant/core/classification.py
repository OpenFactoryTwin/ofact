# SPDX-License-Identifier: Apache-2.0
"""
Identify phase: ContentType, ContentClassification, Classifier ABC.

The ContentClassification is deliberately mutable so the USER can correct
the detected type BEFORE interpretation runs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
        SourceSummary,
    )

logger = logging.getLogger(__name__)


class ContentType(Enum):
    """
    What KIND of knowledge a source carries — decoupled from file format.

    STRUCTURED_MAPPING  BOM / Layout / EventLog with columns → class/attribute.
    PROCESS_NARRATIVE   Free-text process description (PDF, Word, Markdown).
    RESOURCE_DRAWING    Layout as image or diagram (reserved, not yet implemented).
    UNKNOWN             Could not determine content type.
    """

    STRUCTURED_MAPPING = "structured_mapping"
    PROCESS_NARRATIVE = "process_narrative"
    RESOURCE_DRAWING = "resource_drawing"
    UNKNOWN = "unknown"


@dataclass
class ContentClassification:
    """
    Result of the Identify phase.

    Attributes:
        content_type: Semantic type of the source.
        confidence:   0.0 – 1.0.  1.0 = user-confirmed.
        rationale:    Human-readable explanation.
        hints:        Extra info forwarded to the Interpreter
                      (e.g. source_type_hint from the deterministic handler).
    """

    content_type: ContentType
    confidence: float = 0.0
    rationale: str = ""
    hints: dict = field(default_factory=dict)

    # ── User correction ────────────────────────────────────────────────────────

    def override(
        self,
        content_type: ContentType,
        note: str = "",
    ) -> "ContentClassification":
        """
        Non-destructive user correction.

        Returns a new ContentClassification with confidence=1.0 and the
        user-supplied type.  The original instance is NOT modified.
        """
        return ContentClassification(
            content_type=content_type,
            confidence=1.0,
            rationale=f"User override: {note}" if note else "User override.",
            hints=self.hints,
        )

    def __repr__(self) -> str:
        return (
            f"ContentClassification({self.content_type.value}, "
            f"conf={self.confidence:.0%}, {self.rationale[:60]!r})"
        )


class Classifier:
    """
    Identify phase contract.

    Classifies a SourceSummary into a ContentType.
    Concrete implementations may be deterministic or LLM-based.
    The result is shown to the user for optional correction BEFORE
    interpretation runs.
    """

    def classify(self, summary: "SourceSummary") -> ContentClassification:
        """
        Classify the source.

        Args:
            summary: The loaded SourceSummary.

        Returns:
            ContentClassification — never raises; returns UNKNOWN on error.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement classify().")
