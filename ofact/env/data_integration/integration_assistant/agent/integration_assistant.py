# SPDX-License-Identifier: Apache-2.0
"""
IntegrationAssistant — generische Classify → Interpret-Pipeline.

Orchestriert die Quellenverarbeitung über vier komplementäre Pfade:

    Built-in Path (STRUCTURED_MAPPING, kein Custom-Registry-Eintrag)
        Stage 1  DeterministicMappingHandler — rule-based, zero LLM cost.
        Stage 2  propose_integration() via LLM — wenn Stage 1 < Schwelle.
        Stage 3  Placeholder — wenn weder det. noch LLM verfügbar.

    Registry Path (alle ContentTypes mit registrierten Interpretern)
        InterpreterRegistry — pluggable Fallback-Kette.
        Neue Capabilities werden nur durch Registrierung hinzugefügt,
        ohne diesen Code zu ändern.

Backward-kompatibel mit dem bestehenden IntegrationSession-API.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from ofact.env.data_integration.integration_assistant.capabilities.agent_tools import (
    LLMClientProtocol,
    build_integration_proposal,
    propose_integration,
)
from ofact.env.data_integration.integration_assistant.capabilities.deterministic_handler import (
    ColumnPattern,
    DeterministicMappingHandler,
)
from ofact.env.data_integration.integration_assistant.core.classification import (
    ContentClassification,
    ContentType,
)
from ofact.env.data_integration.integration_assistant.core.interpreter import (
    InterpreterRegistry,
)
from ofact.env.data_integration.integration_assistant.proposal import (
    ColumnMappingProposal,
    MappingProposal,
)
from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
    SourceSummary,
)

logger = logging.getLogger(__name__)


class IntegrationAssistant:
    """
    Generic mapping agent: Classify → Interpret → return Proposal.

    For STRUCTURED_MAPPING (default case): uses the built-in two-stage logic
    (deterministic → LLM fallback) — fully backward-compatible.

    For all other ContentTypes (or when custom interpreters are registered
    for STRUCTURED_MAPPING): routed via the pluggable InterpreterRegistry.

    Args:
        llm_client:
            Any LLMClientProtocol implementation (optional).
            If None, only Stage 1 (deterministic) is available.
        patterns:
            Custom ColumnPattern list for DeterministicMappingHandler.
            Defaults to DEFAULT_PATTERNS when None.
        min_deterministic_confidence:
            Stage 1 confidence threshold.  Default: 0.45.
        interpreter_registry:
            Registry for non-STRUCTURED content types, or for STRUCTURED
            when custom interpreters are explicitly registered.
            Creates an empty registry when None.
    """

    def __init__(
        self,
        llm_client: Optional[LLMClientProtocol] = None,
        patterns: Optional[list[ColumnPattern]] = None,
        min_deterministic_confidence: float = 0.45,
        interpreter_registry: Optional[InterpreterRegistry] = None,
    ) -> None:
        # ── Built-in structured pipeline (backward compat) ────────────────────
        self._llm_client = llm_client
        self._handler = DeterministicMappingHandler(patterns=patterns)
        self._min_det_conf = min_deterministic_confidence

        # ── Generic infrastructure (new) ──────────────────────────────────────
        from ofact.env.data_integration.integration_assistant.capabilities.interpreters import (
            StructuredClassifier,
        )

        self._classifier = StructuredClassifier()
        self._interpreter_registry = interpreter_registry or InterpreterRegistry()

    # ── Properties ─────────────────────────────────────────────────────────────

    @property
    def llm_client(self) -> Optional[LLMClientProtocol]:
        """The configured LLM client, or None if not set."""
        return self._llm_client

    @property
    def has_llm(self) -> bool:
        """True if an LLM client is configured (Stage 2 available)."""
        return self._llm_client is not None

    @property
    def min_deterministic_confidence(self) -> float:
        return self._min_det_conf

    @min_deterministic_confidence.setter
    def min_deterministic_confidence(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"min_deterministic_confidence must be in [0.0, 1.0], got {value!r}."
            )
        self._min_det_conf = value

    @property
    def interpreter_registry(self) -> InterpreterRegistry:
        """Registry for non-STRUCTURED content types."""
        return self._interpreter_registry

    # ── Core API ───────────────────────────────────────────────────────────────

    def process_source(
        self,
        source_summary: SourceSummary,
        classification: Optional[ContentClassification] = None,
        **llm_kwargs: Any,
    ):
        """
        Process a single SourceSummary and return a Proposal.

        Flow:
            [1] Identify   — classify the source (or use provided classification).
            [2] Understand — route to interpreter:
                   STRUCTURED_MAPPING + no custom registry  → built-in two-stage
                   Any ContentType  + custom registry entry → registry fallback chain
                   No interpreter found                     → placeholder

        Args:
            source_summary:   The SourceSummary to map.
            classification:   Pre-computed or user-corrected ContentClassification.
                              When None, StructuredClassifier is used.
            **llm_kwargs:     Forwarded to the LLM client.

        Returns:
            Proposal — always non-None.
        """
        source_name = Path(source_summary.source_path).name

        # ── [1] Identify ──────────────────────────────────────────────────────
        if classification is None:
            classification = self._classifier.classify(source_summary)

        logger.debug(
            "IntegrationAssistant: '%s' → %s (conf=%.2f).",
            source_name,
            classification.content_type.value,
            classification.confidence,
        )

        # ── [2] Route ─────────────────────────────────────────────────────────
        custom_interpreters = self._interpreter_registry.get(
            classification.content_type
        )

        # Built-in path: STRUCTURED without a custom registry override
        if (
            classification.content_type == ContentType.STRUCTURED_MAPPING
            and not custom_interpreters
        ):
            return self._process_structured(source_summary, source_name, **llm_kwargs)

        # Registry path: custom interpreters registered for this ContentType
        if custom_interpreters:
            return self._try_interpreters(
                custom_interpreters,
                source_summary,
                classification,
                source_name,
                **llm_kwargs,
            )

        # No interpreter available → placeholder
        logger.warning(
            "IntegrationAssistant [placeholder] '%s': no interpreter for ContentType '%s'. "
            "Register one via agent.interpreter_registry.register().",
            source_name,
            classification.content_type.value,
        )
        return self._placeholder_proposal(
            source_summary,
            notes=(
                f"No interpreter registered for ContentType "
                f"'{classification.content_type.value}'. "
                "Use agent.interpreter_registry.register() to add one."
            ),
        )

    def process_sources(
        self,
        source_summaries: list[SourceSummary],
        **llm_kwargs: Any,
    ) -> list:
        """
        Process a list of SourceSummaries sequentially.

        Per-source errors are caught and replaced with placeholder proposals.

        Returns:
            List of Proposals — same length and order as source_summaries.
        """
        total = len(source_summaries)
        proposals = []

        for idx, summary in enumerate(source_summaries, 1):
            name = Path(summary.source_path).name
            logger.info("IntegrationAssistant: processing %d/%d '%s'.", idx, total, name)
            try:
                proposals.append(self.process_source(summary, **llm_kwargs))
            except Exception as exc:
                logger.error("IntegrationAssistant: unexpected error for '%s': %s", name, exc)
                proposals.append(self._placeholder_proposal(summary, notes=str(exc)))

        return proposals

    # ── Interpretation paths ───────────────────────────────────────────────────

    def _process_structured(
        self,
        source_summary: SourceSummary,
        source_name: str,
        **llm_kwargs: Any,
    ):
        """
        Built-in two-stage logic for STRUCTURED_MAPPING.

        Preserved exactly from the original implementation so that
        all existing tests and session flows remain unchanged.
        """
        # Stage 1: Deterministic
        proposal = self._handler.match(
            source_summary, min_type_confidence=self._min_det_conf
        )
        if proposal is not None:
            logger.info(
                "IntegrationAssistant [det] '%s': conf=%.2f type=%s.",
                source_name,
                proposal.overall_confidence,
                proposal.source_type_hint,
            )
            return proposal

        # Stage 2: LLM fallback
        if self._llm_client is not None:
            try:
                col_proposals, meta = propose_integration(
                    source_summary, self._llm_client, **llm_kwargs
                )
                result = build_integration_proposal(
                    source_summary, col_proposals, **meta
                )
                logger.info(
                    "IntegrationAssistant [llm] '%s': conf=%.2f type=%s.",
                    source_name,
                    result.overall_confidence,
                    result.source_type_hint,
                )
                return result
            except Exception as exc:
                logger.error(
                    "IntegrationAssistant [llm] '%s' failed: %s — returning placeholder.",
                    source_name,
                    exc,
                )
                return self._placeholder_proposal(
                    source_summary, notes=f"LLM error: {exc}"
                )

        # Stage 3: Placeholder
        logger.warning(
            "IntegrationAssistant [placeholder] '%s': deterministic below threshold "
            "(%.0f%%) and no LLM client configured.",
            source_name,
            self._min_det_conf * 100,
        )
        return self._placeholder_proposal(
            source_summary,
            notes=(
                f"Deterministic confidence below threshold "
                f"({self._min_det_conf:.0%}) and no LLM client configured. "
                "Map columns manually via IntegrationSession.refine_column()."
            ),
        )

    def _try_interpreters(
        self,
        interpreters: list,
        source_summary: SourceSummary,
        classification: ContentClassification,
        source_name: str,
        **kwargs: Any,
    ):
        """Try each interpreter in the fallback chain; placeholder on total failure."""
        last_exc = None
        for interp in interpreters:
            try:
                proposal = interp.interpret(source_summary, classification, **kwargs)
                logger.info(
                    "IntegrationAssistant [%s] '%s': conf=%.2f.",
                    type(interp).__name__,
                    source_name,
                    getattr(proposal, "overall_confidence", 0.0),
                )
                return proposal
            except Exception as exc:
                last_exc = exc
                logger.debug(
                    "IntegrationAssistant: %s failed for '%s': %s — trying next.",
                    type(interp).__name__,
                    source_name,
                    exc,
                )

        logger.warning(
            "IntegrationAssistant [placeholder] '%s': all %d interpreter(s) failed. Last: %s",
            source_name,
            len(interpreters),
            last_exc,
        )
        return self._placeholder_proposal(
            source_summary,
            notes=f"All interpreters failed. Last error: {last_exc}",
        )

    # ── Static helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _placeholder_proposal(
        source_summary: SourceSummary,
        notes: str = "",
    ) -> MappingProposal:
        """Zero-confidence MappingProposal with all source columns unmapped."""
        return MappingProposal(
            source_path=source_summary.source_path,
            source_name=Path(source_summary.source_path).stem,
            column_proposals=[
                ColumnMappingProposal(
                    external_column=col,
                    confidence=0.0,
                    notes=notes or "Not automatically mapped.",
                )
                for col in source_summary.columns
            ],
            overall_confidence=0.0,
            source_type_hint="UNKNOWN",
            notes=notes,
        )
