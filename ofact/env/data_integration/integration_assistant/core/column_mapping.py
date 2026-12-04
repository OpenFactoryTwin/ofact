# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
Event-log column mapping proposals for the pipeline editor.

Deterministic first (DeterministicMappingHandler); the LLM runs only when no
rule matched. The result is returned as editor rows and stays a proposal until
the user saves (propose -> confirm).

Example: propose_columns(Path("data/executions.xlsx"), source="executions",
                         classification="OCEL - Executions").rows
         -> [{"external": "Start Time", "attribute": "EXECUTION_START_TIME", ...}]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional
from ofact.cross_cutting.llm.client import get_llm_client  # noqa: E402
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogOrderAttributes,
    EventLogResourceAttributes,
    EventLogStandardAttributes,
    EventLogStandardClasses,
    EventLogStandardHandling,
)

logger = logging.getLogger(__name__)

# Only OCEL event-log classifications for now — every other stays manual.
SUPPORTED_CLASSIFICATIONS = frozenset({"OCEL - Order", "OCEL - Executions"})

# Editor dropdowns hold enum *names*; proposals carry enum *strings*.
_CLASS_NAMES = {m.string: m.name for m in EventLogStandardClasses}
_ATTR_NAMES = {
    m.string: m.name
    for m in (
        *EventLogStandardAttributes,
        *EventLogOrderAttributes,
        *EventLogResourceAttributes,
    )
}
_HANDLING_NAMES = {m.string: m.name for m in EventLogStandardHandling}


@dataclass
class MappingSuggestion:
    """Editor-ready proposal for a single source."""

    source: str
    rows: list[dict] = field(default_factory=list)
    confidence: float = 0.0
    origin: str = "none"  # deterministic | llm | none
    reason: str = ""
    skipped: list[str] = field(default_factory=list)  # already mapped by the user


def _name(value: Optional[str], vocabulary: dict[str, str]) -> Optional[str]:
    """Enum string -> enum name; pass through names, drop anything unknown."""
    if not value:
        return None
    if value in vocabulary:
        return vocabulary[value]
    return value if value in vocabulary.values() else None


def _extract(path: Path, skiprows: Optional[int]):
    """Read the source through the registered knowledge adapter."""
    from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
        KnowledgeSourceAdapterRegistry,
    )

    adapter = KnowledgeSourceAdapterRegistry.default().get_adapter(str(path))
    if skiprows:
        try:
            return adapter.extract(str(path), skiprows=skiprows)
        except TypeError:  # adapter without skiprows support
            logger.debug("Adapter ignores skiprows for '%s'.", path)
    return adapter.extract(str(path))


def _to_suggestion(
    proposal, source: str, known: Iterable[str], origin: str
) -> MappingSuggestion:
    """Turn a MappingProposal into editor rows, skipping user-mapped columns."""
    known_set = {str(c).strip() for c in known if str(c).strip()}
    rows, skipped = [], []
    for col in proposal.column_proposals:
        if not (col.state_model_class or col.state_model_attribute):
            continue  # nothing learned for this column
        if col.external_column in known_set:
            skipped.append(col.external_column)
            continue
        rows.append(
            {
                "source": source,
                "external": col.external_column,
                "class": _name(col.state_model_class, _CLASS_NAMES),
                "attribute": _name(col.state_model_attribute, _ATTR_NAMES),
                "handling": _name(col.handling, _HANDLING_NAMES),
                "MG": "True",
                "DI": "True",
                "Notes": f"🤖 {origin} {col.confidence:.0%}"
                + (f" — {col.notes}" if col.notes else ""),
            }
        )
    return MappingSuggestion(
        source=source,
        rows=rows,
        origin=origin,
        confidence=proposal.overall_confidence,
        reason=proposal.notes or "",
        skipped=skipped,
    )


def propose_columns(
    path: Path,
    *,
    source: str,
    classification: Optional[str] = None,
    skiprows: Optional[int] = None,
    known_columns: Iterable[str] = (),
    use_llm: bool = True,
) -> MappingSuggestion:
    """Propose class/attribute mappings for one event-log source."""
    from ofact.env.data_integration.integration_assistant.agent.integration_assistant import (
        IntegrationAssistant,
    )

    if classification not in SUPPORTED_CLASSIFICATIONS:
        return MappingSuggestion(
            source=source,
            reason=f"Mapping-Vorschläge gibt es bisher nur für "
            f"{', '.join(sorted(SUPPORTED_CLASSIFICATIONS))}.",
        )

    summary = _extract(Path(path), skiprows)
    if not getattr(summary, "is_ok", True):
        return MappingSuggestion(
            source=source, reason=f"Quelle nicht lesbar: {summary.error}"
        )

    # Stage 1 — rules only, no API call.
    deterministic = IntegrationAssistant(llm_client=None).process_source(summary)
    if deterministic.mapped_count:
        return _to_suggestion(deterministic, source, known_columns, "deterministic")

    # Stage 2 — LLM fallback.
    client = get_llm_client() if use_llm else None
    if client is None:
        return MappingSuggestion(
            source=source,
            reason="Keine Regel hat gegriffen und kein LLM konfiguriert (api_key fehlt).",
        )
    llm = IntegrationAssistant(llm_client=client).process_source(summary)
    return _to_suggestion(llm, source, known_columns, "llm")
