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
from ofact.env.data_integration.integration_assistant.capabilities.deterministic_handler import (
    DeterministicMappingHandler,
    SourceTypeHint,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EVENT_LOG_ATTRIBUTE_CLASSES,
    EventLogEntityAttributes,
    EventLogOrderAttributes,
    EventLogProcessExecutionAttributes,
    EventLogResourceAttributes,
    EventLogStandardClasses,
    EventLogStandardHandling,
)

logger = logging.getLogger(__name__)

# Only OCEL event-log classifications for now — every other stays manual.
SUPPORTED_CLASSIFICATIONS = frozenset({"OCEL - Order", "OCEL - Executions"})
# the user's classification names the source type, the rules need not guess it
_SOURCE_TYPES = {
    "OCEL - Order": SourceTypeHint.ORDER,
    "OCEL - Executions": SourceTypeHint.EVENT_LOG,
}

# Editor dropdowns hold enum *names*; proposals carry enum *strings*.
_CLASS_NAMES = {m.string: m.name for m in EventLogStandardClasses}
_ATTR_NAMES = {m.string: m.name for c in EVENT_LOG_ATTRIBUTE_CLASSES for m in c}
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
    # source rows for the reference identification proposal
    records: list[dict] = field(default_factory=list)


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


def _class_beside(class_name: Optional[str], attribute: Optional[str]) -> Optional[str]:
    """The class of a row beside its attribute; empty if it only repeats the owner.

    An attribute names the object it belongs to (ADR 0060), and the reference
    identification links the row to it: ``EXECUTION_START_TIME`` needs no
    ``PROCESS_EXECUTION`` class. A different class stays, e.g. the Resource
    class of a ``DESTINATION`` column names the referenced object.
    """
    if class_name and class_name in _OWNER_CLASSES.get(attribute, frozenset()):
        return None
    return class_name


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
        attribute = _name(col.state_model_attribute, _ATTR_NAMES)
        rows.append(
            {
                "source": source,
                "external": col.external_column,
                "class": _class_beside(
                    _name(col.state_model_class, _CLASS_NAMES), attribute
                ),
                "attribute": attribute,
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

    # Stage 1 — rules only, no API call; a partial match is kept as well.
    deterministic = DeterministicMappingHandler().match(
        summary, source_type=_SOURCE_TYPES[classification]
    )
    if deterministic is not None and deterministic.mapped_count:
        suggestion = _to_suggestion(
            deterministic, source, known_columns, "deterministic"
        )
    else:
        # Stage 2 — LLM fallback.
        client = get_llm_client() if use_llm else None
        if client is None:
            return MappingSuggestion(
                source=source,
                reason="Keine Regel hat gegriffen und kein LLM konfiguriert (api_key fehlt).",
            )
        llm = IntegrationAssistant(llm_client=client).process_source(summary)
        suggestion = _to_suggestion(llm, source, known_columns, "llm")
    suggestion.records = _records(Path(path), skiprows)
    return suggestion


# ── Reference identification proposal ─────────────────────────────────────────

_REFERENCE_SAMPLE_ROWS = 500
_RESOURCE_CLASSES = frozenset(
    {
        EventLogStandardClasses.RESOURCE.name,
        EventLogStandardClasses.STATIONARY_RESOURCE.name,
        EventLogStandardClasses.NON_STATIONARY_RESOURCE.name,
    }
)
# classes that can name the main object of a source, most specific first
_ANCHOR_TIERS: tuple[frozenset[str], ...] = (
    frozenset({EventLogStandardClasses.PROCESS_EXECUTION.name}),
    frozenset({EventLogStandardClasses.ORDER.name}),
    _RESOURCE_CLASSES,
    frozenset({EventLogStandardClasses.PART.name}),
)
# attribute name -> classes of the object it describes (ADR 0060)
_OWNER_CLASSES: dict[str, frozenset[str]] = {
    **{
        m.name: frozenset({EventLogStandardClasses.PROCESS_EXECUTION.name})
        for m in EventLogProcessExecutionAttributes
    },
    **{
        m.name: frozenset({EventLogStandardClasses.ORDER.name})
        for m in EventLogOrderAttributes
    },
    **{m.name: _RESOURCE_CLASSES for m in EventLogResourceAttributes},
}
_ENTITY_ATTRIBUTES = frozenset(m.name for m in EventLogEntityAttributes)
# type classes describe another object of the row, like an entity attribute
_TYPE_CLASSES = frozenset(
    {
        EventLogStandardClasses.ENTITY_TYPE.name,
        EventLogStandardClasses.RESOURCE_TYPE.name,
        EventLogStandardClasses.PART_TYPE.name,
    }
)


def _records(path: Path, skiprows: Optional[int]) -> list[dict]:
    """Up to ``_REFERENCE_SAMPLE_ROWS`` source rows; empty if unreadable."""
    from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
        KnowledgeSourceAdapterRegistry,
    )

    kwargs = {"n_sample": _REFERENCE_SAMPLE_ROWS}
    if skiprows:
        kwargs["skiprows"] = skiprows
    try:
        adapter = KnowledgeSourceAdapterRegistry.default().get_adapter(str(path))
        return list(adapter.extract(str(path), **kwargs).sample_rows or [])
    except Exception:  # the proposal works without rows, only less precise
        logger.debug("No rows for the reference proposal of '%s'.", path)
        return []


def _cell_set(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and value != value:
        return False
    return str(value).strip() not in ("", "nan", "None", "NaN")


def _ident(value: object) -> Optional[int]:
    if not _cell_set(value):
        return None
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return None


def _object_rows(rows: list[dict]) -> list[dict]:
    """Rows that name an object: class set, no attribute."""
    return [
        row
        for row in rows
        if _cell_set(row.get("class")) and not _cell_set(row.get("attribute"))
    ]


def _anchor(rows: list[dict]) -> Optional[dict]:
    """The single row naming the main object of the source, if unambiguous.

    The object classes the attributes describe count too: a source with
    ProcessExecution attributes but without a ProcessExecution column has no
    anchor, instead of falling back to e.g. its Order column.
    """
    objects = _object_rows(rows)
    implied = {row["class"] for row in objects}
    for row in rows:
        implied |= _OWNER_CLASSES.get(row.get("attribute"), frozenset())
    for tier in _ANCHOR_TIERS:
        if not tier & implied:
            continue
        hits = [row for row in objects if row["class"] in tier]
        return hits[0] if len(hits) == 1 else None
    return None


def _described_classes(row: dict) -> frozenset[str]:
    """Object classes an entity attribute row (e.g. a type column) can describe."""
    if row.get("class") == EventLogStandardClasses.PART_TYPE.name:
        return frozenset({EventLogStandardClasses.PART.name})
    if row.get("class") == EventLogStandardClasses.RESOURCE_TYPE.name:
        return _RESOURCE_CLASSES
    return _RESOURCE_CLASSES | {EventLogStandardClasses.PART.name}


def _described_row(row: dict, rows: list[dict], records: list[dict]) -> Optional[dict]:
    """The object row an entity attribute describes: same empty cells, if clear."""
    candidates = [
        other
        for other in _object_rows(rows)
        if other is not row and other["class"] in _described_classes(row)
    ]
    if len(candidates) <= 1:
        return candidates[0] if candidates else None
    if not records:
        return None
    own = [_cell_set(record.get(row.get("external"))) for record in records]
    scores = {
        id(candidate): sum(
            _cell_set(record.get(candidate.get("external"))) == filled
            for record, filled in zip(records, own)
        )
        for candidate in candidates
    }
    best = max(scores.values())
    winners = [c for c in candidates if scores[id(c)] == best]
    return winners[0] if len(winners) == 1 else None


def propose_reference_identifications(
    rows: list[dict], records: Optional[list[dict]] = None
) -> dict[int, int]:
    """Propose the reference identification of the column rows of one source.

    The anchor (the single column naming the source's main object, e.g. the
    ProcessExecution) references nothing; object columns and attributes of the
    anchor reference the anchor; an attribute of another object references
    that object's column; an entity attribute or a type column (with or
    without attribute) references the object column with the same empty
    cells in the source rows. Rows that
    already hold a reference, and every unclear case, get no proposal.

    Args:
        rows: Editor rows of one source (``class`` / ``attribute`` as enum
            names, ``identification``, ``reference identification``).
        records: Source rows (column name -> cell); needed only to tell
            several described object columns apart.

    Returns:
        Identification -> proposed reference identification.
    """
    records = records or []
    anchor = _anchor(rows)
    objects = _object_rows(rows)
    proposals: dict[int, int] = {}
    for row in rows:
        ident = _ident(row.get("identification"))
        if (
            ident is None
            or row is anchor
            or _cell_set(row.get("reference identification"))
        ):
            continue
        attribute = row.get("attribute") if _cell_set(row.get("attribute")) else None
        if attribute in _ENTITY_ATTRIBUTES or row.get("class") in _TYPE_CLASSES:
            target = _described_row(row, rows, records)
        elif (
            attribute in _OWNER_CLASSES
            and anchor is not None
            and anchor["class"] not in _OWNER_CLASSES[attribute]
        ):
            owners = [o for o in objects if o["class"] in _OWNER_CLASSES[attribute]]
            target = owners[0] if len(owners) == 1 else None
        else:
            target = anchor
        target_ident = _ident(target.get("identification")) if target else None
        if target_ident is not None and target_ident != ident:
            proposals[ident] = target_ident
    return proposals
