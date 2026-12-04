"""
#############################################################
SPDX-License-Identifier: Apache-2.0
#############################################################

Cross-Source Linker — proposes identification ↔ reference_identification links
across multiple mapped sources, enabling the Aggregator to join BOM / Layout
dimension tables onto the EventLog fact table.

Aggregator convention (see aggregantion.py):
    dimension column  owns  identification = X            (LEFT  / referenced)
    fact column       owns  reference_identification = X  (RIGHT / referencing)

This module is the ONLY place that assigns identification values, so that the
values are stable and the reference_identification links remain valid on export.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

from ofact.env.data_integration.integration_assistant.proposal import (
    ColumnMappingProposal,
    MappingProposal,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogStandardClasses,
)
from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
    SourceSummary,
)

logger = logging.getLogger(__name__)

# ── Which classes are "entity identities" worth joining on ────────────────────
# Only ID columns (attribute is None) of these classes are join candidates.
_LINKABLE_CLASSES: frozenset[str] = frozenset(
    {
        EventLogStandardClasses.PART.string,
        EventLogStandardClasses.PART_TYPE.string,
        EventLogStandardClasses.STATIONARY_RESOURCE.string,
        EventLogStandardClasses.RESOURCE_TYPE.string,
        EventLogStandardClasses.ORDER.string,
        EventLogStandardClasses.CUSTOMER.string,
        EventLogStandardClasses.FEATURE.string,
    }
)

# Low-cardinality "type" classes: an accidental value overlap is far more
# likely here, so links require a MEASURED overlap above a stricter threshold.
# Note: RESOURCE_TYPE and ENTITY_TYPE share the string "EntityType'".
_TYPE_CLASSES: frozenset[str] = frozenset(
    {
        EventLogStandardClasses.PART_TYPE.string,
        EventLogStandardClasses.RESOURCE_TYPE.string,
    }
)

# Minimum sample-value containment required to accept a TYPE-class link.
_MIN_TYPE_OVERLAP: float = 0.5

# Source-type ranking: lower = more likely to be the DIMENSION (owns identification).
# BOM/Layout/Catalog are master data; EventLog is the fact table.
_DIMENSION_RANK: dict[str, int] = {
    "BOM": 0,
    "LAYOUT": 0,
    "PROCESS_CATALOG": 1,
    "UNKNOWN": 2,
    "EVENT_LOG": 3,
}


@dataclass
class LinkProposal:
    """One proposed cross-source join, for UI display and logging."""

    dimension_source: str
    dimension_column: str
    fact_source: str
    fact_column: str
    state_model_class: str
    shared_id: int
    confidence: float
    rationale: str = ""

    def __str__(self) -> str:
        return (
            f"'{self.dimension_source}'.{self.dimension_column} "
            f"←[id={self.shared_id}]→ "
            f"'{self.fact_source}'.{self.fact_column} "
            f"({self.state_model_class}, {self.confidence:.0%})"
        )


class CrossSourceLinker:
    """
    Assigns identification / reference_identification across all proposals.

    Usage:
        linker = CrossSourceLinker()
        links  = linker.link(list_of_mapping_proposals)   # mutates proposals in place
    """

    # ── Public API ───────────────────────────────────────────────────────────

    def link(
        self,
        proposals: list[MappingProposal],
        source_summaries: Optional[dict[str, SourceSummary]] = None,
    ) -> list[LinkProposal]:
        """
        Deterministic linking with optional sample-value overlap support.

        When *source_summaries* is provided, the linker validates each proposed
        link against the actual sample values: the confidence is scaled by the
        value containment and, when a fact source has several candidate columns
        of the same class, the column with the highest overlap is chosen.
        """
        self._assign_identifications(proposals)
        candidates = self._collect_candidates(proposals)
        value_index = self._build_value_index(source_summaries)
        return self._build_links(candidates, value_index)

    # ── Value index       ──────────────────────────────────────────────────────

    @staticmethod
    def _build_value_index(
        source_summaries: Optional[dict[str, SourceSummary]],
    ) -> dict[tuple[str, str], frozenset[str]]:
        """
        Build {(source_name, external_column): {sample values}} from sample_rows.

        Sample values are already strings (structured_source stores them via
        astype(str)); empty / 'nan' / 'None' placeholders are dropped.
        """
        index: dict[tuple[str, str], frozenset[str]] = {}
        if not source_summaries:
            return index
        for name, summary in source_summaries.items():
            if summary is None or not getattr(summary, "is_ok", False):
                continue
            for col in summary.columns:
                values = {
                    str(row[col]).strip()
                    for row in summary.sample_rows
                    if col in row and str(row[col]).strip() not in ("", "nan", "None")
                }
                if values:
                    index[(name, col)] = frozenset(values)
        return index

    @staticmethod
    def _containment(
        a: Optional[frozenset[str]],
        b: Optional[frozenset[str]],
    ) -> Optional[float]:
        """
        Containment overlap = |a ∩ b| / min(|a|, |b|).

        Containment (not Jaccard) is used because sample_rows are small and a
        dimension table may hold far more keys than appear in a fact sample.
        Returns None when overlap cannot be measured (missing sample values).
        """
        if not a or not b:
            return None
        return len(a & b) / min(len(a), len(b))

    # ── Step 1: stable IDs ─────────────────────────────────────────────────────

    @staticmethod
    def _assign_identifications(proposals: list[MappingProposal]) -> None:
        """Give every column a stable 1-based identification (matches export order)."""
        counter = 1
        for proposal in proposals:
            for col in proposal.column_proposals:
                if col.identification is None:
                    col.identification = counter
                counter += 1

    # ── Step 2: collect candidate ID columns ───────────────────────────────────

    @staticmethod
    def _collect_candidates(
        proposals: list[MappingProposal],
    ) -> dict[str, list[tuple[MappingProposal, ColumnMappingProposal]]]:
        """
        Group linkable ID columns by state_model_class.

        A column qualifies when:
          - state_model_class is linkable, AND
          - state_model_attribute is None (it is an identity/ID column, not e.g. a time).
        """
        grouped: dict[str, list[tuple]] = {}
        for proposal in proposals:
            for col in proposal.column_proposals:
                if (
                    col.state_model_class in _LINKABLE_CLASSES
                    and col.state_model_attribute is None
                ):
                    grouped.setdefault(col.state_model_class, []).append(
                        (proposal, col)
                    )
        return grouped

    # ── Step 3: build links ─────────────────────────────────────────────────────

    def _build_links(
        self,
        grouped: dict[str, list[tuple[MappingProposal, ColumnMappingProposal]]],
        value_index: Optional[dict[tuple[str, str], frozenset[str]]] = None,
    ) -> list[LinkProposal]:
        value_index = value_index or {}
        links: list[LinkProposal] = []

        for cls_string, entries in grouped.items():
            # Need columns from at least two DIFFERENT sources to link.
            sources = {p.source_name for p, _ in entries}
            if len(sources) < 2:
                continue

            dim_proposal, dim_col = self._pick_dimension(entries)
            shared_id = dim_col.identification
            dim_values = value_index.get(
                (dim_proposal.source_name, dim_col.external_column)
            )

            # Group the fact-side candidates per source so we can disambiguate.
            fact_by_source: dict[str, list[tuple]] = {}
            for fp, fc in entries:
                if fp.source_name == dim_proposal.source_name:
                    continue
                fact_by_source.setdefault(fp.source_name, []).append((fp, fc))

            for fact_entries in fact_by_source.values():
                fact_proposal, fact_col, containment = self._pick_fact_column(
                    fact_entries, dim_values, value_index
                )

                # ── Type-class safeguard ──────────────────────────────────────
                # Low-cardinality type columns need a MEASURED, sufficiently high
                # overlap; otherwise the link is too likely to be spurious
                # (e.g. RESOURCE_TYPE ↔ PART_TYPE both mapping to "EntityType'").
                if cls_string in _TYPE_CLASSES:
                    if containment is None:
                        logger.info(
                            "[CrossSourceLinker] Skipped %s link '%s'.%s ↔ '%s'.%s: "
                            "type class without sample-value evidence.",
                            cls_string,
                            dim_proposal.source_name,
                            dim_col.external_column,
                            fact_proposal.source_name,
                            fact_col.external_column,
                        )
                        continue
                    if containment < _MIN_TYPE_OVERLAP:
                        logger.info(
                            "[CrossSourceLinker] Skipped %s link '%s'.%s ↔ '%s'.%s: "
                            "overlap %.0f%% < %.0f%% threshold.",
                            cls_string,
                            dim_proposal.source_name,
                            dim_col.external_column,
                            fact_proposal.source_name,
                            fact_col.external_column,
                            containment * 100,
                            _MIN_TYPE_OVERLAP * 100,
                        )
                        continue

                fact_col.reference_identification = shared_id

                base = min(dim_col.confidence, fact_col.confidence)
                if containment is not None:
                    factor = 0.5 + 0.5 * containment  # 0.5 … 1.0
                    overlap_note = f"sample value overlap={containment:.0%}"
                else:
                    factor = 0.9  # no sample data
                    overlap_note = "no sample-value data (class match only)"
                confidence = round(base * factor, 4)

                link = LinkProposal(
                    dimension_source=dim_proposal.source_name,
                    dimension_column=dim_col.external_column,
                    fact_source=fact_proposal.source_name,
                    fact_column=fact_col.external_column,
                    state_model_class=cls_string,
                    shared_id=shared_id,
                    confidence=confidence,
                    rationale=(
                        f"Both columns map to {cls_string}; "
                        f"'{dim_proposal.source_type_hint}' treated as dimension; "
                        f"{overlap_note}."
                    ),
                )
                links.append(link)
                logger.info("[CrossSourceLinker] %s", link)

        if not links:
            logger.info("[CrossSourceLinker] No cross-source links found.")
        return links

    @staticmethod
    def _pick_fact_column(
        fact_entries: list[tuple[MappingProposal, ColumnMappingProposal]],
        dim_values: Optional[frozenset[str]],
        value_index: dict[tuple[str, str], frozenset[str]],
    ) -> tuple[MappingProposal, ColumnMappingProposal, Optional[float]]:
        """
        Choose the best fact column within one source for the current class.

        Preference: highest measured value containment with the dimension.
        A measured overlap (incl. 0.0) is preferred over 'no data' (-1.0), so
        columns that demonstrably share keys win. Falls back to the first
        candidate when no sample values are available.
        """
        best: Optional[tuple] = None
        for fp, fc in fact_entries:
            fv = value_index.get((fp.source_name, fc.external_column))
            cont = CrossSourceLinker._containment(dim_values, fv)
            score = cont if cont is not None else -1.0
            if best is None or score > best[3]:
                best = (fp, fc, cont, score)
        return best[0], best[1], best[2]

    @staticmethod
    def _pick_dimension(
        entries: list[tuple[MappingProposal, ColumnMappingProposal]],
    ) -> tuple[MappingProposal, ColumnMappingProposal]:
        """
        Choose the dimension (identification owner) by source-type rank.
        Lowest rank wins (BOM/Layout before EventLog); ties broken by confidence.
        """
        return min(
            entries,
            key=lambda e: (
                _DIMENSION_RANK.get(e[0].source_type_hint, 2),
                -e[1].confidence,
            ),
        )

    # ── Optional: LLM refinement ────────────────────────────────────────────────

    def link_with_llm(
        self,
        proposals: list[MappingProposal],
        llm_client: Any,
        source_summaries: Optional[dict[str, SourceSummary]] = None,
        **llm_kwargs: Any,
    ) -> list[LinkProposal]:
        """LLM-assisted linking; falls back to deterministic (with overlap) on error."""
        self._assign_identifications(proposals)
        value_index = self._build_value_index(source_summaries)
        try:
            messages = [
                {"role": "system", "content": _build_link_system_prompt()},
                {"role": "user", "content": _build_link_user_prompt(proposals)},
            ]
            response = llm_client.complete(messages, **llm_kwargs)
            return self._apply_llm_links(proposals, _parse_link_response(response))
        except Exception as exc:
            logger.error(
                "[CrossSourceLinker] LLM linking failed (%s) — falling back to "
                "deterministic.",
                exc,
            )
            return self._build_links(self._collect_candidates(proposals), value_index)

    @staticmethod
    def _apply_llm_links(
        proposals: list[MappingProposal],
        raw_links: list[dict],
    ) -> list[LinkProposal]:
        by_name = {p.source_name: p for p in proposals}
        result: list[LinkProposal] = []

        for raw in raw_links:
            dim_p = by_name.get(raw.get("dimension_source", ""))
            fact_p = by_name.get(raw.get("fact_source", ""))
            if dim_p is None or fact_p is None:
                continue
            dim_col = dim_p.get_column(raw.get("dimension_column", ""))
            fact_col = fact_p.get_column(raw.get("fact_column", ""))
            if dim_col is None or fact_col is None or dim_col.identification is None:
                continue

            fact_col.reference_identification = dim_col.identification
            result.append(
                LinkProposal(
                    dimension_source=dim_p.source_name,
                    dimension_column=dim_col.external_column,
                    fact_source=fact_p.source_name,
                    fact_column=fact_col.external_column,
                    state_model_class=dim_col.state_model_class or "?",
                    shared_id=dim_col.identification,
                    confidence=float(raw.get("confidence", 0.5)),
                    rationale=str(raw.get("rationale", "LLM-proposed link.")),
                )
            )
        return result


def _build_link_system_prompt() -> str:
    return (
        "You are an expert in manufacturing data integration for the OFacT "
        "Digital Twin.\n\n"
        "You are given several already-mapped data sources. Your task: identify "
        "JOIN links between them, i.e. columns in different sources that refer to "
        "the SAME real-world entity (same part, resource, order, ...).\n\n"
        "## Direction rule\n"
        "For each link, name the DIMENSION source (master data: BOM, Layout, "
        "catalog) and the FACT source (the event log). The dimension owns the "
        "identity; the fact references it.\n\n"
        "## Response format\n"
        "Respond ONLY with a JSON object — no markdown, no extra text:\n"
        "{\n"
        '  "links": [\n'
        "    {\n"
        '      "dimension_source": "<source name>",\n'
        '      "dimension_column": "<exact column name>",\n'
        '      "fact_source":      "<source name>",\n'
        '      "fact_column":      "<exact column name>",\n'
        '      "confidence":       <float 0.0-1.0>,\n'
        '      "rationale":        "<why these columns refer to the same entity>"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "## Rules\n"
        "1. Only link columns that map to the SAME OFacT class.\n"
        "2. Column names may differ (e.g. 'Material No.' vs 'Part_ID').\n"
        "3. Do NOT link a source to itself.\n"
        "4. If no reliable link exists, return an empty links list.\n"
    )


def _build_link_user_prompt(proposals: list[MappingProposal]) -> str:
    lines = ["The following sources have been mapped:\n"]
    for p in proposals:
        lines.append(f"### Source '{p.source_name}' (type: {p.source_type_hint})")
        for col in p.column_proposals:
            if col.state_model_class:  # only show mapped columns
                attr = col.state_model_attribute or "(id)"
                lines.append(
                    f"  - '{col.external_column}' → {col.state_model_class} / {attr}"
                )
        lines.append("")
    lines.append("Propose join links and respond ONLY with the JSON object.")
    return "\n".join(lines)


def _parse_link_response(response_text: str) -> list[dict]:
    """Parse the LLM link response; returns [] on malformed output (non-fatal)."""
    cleaned = re.sub(r"```(?:json)?\s*", "", response_text).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        logger.warning("[CrossSourceLinker] No JSON in link response.")
        return []
    try:
        return list(json.loads(match.group()).get("links", []))
    except json.JSONDecodeError as exc:
        logger.warning("[CrossSourceLinker] Link JSON decode error: %s", exc)
        return []
