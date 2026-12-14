"""
#############################################################
This program and the accompanying materials are made available under the
terms of the Apache License, Version 2.0 which is available at
https://www.apache.org/licenses/LICENSE-2.0.

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
License for the specific language governing permissions and limitations
under the License.

SPDX-License-Identifier: Apache-2.0
#############################################################

Deterministic (rule-based) Mapping Handler for the Data Integration Assistant.

Provides fast, zero-LLM mapping proposals for well-known source types
(BOM, Layout, EventLog, ProcessCatalog) by matching column names against
keyword patterns and mapping them to OFacT EventLog standard entries.

Flow:
    SourceSummary
         │
    DeterministicMappingHandler.match()
         │
         ├─ _detect_source_type(columns)
         │        └─ collect matched class / attribute strings
         │           → score each SourceTypeHint
         │           → return (best_hint, confidence)
         │
         ├─ _propose_columns(columns, hint)
         │        └─ for each column: _best_pattern_for_column()
         │           → ColumnMappingProposal (or unmatched placeholder)
         │
         └─ MappingProposal  ─or─  None (if confidence < threshold)

Extensibility:
    Pass a custom list of ColumnPattern objects to DeterministicMappingHandler
    to override or extend DEFAULT_PATTERNS for project-specific column naming.
"""

# This file was developed with AI assistance.

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

from ofact.env.data_integration.integration_assistant.proposal import (
    ColumnMappingProposal,
    MappingProposal,
)
from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
    SourceModality,
    SourceSummary,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogOrderAttributes,
    EventLogProcessExecutionAttributes,
    EventLogStandardClasses,
    EventLogStandardHandling,
)

logger = logging.getLogger(__name__)


# ── SourceTypeHint ─────────────────────────────────────────────────────────────


class SourceTypeHint(Enum):
    """
    Detected semantic type of a structured data source.

    Used by DeterministicMappingHandler to select the appropriate matching
    strategy and stored in MappingProposal.source_type_hint.

    Members:
        BOM:             Bill of Materials / Stückliste.
                         Has Part / PartType / Quantity columns; no timestamps.
        LAYOUT:          Machine or resource floor-plan data.
                         Has Resource / ResourceType columns; no timestamps.
        EVENT_LOG:       Manufacturing event log with process execution data.
                         Has at least one timestamp + Order / Process / Resource.
        PROCESS_CATALOG: Static catalog of processes (name, duration, …).
                         Has Process columns but no execution or order data.
        ORDER:           Order data (Orders with their dates, customer, features).
                         Only set from the source classification, not detected.
        UNKNOWN:         Could not determine a source type with sufficient confidence.
    """

    BOM = "BOM"
    LAYOUT = "LAYOUT"
    EVENT_LOG = "EVENT_LOG"
    PROCESS_CATALOG = "PROCESS_CATALOG"
    ORDER = "ORDER"
    UNKNOWN = "UNKNOWN"


# ── ColumnPattern ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ColumnPattern:
    """
    A single matching rule: keyword set → OFacT standard mapping target.

    A column matches this pattern when ANY keyword in *keywords* is
    a substring of the normalised column name (lowercase, delimiters → space).
    Multi-word keywords require ALL words to appear in the column name.

    Attributes:
        keywords:              Lowercase keyword strings that trigger this rule.
        state_model_class:     DataEntryMapping.state_model_class value.
                               Must be one of EventLogStandardClasses.*.string.
        state_model_attribute: DataEntryMapping.state_model_attribute value.
                               Must be one of the attribute strings (EVENT_LOG_ATTRIBUTE_CLASSES).
        handling:              DataEntryMapping.handling value.
                               Must be one of EventLogStandardHandling.*.string.
        confidence:            Base confidence (0.0 – 1.0) on a keyword match.
        mandatory:             Whether the mapped column is mandatory in the pipeline.
        time_filter:           time_filter group name for datetime row filtering.
                               Typically "time" — forwarded to DataEntryMapping.
        source_type_hints:     SourceTypeHints for which this pattern is relevant.
                               Matches for the detected type receive a +10 % boost.
                               Empty frozenset = universal (no boost, applies everywhere).
    """

    keywords: frozenset[str]
    state_model_class: Optional[str]
    state_model_attribute: Optional[str]
    handling: Optional[str]
    confidence: float
    mandatory: bool = False
    time_filter: Optional[str] = None
    source_type_hints: frozenset[SourceTypeHint] = frozenset()


# ── DEFAULT_PATTERNS ───────────────────────────────────────────────────────────

DEFAULT_PATTERNS: list[ColumnPattern] = [
    # ════════════════════════════════════════════════════════════════════════
    # ORDER (Auftrag / Fertigungsauftrag)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "order",
                "auftrag",
                "order id",
                "order nr",
                "auftragnr",
                "work order",
                "fertigungsauftrag",
                "job id",
                "bestellnr",
            }
        ),
        state_model_class=EventLogStandardClasses.ORDER.string,
        state_model_attribute=None,
        handling=None,
        confidence=0.85,
        mandatory=True,
        source_type_hints=frozenset({SourceTypeHint.EVENT_LOG}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # ORDER DATE (Bestelldatum / Auftragsdatum)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "order date",
                "bestelldatum",
                "auftragsdatum",
            }
        ),
        state_model_class=None,
        state_model_attribute=EventLogOrderAttributes.ORDER_DATE.string,
        handling=None,
        confidence=0.80,
        mandatory=False,
        source_type_hints=frozenset({SourceTypeHint.ORDER}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # RELEASE DATE PLANNED (geplante Freigabe)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "release date planned",
                "planned release",
                "geplante freigabe",
            }
        ),
        state_model_class=None,
        state_model_attribute=EventLogOrderAttributes.RELEASE_DATE_PLANNED.string,
        handling=None,
        confidence=0.80,
        mandatory=False,
        source_type_hints=frozenset({SourceTypeHint.ORDER}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # RELEASE DATE ACTUAL (Freigabedatum)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "release date",
                "release date actual",
                "freigabedatum",
            }
        ),
        state_model_class=None,
        state_model_attribute=EventLogOrderAttributes.RELEASE_DATE_ACTUAL.string,
        handling=None,
        confidence=0.80,
        mandatory=False,
        source_type_hints=frozenset({SourceTypeHint.ORDER}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # DELIVERY DATE PLANNED (geplanter Liefertermin)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "delivery date planned",
                "planned delivery",
                "geplanter liefertermin",
            }
        ),
        state_model_class=None,
        state_model_attribute=EventLogOrderAttributes.DELIVERY_DATE_PLANNED.string,
        handling=None,
        confidence=0.80,
        mandatory=False,
        source_type_hints=frozenset({SourceTypeHint.ORDER}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # DELIVERY DATE ACTUAL (tatsächlicher Liefertermin)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "delivery date actual",
                "actual delivery",
                "tatsächlicher liefertermin",
            }
        ),
        state_model_class=None,
        state_model_attribute=EventLogOrderAttributes.DELIVERY_DATE_ACTUAL.string,
        handling=None,
        confidence=0.80,
        mandatory=False,
        source_type_hints=frozenset({SourceTypeHint.ORDER}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # PRODUCT CLASS (Produktklasse)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "product class",
                "produktklasse",
            }
        ),
        state_model_class=None,
        state_model_attribute=EventLogOrderAttributes.PRODUCT_CLASSES.string,
        handling=None,
        confidence=0.80,
        mandatory=False,
        source_type_hints=frozenset({SourceTypeHint.ORDER}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # CUSTOMER (Kunde / Debitor)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "customer",
                "kunde",
                "customer id",
                "customer nr",
                "kunden nr",
                "debitor",
                "client",
            }
        ),
        state_model_class=EventLogStandardClasses.CUSTOMER.string,
        state_model_attribute=None,
        handling=None,
        confidence=0.80,
        mandatory=False,
        source_type_hints=frozenset({SourceTypeHint.EVENT_LOG}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # PROCESS (Prozess / Vorgang / Operation)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "process",
                "prozess",
                "operation",
                "vorgang",
                "activity",
                "step",
                "schritt",
                "op nr",
                "process id",
                "process name",
                "vorgangsnr",
            }
        ),
        state_model_class=EventLogStandardClasses.VALUE_ADDED_PROCESS.string,
        state_model_attribute=None,
        handling=None,
        confidence=0.78,
        mandatory=False,
        source_type_hints=frozenset(
            {
                SourceTypeHint.EVENT_LOG,
                SourceTypeHint.PROCESS_CATALOG,
            }
        ),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # EXECUTION ID (Prozessausführungs-ID / Case / Trace)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "execution",
                "process execution",
                "pe id",
                "case id",
                "case",
                "trace id",
                "trace",
                "instance id",
            }
        ),
        state_model_class=EventLogStandardClasses.PROCESS_EXECUTION.string,
        state_model_attribute=None,
        handling=None,
        confidence=0.75,
        mandatory=False,
        source_type_hints=frozenset({SourceTypeHint.EVENT_LOG}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # EXECUTION START TIME (Startzeit)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "start time",
                "startzeit",
                "start_time",
                "begin time",
                "beginn",
                "von datum",
                "start datum",
                "von uhrzeit",
                "actual start",
                "tatsächlicher start",
                "gestartet",
            }
        ),
        state_model_class=EventLogStandardClasses.PROCESS_EXECUTION.string,
        state_model_attribute=EventLogProcessExecutionAttributes.EXECUTION_START_TIME.string,
        handling=None,
        confidence=0.90,
        mandatory=True,
        time_filter="time",
        source_type_hints=frozenset({SourceTypeHint.EVENT_LOG}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # EXECUTION END TIME (Endzeit)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "end time",
                "endzeit",
                "end_time",
                "bis datum",
                "bis uhrzeit",
                "finish time",
                "fertig",
                "ende",
                "actual end",
                "completion",
                "abgeschlossen",
            }
        ),
        state_model_class=EventLogStandardClasses.PROCESS_EXECUTION.string,
        state_model_attribute=EventLogProcessExecutionAttributes.EXECUTION_END_TIME.string,
        handling=None,
        confidence=0.90,
        mandatory=True,
        time_filter="time",
        source_type_hints=frozenset({SourceTypeHint.EVENT_LOG}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # SINGLE TIMESTAMP (Einzelner Zeitstempel / Event-Zeitpunkt)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "timestamp",
                "zeitstempel",
                "event time",
                "ereigniszeit",
            }
        ),
        state_model_class=EventLogStandardClasses.PROCESS_EXECUTION.string,
        state_model_attribute=EventLogProcessExecutionAttributes.EVENT_TIME_SINGLE.string,
        handling=None,
        confidence=0.72,
        mandatory=True,
        time_filter="time",
        source_type_hints=frozenset({SourceTypeHint.EVENT_LOG}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # STATIONARY RESOURCE (Maschine / Station / Arbeitsplatz)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "resource",
                "ressource",
                "machine",
                "maschine",
                "station",
                "workstation",
                "arbeitsplatz",
                "equipment",
                "anlage",
                "work center",
                "kostenstelle",
                "facility",
                "sr name",
            }
        ),
        state_model_class=EventLogStandardClasses.STATIONARY_RESOURCE.string,
        state_model_attribute=None,
        handling=None,
        confidence=0.78,
        mandatory=False,
        source_type_hints=frozenset(
            {
                SourceTypeHint.EVENT_LOG,
                SourceTypeHint.LAYOUT,
            }
        ),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # RESOURCE TYPE (Maschinentyp / Anlagentyp)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "resource type",
                "maschinentyp",
                "machine type",
                "equipment type",
                "anlagentyp",
                "ressourcentyp",
            }
        ),
        state_model_class=EventLogStandardClasses.RESOURCE_TYPE.string,
        state_model_attribute=None,
        handling=None,
        confidence=0.73,
        mandatory=False,
        source_type_hints=frozenset(
            {
                SourceTypeHint.LAYOUT,
                SourceTypeHint.EVENT_LOG,
            }
        ),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # PART / MATERIAL (Bauteil / Werkstück)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "part",
                "bauteil",
                "material",
                "component",
                "artikel",
                "item",
                "werkstück",
                "workpiece",
                "part id",
                "mat nr",
                "matl",
                "baugruppe",
                "assembly",
            }
        ),
        state_model_class=EventLogStandardClasses.PART.string,
        state_model_attribute=None,
        handling=None,
        confidence=0.78,
        mandatory=False,
        source_type_hints=frozenset(
            {
                SourceTypeHint.BOM,
                SourceTypeHint.EVENT_LOG,
            }
        ),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # PART TYPE (Bauteiltyp / Materialgruppe)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "part type",
                "bauteiletyp",
                "material type",
                "material group",
                "component type",
                "artikeltyp",
                "item type",
                "warengruppe",
            }
        ),
        state_model_class=EventLogStandardClasses.PART_TYPE.string,
        state_model_attribute=None,
        handling=None,
        confidence=0.73,
        mandatory=False,
        source_type_hints=frozenset({SourceTypeHint.BOM}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # ORIGIN (Herkunft / Quell-Ressource)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "origin",
                "herkunft",
                "from resource",
                "source location",
                "quell ressource",
                "von maschine",
                "from station",
            }
        ),
        state_model_class=EventLogStandardClasses.STATIONARY_RESOURCE.string,
        state_model_attribute=EventLogProcessExecutionAttributes.ORIGIN.string,
        handling=None,
        confidence=0.75,
        mandatory=False,
        source_type_hints=frozenset({SourceTypeHint.EVENT_LOG}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # DESTINATION (Ziel-Ressource)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "destination",
                "ziel",
                "to resource",
                "target location",
                "ziel ressource",
                "zu maschine",
                "to station",
            }
        ),
        state_model_class=EventLogStandardClasses.STATIONARY_RESOURCE.string,
        state_model_attribute=EventLogProcessExecutionAttributes.DESTINATION.string,
        handling=None,
        confidence=0.75,
        mandatory=False,
        source_type_hints=frozenset({SourceTypeHint.EVENT_LOG}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # QUANTITY (Anzahl / Menge) — NUMBER handling
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "quantity",
                "anzahl",
                "menge",
                "qty",
                "count",
                "stückzahl",
                "amount",
            }
        ),
        state_model_class=EventLogStandardClasses.PART.string,
        state_model_attribute=None,
        handling=EventLogStandardHandling.NUMBER.string,
        confidence=0.68,
        mandatory=False,
        source_type_hints=frozenset(
            {
                SourceTypeHint.BOM,
                SourceTypeHint.EVENT_LOG,
            }
        ),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # RESULTING QUALITY (Qualitätsergebnis)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "quality",
                "qualität",
                "result",
                "outcome",
                "io nio",
                "pass fail",
                "gut schlecht",
            }
        ),
        state_model_class=EventLogStandardClasses.PROCESS_EXECUTION.string,
        state_model_attribute=EventLogProcessExecutionAttributes.RESULTING_QUALITY.string,
        handling=None,
        confidence=0.65,
        mandatory=False,
        source_type_hints=frozenset({SourceTypeHint.EVENT_LOG}),
    ),
    # ════════════════════════════════════════════════════════════════════════
    # FEATURE / OPTION (Produktmerkmal / Variante)
    # ════════════════════════════════════════════════════════════════════════
    ColumnPattern(
        keywords=frozenset(
            {
                "feature",
                "merkmal",
                "option",
                "variant",
                "variante",
                "product option",
                "configuration",
            }
        ),
        state_model_class=EventLogStandardClasses.FEATURE.string,
        state_model_attribute=None,
        handling=None,
        confidence=0.62,
        mandatory=False,
        source_type_hints=frozenset({SourceTypeHint.EVENT_LOG}),
    ),
]


# ── DeterministicMappingHandler ────────────────────────────────────────────────


class DeterministicMappingHandler:
    """
    Rule-based handler that maps source columns to OFacT standard entries
    without requiring an LLM call.

    Suitable for well-known source types (BOM, Layout, EventLog) where
    column names follow recognisable naming conventions.

    Strategy
    --------
    1. _detect_source_type(columns)
           Scan all columns with all patterns (no type bias).
           Collect matched class / attribute strings.
           Score each SourceTypeHint from the collected signals.
           Return (best_hint, confidence) or (UNKNOWN, 0.0).

    2. _propose_columns(columns, hint)
           For every column, find the best-matching pattern with a +10 %
           confidence boost when the pattern belongs to the detected type.
           Unmatched columns get a placeholder proposal (confidence 0.10).

    3. Assemble MappingProposal or return None.
           Returns None if type confidence < min_type_confidence so the
           calling agent can fall back to LLM-driven proposals.

    Extensibility:
        Pass custom patterns via the *patterns* constructor argument.
        To extend DEFAULT_PATTERNS: DeterministicMappingHandler(
            patterns=DEFAULT_PATTERNS + my_domain_patterns
        )
    """

    #: Minimum source-type confidence to produce a proposal (vs. return None).
    _MIN_TYPE_CONFIDENCE: float = 0.45

    def __init__(
        self,
        patterns: Optional[list[ColumnPattern]] = None,
    ) -> None:
        """
        Args:
            patterns: Column matching patterns.
                      Defaults to DEFAULT_PATTERNS when None.
        """
        self._patterns: list[ColumnPattern] = (
            patterns if patterns is not None else DEFAULT_PATTERNS
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def match(
        self,
        source_summary: SourceSummary,
        min_type_confidence: float = _MIN_TYPE_CONFIDENCE,
        source_type: Optional[SourceTypeHint] = None,
    ) -> Optional[MappingProposal]:
        """
        Try to match the source to a known type and return a MappingProposal.

        Returns None when:
            - source_summary.is_ok is False (extraction error)
            - source_summary.modality is not STRUCTURED (documents skipped)
            - No source type given and none detected with confidence
              >= min_type_confidence

        Args:
            source_summary:      The structured source to analyse.
            min_type_confidence: Confidence threshold (default 0.45).
                                 Lower → more lenient; higher → stricter.
            source_type:         The known type of the source (e.g. from the
                                 user's source classification); skips the
                                 detection, so every column with a matching
                                 pattern is proposed, even only a part.

        Returns:
            MappingProposal if a confident source type is found, else None.
        """
        if not source_summary.is_ok:
            logger.warning(
                "DeterministicMappingHandler: SourceSummary error — skipping. "
                "Error: %s",
                source_summary.error,
            )
            return None

        if source_summary.modality != SourceModality.STRUCTURED:
            logger.debug(
                "DeterministicMappingHandler: skipping non-structured '%s'.",
                Path(source_summary.source_path).name,
            )
            return None

        columns = source_summary.columns
        if source_type is not None:
            type_confidence = 1.0
        else:
            source_type, type_confidence = self._detect_source_type(columns)

        logger.info(
            "DeterministicMappingHandler '%s': type=%s confidence=%.2f",
            Path(source_summary.source_path).name,
            source_type.value,
            type_confidence,
        )

        if (
            source_type == SourceTypeHint.UNKNOWN
            or type_confidence < min_type_confidence
        ):
            logger.debug(
                "DeterministicMappingHandler: confidence %.2f < threshold %.2f "
                "— returning None.",
                type_confidence,
                min_type_confidence,
            )
            return None

        column_proposals = self._propose_columns(columns, source_type)

        matched_count = sum(
            1 for p in column_proposals if p.state_model_class is not None
        )
        match_rate = matched_count / max(len(column_proposals), 1)

        # Overall confidence: source-type confidence × column hit rate
        overall_confidence = type_confidence * (0.65 + 0.35 * match_rate)

        notes = (
            f"Deterministic match: type='{source_type.value}' "
            f"(type_conf={type_confidence:.0%}, "
            f"cols={matched_count}/{len(column_proposals)} matched)."
        )
        logger.info("DeterministicMappingHandler: %s", notes)

        return MappingProposal(
            source_path=source_summary.source_path,
            source_name=Path(source_summary.source_path).stem,
            column_proposals=column_proposals,
            overall_confidence=round(overall_confidence, 4),
            source_type_hint=source_type.value,
            notes=notes,
        )

    # ── Source type detection ───────────────────────────────────────────────────

    def _detect_source_type(
        self,
        columns: list[str],
    ) -> tuple[SourceTypeHint, float]:
        """
        Score each SourceTypeHint by collecting matched class / attribute strings.

        Detection runs WITHOUT a source-type hint to avoid chicken-and-egg bias.
        The scoring formulas are additive:

            EVENT_LOG  needs at least one time attribute
            BOM        needs a Part class; bonus if no time column
            LAYOUT     needs a Resource class; bonus if no time column
            PROCESS_CATALOG  needs a Process class without order / time

        Returns:
            (SourceTypeHint, confidence)  where confidence ∈ [0.0, 1.0].
        """
        matched_classes: set[str] = set()
        matched_attributes: set[str] = set()

        for col in columns:
            result = self._best_pattern_for_column(col, source_type_hint=None)
            if result is None:
                continue
            pattern, _ = result
            if pattern.state_model_class:
                matched_classes.add(pattern.state_model_class)
            if pattern.state_model_attribute:
                matched_attributes.add(pattern.state_model_attribute)

        # ── Shorthand signals ─────────────────────────────────────────────────
        has_start = (
            EventLogProcessExecutionAttributes.EXECUTION_START_TIME.string
            in matched_attributes
        )
        has_end = (
            EventLogProcessExecutionAttributes.EXECUTION_END_TIME.string
            in matched_attributes
        )
        has_ts = (
            EventLogProcessExecutionAttributes.EVENT_TIME_SINGLE.string
            in matched_attributes
        )
        has_time = has_start or has_end or has_ts

        has_part = EventLogStandardClasses.PART.string in matched_classes
        has_part_type = EventLogStandardClasses.PART_TYPE.string in matched_classes
        has_resource = (
            EventLogStandardClasses.STATIONARY_RESOURCE.string in matched_classes
        )
        has_res_type = EventLogStandardClasses.RESOURCE_TYPE.string in matched_classes
        has_order = EventLogStandardClasses.ORDER.string in matched_classes
        has_process = EventLogStandardClasses.PROCESS.string in matched_classes
        has_execution = (
            EventLogStandardClasses.PROCESS_EXECUTION.string in matched_classes
        )

        scores: dict[SourceTypeHint, float] = {
            h: 0.0 for h in SourceTypeHint if h != SourceTypeHint.UNKNOWN
        }

        # EVENT_LOG: anchored on a time column
        if has_time:
            scores[SourceTypeHint.EVENT_LOG] += 0.50
            if has_order:
                scores[SourceTypeHint.EVENT_LOG] += 0.15
            if has_process:
                scores[SourceTypeHint.EVENT_LOG] += 0.12
            if has_resource:
                scores[SourceTypeHint.EVENT_LOG] += 0.10
            if has_part:
                scores[SourceTypeHint.EVENT_LOG] += 0.08
            if has_execution:
                scores[SourceTypeHint.EVENT_LOG] += 0.05

        # BOM: anchored on Part; penalty if time columns are present
        if has_part:
            scores[SourceTypeHint.BOM] += 0.40
            if not has_time:
                scores[SourceTypeHint.BOM] += 0.25
            if has_part_type:
                scores[SourceTypeHint.BOM] += 0.15

        # LAYOUT: anchored on Resource; penalty if time columns are present
        if has_resource:
            scores[SourceTypeHint.LAYOUT] += 0.35
            if not has_time:
                scores[SourceTypeHint.LAYOUT] += 0.20
            if has_res_type:
                scores[SourceTypeHint.LAYOUT] += 0.20

        # PROCESS_CATALOG: process + no order + no time
        if has_process:
            scores[SourceTypeHint.PROCESS_CATALOG] += 0.30
            if not has_order and not has_time:
                scores[SourceTypeHint.PROCESS_CATALOG] += 0.25

        best_type = max(scores, key=scores.__getitem__)
        best_score = scores[best_type]

        if best_score < 0.10:
            return SourceTypeHint.UNKNOWN, 0.0

        return best_type, min(best_score, 1.0)

    # ── Column proposals ────────────────────────────────────────────────────────

    def _propose_columns(
        self,
        columns: list[str],
        source_type: SourceTypeHint,
    ) -> list[ColumnMappingProposal]:
        """
        Generate one ColumnMappingProposal per column.

        Unmatched columns receive a placeholder proposal (confidence 0.10,
        all mapping fields None) so every source column appears in the output.
        """
        proposals: list[ColumnMappingProposal] = []

        for column in columns:
            result = self._best_pattern_for_column(column, source_type_hint=source_type)

            if result is None:
                proposals.append(
                    ColumnMappingProposal(
                        external_column=column,
                        state_model_class=None,
                        state_model_attribute=None,
                        handling=None,
                        confidence=0.10,
                        mandatory=False,
                        notes="No deterministic pattern matched — consider LLM suggestion.",
                    )
                )
                continue

            pattern, confidence = result
            proposals.append(
                ColumnMappingProposal(
                    external_column=column,
                    state_model_class=pattern.state_model_class,
                    state_model_attribute=pattern.state_model_attribute,
                    handling=pattern.handling,
                    confidence=round(confidence, 4),
                    mandatory=pattern.mandatory,
                    time_filter=pattern.time_filter,
                    notes=f"Deterministic match (conf={confidence:.0%}).",
                )
            )

        return proposals

    # ── Pattern matching internals ─────────────────────────────────────────────

    @staticmethod
    def _normalize(text: str) -> str:
        """
        Lowercase + strip + replace common delimiters with space.

        This ensures 'start_time', 'Start-Time', 'Start Time', and
        'StartTime' all normalise to a common form for comparison.
        """
        return (
            text.lower()
            .strip()
            .replace("-", " ")
            .replace("_", " ")
            .replace("/", " ")
            .replace("(", " ")
            .replace(")", " ")
        )

    def _column_matches_pattern(
        self,
        column: str,
        pattern: ColumnPattern,
    ) -> bool:
        """
        True if any keyword in *pattern.keywords* matches *column*.

        Matching rules:
            Single-word keyword: the keyword must be a substring of the
                                 normalised column name.
            Multi-word keyword:  ALL words of the keyword must appear
                                 (in any order) in the normalised column.
        """
        normalized_col = self._normalize(column)
        for keyword in pattern.keywords:
            kw = self._normalize(keyword)
            if " " in kw:
                if all(word in normalized_col for word in kw.split()):
                    return True
            else:
                if kw in normalized_col:
                    return True
        return False

    def _best_pattern_for_column(
        self,
        column: str,
        source_type_hint: Optional[SourceTypeHint],
    ) -> Optional[tuple[ColumnPattern, float]]:
        """
        Return (best_pattern, adjusted_confidence) for *column* or None.

        The most specific match wins: the pattern whose longest matching
        keyword is longest (e.g. "process execution" beats "process id" for
        "Process Execution ID"). The confidence decides only between equally
        long keywords.

        Patterns that belong to the detected source type receive a +10 %
        confidence boost (capped at 1.0).

        When *source_type_hint* is None (type-detection phase), no boost
        is applied — all patterns compete on base confidence alone.
        """
        best_pattern: Optional[ColumnPattern] = None
        best_confidence: float = 0.0
        best_length: int = 0

        for pattern in self._patterns:
            length = self._matched_keyword_length(column, pattern)
            if not length:
                continue

            conf = pattern.confidence
            if (
                source_type_hint is not None
                and source_type_hint in pattern.source_type_hints
            ):
                conf = min(conf * 1.10, 1.0)

            if (length, conf) > (best_length, best_confidence):
                best_length = length
                best_confidence = conf
                best_pattern = pattern

        if best_pattern is None:
            return None

        return best_pattern, best_confidence

    def _matched_keyword_length(self, column: str, pattern: ColumnPattern) -> int:
        """
        Length of the longest keyword of *pattern* that matches *column*.

        Uses the matching rules of ``_column_matches_pattern``; 0 means no match.
        """
        normalized_col = self._normalize(column)
        longest = 0
        for keyword in pattern.keywords:
            kw = self._normalize(keyword)
            if all(word in normalized_col for word in kw.split()):
                longest = max(longest, len(kw))
        return longest
