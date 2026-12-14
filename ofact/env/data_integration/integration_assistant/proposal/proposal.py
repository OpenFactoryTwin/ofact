# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
Consolidated proposal schema for the Data Integration Assistant.

MappingProposal now inherits from the generic Proposal ABC so that
IntegrationSession can handle it alongside future proposal types
(ProcessProposal, LayoutProposal, …) without type-specific code.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ofact.env.data_integration.integration_assistant.core.proposal_base import Proposal
from ofact.env.data_integration.preprocessing.data_entry_mapping import DataEntryMapping
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EVENT_LOG_ATTRIBUTE_CLASSES,
    EventLogResourceAttributes,
    EventLogSpecialHandling,
    EventLogStandardClasses,
    EventLogStandardHandling,
)

logger = logging.getLogger(__name__)

# ── Validation sets (computed once) ───────────────────────────────────────────

_VALID_CLASSES: frozenset[str] = frozenset(m.string for m in EventLogStandardClasses)
_VALID_ATTRIBUTES: frozenset[str] = frozenset(
    m.string
    for attribute_class in EVENT_LOG_ATTRIBUTE_CLASSES
    if attribute_class is not EventLogResourceAttributes
    for m in attribute_class
)
_VALID_HANDLING: frozenset[str] = frozenset(m.string for m in EventLogStandardHandling)
_VALID_SPECIAL_HANDLING: frozenset[str] = frozenset(
    member.string for member in EventLogSpecialHandling
)
_TIMEDELTA_EXPRESSION_PREFIXES: tuple[str, ...] = ("+pd.Timedelta", "-pd.Timedelta")


def _is_valid_special_handling(entry: object) -> bool:
    """Whether a proposed special_handling entry is recognized.

    Mirrors the mapper-side vocabulary: a bare entry must be an
    EventLogSpecialHandling token or a signed ``pd.Timedelta``
    expression (the legacy timedelta form) — except ``EXTRACT_VALUE``,
    which is parameterized-only (ADR 0014; a bare token breaks the
    preprocessing pipeline). A dict entry is accepted for the tokens
    that take parameters — ``GROUP_VALUES_EMBEDDING`` and
    ``EXTRACT_VALUE`` — with a mapping body.
    """
    if isinstance(entry, str):
        if entry == EventLogSpecialHandling.EXTRACT_VALUE.string:
            return False  # parameterized form only
        return entry in _VALID_SPECIAL_HANDLING or entry.startswith(
            _TIMEDELTA_EXPRESSION_PREFIXES
        )
    if isinstance(entry, dict):
        if len(entry) != 1:
            return False
        token, parameters = next(iter(entry.items()))
        return (
            token
            in (
                EventLogSpecialHandling.GROUP_VALUES_EMBEDDING.string,
                EventLogSpecialHandling.EXTRACT_VALUE.string,
            )
            and isinstance(parameters, dict)
            and bool(parameters)
        )
    return False


# ── ColumnMappingProposal ─────────────────────────────────────────────────────


@dataclass
class ColumnMappingProposal:
    """
    Proposed mapping for a single external column.

    Maps one external column to a state-model class/attribute plus optional
    processing operations (replacing, special_handling). Converted to a DataEntryMapping via to_data_entry_mapping().

    Cross-source linking
    ---------------------
    identification / reference_identification enable the Aggregator to join
    sources: a column in source A with identification=X is joined to a column
    in source B with reference_identification=X.
    """

    external_column: str
    state_model_class: Optional[str] = None
    state_model_attribute: Optional[str] = None
    handling: Optional[str] = None
    confidence: float = 0.0
    mandatory: bool = False
    value: Optional[object] = None
    time_filter: Optional[str] = None
    identification: Optional[int] = None
    reference_identification: Optional[int] = None
    replacing: tuple = (None, None)
    special_handling: list = field(default_factory=list)
    notes: str = ""

    # ── Validation ────────────────────────────────────────────────────────────

    def validate(self) -> float:
        """
        Validate vocabulary strings; return the confidence penalty (<= 0.0).
        Invalid values are set to None (non-fatal), penalty applied per field.
        """
        penalty = 0.0
        if self.state_model_class and self.state_model_class not in _VALID_CLASSES:
            logger.warning("Invalid class '%s' → None.", self.state_model_class)
            self.state_model_class = None
            penalty -= 0.20
        if (
            self.state_model_attribute
            and self.state_model_attribute not in _VALID_ATTRIBUTES
        ):
            logger.warning("Invalid attribute '%s' → None.", self.state_model_attribute)
            self.state_model_attribute = None
            penalty -= 0.20
        if self.handling and self.handling not in _VALID_HANDLING:
            logger.warning("Invalid handling '%s' → None.", self.handling)
            self.handling = None
            penalty -= 0.20
        # validate processing tokens against the special handling vocabulary
        invalid = [
            h for h in self.special_handling if not _is_valid_special_handling(h)
        ]
        if invalid:
            logger.warning("Invalid special_handling %s → dropped.", invalid)
            self.special_handling = [
                h for h in self.special_handling if _is_valid_special_handling(h)
            ]
            penalty -= 0.10 * len(invalid)
        return penalty

    @property
    def is_mapped(self) -> bool:
        return self.state_model_class is not None

    # ── Conversion ─────────────────────────────────────────────────────────────

    def to_data_entry_mapping(
        self,
        required_for_model_generation: bool = True,
        required_for_data_integration: bool = True,
    ) -> DataEntryMapping:
        return DataEntryMapping(
            external_name=self.external_column,
            identification=self.identification,
            reference_identification=self.reference_identification,
            state_model_class=self.state_model_class,
            state_model_attribute=self.state_model_attribute,
            handling=self.handling,
            mandatory=True if self.mandatory else None,
            time_filter=self.time_filter,
            value=self.value,
            replacing=self.replacing,
            special_handling=self.special_handling,
            required_for_model_generation=required_for_model_generation,
            required_for_data_integration=required_for_data_integration,
        )


# ── MappingProposal ───────────────────────────────────────────────────────────


@dataclass
class MappingProposal(Proposal):
    """
    A full source-level mapping proposal (one per external file).

    Inherits from Proposal so IntegrationSession can handle it alongside
    future non-mapping proposal types without type-specific dispatch.

    apply_target_key() returns 'mapper_xlsx' — routed to MapperXlsxApplyTarget.
    """

    source_path: str
    source_name: str
    column_proposals: list[ColumnMappingProposal] = field(default_factory=list)
    overall_confidence: float = 0.0
    source_type_hint: str = "UNKNOWN"
    notes: str = ""

    # ── Proposal ABC ──────────────────────────────────────────────────────────

    def apply_target_key(self) -> str:
        """Route confirmed MappingProposals to MapperXlsxApplyTarget."""
        return "mapper_xlsx"

    def to_diff_view(self) -> list[dict]:
        """Structured diff for UI / logging."""
        return [
            {
                "external": c.external_column,
                "class": c.state_model_class,
                "attribute": c.state_model_attribute,
                "handling": c.handling,
                "ref_id": c.reference_identification,
                "confidence": f"{c.confidence:.0%}",
                "mapped": c.is_mapped,
            }
            for c in self.column_proposals
        ]

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def placeholder(
        cls,
        source_path: str,
        columns: list[str],
        notes: str = "",
    ) -> "MappingProposal":
        """Zero-confidence proposal with every column present but unmapped."""
        return cls(
            source_path=source_path,
            source_name=Path(source_path).stem,
            column_proposals=[
                ColumnMappingProposal(
                    external_column=c,
                    confidence=0.0,
                    notes=notes or "Not automatically mapped.",
                )
                for c in columns
            ],
            overall_confidence=0.0,
            source_type_hint="UNKNOWN",
            notes=notes,
        )

    # ── Aggregate helpers ─────────────────────────────────────────────────────

    def validate(self) -> None:
        """Validate all columns and recompute overall_confidence from mapped ones."""
        for col in self.column_proposals:
            col.confidence = max(0.0, col.confidence + col.validate())
        mapped = [c for c in self.column_proposals if c.is_mapped]
        if mapped:
            self.overall_confidence = round(
                sum(c.confidence for c in mapped) / len(mapped), 4
            )

    @property
    def mapped_count(self) -> int:
        return sum(1 for c in self.column_proposals if c.is_mapped)

    def get_column(self, external_column: str) -> Optional[ColumnMappingProposal]:
        return next(
            (c for c in self.column_proposals if c.external_column == external_column),
            None,
        )

    def to_data_entry_mappings(self) -> list[DataEntryMapping]:
        return [c.to_data_entry_mapping() for c in self.column_proposals]


@dataclass
class PipelineSpecProposal(Proposal):
    """
    Proposed pipeline specification: building-block bindings (name → import path)
    plus general-sheet references.

    Materialises to building_blocks.yaml via MapperYamlApplyTarget.
    apply_target_key() returns 'mapper_yaml'.
    """

    building_blocks: dict[str, str] = field(default_factory=dict)  # name → import path
    general: dict[str, str] = field(default_factory=dict)  # general-sheet key → value
    confidence: float = 0.0
    notes: str = ""

    # ── Proposal ABC ──────────────────────────────────────────────────────────

    def apply_target_key(self) -> str:
        return "mapper_yaml"

    def validate(self) -> None:
        """Ensure every building-block value is a plausible import path."""
        cleaned: dict[str, str] = {}
        for name, path in self.building_blocks.items():
            if isinstance(path, str) and "." in path:  # module.Class heuristic
                cleaned[name] = path
            else:
                logger.warning(
                    "Invalid building-block ref '%s: %s' → dropped.", name, path
                )
        self.building_blocks = cleaned

    def to_diff_view(self) -> list[dict]:
        return [
            {"building_block": name, "import_path": path}
            for name, path in self.building_blocks.items()
        ]


# Valid top-level state-model elements the diff may touch.
_VALID_SM_ELEMENTS: frozenset[str] = frozenset(
    {"Orders", "Entities", "Processes", "ProcessExecutions"}
)


@dataclass
class StateModelElementChange:
    """A single add / remove / change against one state-model element."""

    element: str  # one of _VALID_SM_ELEMENTS
    operation: str  # "add" | "remove" | "change"
    object_id: Optional[str] = None
    payload: dict = field(default_factory=dict)


@dataclass
class StateModelDiffProposal(Proposal):
    """
    Proposed state-model modification (Model Adaption / Add-remove elements).

    NOT written to a file — routed through the change handler (sm_update.py)
    by StateModelApplyTarget. apply_target_key() returns 'state_model'.
    """

    changes: list[StateModelElementChange] = field(default_factory=list)
    confidence: float = 0.0
    notes: str = ""

    # ── Proposal ABC ──────────────────────────────────────────────────────────

    def apply_target_key(self) -> str:
        return "state_model"

    def validate(self) -> None:
        valid_ops = {"add", "remove", "change"}
        kept: list[StateModelElementChange] = []
        for ch in self.changes:
            if ch.element not in _VALID_SM_ELEMENTS:
                logger.warning("Invalid SM element '%s' → dropped.", ch.element)
                continue
            if ch.operation not in valid_ops:
                logger.warning("Invalid operation '%s' → dropped.", ch.operation)
                continue
            if ch.operation in {"remove", "change"} and ch.object_id is None:
                logger.warning("'%s' needs object_id → dropped.", ch.operation)
                continue
            if ch.operation in {"add", "change"} and not ch.payload:
                logger.warning("'%s' needs payload → dropped.", ch.operation)
                continue
            kept.append(ch)
        self.changes = kept

    def to_diff_view(self) -> list[dict]:
        return [
            {
                "element": ch.element,
                "operation": ch.operation,
                "object_id": ch.object_id,
                "fields": list(ch.payload.keys()),
            }
            for ch in self.changes
        ]
