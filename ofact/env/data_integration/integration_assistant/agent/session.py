### SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""
### IntegrationSession — Multi-Step Workflow and Pipeline Export

Manages the full mapping workflow from proposal to a ready-to-run pipeline
configuration.  Now handles generic Proposal types alongside MappingProposal,
enabling future capabilities (ProcessProposal, LayoutProposal, …) without
changes to the session's core propose → refine → confirm loop.

New in this version:

    - _pending / _confirmed typed as dict[str, Proposal] (base type)
    - export_to_excel / export_to_yaml filter for MappingProposal instances

    - propose_cross_source_links filters for MappingProposal instances
    - apply(output_path, registry) routes all proposal types via ApplyTargetRegistry

    - isinstance guards in refinement methods for graceful error messages

"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml

from ofact.env.data_integration.integration_assistant.agent.integration_assistant import (
    IntegrationAssistant,
)
from ofact.env.data_integration.integration_assistant.core.proposal_base import Proposal
from ofact.env.data_integration.integration_assistant.proposal import (
    ColumnMappingProposal,
    MappingProposal,
)
from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
    SourceSummary,
)
from ofact.env.data_integration.helper import load_blocks_defaults
from ofact.env.data_integration.preprocessing.data_entry_mapping import DataEntryMapping
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EVENT_LOG_ATTRIBUTE_CLASSES,
    attribute_from_string,
    EventLogResourceAttributes,
    EventLogStandardClasses,
    EventLogStandardHandling,
)

logger = logging.getLogger(__name__)


### ── Vocabulary reverse maps ────────────────────────────────────────────────────

_CLASS_STR_TO_NAME: dict[str, str] = {m.string: m.name for m in EventLogStandardClasses}
# Resource attributes are not offered to the agent
_AGENT_ATTRIBUTE_CLASSES = tuple(
    c for c in EVENT_LOG_ATTRIBUTE_CLASSES if c is not EventLogResourceAttributes
)
_ATTR_STR_TO_NAME: dict[str, str] = {
    m.string: m.name for c in _AGENT_ATTRIBUTE_CLASSES for m in c
}
_HANDLING_STR_TO_NAME: dict[str, str] = {
    m.string: m.name for m in EventLogStandardHandling
}


def _to_excel_class(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    if value in _CLASS_STR_TO_NAME:
        return _CLASS_STR_TO_NAME[value]
    try:
        EventLogStandardClasses[value]
        return value
    except KeyError:
        return None


def _to_excel_attr(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    if value in _ATTR_STR_TO_NAME:
        return _ATTR_STR_TO_NAME[value]
    try:
        attribute_from_string(value, _AGENT_ATTRIBUTE_CLASSES)
        return value
    except KeyError:
        return None


def _to_excel_handling(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    if value in _HANDLING_STR_TO_NAME:
        return _HANDLING_STR_TO_NAME[value]
    try:
        EventLogStandardHandling[value]
        return value
    except KeyError:
        return None


def _adapter_type(source_path: str) -> str:
    return {".xlsx": "Excel", ".csv": "csv"}.get(
        Path(source_path).suffix.lower(), "Excel"
    )


### ── Excel columns-sheet layout ─────────────────────────────────────────────────

_COLS_SHEET_COLUMNS: list[str] = [
    "source",
    "external",
    "Notes",
    "MG",
    "DI",
    "identification",
    "class",
    "reference identification",
    "attribute",
    "value",
    "depends on",
    "handling",
    "mandatory",
    "combination_part",
    "action",
    "separator",
    "operation id",
    "old value",
    "replacing value",
    "delete",
    "sort by",
    "time filter",
    "filter operation",
    "filter by",
    "special_handling",
]

_COLS_SHEET_GROUPS: list[str] = [
    "",
    "",
    "",
    "",
    "",
    "Mapping",
    "Mapping",
    "Mapping",
    "Mapping",
    "Static refinement",
    "Mapping",
    "Handling",
    "MG/DI/M(G)D(I)",
    "Combination",
    "Separation",
    "Separation",
    "Separation",
    "Replace",
    "Replace",
    "Delete",
    "Sort",
    "Filter",
    "Filter",
    "Filter",
    "Adapter",
]

_SOURCES_SHEET_COLUMNS: list[str] = [
    "source",
    "name space",
    "Adapter",
    "path",
    "sequence",
    "standardized data path",
    "skiprows",
]


def export_proposals_to_excel(
    proposals: list[MappingProposal],
    output_path: Path,
    project_path: Optional[Path] = None,
    blocks_path: Optional[Path] = None,
) -> Path:
    """Standalone export — no Session or Agent required."""
    if not proposals:
        raise ValueError("No MappingProposal instances to export.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # reuse the existing helpers via a minimal throwaway session
    _s = IntegrationSession.__new__(IntegrationSession)
    _s._project_path = Path(project_path) if project_path else None
    _s._blocks_path = Path(blocks_path) if blocks_path else None

    general_df = pd.DataFrame([_s._general_dict()])
    sources_df = _s._build_sources_df(proposals)
    columns_df = _s._build_columns_df(proposals)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        general_df.to_excel(writer, sheet_name="general", index=False)
        sources_df.to_excel(writer, sheet_name="data sources", index=False)
        columns_df.to_excel(writer, sheet_name="columns", index=False, startrow=1)
        ws = writer.sheets["columns"]
        for col_idx, label in enumerate(_COLS_SHEET_GROUPS, 1):
            ws.cell(row=1, column=col_idx, value=label)

    return output_path


### ── IntegrationSession ─────────────────────────────────────────────────────────────


class IntegrationSession:
    """
     Multi-step assistant workflow: propose → refine → confirm → export / apply.

    #### State
     _pending:   {source_name: Proposal} — awaiting review/confirmation.
     _confirmed: {source_name: Proposal} — user-confirmed, ready for export.

     Both dicts accept any Proposal subtype so the session can hold
     MappingProposal and future types (ProcessProposal, …) side by side.
     Export methods filter by isinstance(p, MappingProposal) where needed.
    """

    def __init__(
        self,
        agent: IntegrationAssistant,
        project_path: Optional[Path] = None,
        blocks_path: Optional[Path] = None,
    ) -> None:
        self._agent = agent
        self._project_path = Path(project_path) if project_path else None
        self._blocks_path = Path(blocks_path) if blocks_path else None

        self._pending: dict[str, Proposal] = {}
        self._confirmed: dict[str, Proposal] = {}
        self._summaries: dict[str, SourceSummary] = {}

    # ── Properties ─────────────────────────────────────────────────────────────

    @property
    def agent(self) -> IntegrationAssistant:
        return self._agent

    @property
    def project_path(self) -> Optional[Path]:
        return self._project_path

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    @property
    def confirmed_count(self) -> int:
        return len(self._confirmed)

    @property
    def pending_source_names(self) -> list[str]:
        return list(self._pending.keys())

    @property
    def confirmed_source_names(self) -> list[str]:
        return list(self._confirmed.keys())

    # ── Proposal management ────────────────────────────────────────────────────

    def add_sources(
        self,
        source_summaries: list[SourceSummary],
        **llm_kwargs: Any,
    ) -> list:
        """
        Process source summaries via the agent and add results to the pending queue.
        """
        proposals = self._agent.process_sources(source_summaries, **llm_kwargs)
        for summary, proposal in zip(source_summaries, proposals):
            self._pending[proposal.source_name] = proposal
            self._summaries[proposal.source_name] = summary
        logger.info(
            "IntegrationSession.add_sources: %d proposal(s) queued.", len(proposals)
        )
        return proposals

    def add_proposal(self, proposal: Proposal) -> None:
        """Manually add or replace a proposal in the pending queue."""
        self._pending[proposal.source_name] = proposal

    def get_pending(self) -> list[Proposal]:
        return list(self._pending.values())

    def get_confirmed(self) -> list[Proposal]:
        return list(self._confirmed.values())

    def get_proposal(self, source_name: str) -> Optional[Proposal]:
        return self._pending.get(source_name)

    def get_confirmed_proposal(self, source_name: str) -> Optional[Proposal]:
        return self._confirmed.get(source_name)

    # ── Refinement ─────────────────────────────────────────────────────────────

    def refine_column(
        self,
        source_name: str,
        external_column: str,
        **updates: Any,
    ) -> Optional[ColumnMappingProposal]:
        """
        Update specific fields of a ColumnMappingProposal in the pending queue.

        Only supported for MappingProposal.  Returns None for other types.
        """
        proposal = self._pending.get(source_name)
        if proposal is None:
            logger.warning(
                "IntegrationSession.refine_column: '%s' not in pending queue.",
                source_name,
            )
            return None

        if not isinstance(proposal, MappingProposal):
            logger.warning(
                "IntegrationSession.refine_column: '%s' is a %s, not a MappingProposal. "
                "Column refinement is only supported for structured sources.",
                source_name,
                type(proposal).__name__,
            )
            return None

        new_cols: list[ColumnMappingProposal] = []
        updated_col: Optional[ColumnMappingProposal] = None

        for col in proposal.column_proposals:
            if col.external_column == external_column:
                updated_col = dataclasses.replace(col, **updates)
                new_cols.append(updated_col)
            else:
                new_cols.append(col)

        if updated_col is None:
            logger.warning(
                "IntegrationSession.refine_column: column '%s' not found in '%s'.",
                external_column,
                source_name,
            )
            return None

        self._pending[source_name] = dataclasses.replace(
            proposal, column_proposals=new_cols
        )
        return updated_col

    def set_column_proposals(
        self,
        source_name: str,
        column_proposals: list[ColumnMappingProposal],
    ) -> bool:
        """
        Replace the entire column proposal list for a pending MappingProposal.

        Returns False if the source is not a MappingProposal.
        """
        proposal = self._pending.get(source_name)
        if proposal is None:
            logger.warning(
                "IntegrationSession.set_column_proposals: '%s' not in pending.",
                source_name,
            )
            return False
        if not isinstance(proposal, MappingProposal):
            logger.warning(
                "IntegrationSession.set_column_proposals: '%s' is %s — skipped.",
                source_name,
                type(proposal).__name__,
            )
            return False
        self._pending[source_name] = dataclasses.replace(
            proposal, column_proposals=column_proposals
        )
        return True

    # ── Confirmation ───────────────────────────────────────────────────────────

    def confirm_proposal(self, source_name: str) -> bool:
        if source_name not in self._pending:
            logger.warning(
                "IntegrationSession.confirm_proposal: '%s' not in pending.", source_name
            )
            return False
        self._confirmed[source_name] = self._pending.pop(source_name)
        logger.info("IntegrationSession: confirmed '%s'.", source_name)
        return True

    def confirm_all(self) -> int:
        names = list(self._pending.keys())
        for name in names:
            self.confirm_proposal(name)
        logger.info(
            "IntegrationSession.confirm_all: %d proposal(s) confirmed.", len(names)
        )
        return len(names)

    def unconfirm_proposal(self, source_name: str) -> bool:
        if source_name not in self._confirmed:
            return False
        self._pending[source_name] = self._confirmed.pop(source_name)
        logger.info(
            "IntegrationSession: unconfirmed '%s' — moved back to pending.", source_name
        )
        return True

    # ── DataEntryMapping conversion ────────────────────────────────────────────

    def to_data_entry_mappings(
        self,
        source_name: str,
        use_confirmed: bool = True,
    ) -> list[DataEntryMapping]:
        """
        Convert a source's MappingProposal to DataEntryMapping objects.

        Raises TypeError for non-MappingProposal sources.
        """
        store = self._confirmed if use_confirmed else self._pending
        if source_name not in store:
            queue = "confirmed" if use_confirmed else "pending"
            raise KeyError(
                f"Source '{source_name}' not found in {queue} proposals. "
                f"Available: {list(store.keys())}"
            )
        proposal = store[source_name]
        if not isinstance(proposal, MappingProposal):
            raise TypeError(
                f"Source '{source_name}' holds a {type(proposal).__name__}, not a "
                f"MappingProposal.  DataEntryMappings are only available for "
                "structured sources."
            )

        return proposal.to_data_entry_mappings()

    def all_to_data_entry_mappings(
        self,
        use_confirmed: bool = True,
    ) -> dict[str, list[DataEntryMapping]]:
        store = self._confirmed if use_confirmed else self._pending
        result = {}
        for name, proposal in store.items():
            if isinstance(proposal, MappingProposal):
                result[name] = self.to_data_entry_mappings(
                    name, use_confirmed=use_confirmed
                )
        return result

    # ── Export: Excel ──────────────────────────────────────────────────────────

    def export_to_excel(
        self,
        output_path: Path,
        include_pending: bool = False,
    ) -> Path:
        """
        Export MappingProposals to an OFacT pipeline mapper Excel file.

        Non-MappingProposal instances in the session are silently skipped.
        """
        proposals = [
            p
            for p in self._collect_for_export(include_pending)
            if isinstance(p, MappingProposal)
        ]
        if not proposals:
            raise ValueError("No MappingProposal instances available.")

        return export_proposals_to_excel(
            proposals,
            output_path,
            project_path=self._project_path,
            blocks_path=self._blocks_path,
        )
        return output_path

    # ── Export: YAML ───────────────────────────────────────────────────────────

    def export_to_yaml(
        self,
        output_path: Path,
        include_pending: bool = False,
    ) -> Path:
        """Export MappingProposals to an OFacT pipeline mapper YAML file."""
        all_proposals = self._collect_for_export(include_pending)
        proposals = [p for p in all_proposals if isinstance(p, MappingProposal)]

        if not proposals:
            raise ValueError("No MappingProposal instances available for YAML export.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "general": self._general_dict(),
            "data_sources": self._build_sources_list(proposals),
            "columns": self._build_columns_list(proposals),
        }

        with open(output_path, "w", encoding="utf-8") as f:
            yaml.dump(
                data,
                f,
                allow_unicode=True,
                sort_keys=False,
                default_flow_style=False,
            )

        logger.info(
            "IntegrationSession.export_to_yaml: %d source(s) → '%s'.",
            len(proposals),
            output_path,
        )
        return output_path

    # ── Generic apply via ApplyTargetRegistry ──────────────────────────────────

    def apply(
        self,
        output_path: Path,
        registry: Any,  # ApplyTargetRegistry — avoids circular import at module level
        include_pending: bool = False,
        **kwargs: Any,
    ) -> dict[str, Path]:
        """
        Route all confirmed proposals to their ApplyTargets via *registry*.

        Proposals are grouped by apply_target_key() and each group is
        handed to the registered ApplyTarget.  Unregistered keys are skipped
        with a warning.

        Args:
            output_path:     Target path forwarded to each ApplyTarget.apply().
            registry:        An ApplyTargetRegistry instance.
            include_pending: Also route pending (unconfirmed) proposals.
            **kwargs:        Forwarded to each ApplyTarget.apply().

        Returns:
            {apply_target_key: written_path} for each key that was applied.
        """
        all_proposals = self._collect_for_export(include_pending)
        output_path = Path(output_path)

        # Group proposals by their routing key
        by_key: dict[str, list[Proposal]] = {}
        for p in all_proposals:
            key = (
                p.apply_target_key()
                if hasattr(p, "apply_target_key")
                else "mapper_xlsx"
            )
            by_key.setdefault(key, []).append(p)

        results: dict[str, Path] = {}
        for key, group in by_key.items():
            if not registry.has(key):
                logger.warning(
                    "IntegrationSession.apply: no ApplyTarget for key '%s' "
                    "— skipping %d proposal(s).",
                    key,
                    len(group),
                )
                continue
            target = registry.get(key)
            written = target.apply(group, output_path, **kwargs)
            results[key] = written
            logger.info("IntegrationSession.apply: '%s' → '%s'.", key, written)

        if not results:
            logger.warning(
                "IntegrationSession.apply: no proposals matched any ApplyTarget."
            )
        return results

    # ── Cross-source linking ───────────────────────────────────────────────────

    def propose_cross_source_links(
        self,
        use_llm: bool = False,
        include_pending: bool = False,
        **llm_kwargs: Any,
    ) -> list:
        """
        Propose identification ↔ reference_identification links across sources.

        Only MappingProposal instances are considered; other proposal types are
        silently skipped (the cross-source linker requires column_proposals).
        """
        from ofact.env.data_integration.integration_assistant.capabilities.cross_source_linker import (
            CrossSourceLinker,
        )

        all_confirmed = list(self._confirmed.values())
        if include_pending:
            for name, p in self._pending.items():
                if name not in self._confirmed:
                    all_confirmed.append(p)

        # Filter: only MappingProposal has column_proposals needed by the linker
        proposals = [p for p in all_confirmed if isinstance(p, MappingProposal)]

        if not proposals:
            logger.warning(
                "IntegrationSession.propose_cross_source_links: no MappingProposal "
                "instances available."
            )
            return []

        linker = CrossSourceLinker()
        summaries = {
            p.source_name: self._summaries[p.source_name]
            for p in proposals
            if p.source_name in self._summaries
        }

        if use_llm and self._agent.has_llm:
            return linker.link_with_llm(
                proposals,
                self._agent.llm_client,
                source_summaries=summaries,
                **llm_kwargs,
            )
        return linker.link(proposals, source_summaries=summaries)

    # ── Utilities ──────────────────────────────────────────────────────────────

    def summary(self) -> str:
        llm_status = "available" if self._agent.has_llm else "not configured"
        lines = [
            "╔══ IntegrationSession ══════════════════════════════════════╗",
            f"║  Pending   : {self.pending_count:>3d} source(s)",
            f"║  Confirmed : {self.confirmed_count:>3d} source(s)",
            f"║  Project   : {self._project_path or '(not set)'}",
            f"║  LLM       : {llm_status}",
            "║",
        ]
        for name, p in self._pending.items():
            if isinstance(p, MappingProposal):
                matched = sum(1 for c in p.column_proposals if c.state_model_class)
                total = len(p.column_proposals)
            else:
                matched, total = 0, 0
            conf = getattr(p, "overall_confidence", 0.0)
            lines.append(
                f"║  [PENDING  ] {name[:32]:<32} "
                f"{matched:>3}/{total:<3} mapped  conf={conf:.0%}"
            )
        for name, p in self._confirmed.items():
            if isinstance(p, MappingProposal):
                matched = sum(1 for c in p.column_proposals if c.state_model_class)
                total = len(p.column_proposals)
            else:
                matched, total = 0, 0
            conf = getattr(p, "overall_confidence", 0.0)
            lines.append(
                f"║  [CONFIRMED] {name[:32]:<32} "
                f"{matched:>3}/{total:<3} mapped  conf={conf:.0%}"
            )
        lines.append("╚═══════════════════════════════════════════════════════╝")
        return "\n".join(lines)

    def reset(self, clear_confirmed: bool = False) -> None:
        n_pending = len(self._pending)
        self._pending.clear()
        n_confirmed = 0
        if clear_confirmed:
            n_confirmed = len(self._confirmed)
            self._confirmed.clear()
        logger.info(
            "IntegrationSession.reset: cleared %d pending + %d confirmed.",
            n_pending,
            n_confirmed,
        )

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _collect_for_export(
        self,
        include_pending: bool = False,
    ) -> list[Proposal]:
        proposals = list(self._confirmed.values())
        if include_pending:
            for name, p in self._pending.items():
                if name not in self._confirmed:
                    proposals.append(p)
        if not proposals:
            raise ValueError(
                "No proposals available for export. "
                "Call confirm_all() first, or set include_pending=True."
            )
        return proposals

    def _general_dict(self) -> dict:
        if self._blocks_path is not None:
            return load_blocks_defaults(blocks_path=self._blocks_path)
        return load_blocks_defaults()

    def _relative_path(self, source_path: str) -> str:
        if self._project_path is None:
            return source_path
        try:
            return str(Path(source_path).relative_to(self._project_path))
        except ValueError:
            return source_path

    def _build_sources_df(self, proposals: list[MappingProposal]) -> pd.DataFrame:
        return pd.DataFrame(
            self._build_sources_list(proposals), columns=_SOURCES_SHEET_COLUMNS
        )

    def _build_sources_list(self, proposals: list[MappingProposal]) -> list[dict]:
        rows = []
        for seq, proposal in enumerate(proposals, 1):
            rows.append(
                {
                    "source": proposal.source_name,
                    "name space": "static_model",
                    "Adapter": _adapter_type(proposal.source_path),
                    "path": self._relative_path(proposal.source_path),
                    "sequence": seq,
                    "standardized data path": None,
                    "skiprows": None,
                }
            )
        return rows

    def _build_columns_df(self, proposals: list[MappingProposal]) -> pd.DataFrame:
        return pd.DataFrame(
            self._build_columns_list(proposals), columns=_COLS_SHEET_COLUMNS
        )

    def _build_columns_list(self, proposals: list[MappingProposal]) -> list[dict]:
        rows: list[dict] = []
        fallback_id = 1
        for proposal in proposals:
            for col in proposal.column_proposals:
                if col.identification is None:
                    col.identification = fallback_id  # ← write back → stabil
                id_ = col.identification
                rows.append(self._col_to_row(col, proposal.source_name, id_))
                fallback_id = max(fallback_id, id_) + 1
        return rows

    def _col_to_row(
        self,
        col: ColumnMappingProposal,
        source_name: str,
        id_: int,
    ) -> dict:
        """
        Convert a ColumnMappingProposal to a flat dict matching _COLS_SHEET_COLUMNS.

        All unused pipeline columns are set to None so the DataFrame stays
        aligned with the sheet template regardless of proposal completeness.
        """
        return {
            "source": source_name,
            "external": col.external_column,
            "Notes": col.notes or None,
            "MG": True if col.mandatory else None,
            "DI": True if col.mandatory else None,
            "identification": id_,
            "class": _to_excel_class(col.state_model_class),
            "reference identification": col.reference_identification,
            "attribute": _to_excel_attr(col.state_model_attribute),
            "value": col.value,
            "depends on": None,
            "handling": _to_excel_handling(col.handling),
            "mandatory": True if col.mandatory else None,
            "combination_part": None,
            "action": None,
            "separator": None,
            "operation id": None,
            "old value": None,
            "replacing value": None,
            "delete": None,
            "sort by": None,
            "time filter": col.time_filter,
            "filter operation": None,
            "filter by": None,
            "special_handling": None,
        }
