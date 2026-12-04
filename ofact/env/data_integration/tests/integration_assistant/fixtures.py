"""
Synthetic SourceSummary fixtures for cross-source-link tests of the Data Integration Assistant.

Scenario: a BOM (dimension) and an EventLog (fact) share part identities,
but use differently named columns (Material No. vs Part_ID). The EventLog
additionally has an 'Assembly' column of the same PART class WITHOUT value
overlap — the value-overlap check must prefer 'Part_ID' over 'Assembly'.
"""

from __future__ import annotations

from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
    SourceModality,
    SourceSummary,
)


def bom_summary() -> SourceSummary:
    """Dimension source: BOM with part master data (no timestamps)."""
    return SourceSummary(
        source_path="data/bom.xlsx",
        modality=SourceModality.STRUCTURED,
        columns=["Material No.", "Material Group", "Quantity"],
        dtypes={
            "Material No.": "object",
            "Material Group": "object",
            "Quantity": "int64",
        },
        sample_rows=[
            {"Material No.": "A100", "Material Group": "GEAR", "Quantity": "2"},
            {"Material No.": "A200", "Material Group": "SHAFT", "Quantity": "1"},
            {"Material No.": "A300", "Material Group": "GEAR", "Quantity": "4"},
            {"Material No.": "A400", "Material Group": "BOLT", "Quantity": "8"},
        ],
        n_rows=4,
        metadata={"sheet_name": "BOM"},
    )


def event_log_summary() -> SourceSummary:
    """
    Fact source: EventLog with two PART-class columns.
      - 'Part_ID'  overlaps the BOM (A100/A200/A300) → should be linked.
      - 'Assembly' does NOT overlap (X1/X2)          → must be ignored.
    """
    return SourceSummary(
        source_path="data/event_log.xlsx",
        modality=SourceModality.STRUCTURED,
        columns=[
            "Order ID",
            "Part_ID",
            "Assembly",
            "Start Time",
            "End Time",
            "Machine",
        ],
        dtypes={
            "Order ID": "object",
            "Part_ID": "object",
            "Assembly": "object",
            "Start Time": "datetime64[ns]",
            "End Time": "datetime64[ns]",
            "Machine": "object",
        },
        sample_rows=[
            {
                "Order ID": "O1",
                "Part_ID": "A100",
                "Assembly": "X1",
                "Start Time": "2026-01-01 08:00:00",
                "End Time": "2026-01-01 08:30:00",
                "Machine": "M1",
            },
            {
                "Order ID": "O2",
                "Part_ID": "A200",
                "Assembly": "X2",
                "Start Time": "2026-01-01 09:00:00",
                "End Time": "2026-01-01 09:45:00",
                "Machine": "M2",
            },
            {
                "Order ID": "O3",
                "Part_ID": "A300",
                "Assembly": "X1",
                "Start Time": "2026-01-01 10:00:00",
                "End Time": "2026-01-01 10:20:00",
                "Machine": "M1",
            },
        ],
        n_rows=3,
        metadata={"sheet_name": "Events"},
    )


def layout_summary() -> SourceSummary:
    """Second dimension source: Layout with resource master data."""
    return SourceSummary(
        source_path="data/layout.csv",
        modality=SourceModality.STRUCTURED,
        columns=["Machine", "Machine Type", "Workstation"],
        dtypes={
            "Machine": "object",
            "Machine Type": "object",
            "Workstation": "object",
        },
        sample_rows=[
            {"Machine": "M1", "Machine Type": "CNC", "Workstation": "WS1"},
            {"Machine": "M2", "Machine Type": "LATHE", "Workstation": "WS2"},
        ],
        n_rows=2,
        metadata={"delimiter": "','"},
    )


def all_summaries() -> list[SourceSummary]:
    """BOM + EventLog + Layout — full cross-source scenario."""
    return [bom_summary(), event_log_summary(), layout_summary()]


def layout_with_generic_type() -> SourceSummary:
    """
    Layout whose 'Machine Type' shares NO values with the BOM 'Material Group'.
    Both map to a type class ("EntityType'" / "PartType'"); the type-class
    safeguard must prevent a spurious cross-link between them.
    """
    return SourceSummary(
        source_path="data/layout.csv",
        modality=SourceModality.STRUCTURED,
        columns=["Machine", "Machine Type"],
        dtypes={"Machine": "object", "Machine Type": "object"},
        sample_rows=[
            {"Machine": "M1", "Machine Type": "CNC"},
            {"Machine": "M2", "Machine Type": "LATHE"},
        ],
        n_rows=2,
        metadata={"delimiter": "','"},
    )
