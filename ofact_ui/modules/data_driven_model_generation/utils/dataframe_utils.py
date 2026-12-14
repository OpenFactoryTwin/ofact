# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Pure DataFrame / record transformation helpers."""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd

from ofact.env.data_integration.config import (
    BOOL_COLS,
    COL_DROPDOWN_COLS,
    COLUMNS_GROUP_MAP,
)
from ofact.env.data_integration.preprocessing.data_entry_mapping import (
    split_special_handling_entry,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogSpecialHandling,
    EventLogStandardClasses,
)


# ── Bool normalisation ────────────────────────────────────────────────────────


def normalize_bool_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in BOOL_COLS:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: (
                    "True"
                    if (x is True or str(x) in ("True", "1", "1.0"))
                    else (
                        "False"
                        if (x is False or str(x) in ("False", "0", "0.0"))
                        else x
                    )
                )
            )
    return df


def denormalize_bool_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in BOOL_COLS:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: (
                    True if str(x) == "True" else (False if str(x) == "False" else x)
                )
            )
    return df


# ── Record conversion ─────────────────────────────────────────────────────────


def to_records(df: pd.DataFrame) -> list[dict]:
    return df.replace({np.nan: None}).to_dict("records")


def to_records_col(df: pd.DataFrame) -> list[dict]:
    """Column-table records; special_handling shown compact, kept in full.

    The visible ``special_handling`` cell holds only the token names; the
    complete tokens (parameters included) ride along in the hidden
    ``HANDLING_FULL_KEY`` field of the same record (see ``with_handling``).
    """
    df = normalize_bool_cols(df)
    if "special_handling" in df.columns:
        df = df.copy()
        tokens = df["special_handling"].apply(parse_handling)
        df[HANDLING_FULL_KEY] = tokens.apply(format_handling)
        df["special_handling"] = tokens.apply(handling_display)
    return df.replace({np.nan: None}).to_dict("records")


def from_records(data: list[dict] | None, col_ids: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(data or [], columns=col_ids)
    return df.replace({"nan": None, "None": None, "NaN": None})


# ── Column helpers ────────────────────────────────────────────────────────────


def next_identification(rows: list[dict]) -> int:
    ids = []
    for r in rows or []:
        v = r.get("identification")
        if v is not None:
            try:
                ids.append(int(float(str(v))))
            except (ValueError, TypeError):
                pass
    return (max(ids) + 1) if ids else 1


def has_note(row: dict) -> bool:
    n = row.get("Notes")
    return bool(n) and str(n).strip() not in ("", "nan", "None")


def build_tooltip_data(records: list[dict]) -> list[dict]:
    return [
        {"external": {"value": f"📝 **Notes:** {row['Notes']}", "type": "markdown"}}
        if has_note(row)
        else {}
        for row in records
    ]


def note_styles(records: list[dict]) -> list[dict]:
    return [
        {
            "if": {"row_index": i, "column_id": "external"},
            "borderLeft": "3px solid #8e44ad",
            "backgroundColor": "#fdf2ff",
        }
        for i, row in enumerate(records)
        if has_note(row)
    ]


def build_col_dropdown(col_df: pd.DataFrame) -> dict:
    dd: dict = {}
    for c, vals in COL_DROPDOWN_COLS.items():
        if c in col_df.columns:
            dd[c] = {
                "options": [{"label": v, "value": v} for v in vals],
                "clearable": True,
            }
    for c in BOOL_COLS:
        if c in col_df.columns:
            dd[c] = {
                "options": [
                    {"label": "✓", "value": "True"},
                    {"label": "✗", "value": "False"},
                ],
                "clearable": False,
            }
    return dd


# ── Adapter column dropdown helpers ──────────────────────────────────────────


def build_external_dropdown_conditional(
    source_columns_map: dict,
    current_records: list[dict] | None = None,
) -> list[dict]:
    existing: dict[str, set[str]] = {}
    for r in current_records or []:
        src, val = str(r.get("source", "")).strip(), r.get("external")
        if src and val not in (None, "", "nan", "None"):
            existing.setdefault(src, set()).add(str(val))

    result = []
    for source_name, columns in (source_columns_map or {}).items():
        values = [str(c) for c in (columns or [])]
        for v in sorted(existing.get(source_name, set())):
            if v not in values:
                values.append(v)
        result.append(
            {
                "if": {
                    "column_id": "external",
                    "filter_query": f'{{source}} = "{source_name}"',
                },
                "options": [{"label": v, "value": v} for v in values],
                "clearable": True,
            }
        )
    return result


# ── special_handling cell (de)serialization ───────────────────────────────────


def parse_handling(cell) -> list:
    """Cell string/list -> clean token list (bare strings and dict tokens).

    A cell is round-trippable with :func:`format_handling`: parameterized
    single-key mapping tokens (``{"EXTRACT_VALUE": {...}}``, ADR 0014)
    stay dicts, bare-string tokens stay stripped strings.
    """
    if cell is None or (isinstance(cell, float)):
        return []
    if isinstance(cell, list):
        return [
            token if isinstance(token, dict) else str(token).strip()
            for token in cell
            if isinstance(token, dict) or str(token).strip()
        ]
    s = str(cell).strip()
    if not s or s in ("nan", "None"):
        return []
    if s.startswith("["):  # JSON/py-list literal
        try:
            literal = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            literal = None
        if isinstance(literal, list):
            if any(isinstance(token, dict) for token in literal):
                return literal  # parameterized token form: keep dicts intact
            return [str(token).strip() for token in literal if str(token).strip()]
    return [t.strip() for t in s.split(",") if t.strip()]  # "a, b"


def format_handling(tokens: list) -> str | None:
    """Token list -> compact display string for the cell.

    All-string lists join with ``", "`` (legacy cells keep their format);
    a list carrying a parameterized dict token serializes as a Python
    list literal so :func:`parse_handling` round-trips the dicts.
    """
    tokens = [t for t in (tokens or []) if t]
    if not tokens:
        return None
    if all(isinstance(t, str) for t in tokens):
        return ", ".join(tokens)
    return repr(tokens)


# Hidden record field (no table column) with the complete special_handling
# tokens; the visible cell shows only their names.
HANDLING_FULL_KEY = "special_handling_full"


def handling_display(tokens: list) -> str | None:
    """Compact cell text: the token names only, e.g. ``"GROUP_VALUES, ffill"``.

    Args:
        tokens: Token list (bare strings and single-key dict tokens).

    Returns:
        The distinct token names joined with ``", "``, or None when empty.
    """
    names = [
        next(iter(token)) if isinstance(token, dict) else token
        for token in tokens or []
        if token
    ]
    return ", ".join(dict.fromkeys(names)) or None


def handling_tokens(row: dict) -> list:
    """The complete special_handling tokens of a table row.

    Reads the hidden full field when present, otherwise the visible cell
    (rows added in the table before any handling edit carry no full field).

    Args:
        row: One column-table record.

    Returns:
        The token list, parameters included.
    """
    full = (row or {}).get(HANDLING_FULL_KEY)
    return parse_handling(
        full if full not in (None, "") else (row or {}).get("special_handling")
    )


def with_handling(row: dict, tokens: list) -> dict:
    """Copy of ``row`` with new special_handling tokens (compact + full).

    Args:
        row: One column-table record.
        tokens: The new token list.

    Returns:
        The record with the names in the visible cell and the complete
        tokens in ``HANDLING_FULL_KEY``.
    """
    return {
        **row,
        "special_handling": handling_display(tokens),
        HANDLING_FULL_KEY: format_handling(tokens),
    }


def interactive_subtype_token() -> dict:
    """The CLASSIFY_SUBTYPE token the UI writes: with the interactive review.

    A subtype classification set in the UI pauses the pipeline for the
    subtype review by default (user, 2026-12-08; ADR 0041 parameter).

    Returns:
        ``{"CLASSIFY_SUBTYPE": {"interactive": True}}``
    """
    return {EventLogSpecialHandling.CLASSIFY_SUBTYPE.string: {"interactive": True}}


def with_resource_classification(rows: list[dict] | None) -> list[dict] | None:
    """Rows mapped to the generic RESOURCE get the subtype classification.

    The generic Resource never enters the State Model; its resources are
    always classified into Stationary / NonStationaryResource, so the row
    shows the CLASSIFY_SUBTYPE token (user, 2026-12-02; the data integration
    adds it in any case), written with the interactive review.

    Args:
        rows: Column-table records.

    Returns:
        The records with the token added, or None when no row changed.
    """
    token = EventLogSpecialHandling.CLASSIFY_SUBTYPE.string
    changed = False
    result = []
    for row in rows or []:
        if (row or {}).get("class") == EventLogStandardClasses.RESOURCE.name:
            tokens = handling_tokens(row)
            if not any(split_special_handling_entry(t)[0] == token for t in tokens):
                row = with_handling(row, tokens + [interactive_subtype_token()])
                changed = True
        result.append(row)
    return result if changed else None


def handling_records_for_save(rows: list[dict] | None) -> list[dict]:
    """Records ready for the yml: full tokens back in the visible field.

    Args:
        rows: Column-table records.

    Returns:
        Copies without ``HANDLING_FULL_KEY`` whose ``special_handling``
        holds the complete tokens again.
    """
    records = []
    for row in rows or []:
        record = dict(row or {})
        full = record.pop(HANDLING_FULL_KEY, None)
        if full not in (None, ""):
            record["special_handling"] = full
        records.append(record)
    return records


# ── Column-mapping table ──────────────────────────────────────────────────────


# Display names for column-mapping headers: the id stays the data key that
# saved YAMLs, assistant proposals and the mapper share — only the header
# shown in the Table View changes.
_COLUMN_LABELS = {"class": "MODEL CLASS"}

# Header marker of the columns carrying an info text (tooltip_header).
INFO_MARKER = " ℹ️"

# "What belongs in this column": one info text per column-mapping column,
# shown as a tooltip_header over the leaf header cell. Semantics follow the
# DataEntryMapping reference (generation_and_integration/README.md) and the
# columns_group_map of pipeline_building_blocks.yaml.
COLUMN_INFO: dict[str, str] = {
    "source": (
        "Name of the data source this row maps — must match a source of the "
        "Data Sources table. The Adapter and every later stage find the raw "
        "column through it."
    ),
    "external": (
        "Column name in the raw source file. Fill it from the columns the "
        "executed Adapter extracts; free text is allowed for planned columns."
    ),
    "Notes": (
        "Free-text note for this row (pop-up). It has no pipeline effect; "
        "it appears as a tooltip on the external column cell."
    ),
    "MG": (
        "Marks the column as used in the Model Generation pipeline — rows "
        "without the flag are ignored when a State Model is generated."
    ),
    "DI": (
        "Marks the column as used in the Data Integration pipeline — rows "
        "without the flag are ignored when data is mapped onto an existing "
        "State Model."
    ),
    "identification": (
        "Unique id of the mapping row; together with class / attribute / "
        "handling it forms the internal (standardized) column name."
    ),
    "reference identification": (
        "identification of another mapping row this one belongs to; the "
        "Aggregation step joins sources along these links."
    ),
    "class": (
        "State Model class the external column is mapped to (e.g. ORDER, "
        "PROCESS). Standardization renames the column after it."
    ),
    "attribute": (
        "State Model attribute of the class (e.g. executed_start_time); with "
        "class it forms the internal column name."
    ),
    "value": (
        "Static value for a column that is missing in the source (Static "
        "refinement); the pipeline fills it without reading raw data."
    ),
    "handling": (
        "Standardization handling role of the column values (event log "
        "handling token); part of the internal column name when set."
    ),
    "mandatory": (
        "Drops rows whose value in this column is empty, scoped by prefix: "
        "'MG…', 'DI…' or 'MD…' (both pipelines) followed by True/False."
    ),
    "depends on": (
        "Step annotation of the row (e.g. 'Mapping'): what the Preprocessing "
        "configuration of this column depends on; carried, not consumed."
    ),
    "combination_part": (
        "'order;required' — columns of one group are concatenated "
        "(space-joined) into the first column of the group, in this order."
    ),
    "action": "Reserved splitting rule — not consumed by today's pipeline.",
    "separator": (
        "Reserved splitting rule (separator) — not consumed by today's pipeline."
    ),
    "operation id": (
        "Reserved splitting rule (operation id) — not consumed by today's pipeline."
    ),
    "old value": (
        "Value replaced in preprocessing; together with 'replacing value' "
        "it forms the replacement rule."
    ),
    "replacing value": (
        "New value of the replacement; 'old value' is replaced by it in preprocessing."
    ),
    "delete": "Reserved delete rule — not consumed by today's pipeline.",
    "sort by": "Reserved sort rule — not consumed by today's pipeline.",
    "time filter": (
        "Datetime column the Raw Preprocessing filters the rows with, "
        "between the pipeline's start and end timestamp."
    ),
    "filter operation": (
        "Filter operator applied to this column after Standardization "
        "(e.g. allow the listed values)."
    ),
    "filter by": ("Values of the filter operation — a literal list of allowed values."),
    "special_handling": (
        "Value tokens such as ffill, CLASSIFY_SUBTYPE or GROUP_VALUES "
        "(pop-up); they steer value grouping and subtype refinement."
    ),
}

# Header info of the Data Sources table (same mechanism). The stage fields
# (Standardization, Preprocessing) are hidden table columns — no info needed.
SRC_COLUMN_INFO: dict[str, str] = {
    "source": (
        "Unique name of the data source; the Column Mapping rows reference "
        "it and the pipeline configures this source under it."
    ),
    "name space": (
        "Namespace of the source, carried into the pipeline's source "
        "settings (e.g. static_model)."
    ),
    "Adapter": (
        "Adapter class reading the raw data (dropdown). The Raw "
        "Preprocessing step is derived from it."
    ),
    "path": (
        "Path of the raw file, relative to the project path (MSSQL sources "
        "use their own connection settings)."
    ),
    "classification": (
        "Source classification of the Data Integration Assistant (e.g. 'OCEL - Order', "
        "'OCEL - Executions'); it presets the standardization / "
        "preprocessing profile of the source."
    ),
    "sequence": (
        "Sequence marker of the source, carried into the pipeline's source settings."
    ),
    "standardized data path": (
        "Path of the standardized data of this source, carried into the "
        "pipeline's source settings."
    ),
    "skiprows": (
        "Number of header rows the Excel Adapter skips before the data "
        "starts (Excel sources only)."
    ),
}


def info_label(col_id: str, info: dict[str, str], label: str | None = None) -> str:
    """Header label with the info marker when the column has an info text.

    Args:
        col_id: Column id (the header key of *info*).
        info: Column id -> info text (``COLUMN_INFO`` or ``SRC_COLUMN_INFO``).
        label: Label to decorate; defaults to *col_id*.

    Returns:
        The label, plus ``INFO_MARKER`` when an info text exists.
    """
    text = label if label is not None else col_id
    return f"{text}{INFO_MARKER}" if col_id in info else text


def build_header_tooltips(col_ids: list[str], info: dict[str, str]) -> dict:
    """tooltip_header entries for the columns carrying an info text.

    Args:
        col_ids: Ids of the table's columns.
        info: Column id -> info text (``COLUMN_INFO`` or ``SRC_COLUMN_INFO``).

    Returns:
        ``{column id: {"value": info, "type": "markdown"}}`` for DataTable's
        ``tooltip_header``; columns without an info text are left out.
    """
    return {c: {"value": info[c], "type": "markdown"} for c in col_ids if c in info}


def build_col_columns(col_df: pd.DataFrame) -> list[dict]:
    return [
        {
            "name": [
                COLUMNS_GROUP_MAP.get(c, ""),
                info_label(c, COLUMN_INFO, _COLUMN_LABELS.get(c, c)),
            ],
            "id": c,
            # special_handling and Notes are edited in their pop-ups
            "editable": c not in ("special_handling", "Notes"),
            **(
                {"presentation": "dropdown"}
                if c in COL_DROPDOWN_COLS or c in BOOL_COLS
                else {}
            ),
        }
        for c in col_df.columns
        if c != HANDLING_FULL_KEY
    ]
