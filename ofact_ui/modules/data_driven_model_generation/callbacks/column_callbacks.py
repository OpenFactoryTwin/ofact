# This file was developed with AI assistance.
"""This file is the column-mapping callback module of the data_driven_model_generation view.

It wires the Column Mapping table (add, save, notes pop-up, tooltip
decoration, Assistant proposal, special-handling editor) and the value
grouping of the ADR 0014 review loop as a three-step workflow — 1 input
values, 2 method and parameters (with the one-time gold sample setup for
taxonomy/LLM: two LLM annotation passes, agreement stats, adjudication
table, save, gold labels as categories), 3 output groups with the
evaluation against the gold sample and "Write to mapping row", which puts
the last run as grouping token into the row's special_handling (unsaved;
the yml changes only on "Save" below the table).

The review dialogs are opened from the special-handling editor: choosing
GROUP_VALUES* (value grouping) or EXTRACT_VALUE (value extraction) and
pressing "Update" opens the matching dialog for a saved row
(``update_handling``); an unsaved row gets a "save first" hint instead.

Usage example: importing this module registers callbacks on the shared app;
``load_grouping_values`` renders the column's input values (step 1),
``toggle_grouping_method`` shows help and parameters of the chosen method
(step 2) and ``run_grouping_method`` computes groups and evaluation on
demand (step 3).
"""

from __future__ import annotations

import csv
import io
import os
import threading
import time
import traceback
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import fields, replace
from pathlib import Path

import dash
import yaml
from dash import Input, Output, State, dcc, html
from ofact_ui.modules.shared import unsaved
from ofact_ui.modules.shared.state.store import STORE_DIRTY, STORE_SAVE_REQUEST

from ofact.env.data_integration.integration_assistant.core.column_mapping import (
    propose_columns,
    propose_reference_identifications,
)
from ofact.env.data_integration.config import PIPELINE_CONFIG_PATH, PipelineType
from ofact.env.data_integration.preprocessing.data_entry_mapping import (
    split_special_handling_entry,
)
from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
    EmbeddingValueGroupingConfig,
    GoldSample,
    GoldSampleEntry,
    _LABELLER_CHUNK_SIZE,
    _labeller_chunks,
    LlmValueGrouper,
    LlmValueGroupingConfig,
    TaxonomyGrouper,
    TaxonomyValueGroupingConfig,
    ValueGrouper,
    ValueGroupingConfig,
    _gold_label_key,
    _sweep_groups,
    _sweep_metrics,
    compare_to_gold_sample,
    draw_gold_sample_values,
    fill_agreed_labels,
    gold_sample_agreement,
    label_gold_sample,
    load_frozen_grouping,
    load_gold_sample,
    save_frozen_grouping,
    save_gold_sample,
    suggest_min_share,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogSpecialHandling,
)
from ..dash_app import app
from ..file_io.yaml_io import (
    DEFAULT_COL_ORDER,
    df_to_yaml_records,
    load_full_config,
    save_full_config,
)
from ..ui.components import err, no_path_warning, ok
from styles import BASE_COND
from ..utils.dataframe_utils import (
    build_tooltip_data,
    denormalize_bool_cols,
    format_handling,
    from_records,
    handling_records_for_save,
    handling_tokens,
    interactive_subtype_token,
    next_identification,
    note_styles,
    parse_handling,
    with_handling,
    with_resource_classification,
)


@app.callback(
    Output("mg-tbl-col", "data"),
    Output("mg-dd-col-source", "value"),
    Output("mg-dd-col-external", "value"),
    Output("mg-input-col-notes", "value"),
    Output("mg-dd-col-class", "value"),
    Output("mg-dd-col-attribute", "value"),
    Output("mg-dd-col-ref-identification", "value"),
    Output("mg-msg-col", "children", allow_duplicate=True),
    Input("mg-btn-add-col", "n_clicks"),
    State("mg-dd-col-source", "value"),
    State("mg-dd-col-external", "value"),
    State("mg-input-col-notes", "value"),
    State("mg-dd-col-class", "value"),
    State("mg-dd-col-attribute", "value"),
    State("mg-check-col-mg", "value"),
    State("mg-check-col-di", "value"),
    State("mg-dd-col-ref-identification", "value"),
    State("mg-tbl-col", "data"),
    State("mg-store-col-order", "data"),
    State("mg-store-adapter-columns", "data"),
    prevent_initial_call=True,
)
def add_mapping(
    _,
    source,
    external,
    notes,
    cls,
    attribute,
    mg_val,
    di_val,
    ref_ident,
    rows,
    col_order,
    adapter_columns,
):
    """Append a mapping row — the Adapter step must have run for the source.

    The external columns of a source are known only after its Adapter step
    executed (step_result_callbacks.extract_adapter_columns fills the
    store from the raw logs), so without it nothing sensible can be mapped.
    The source stays selected after the add: the preview and further
    mappings of the same source keep using it (user, 2026-11-19) — only
    the per-mapping fields reset.
    """
    col_order = col_order or DEFAULT_COL_ORDER
    if not source:
        return (
            rows,
            source,
            external,
            notes,
            cls,
            attribute,
            ref_ident,
            html.Span(
                "⚠️  Please select a source first.",
                style={"color": "#e67e22", "fontWeight": "bold"},
            ),
        )
    if not (adapter_columns or {}).get(source):
        return (
            rows,
            source,
            external,
            notes,
            cls,
            attribute,
            ref_ident,
            html.Span(
                f"⚠️  Please execute the Adapter for '{source}' first "
                "(▶ on the Adapter node or Run All) — a mapping needs the "
                "columns the Adapter extracts.",
                style={"color": "#e67e22", "fontWeight": "bold"},
            ),
        )
    new = {c: None for c in col_order}
    new.update(
        {
            "source": source,
            "external": external.strip() if external and external.strip() else None,
            "Notes": notes.strip() if notes and notes.strip() else None,
            "class": cls,
            "attribute": attribute,
            "MG": "True" if mg_val else "False",
            "DI": "True" if di_val else "False",
            "identification": next_identification(rows or []),
            "reference identification": ref_ident,
        }
    )
    return list(rows or []) + [new], source, "", "", None, None, None, ""


# ── Adapter hint below the mapping toolbar ────────────────────────────────────


@app.callback(
    Output("mg-msg-col-adapter", "children"),
    Input("mg-dd-col-source", "value"),
    Input("mg-store-adapter-columns", "data"),
    prevent_initial_call=True,
)
def set_external_columns_hint(selected_source, adapter_columns):
    """Tell the user whether the selected source has external columns.

    The external columns of a source exist only after its Adapter step ran
    (``step_result_callbacks.extract_adapter_columns`` fills the store from
    the raw logs); until then the External column dropdown stays empty, so
    the hint asks the user to run the Adapter first. ``add_mapping`` blocks
    on the same store.

    Args:
        selected_source: Source selected in the mapping toolbar.
        adapter_columns: ``mg-store-adapter-columns`` (source -> columns).

    Returns:
        A warning, a confirmation with the column count, or an empty string.
    """
    if not selected_source:
        return ""
    columns = (adapter_columns or {}).get(selected_source)
    if not columns:
        return html.Span(
            f"⚠️  Please execute the Adapter for '{selected_source}' first "
            "(▶ on the Adapter node or Run All) — its external columns "
            "become available here afterwards.",
            style={"color": "#e67e22", "fontWeight": "bold"},
        )
    return html.Span(
        f"✓ Adapter executed: {len(columns)} external column"
        f"{'s' if len(columns) != 1 else ''} of '{selected_source}' available.",
        style={"color": "#2e7d32"},
    )


# ── Notes pop-up (opened by a click on the Notes column) ──────────────────────


@app.callback(
    Output("mg-notes-panel", "style"),
    Output("mg-notes-textarea", "value"),
    Output("mg-store-active-row", "data"),
    Input("mg-tbl-col", "active_cell"),
    State("mg-tbl-col", "data"),
)
def show_notes_panel(active_cell, data):
    """Open the notes pop-up only when a cell of the Notes column is clicked."""
    hide = {"display": "none"}
    if not active_cell or not data or active_cell.get("column_id") != "Notes":
        return hide, "", None
    idx = active_cell["row"]
    if idx >= len(data):
        return hide, "", None
    notes = data[idx].get("Notes") or ""
    if str(notes) in ("nan", "None"):
        notes = ""
    return {"display": "block"}, str(notes), idx


@app.callback(
    Output("mg-tbl-col", "data", allow_duplicate=True),
    Output("mg-notes-panel", "style", allow_duplicate=True),
    Input("mg-btn-update-notes", "n_clicks"),
    State("mg-notes-textarea", "value"),
    State("mg-store-active-row", "data"),
    State("mg-tbl-col", "data"),
    prevent_initial_call=True,
)
def update_row_notes(_, notes_val, row_idx, data):
    """Write the edited note into the row (unsaved) and close the pop-up."""
    if row_idx is None or not data:
        raise dash.exceptions.PreventUpdate
    data = list(data)
    data[row_idx] = {**data[row_idx], "Notes": notes_val or None}
    return data, {"display": "none"}


@app.callback(
    Output("mg-notes-panel", "style", allow_duplicate=True),
    Input("mg-btn-cancel-notes", "n_clicks"),
    prevent_initial_call=True,
)
def cancel_notes(_):
    """Close the notes pop-up without changes."""
    return {"display": "none"}


@app.callback(
    Output("mg-dd-col-ref-identification", "options"),
    Input("mg-tbl-col", "data"),
)
def sync_ref_identification_options(data):
    opts = []
    for row in data or []:
        ident = row.get("identification")
        ext = row.get("external") or ""
        if ident is not None and str(ident).strip() not in ("", "nan", "None"):
            label = f"{ident} — {ext}" if ext else str(ident)
            opts.append({"label": label, "value": ident})
    return opts


@app.callback(
    Output("mg-tbl-col", "tooltip_data"),
    Output("mg-tbl-col", "style_data_conditional"),
    Input("mg-tbl-col", "data"),
)
def update_col_decorations(data):
    records = data or []
    return build_tooltip_data(records), BASE_COND + note_styles(records)


def save_column_mapping(path, data: list[dict], col_order: list | None) -> int:
    """Write the Column Mapping table into the pipeline spec.

    Args:
        path: The pipeline spec (yml).
        data: The rows of the Column Mapping table.
        col_order: Column order of the rows; the default order if None.

    Returns:
        The number of saved rows.
    """
    col_order = col_order or DEFAULT_COL_ORDER
    data = handling_records_for_save(data)
    all_keys = list(dict.fromkeys(k for row in data for k in (row or {}).keys()))
    df = from_records(data, all_keys)
    ordered = [c for c in col_order if c in df.columns]
    remaining = [c for c in df.columns if c not in ordered]
    df = denormalize_bool_cols(df[ordered + remaining])
    cfg = load_full_config(path)
    if "special_handling" in df.columns:
        df["special_handling"] = df["special_handling"].apply(parse_handling)
    cfg["columns"] = df_to_yaml_records(df)
    save_full_config(path, cfg)
    return len(df)


@app.callback(
    Output("mg-msg-col", "children"),
    Output(STORE_DIRTY, "data", allow_duplicate=True),
    Output(STORE_SAVE_REQUEST, "data", allow_duplicate=True),
    Input("mg-btn-save-col", "n_clicks"),
    # ADR 0049: the popup's "Save" requests this flow
    Input(STORE_SAVE_REQUEST, "data"),
    State("mg-tbl-col", "data"),
    State("mg-store-filepath", "data"),
    State("mg-store-col-order", "data"),
    State(STORE_DIRTY, "data"),
    prevent_initial_call=True,
)
def save_col(_, request, data, filepath, col_order, dirty):
    dirty_key = "mg-btn-save-col"
    # ADR 0049: idle on a renderer page-mount (no click, no popup request)
    if unsaved.is_mount_fire(_, request):
        raise dash.exceptions.PreventUpdate
    # ADR 0049: idle when the popup requested another surface's save, not ours
    if unsaved.requested_keys(request) and dirty_key not in unsaved.requested_keys(
        request
    ):
        raise dash.exceptions.PreventUpdate
    try:
        if not data:
            # Nothing to persist — an empty table cannot hold unsaved edits
            return (
                ok("Nothing to save."),
                unsaved.mark_clean(dirty, dirty_key),
                unsaved.request_done(request, dirty_key),
            )
        path = filepath or PIPELINE_CONFIG_PATH
        if not path:
            return no_path_warning(), dash.no_update, dash.no_update
        saved_rows = save_column_mapping(path, data, col_order)
        # ADR 0049: saved — the surface is clean, the request is acknowledged
        return (
            ok(f"Column Mapping saved — {saved_rows} row(s)."),
            unsaved.mark_clean(dirty, dirty_key),
            unsaved.request_done(request, dirty_key),
        )
    except Exception as exc:
        return err(exc), dash.no_update, dash.no_update


# ── Special-handling editor (opens the review dialogs) ────────────────────────


@app.callback(
    Output("mg-handling-modal", "style"),
    Output("mg-handling-dropdown", "value"),
    Output("mg-store-handling-row", "data"),
    Input("mg-tbl-col", "active_cell"),
    State("mg-tbl-col", "data"),
)
def show_handling_modal(active_cell, data):
    """Open the token editor on a click into the special_handling column.

    The dropdown only takes strings, so parameterized tokens (dicts such as
    ``{"EXTRACT_VALUE": {...}}``) are shown by their name;
    ``merge_handling_tokens`` restores the dicts on "Update".
    """
    hide = {"display": "none"}
    if (
        not active_cell
        or not data
        or active_cell.get("column_id") != "special_handling"
    ):
        return hide, [], None
    idx = active_cell["row"]
    tokens = handling_tokens(data[idx]) if idx < len(data) else []
    names = list(
        dict.fromkeys(next(iter(t)) if isinstance(t, dict) else t for t in tokens)
    )
    return {"display": "block"}, names, idx


def merge_handling_tokens(old: list, selected: list[str]) -> list:
    """Merge dropdown names back into the cell's tokens.

    Parameterized tokens (dicts) survive as long as their name stays
    selected; a bare EXTRACT_VALUE is never written (it needs a pattern,
    ADR 0014) — selecting it only opens the extraction dialog. A newly
    selected CLASSIFY_SUBTYPE is written with the interactive review; one
    already in the cell keeps its form.

    Args:
        old: Tokens currently in the cell (``parse_handling`` result).
        selected: Token names chosen in the dropdown.

    Returns:
        The new token list: bare tokens first, then the kept dict tokens.
    """
    keys = {s for s in selected if s}
    kept = [t for t in old if isinstance(t, dict) and next(iter(t)) in keys]
    kept_keys = {next(iter(t)) for t in kept}
    plain = [s for s in selected if s and s != "EXTRACT_VALUE" and s not in kept_keys]
    bare_before = {t for t in old if isinstance(t, str)}
    subtype_token = interactive_subtype_token()
    plain = [
        subtype_token
        if name in subtype_token and name not in bare_before
        else name
        for name in plain
    ]
    return plain + kept


def _saved_row(filepath, identification) -> dict | None:
    """The row as saved in the yml (looked up by identification), or None."""
    ident = _ident_key(identification)
    if ident is None:
        return None
    try:
        rows = (load_full_config(filepath or PIPELINE_CONFIG_PATH) or {}).get(
            "columns"
        ) or []
    except Exception:
        return None
    return next(
        (row for row in rows if _ident_key(row.get("identification")) == ident),
        None,
    )


@app.callback(
    Output("mg-tbl-col", "data", allow_duplicate=True),
    Output("mg-handling-modal", "style", allow_duplicate=True),
    Output("mg-msg-col", "children", allow_duplicate=True),
    Output("mg-store-grouping-row", "data"),
    Output("mg-ext-store-row", "data"),
    Input("mg-btn-update-handling", "n_clicks"),
    State("mg-handling-dropdown", "value"),
    State("mg-store-handling-row", "data"),
    State("mg-tbl-col", "data"),
    State("mg-store-filepath", "data"),
    State("mg-store-col-order", "data"),
    prevent_initial_call=True,
)
def update_handling(_, selected, row_idx, data, filepath, col_order=None):
    """Write the tokens; open the matching review dialog.

    GROUP_VALUES* opens the value grouping, EXTRACT_VALUE the
    value extraction (grouping wins if both are chosen). Both dialogs load
    the column from the saved yml, so the table is saved first when the row
    (for grouping including its grouping token) is not saved yet (T-0331).
    """
    if row_idx is None or not data:
        raise dash.exceptions.PreventUpdate
    selected = selected or []
    data = list(data)
    row = data[row_idx]
    tokens = merge_handling_tokens(handling_tokens(row), selected)
    data[row_idx] = with_handling(row, tokens)
    hide, keep = {"display": "none"}, dash.no_update

    grouping = detect_grouping_token(tokens)
    extraction = "EXTRACT_VALUE" in selected
    if not grouping and not extraction:
        return data, hide, "", keep, keep

    def _ready(saved_row) -> bool:
        return saved_row is not None and (
            not grouping
            or detect_grouping_token(saved_row.get("special_handling")) == grouping
        )

    saved = _saved_row(filepath, row.get("identification"))
    if not _ready(saved):
        path = filepath or PIPELINE_CONFIG_PATH
        try:
            if not path:
                raise ValueError("no pipeline spec selected")
            save_column_mapping(path, data, col_order)
        except Exception as exc:
            return data, hide, err(exc), keep, keep
        saved = _saved_row(filepath, row.get("identification"))
        if not _ready(saved):
            review = "Value Grouping" if grouping else "Value Extraction"
            return (
                data,
                hide,
                html.Span(
                    f"⚠️ The row has no identification — {review} cannot open.",
                    className="mg-warn",
                ),
                keep,
                keep,
            )

    payload = {
        "identification": _ident_key(row.get("identification")),
        "external": str(saved.get("external") or ""),
        "ts": time.time(),  # re-opens even for the same row
    }
    if grouping:
        # the row's own tokens: the dialog pre-fills step 2 from them
        return data, hide, "", {**payload, "tokens": tokens}, keep
    return data, hide, "", keep, {**payload, "class": saved.get("class")}


@app.callback(
    Output("mg-handling-modal", "style", allow_duplicate=True),
    Input("mg-btn-cancel-handling", "n_clicks"),
    prevent_initial_call=True,
)
def cancel_handling(_):
    return {"display": "none"}


@app.callback(
    Output("mg-tbl-col", "data", allow_duplicate=True),
    Output("mg-msg-col", "children", allow_duplicate=True),
    Input("mg-btn-propose-col", "n_clicks"),
    State("mg-dd-col-source", "value"),
    State("mg-tbl-src", "data"),
    State("mg-tbl-col", "data"),
    State("mg-store-col-order", "data"),
    State("mg-store-project-path", "data"),
    prevent_initial_call=True,
)
def propose_col_mapping(_, source, src_rows, rows, col_order, project_path):
    """Append assistant-proposed mappings for the selected event-log source."""
    if not source:
        return dash.no_update, html.Span(
            "⚠️  Please select a source first.",
            style={"color": "#e67e22", "fontWeight": "bold"},
        )

    src_row = next(
        (
            r
            for r in (src_rows or [])
            if str(r.get("source", "")).strip() == str(source).strip()
        ),
        None,
    )
    if src_row is None:
        return dash.no_update, err(Exception(f"Source '{source}' not found."))

    raw_path = str(src_row.get("path") or "").strip()
    if not raw_path:
        return dash.no_update, err(Exception("Source has no file path."))
    target = Path(raw_path)
    if not target.is_absolute():
        target = Path(project_path or ".") / target

    skiprows = str(src_row.get("skiprows") or "").strip()
    known = [
        r.get("external")
        for r in (rows or [])
        if str(r.get("source", "")).strip() == str(source).strip()
    ]

    try:
        suggestion = propose_columns(
            target,
            source=str(source),
            classification=str(src_row.get("classification") or "").strip() or None,
            skiprows=int(skiprows) if skiprows.isdigit() else None,
            known_columns=known,
        )
    except Exception as exc:
        return dash.no_update, err(exc)

    if not suggestion.rows:
        return dash.no_update, html.Span(
            f"🤖 No proposal — {suggestion.reason}", style={"color": "#e67e22"}
        )

    order = col_order or DEFAULT_COL_ORDER
    ident = next_identification(rows or [])
    appended = list(rows or [])
    new_rows = []
    for proposed in suggestion.rows:
        new = {c: None for c in order}
        new.update({k: v for k, v in proposed.items() if k in new})
        new["identification"] = ident
        ident += 1
        appended.append(new)
        new_rows.append(new)
    referenced = with_proposed_references(
        appended, source, new_rows, suggestion.records
    )

    note = (
        f" · {len(suggestion.skipped)} existing skipped" if suggestion.skipped else ""
    )
    return appended, ok(
        f"🤖 {len(suggestion.rows)} mapping(s) proposed "
        f"({suggestion.origin}, {suggestion.confidence:.0%}), "
        f"{referenced} reference(s){note} "
        f"— please review and 💾 Save."
    )


def with_proposed_references(
    rows: list[dict], source: str, new_rows: list[dict], records: list[dict]
) -> int:
    """Fill the reference identification of newly proposed rows in place.

    The rule sees every row of the source, so a main object column mapped
    by the user counts too; rows the user already filled stay unchanged.

    Args:
        rows: All column table rows.
        source: The source of the proposal.
        new_rows: The rows just proposed (part of ``rows``).
        records: Source rows for telling described object columns apart.

    Returns:
        Number of filled reference identifications.
    """
    source_rows = [
        r for r in rows if str(r.get("source", "")).strip() == str(source).strip()
    ]
    proposals = propose_reference_identifications(source_rows, records)
    filled = 0
    for row in new_rows:
        reference = proposals.get(row.get("identification"))
        if reference is not None:
            row["reference identification"] = reference
            filled += 1
    return filled


# ── Value grouping (ADR 0014 review loop) ──────────────────────────────────────


def _ident_key(value: object) -> int | None:
    """Normalize a table cell identification (int, float or str) to an int.

    Args:
        value: Cell value; NaN and garbage string forms are rejected.

    Returns:
        The identification as int, or None when it cannot be normalized.
    """
    try:
        return int(float(str(value)))
    except (TypeError, ValueError, OverflowError):
        return None


def detect_grouping_token(special_handling: object) -> str | None:
    """Return the value-grouping token carried in a special_handling cell.

    Mirrors the pipeline's detection on ``DataEntryMapping``: a
    ``GROUP_VALUES_EMBEDDING`` entry (bare or parameterized) wins over
    ``GROUP_VALUES``; non-list cells carry no token, like the pipeline's
    handling of non-list special_handling values.

    Args:
        special_handling: Saved yml cell value or token list (list, str or None).

    Returns:
        The token name string, or None when the cell carries no grouping token.
    """
    embedding = EventLogSpecialHandling.GROUP_VALUES_EMBEDDING.string
    difflib = EventLogSpecialHandling.GROUP_VALUES.string
    has_difflib = False
    for entry in special_handling if isinstance(special_handling, list) else []:
        entry_token, _ = split_special_handling_entry(entry)
        if entry_token == embedding:
            return embedding
        has_difflib = has_difflib or entry_token == difflib
    return difflib if has_difflib else None


def frequency_table_records(report: list) -> list[dict]:
    """Convert a ``frequency_report()`` result into DataTable records.

    Order is preserved exactly (frequency descending, ties alphabetical);
    no re-sorting, no recomputation.

    Args:
        report: Tuples ``(value, count, share)`` as returned by
            ``frequency_report``.

    Returns:
        Records ``{"value", "count", "share"}`` with share formatted "12.34%".
    """
    return [
        {"value": value, "count": count, "share": f"{share:.2%}"}
        for value, count, share in report
    ]


def group_table_records(groups: list | None) -> list[dict]:
    """Convert one threshold's group list into DataTable records.

    Order is preserved exactly (largest group first, other-bucket entry
    last, as built by ``_sweep_groups``); no re-sorting, no
    recomputation.

    Args:
        groups: One threshold's ``"groups"`` list, or None when the
            threshold exists in the cache but carries no groups.

    Returns:
        Records ``{"group", "count", "share", "values"}`` with share
        formatted "12.34%" and members joined as ``value (count)``.
    """
    if not groups:
        return []
    return [
        {
            "group": group["canonical"],
            "count": group["count"],
            "share": f"{group['share']:.2%}",
            "values": "; ".join(
                f"{value} ({count})" for value, count in group["members"]
            ),
        }
        for group in groups
    ]


_GROUPING_VALUES_CACHE_MAX = 4
# Column values of each loaded run (step 1), reused by run_grouping_method so a
# method run never repeats the source -> preprocessing -> standardization chain.
_GROUPING_VALUES_CACHE: OrderedDict[tuple, list[str]] = OrderedDict()


def _grouping_cache_key(run_context: object) -> tuple | None:
    """Build the server-side cache key from an armed run context.

    Mirrors the key fields of ``mg-store-grouping-run``: identification,
    external column, filepath and project path identify one review run.

    Args:
        run_context: Armed run context (``mg-store-grouping-run`` data).

    Returns:
        The hashable cache key, or None when the context is empty.
    """
    row = run_context if isinstance(run_context, dict) else {}
    ident = _ident_key(row.get("identification"))
    if ident is None:
        return None
    return (
        ident,
        str(row.get("external") or ""),
        str(row.get("filepath") or ""),
        str(row.get("project_path") or ""),
    )


def _grouping_values_cache_put(key, values: list[str]) -> None:
    """Store one run's column values in the bounded server cache (LRU).

    Args:
        key: Cache key from ``_grouping_cache_key``.
        values: Non-null column values of the standardized event log.
    """
    _GROUPING_VALUES_CACHE.pop(key, None)
    _GROUPING_VALUES_CACHE[key] = values
    while len(_GROUPING_VALUES_CACHE) > _GROUPING_VALUES_CACHE_MAX:
        _GROUPING_VALUES_CACHE.popitem(last=False)


def _grouping_values_cache_get(key) -> list[str] | None:
    """Fetch one run's column values from the server cache.

    Args:
        key: Cache key from ``_grouping_cache_key``.

    Returns:
        The cached values, or None on a cache miss (e.g. after a restart).
    """
    if key is None or key not in _GROUPING_VALUES_CACHE:
        return None
    _GROUPING_VALUES_CACHE.move_to_end(key)
    return _GROUPING_VALUES_CACHE[key]


def _load_error_response(exc: Exception, title: str):
    """Build the modal outputs of ``load_grouping_values`` for a failed load.

    Args:
        exc: The exception that aborted the load.
        title: Modal title text.

    Returns:
        The ordered outputs (modal style, title, message, input table rows).
    """
    return {"display": "block"}, title, err(exc), []


# ── Gold sample probe: path resolution, client seam, server cache, rendering


_GOLD_PASS_ANNOTATORS = {"label_a": "LLM (Pass A)", "label_b": "LLM (Pass B)"}
_GOLD_SAMPLE_CACHE_MAX = 4
_GOLD_SAMPLE_CACHE: OrderedDict[tuple, GoldSample] = OrderedDict()


_GOLD_GRANULARITIES = ("coarse", "detailed")

# Starting points only — domain-agnostic on purpose, since which attributes
# count as "just a variant" (size/pressure/angle for pipe fittings, color/
# size for apparel, ...) is a per-use-case decision. The textarea
# (``mg-txt-gold-granularity-hint``) is pre-filled with these but freely
# editable per column before running a pass; the edited text, not this
# dict, is what reaches ``label_gold_sample``.
_GRANULARITY_HINTS = {
    "coarse": (
        "Fasse Varianten desselben Grundelements, die sich nur in"
        " einzelnen Kenn- oder Parameterwerten unterscheiden, in eine"
        " Gruppe zusammen — nur die Grundbezeichnung zählt als Inhalt."
        " (Beispiel, an den Use Case anpassen: bei Rohrleitungsteilen"
        " zählen Größe, Druckstufe oder Winkel nicht als eigener Inhalt.)"
    ),
    "detailed": (
        "Jede Variante mit abweichenden Kenn- oder Parameterwerten ist"
        " eine eigene Gruppe — nur echte Schreibvarianten oder Synonyme"
        " desselben Werts gehören zusammen."
    ),
}


def resolve_gold_sample_path(
    mapping_config_path: str | None, column: str, granularity: str = "coarse"
) -> Path:
    """Resolve the gold-sample yml path for one grouping column.

    Convention (ADR 0014): the sample lives in a ``gold_sample`` folder
    next to the analysed mapping yml, named
    ``gold_sample_<column>__<granularity>.yml`` with the column
    case-folded (tk_uhde, coarse: ``models/generation/gold_sample/
    gold_sample_kurztext__coarse.yml``). Coarse and detailed labelling are
    two different ground truths for the same column, so they live in two
    separate files rather than two fields of one file. The path is only
    resolved here, never created or written.

    Args:
        mapping_config_path: Path of the loaded mapping configuration yml;
            empty falls back to ``PIPELINE_CONFIG_PATH`` like the analysis.
        column: External column name of the analysed mapping row.
        granularity: Labelling granularity, ``"coarse"`` or ``"detailed"``;
            an unrecognized value falls back to ``"coarse"``.

    Returns:
        The expected gold-sample path, existing or not.
    """
    granularity = granularity if granularity in _GOLD_GRANULARITIES else "coarse"
    base = Path(mapping_config_path or PIPELINE_CONFIG_PATH or ".")
    return (
        base.parent
        / "gold_sample"
        / f"gold_sample_{column.casefold()}__{granularity}.yml"
    )


def resolve_categories_artifact_path(
    mapping_config_path: str | None, column: str
) -> Path:
    """Resolve the derived-categories yml path for one grouping column.

    Convention (ADR 0014 pattern, like ``gold_sample/`` and
    ``frozen_grouping/``): the artifact lives in a ``value_grouping``
    folder next to the analysed mapping yml, named
    ``categories_<column>.yml`` with the column case-folded (tk_uhde:
    ``models/generation/value_grouping/categories_kurztext.yml``). The
    path is only resolved here; ``derive_categories_from_data`` writes it.

    Args:
        mapping_config_path: Path of the loaded mapping configuration yml;
            empty falls back to ``PIPELINE_CONFIG_PATH`` like the analysis.
        column: External column name of the analysed mapping row.

    Returns:
        The artifact path, existing or not.
    """
    base = Path(mapping_config_path or PIPELINE_CONFIG_PATH or ".")
    return base.parent / "value_grouping" / f"categories_{column.casefold()}.yml"


def _short_path(path: Path, parts: int = 2) -> str:
    """Shorten a path to its last ``parts`` segments for display.

    The full path is still logged server-side (``print(...)``) and
    resolved exactly as before; this only shortens what the modal shows
    the person, who cares about the file, not the absolute project
    location on disk.

    Args:
        path: Full path.
        parts: Number of trailing segments to keep.

    Returns:
        E.g. ``"gold_sample/gold_sample_kurztext.yml"`` for ``parts=2``;
        the full path if it has fewer than ``parts`` segments.
    """
    segments = path.parts
    return str(Path(*segments[-parts:])) if len(segments) > parts else str(path)


class _ModelBoundClient:
    """Client wrapper that sends every request to one chosen model.

    ``value_grouping`` calls ``complete(messages, **kwargs)`` without a
    model; this wrapper adds it, so the grouping module stays untouched.
    """

    def __init__(self, client, model: str):
        self._client = client
        self.model = model

    def complete(self, messages, **kwargs):
        return self._client.complete(messages, **{**kwargs, "model": self.model})


def _llm_client_for(model: str | None):
    """The LLM client bound to ``model`` (None: no api key configured)."""
    client = _gold_labeller_client()
    if client is None or not model:
        return client
    return _ModelBoundClient(client, model)


def _short_path(path: Path, parts: int = 2) -> str:
    """Shorten a path to its last ``parts`` segments for display.

    The full path is still logged server-side (``print(...)``) and
    resolved exactly as before; this only shortens what the modal shows
    the person, who cares about the file, not the absolute project
    location on disk.

    Args:
        path: Full path.
        parts: Number of trailing segments to keep.

    Returns:
        E.g. ``"generation/gold_sample_kurztext.yml"`` for ``parts=2``;
        the full path if it has fewer than ``parts`` segments.
    """
    segments = path.parts
    return str(Path(*segments[-parts:])) if len(segments) > parts else str(path)


def _gold_labeller_client():
    """Return the LLM client for one gold-sample annotation pass.

    The lazy import keeps the LLM client package out of module import time and
    keeps the injection in this callback layer (``value_grouping`` never
    imports the LLM client, ADR 0014 Decision 10); tests monkeypatch
    this seam instead of building a real client. ``run_grouping_method``
    reuses the same seam for the LLM grouping method.

    Returns:
        Any client with ``complete(messages, **kwargs) -> str``, or None
        when the environment has no api key configured.
    """
    from ofact.cross_cutting.llm.client import get_llm_client

    return get_llm_client()


def _gold_remember_gold_sample(run_context: object, gold_sample: GoldSample) -> None:
    """Store one run's sample in the bounded LRU server cache.

    Mirrors the groups cache: re-putting refreshes the run, the least
    recently used run is evicted first. The cache carries the unsaved pass
    labels and adjudications between the modal actions (passes, fill,
    save); every modal (re-)open re-reads the disk state.

    Args:
        run_context: Armed run context (``mg-store-grouping-run`` data).
        gold_sample: The sample to cache for the run.
    """
    key = _grouping_cache_key(run_context)
    if key is None:
        return
    _GOLD_SAMPLE_CACHE.pop(key, None)
    _GOLD_SAMPLE_CACHE[key] = gold_sample
    while len(_GOLD_SAMPLE_CACHE) > _GOLD_SAMPLE_CACHE_MAX:
        _GOLD_SAMPLE_CACHE.popitem(last=False)


def _gold_current_gold_sample(run_context: object, path: Path) -> GoldSample:
    """Fetch the run's sample: server cache first, disk on a miss.

    Cache hits avoid re-reading the disk between the pass/fill/save
    actions; a miss (e.g. after a server restart) degrades to the disk
    state, which is the same truth the modal loaded on open.

    Args:
        run_context: Armed run context (``mg-store-grouping-run`` data).
        path: Gold-sample path resolved by ``resolve_gold_sample_path``.

    Returns:
        The current sample for the run.

    Raises:
        Exception: Whatever ``load_gold_sample`` raises on invalid files.
    """
    key = _grouping_cache_key(run_context)
    if key is not None:
        cached = _GOLD_SAMPLE_CACHE.get(key)
        if cached is not None:
            _GOLD_SAMPLE_CACHE.move_to_end(key)
            return cached
    return load_gold_sample(path)


def gold_table_records(gold_sample: GoldSample) -> list[dict]:
    """Build the adjudication table rows for one gold sample.

    Every entry is listed (value, both pass labels and the editable
    final label input), so a fully labelled sample stays inspectable
    and correctable in the table; the open count lives in the stats
    line. ``None`` labels render as empty strings so the DataTable
    cells stay blank instead of showing ``None``.

    Args:
        gold_sample: The current sample of the run.

    Returns:
        Records ``{"value", "label_a", "label_b", "label"}`` in file order.
    """
    return [
        {
            "value": entry.value,
            "label_a": entry.label_a or "",
            "label_b": entry.label_b or "",
            "label": entry.label or "",
        }
        for entry in gold_sample.entries
    ]


def apply_final_labels(gold_sample: GoldSample, table_rows: list) -> GoldSample:
    """Merge the operator's final labels from the table back into the sample.

    The table always lists every entry and the input is authoritative: a
    non-blank final label is stored (overwriting an existing one), a
    blank input clears a stored final label and thereby re-opens the
    entry; rows with unknown values (stale table state) are ignored — a
    fresh render replaces the table anyway.

    Args:
        gold_sample: The current sample of the run.
        table_rows: DataTable rows as rendered by ``gold_table_records``
            plus the operator's edits in the final label column.

    Returns:
        A new sample with the adjudicated final labels; input not mutated.
    """
    inputs: dict[str, str] = {}
    for row in table_rows or []:
        value = str((row or {}).get("value") or "")
        if value:
            inputs[value] = str((row or {}).get("label") or "").strip()
    entries = [
        replace(entry, label=inputs[entry.value] or None)
        if entry.value in inputs
        else entry
        for entry in gold_sample.entries
    ]
    return GoldSample(
        source=gold_sample.source,
        column=gold_sample.column,
        annotators=list(gold_sample.annotators),
        entries=entries,
    )


def unify_final_labels(gold_sample: GoldSample) -> GoldSample:
    """Give every final label the spelling it first has in the sample.

    Labels that differ only in case or surrounding whitespace are the same
    label for the gold evaluation (``_gold_label_key``); keeping one
    spelling per label means the category list built from them
    (``gold_categories``) never holds duplicates that
    ``LlmValueGroupingConfig`` would reject.

    Args:
        gold_sample: The current sample of the run.

    Returns:
        A new sample with unified final labels; input not mutated.
    """
    spelling: dict[str, str] = {}
    entries = []
    for entry in gold_sample.entries:
        if entry.label is None:
            entries.append(entry)
            continue
        canonical = spelling.setdefault(
            _gold_label_key(entry.label), entry.label.strip()
        )
        entries.append(
            entry if entry.label == canonical else replace(entry, label=canonical)
        )
    return GoldSample(
        source=gold_sample.source,
        column=gold_sample.column,
        annotators=list(gold_sample.annotators),
        entries=entries,
    )


def _gold_entry_auto_filled(entry) -> bool:
    """True if the entry's final label matches both agreeing pass labels.

    Only a status-line heuristic: an operator typing the agreed label
    manually is indistinguishable from ``fill_agreed_labels`` in the saved
    file, and a re-loaded save cannot tell them apart either.

    Args:
        entry: One :class:`GoldSampleEntry` of the current sample.

    Returns:
        Whether the final label equals both pass labels under the
        stripped, case-folded comparison.
    """
    if entry.label is None or entry.label_a is None or entry.label_b is None:
        return False
    key = _gold_label_key(entry.label)
    return key == _gold_label_key(entry.label_a) and key == _gold_label_key(
        entry.label_b
    )


def gold_stats_line(gold_sample: GoldSample) -> str:
    """Render the probe status of one sample as a plain text line.

    Args:
        gold_sample: The current sample of the run.

    Returns:
        Entry counts, the ``gold_sample_agreement`` shares and the labelled,
        auto-filled and open counts as one line.
    """
    report = gold_sample_agreement(gold_sample)
    auto_filled = sum(
        1 for entry in gold_sample.entries if _gold_entry_auto_filled(entry)
    )
    open_count = report["entries"] - report["final_labelled"]
    return (
        f"{report['entries']} entries · {report['agreement_labelled']}"
        " doubly-labelled · label agreement "
        f"{report['label_agreement_share']:.1%} · partition agreement "
        f"{report['partition_agreement_share']:.1%} · "
        f"{report['final_labelled']} final-labelled "
        f"({auto_filled} auto-filled, {open_count} open)"
    )


def _gold_missing_hint(external: str, path: Path):
    """Build the modal hint component for a missing gold-sample file.

    Args:
        external: External column name of the analysed mapping row.
        path: Expected gold-sample path (existing or not).

    Returns:
        A warning span naming the expected path and the draw path.
    """
    return html.Span(
        "⚠️  No gold sample for this column yet — expected at"
        f" {_short_path(path)}. Draw one first (draw_gold_sample_values,"
        " T-0079 scaffold); the probe actions need the file.",
        className="mg-warn",
    )


def _gold_section_payload(gold_sample: GoldSample, message):
    """Assemble the shared gold section outputs for one sample state.

    Args:
        gold_sample: The current sample of the run.
        message: Message component (ok/err/hint) for ``mg-gold-msg``.

    Returns:
        The 3-tuple (message, stats line, table rows) shared by the
        pass, fill and save callbacks.
    """
    return (
        message,
        gold_stats_line(gold_sample),
        gold_table_records(gold_sample),
    )


@app.callback(
    Output("mg-grouping-modal", "style", allow_duplicate=True),
    Output("mg-grouping-title", "children", allow_duplicate=True),
    Output("mg-grouping-msg", "children", allow_duplicate=True),
    Output("mg-tbl-grouping-freq", "data", allow_duplicate=True),
    Output("mg-grouping-method-msg", "children", allow_duplicate=True),
    Output("mg-grouping-groups-wrap", "style", allow_duplicate=True),
    Output("mg-tbl-grouping-groups", "data", allow_duplicate=True),
    Output("mg-grouping-eval-wrap", "style", allow_duplicate=True),
    Output("mg-grouping-apply-msg", "children", allow_duplicate=True),
    Output("mg-grouping-yml", "children", allow_duplicate=True),
    Output("mg-store-grouping-run", "data"),
    Input("mg-store-grouping-row", "data"),
    State("mg-store-filepath", "data"),
    State("mg-store-project-path", "data"),
    prevent_initial_call=True,
)
def open_grouping_analysis(row_store, filepath, project_path):
    """Open the modal with a loading hint, clear old results, arm the run store.

    Triggered by ``update_handling`` (GROUP_VALUES* chosen on a saved
    row). The value load in ``load_grouping_values`` runs the source chain
    and can take a while, so the modal opens immediately. Results of a
    previous run (step 3) are cleared. The store's ``ts`` rides along so a
    repeated "Update" re-triggers the load even for the same row.

    Raises:
        dash.exceptions.PreventUpdate: If the row context is missing.
    """
    if not row_store:
        raise dash.exceptions.PreventUpdate

    external = str(row_store.get("external") or "")
    title = f"Value grouping — {external}" if external else "Value grouping"
    loading = html.Span(
        [
            html.I(className="fas fa-spinner fa-spin me-2"),
            "Loading the column values (source, preprocessing, standardization)…",
        ],
        style={"color": "#2980b9", "fontSize": "13px"},
    )
    return (
        {"display": "block"},
        title,
        loading,
        [],
        "",
        {"display": "none"},
        [],
        {"display": "none"},
        "",
        "",
        {
            "identification": row_store.get("identification"),
            "external": external,
            "filepath": filepath or "",
            "project_path": project_path or "",
            "n_clicks": row_store.get("ts"),
            "granularity": "coarse",
        },
    )


# Step-2 inputs in output order, with the layout defaults of col_mapping_panel.
_GROUPING_INPUT_DEFAULTS: dict = {
    "method": None,
    "difflib_threshold": 0.85,
    "difflib_paren": [],
    "embedding_threshold": 0.75,
    "linkage": "leader",
    "fold_threshold": 0.85,
    "embed_normalized": [],
    "rules_text": "",
    "categories_text": "",
    "llm_new": [],
    "llm_fold": ["on"],
    "min_share_pct": 0,
    "other_label": "Other",
}


def grouping_inputs_from_tokens(tokens: list | None) -> dict:
    """Step-2 input values for one mapping row, read from its grouping token.

    ``GROUP_VALUES_EMBEDDING`` -> embedding with its parameters;
    ``GROUP_VALUES`` with ``custom_overrides`` -> a frozen taxonomy/LLM
    result, shown as LLM method with the distinct override targets as
    categories (the original rules cannot be recovered from the frozen
    mapping); ``GROUP_VALUES`` otherwise -> difflib. Missing parameters
    and rows without a grouping token keep the layout defaults.

    Args:
        tokens: The row's special_handling tokens (``handling_tokens``).

    Returns:
        Values keyed like ``_GROUPING_INPUT_DEFAULTS``.
    """
    values = dict(_GROUPING_INPUT_DEFAULTS)
    entries = [split_special_handling_entry(token) for token in tokens or []]
    found = {name: params for name, params in entries if name in _GROUPING_TOKENS}
    embedding = EventLogSpecialHandling.GROUP_VALUES_EMBEDDING.string
    lexical = EventLogSpecialHandling.GROUP_VALUES.string

    def common(params: dict) -> None:
        if "min_share" in params:
            values["min_share_pct"] = round(float(params["min_share"]) * 100, 1)
        if params.get("other_label"):
            values["other_label"] = params["other_label"]

    if embedding in found:
        params = found[embedding] if isinstance(found[embedding], dict) else {}
        values["method"] = "embedding"
        values["embedding_threshold"] = params.get(
            "similarity_threshold", values["embedding_threshold"]
        )
        values["linkage"] = params.get("linkage", values["linkage"])
        values["fold_threshold"] = params.get(
            "fold_similarity_threshold", values["fold_threshold"]
        )
        values["embed_normalized"] = ["on"] if params.get("embed_normalized") else []
        common(params)
    elif lexical in found:
        params = found[lexical] if isinstance(found[lexical], dict) else {}
        overrides = params.get("custom_overrides") or {}
        if overrides:
            values["method"] = "llm"
            categories = list(dict.fromkeys(str(v) for v in overrides.values()))
            values["categories_text"] = "\n".join(categories)
            common(params)
        else:
            values["method"] = "difflib"
            values["difflib_threshold"] = params.get(
                "similarity_threshold", values["difflib_threshold"]
            )
            values["difflib_paren"] = (
                ["on"] if params.get("strip_parenthetical_suffix") else []
            )
    return values


@app.callback(
    Output("mg-dd-grouping-method", "value", allow_duplicate=True),
    Output("mg-in-difflib-threshold", "value", allow_duplicate=True),
    Output("mg-chk-difflib-paren", "value", allow_duplicate=True),
    Output("mg-in-embedding-threshold", "value", allow_duplicate=True),
    Output("mg-dd-embedding-linkage", "value", allow_duplicate=True),
    Output("mg-in-embedding-fold", "value", allow_duplicate=True),
    Output("mg-chk-embedding-normalized", "value", allow_duplicate=True),
    Output("mg-txt-taxonomy-rules", "value", allow_duplicate=True),
    Output("mg-txt-llm-categories", "value", allow_duplicate=True),
    Output("mg-chk-llm-new", "value", allow_duplicate=True),
    Output("mg-chk-llm-fold", "value", allow_duplicate=True),
    Output("mg-sl-min-share", "value", allow_duplicate=True),
    Output("mg-in-other-label", "value", allow_duplicate=True),
    Output("mg-dd-gold-granularity", "value", allow_duplicate=True),
    Output("mg-msg-suggest-min-share", "children", allow_duplicate=True),
    Input("mg-store-grouping-row", "data"),
    prevent_initial_call=True,
)
def prefill_grouping_inputs(row_store):
    """Step 2 per row: show the opened row's own method and parameters.

    Runs on every open (``update_handling`` fills ``mg-store-grouping-row``
    with the row's tokens), so a second row never inherits the inputs of
    the first one; the gold granularity starts at coarse, like the run.
    """
    if not row_store:
        raise dash.exceptions.PreventUpdate
    values = grouping_inputs_from_tokens(row_store.get("tokens"))
    return (*values.values(), "coarse", "")


@app.callback(
    Output("mg-store-grouping-run", "data", allow_duplicate=True),
    Output("mg-txt-gold-granularity-hint", "value"),
    Input("mg-dd-gold-granularity", "value"),
    State("mg-store-grouping-run", "data"),
    prevent_initial_call=True,
)
def set_gold_granularity(granularity, run_context):
    """Switch the active gold-sample granularity and re-arm the run.

    Coarse and detailed labelling are two different gold-sample files
    (``resolve_gold_sample_path``); merging the chosen granularity into
    the run store re-fires ``load_gold_section`` (an Input on the same
    store) so the section reloads whichever file matches the new choice
    instead of a dedicated reload callback. The hint textarea is reset to
    the generic starting point for the newly chosen granularity — any
    column-specific wording typed for the previous granularity is not
    carried over, since the two granularities are different ground
    truths with their own wording.
    """
    if not run_context or granularity not in _GOLD_GRANULARITIES:
        raise dash.exceptions.PreventUpdate
    return {**run_context, "granularity": granularity}, _GRANULARITY_HINTS[granularity]


@app.callback(
    Output("mg-grouping-modal", "style"),
    Output("mg-grouping-title", "children"),
    Output("mg-grouping-msg", "children"),
    Output("mg-tbl-grouping-freq", "data"),
    Input("mg-store-grouping-run", "data"),
    prevent_initial_call=True,
)
def load_grouping_values(run_context):
    """Step 1: load the column values and render the input frequency table.

    Runs the saved configuration through the same chain as the pipeline
    (adapter -> raw preprocessing -> standardization), renders
    ``frequency_report()`` and caches the values server-side for
    ``run_grouping_method``. No grouping is computed here: method and
    parameters are chosen by the user in step 2. Read-only.

    Args:
        run_context: Context armed by ``open_grouping_analysis``.

    Raises:
        dash.exceptions.PreventUpdate: If the context is empty.
    """
    if not run_context:
        raise dash.exceptions.PreventUpdate

    external = str(run_context.get("external") or "")
    title = f"Value grouping — {external}" if external else "Value grouping"
    path = run_context.get("filepath") or PIPELINE_CONFIG_PATH
    if not path:
        return _load_error_response(
            Exception(
                "No pipeline configuration loaded. Open or create a configuration first."
            ),
            title,
        )

    try:
        print(
            "[grouping] load start  "
            f"ident={run_context.get('identification')}  "
            f"external='{external}'  cfg={path}"
        )
        from ofact.env.data_integration.mapper_initialization import (
            get_data_transformation_model,
        )
        from ofact.env.data_integration.preprocessing.preprocessing.raw_preprocessing import (
            AdapterToRawPreprocessorMapper,
        )
        from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
            frequency_report,
        )

        sources, _, _, _ = get_data_transformation_model(
            path,
            run_context.get("project_path") or ".",
            PipelineType.MODEL_GENERATION,
        )
        ident = _ident_key(run_context.get("identification"))
        mapper, source = None, None
        for candidate in sources:
            for data_entry_mapping in candidate.get("data_entry_mappings") or []:
                if _ident_key(data_entry_mapping.identification) == ident:
                    mapper, source = data_entry_mapping, candidate
                    break
            if mapper is not None:
                break
        if mapper is None:
            return _load_error_response(
                Exception(
                    f"Mapping {run_context.get('identification')} not found in the"
                    " configured sources. Save the mapping first."
                ),
                title,
            )

        column = mapper.get_new_column_name()
        title = (
            f"Value grouping — {external} → {column}"
            if external
            else f"Value grouping — {column}"
        )
        raw_df = source["adapter"].get_data(None, None)
        preprocessed = AdapterToRawPreprocessorMapper.get_preprocessor(
            source["adapter"]
        ).preprocess(raw_df=raw_df, start_datetime=None, end_datetime=None)
        standardized, _ = source["standardization_class"](
            source["data_entry_mappings"]
        ).standardize(event_log_df=preprocessed, store=False)
        print(f"[grouping] standardized  rows={len(standardized)}")

        if column not in standardized.columns:
            return _load_error_response(
                Exception(
                    f"Column '{column}' is not present in the standardized event"
                    " log. Check the mapping's external column and its source."
                ),
                title,
            )
        values = standardized[column].dropna().astype(str).tolist()
        key = _grouping_cache_key(run_context)
        if key is not None:
            _grouping_values_cache_put(key, values)
        records = frequency_table_records(frequency_report(values))
        print(f"[grouping] values  distinct={len(records)}  total={len(values)}")

        note = (
            f"{len(records)} distinct value(s) over {len(values)} value(s)."
            " Continue with step 2."
            if values
            else f"No non-null values for '{column}' in the standardized event log."
        )
        return (
            {"display": "block"},
            title,
            html.Span(
                f"Source '{source.get('name')}' → '{column}' · {note}",
                style={"color": "#2c3e50", "fontSize": "13px"},
            ),
            records,
        )
    except Exception as exc:
        print(f"[grouping] FAILED:\n{traceback.format_exc()}")
        return _load_error_response(exc, title)


@app.callback(
    Output("mg-grouping-modal", "style", allow_duplicate=True),
    Input("mg-btn-grouping-close", "n_clicks"),
    prevent_initial_call=True,
)
def close_grouping_analysis(n_clicks):
    """Hide the value grouping modal; the row store survives."""
    return {"display": "none"}


# ── Steps 2 and 3: method, parameters, groups (ADR 0014 review loop)


_GROUPING_METHODS = ("difflib", "embedding", "taxonomy", "llm")

# Category-based methods: the gold sample setup sits in step 2 for them.
_GOLD_SETUP_METHODS = ("taxonomy", "llm")
_GOLD_SETUP_STYLE = {
    "marginTop": "10px",
    "borderTop": "1px dashed #dfe6e9",
    "paddingTop": "10px",
    "marginBottom": "10px",
}

_GROUPING_METHOD_HELP = {
    "difflib": (
        "**Lexical similarity (difflib).** Merges spelling variants: case, "
        "whitespace, punctuation, small typos. Fast, deterministic, no model.  \n"
        "*Use when* the column holds the same terms written differently. "
        "*Not for* synonyms or paraphrases ('Fräsen' vs. 'Milling')."
    ),
    "embedding": (
        "**Semantic similarity (sentence embeddings).** Merges values with "
        "similar meaning, even when worded differently.  \n"
        "*Use when* the column is free text with paraphrases and the target "
        "categories are not known yet. Needs the `[embeddings]` extra; the "
        "first run loads the model."
    ),
    "taxonomy": (
        "**Rule-based routing.** Each value goes to the first category whose "
        "stem occurs inside one of its words. Reproducible and explainable.  \n"
        "*Use when* the target categories are known and have clear keywords "
        "(e.g. German compound process names). Unmatched values stay visible "
        "as their own group."
    ),
    "llm": (
        "**LLM classification against a curated category list.**  \n"
        "*Use when* neither similarity nor keyword rules capture the meaning, "
        "but the target categories are known. Needs an api key and costs "
        "tokens; the result reaches the pipeline only via `custom_overrides`."
    ),
}


@app.callback(
    Output("mg-params-none", "style"),
    Output("mg-params-difflib", "style"),
    Output("mg-params-embedding", "style"),
    Output("mg-params-taxonomy", "style"),
    Output("mg-params-llm", "style"),
    Output("mg-params-common", "style"),
    Output("mg-grouping-gold-section", "style"),
    Output("mg-llm-settings", "style"),
    Output("mg-grouping-method-help", "children"),
    Output("mg-btn-grouping-method-run", "disabled"),
    Input("mg-dd-grouping-method", "value"),
)
def toggle_grouping_method(method):
    """Step 2: show help text and the parameters of the chosen method.

    Without a method only the hint "choose a method first" is shown and the
    run button stays disabled. The shared post-processing block
    (``min_share``, ``other_label``) is hidden for difflib, whose config has
    no bucket cut. The one-time gold sample setup is shown below the
    parameters for the category-based methods (taxonomy, LLM), whose
    category list it can provide. Nothing is computed here.
    """
    show, hide = {"display": "block"}, {"display": "none"}
    styles = [show if name == method else hide for name in _GROUPING_METHODS]
    common = show if method in ("embedding", "taxonomy", "llm") else hide
    gold_setup = (
        {**_GOLD_SETUP_STYLE, "display": "block"}
        if method in _GOLD_SETUP_METHODS
        else {**_GOLD_SETUP_STYLE, "display": "none"}
    )
    return (
        hide if method else show,
        *styles,
        common,
        gold_setup,
        show if method in _GOLD_SETUP_METHODS else hide,
        _GROUPING_METHOD_HELP.get(method, ""),
        method not in _GROUPING_METHODS,
    )


def parse_taxonomy_rules(text: str | None) -> dict[str, list[str]]:
    """Parse the taxonomy rules textarea (YAML mapping category -> stems).

    Args:
        text: YAML text, e.g. ``"Turning: [dreh]\\nMilling: fräs"``; a single
            stem may be given as a plain string.

    Returns:
        Mapping ``category -> list of stems`` in declaration order.

    Raises:
        ValueError: If the text is not a YAML mapping.
    """
    raw = yaml.safe_load(text or "") or {}
    if not isinstance(raw, dict):
        raise ValueError("Rules must be a YAML mapping: category -> [stems].")
    return {
        str(category): [stems] if isinstance(stems, str) else list(stems or [])
        for category, stems in raw.items()
    }


def parse_llm_categories(text: str | None) -> list[str]:
    """Parse the LLM categories textarea (one category per line).

    Lines that repeat an earlier category in another case are dropped, so
    ``LlmValueGroupingConfig`` never rejects the list for it.

    Args:
        text: Textarea content.

    Returns:
        Non-blank, stripped, case-insensitively unique category names in
        input order.
    """
    seen: set[str] = set()
    categories = []
    for line in (text or "").splitlines():
        name = line.strip()
        if name and name.casefold() not in seen:
            seen.add(name.casefold())
            categories.append(name)
    return categories


def _parallel_requests() -> int:
    """How many LLM blocks run at the same time (``llm_parallel_requests``)."""
    try:
        return max(1, int(os.getenv("llm_parallel_requests", "4")))
    except ValueError:
        return 4


class ParallelLlmGrouper:
    """LLM grouper whose blocks are asked concurrently before it groups.

    The server mostly makes each request wait in a queue, so sending the
    blocks at the same time costs about one wait instead of one per block.
    Every block runs in its own ``LlmValueGrouper`` (same config, no
    ``min_share`` cut, no overrides) and only fills the shared answer memo;
    the wrapped grouper then groups all values from that memo — the bucket
    cut and overrides still see every value at once. ``value_grouping``
    stays untouched.
    """

    def __init__(self, grouper, workers: int):
        self.inner = grouper
        self.workers = workers

    @property
    def config(self):
        return self.inner.config

    @property
    def _classified(self) -> dict:
        return self.inner._classified

    def group(self, values: list[str]) -> dict[str, str]:
        self.prefetch(values)
        return self.inner.group(values)

    def prefetch(self, values: list[str]) -> None:
        """Ask all still unknown values block-wise in parallel.

        Answers of finished blocks stay in the memo even when another block
        fails, so a retry asks only what is still missing; the first error
        is raised after all blocks are done.
        """
        open_values = [
            value
            for value in dict.fromkeys(values)
            if value not in self.inner._classified
        ]
        chunks = list(_labeller_chunks(open_values, _LABELLER_CHUNK_SIZE))
        if len(chunks) < 2 or self.workers < 2:
            return
        block_config = replace(self.inner.config, min_share=0.0, custom_overrides=None)
        client = self.inner._client

        def ask(chunk: list[str]) -> dict:
            block = LlmValueGrouper(client, block_config)
            block.group(chunk)
            return block._classified

        workers = min(self.workers, len(chunks))
        print(
            f"[grouping-parallel] {len(chunks)} block(s) of <= {_LABELLER_CHUNK_SIZE}"
            f" values, {workers} at a time"
        )
        started = time.monotonic()
        errors: list[Exception] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(ask, chunk) for chunk in chunks]
            for done, future in enumerate(as_completed(futures), start=1):
                try:
                    self.inner._classified.update(future.result())
                    status = "ok"
                except Exception as exc:  # collect, raise after all blocks
                    errors.append(exc)
                    status = f"FAILED {type(exc).__name__}"
                print(
                    f"[grouping-parallel] block {done}/{len(chunks)} {status}"
                    f"  after={time.monotonic() - started:.1f}s"
                )
        if errors:
            raise errors[0]


class GroupingInputError(ValueError):
    """Missing or invalid input in step 2; shown as a hint, not as a crash."""


def build_method_grouper(method: str, params: dict):
    """Build the grouper for the selected method from the modal inputs.

    Args:
        method: One of ``_GROUPING_METHODS``.
        params: Raw modal inputs keyed by parameter name.

    Returns:
        A grouper with ``group(values) -> dict[str, str]``.

    Raises:
        GroupingInputError: On missing or invalid step 2 input (no rules,
            no categories, invalid YAML) or a missing api key.
        ValueError: On an unknown method.
    """
    common = {
        "min_share": float(params.get("min_share") or 0.0),
        "other_label": params["other_label"],
    }
    if method == "difflib":
        return ValueGrouper(
            ValueGroupingConfig(
                similarity_threshold=float(params.get("difflib_threshold") or 0.85),
                strip_parenthetical_suffix=bool(params.get("difflib_paren")),
            )
        )
    if method == "embedding":
        from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
            EmbeddingValueGrouper,
            EmbeddingValueGroupingConfig,
        )

        return EmbeddingValueGrouper(
            EmbeddingValueGroupingConfig(
                similarity_threshold=float(params.get("embedding_threshold") or 0.75),
                linkage=params.get("linkage") or "leader",
                fold_similarity_threshold=float(params.get("fold_threshold") or 0.85),
                embed_normalized=bool(params.get("embed_normalized")),
                **common,
            )
        )
    if method == "taxonomy":
        try:
            rules = parse_taxonomy_rules(params.get("rules_text"))
        except yaml.YAMLError as exc:
            raise GroupingInputError(f"Rules are not valid YAML: {exc}") from exc
        if not rules:
            raise GroupingInputError(
                "Enter at least one rule (category: [stems]) or use"
                " “Use gold labels as categories”."
            )
        try:
            config = TaxonomyValueGroupingConfig(rules=rules, **common)
        except ValueError as exc:
            raise GroupingInputError(f"Invalid rules: {exc}") from exc
        return TaxonomyGrouper(config)
    if method == "llm":
        categories = parse_llm_categories(params.get("categories_text"))
        if not categories:
            raise GroupingInputError(
                "Enter at least one category (one per line) or use"
                " “Use gold labels as categories”."
            )
        try:
            config = LlmValueGroupingConfig(
                categories=categories,
                instructions=(params.get("instructions") or "").strip() or None,
                allow_new_categories=bool(params.get("llm_new")),
                **common,
            )
        except ValueError as exc:
            raise GroupingInputError(f"Invalid categories: {exc}") from exc
        client = _llm_client_for(params.get("llm_model"))
        if client is None:
            raise GroupingInputError(
                "No api key configured (get_llm_client() is None) —"
                " LLM classification is disabled."
            )
        return ParallelLlmGrouper(LlmValueGrouper(client, config), _parallel_requests())
    raise ValueError(f"Unknown grouping method {method!r}.")


@app.callback(
    Output("mg-sl-min-share", "value", allow_duplicate=True),
    Output("mg-msg-suggest-min-share", "children"),
    Input("mg-btn-suggest-min-share", "n_clicks"),
    State("mg-store-grouping-run", "data"),
    prevent_initial_call=True,
)
def suggest_grouping_min_share(n_clicks, run_context):
    """Fill the min_share slider from the input value distribution (step 2).

    Heuristic, cheap suggestion from the values ``load_grouping_values``
    already cached for the armed run (step 1) — no method runs for this.
    The user can still move the slider afterwards; nothing else changes
    until "Run grouping" is pressed.

    Args:
        n_clicks: Button clicks.
        run_context: Armed run context (``mg-store-grouping-run`` data).

    Returns:
        The suggested slider value in percent (one decimal) and a short
        status line; ``dash.no_update`` for the slider when no values are
        cached yet.
    """
    if not n_clicks or not run_context:
        raise dash.exceptions.PreventUpdate
    values = _grouping_values_cache_get(_grouping_cache_key(run_context))
    if not values:
        return (
            dash.no_update,
            "⚠️  No values cached for this column — wait for step 1 to"
            " finish or reopen value grouping.",
        )
    suggestion_pct = round(suggest_min_share(values) * 100, 1)
    if suggestion_pct <= 0.0:
        message = "No clear long tail found in the input values — left at 0%."
    else:
        message = (
            f"Suggested from the input distribution: {suggestion_pct}%"
            " (based on raw values, before grouping — adjust if needed)."
        )
    return suggestion_pct, message


@app.callback(
    Output("mg-grouping-method-msg", "children"),
    Output("mg-grouping-groups-wrap", "style"),
    Output("mg-tbl-grouping-groups", "data"),
    Output("mg-grouping-eval-wrap", "style"),
    Output("mg-grouping-eval", "children"),
    Output("mg-tbl-grouping-eval", "data"),
    Input("mg-btn-grouping-method-run", "n_clicks"),
    State("mg-dd-grouping-method", "value"),
    State("mg-in-difflib-threshold", "value"),
    State("mg-chk-difflib-paren", "value"),
    State("mg-in-embedding-threshold", "value"),
    State("mg-dd-embedding-linkage", "value"),
    State("mg-in-embedding-fold", "value"),
    State("mg-chk-embedding-normalized", "value"),
    State("mg-txt-taxonomy-rules", "value"),
    State("mg-txt-llm-categories", "value"),
    State("mg-chk-llm-new", "value"),
    State("mg-chk-llm-fold", "value"),
    State("mg-dd-llm-model", "value"),
    State("mg-txt-gold-granularity-hint", "value"),
    State("mg-sl-min-share", "value"),
    State("mg-in-other-label", "value"),
    State("mg-store-grouping-run", "data"),
    # Dash disables "Run grouping" while this callback runs and enables it
    # again afterwards, so a second click cannot start a second, equally
    # long run (no extra callback, no duplicate output on "disabled").
    running=[(Output("mg-btn-grouping-method-run", "disabled"), True, False)],
    prevent_initial_call=True,
)
def run_grouping_method(n_clicks, *inputs):
    """Run the grouping (step 3); the button stays disabled meanwhile."""
    if not n_clicks:
        raise dash.exceptions.PreventUpdate
    return _run_grouping_method(n_clicks, *inputs)


def fold_key(value: str) -> str:
    """Spelling-variant key: upper/lower case and spaces do not count."""
    return " ".join(value.split()).casefold()


def group_with_spelling_fold(grouper, values: list[str]) -> tuple[dict[str, str], int]:
    """Group with every spelling variant sent to the grouper only once.

    Values sharing a ``fold_key`` are replaced by their most frequent
    spelling (ties alphabetical) before grouping, so frequencies and the
    ``min_share`` cut stay the same; the result is mapped back to every
    original spelling.

    Args:
        grouper: Any grouper with ``group(values) -> dict[str, str]``.
        values: Column values (with duplicates).

    Returns:
        The mapping for every original value and the number of distinct
        values the grouper actually received.
    """
    frequency = Counter(values)
    representative: dict[str, str] = {}
    for value, _ in sorted(frequency.items(), key=lambda item: (-item[1], item[0])):
        representative.setdefault(fold_key(value), value)
    folded = [representative[fold_key(value)] for value in values]
    folded_mapping = grouper.group(folded)
    return (
        {value: folded_mapping[representative[fold_key(value)]] for value in frequency},
        len(representative),
    )


def _run_grouping_method(
    n_clicks,
    method,
    difflib_threshold,
    difflib_paren,
    embedding_threshold,
    linkage,
    fold_threshold,
    embed_normalized,
    rules_text,
    categories_text,
    llm_new,
    llm_fold,
    llm_model,
    instructions,
    min_share_pct,
    other_label,
    run_context,
):
    """Group the cached column values with the selected method.

    Step 3. Reuses the values ``load_grouping_values`` cached for the armed run
    (no second pass through the source chain) and renders the result in
    the step 3 groups table with group count and shares as a status line.
    The run is remembered server-side for "Write to mapping row"
    (``apply_grouping_to_mapping``); a failed run forgets the previous one,
    so a stale result can never be written.
    """
    hidden = {"display": "none"}
    if not n_clicks or not run_context:
        raise dash.exceptions.PreventUpdate
    key = _grouping_cache_key(run_context)
    _GROUPING_RESULT_CACHE.pop(key, None)
    values = _grouping_values_cache_get(key)
    if not values:
        return (
            html.Span(
                "⚠️  No values cached for this column — wait for step 1 to"
                " finish or reopen value grouping.",
                className="mg-warn",
            ),
            hidden,
            [],
            *_NO_EVALUATION,
        )
    try:
        other = (other_label or "").strip() or "Other"
        grouper = build_method_grouper(
            method,
            {
                "difflib_threshold": difflib_threshold,
                "difflib_paren": difflib_paren,
                "embedding_threshold": embedding_threshold,
                "linkage": linkage,
                "fold_threshold": fold_threshold,
                "embed_normalized": embed_normalized,
                "rules_text": rules_text,
                "categories_text": categories_text,
                "llm_new": llm_new,
                "llm_model": llm_model,
                "instructions": instructions,
                "min_share": float(min_share_pct or 0.0) / 100.0,
                "other_label": other,
            },
        )
        reused = (
            seed_llm_memo(grouper, run_context, llm_model) if method == "llm" else 0
        )
        print(
            f"[grouping-method] {method} start  values={len(values)}"
            f"{f'  known answers={reused}' if method == 'llm' else ''}"
        )
        mark = time.monotonic()
        sent_note = ""
        if method == "llm":
            known_before = set(grouper._classified)
            try:
                if llm_fold:
                    mapping, sent = group_with_spelling_fold(grouper, values)
                else:
                    mapping, sent = grouper.group(values), len(set(values))
            finally:
                # keep answered blocks even if one block failed
                remember_llm_memo(grouper, run_context, llm_model)
            asked = len(set(grouper._classified) - known_before)
            sent_note = (
                f" · {asked} new value(s) asked {llm_model or 'the LLM'}"
                f" ({sent - asked} answered from earlier runs)"
            )
        else:
            mapping = grouper.group(values)
        frequency, total = Counter(values), len(values)
        metrics = _sweep_metrics(mapping, frequency, total, other)
        rows = group_table_records(_sweep_groups(mapping, frequency, total, other))
        _grouping_result_put(
            key,
            {
                "method": method,
                "token": grouping_token(method, grouper.config, mapping),
                "mapping": mapping,
                "categories": result_categories(method, grouper.config),
                # provenance for the frozen artifact (LLM runs only)
                "model": llm_model if method == "llm" else None,
                "instructions": (
                    getattr(grouper.config, "instructions", None)
                    if method == "llm"
                    else None
                ),
            },
        )
        print(
            f"[grouping-method] {method} done  groups={metrics['group_count']}"
            f"  took={time.monotonic() - mark:.1f}s"
        )
        message = ok(
            f"{method}: {metrics['group_count']} group(s) · coverage"
            f" {metrics['coverage']:.1%} · largest group"
            f" {metrics['largest_group_share']:.1%} · other bucket"
            f" {metrics['other_share']:.1%}{sent_note}"
        )
        return (
            message,
            {"display": "block"} if rows else hidden,
            rows,
            *gold_evaluation(mapping, run_context, other),
        )
    except GroupingInputError as exc:
        print(f"[grouping-method] input  {exc}")
        return (
            html.Span(f"⚠️  {exc}", className="mg-warn"),
            hidden,
            [],
            *_NO_EVALUATION,
        )
    except Exception as exc:
        print(f"[grouping-method] FAILED:\n{traceback.format_exc()}")
        return err(exc), hidden, [], *_NO_EVALUATION


@app.callback(
    Output("mg-dl-grouping", "data"),
    Input("mg-btn-dl-grouping", "n_clicks"),
    State("mg-tbl-grouping-groups", "data"),
    State("mg-store-grouping-run", "data"),
    prevent_initial_call=True,
)
def download_grouping_table(n_clicks, rows, run_context):
    """Send the current step-3 groups table as a csv file.

    Downloads exactly the rows shown in ``mg-tbl-grouping-groups`` for the
    latest run (group, member values, count, share) — nothing is
    recomputed.

    Args:
        n_clicks: Button clicks.
        rows: Current ``mg-tbl-grouping-groups`` data (one row per group).
        run_context: Armed run context, used only to name the file.

    Returns:
        A csv file for ``dcc.Download``, or no update without a run yet.
    """
    if not n_clicks or not rows:
        raise dash.exceptions.PreventUpdate
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["group", "values", "count", "share"])
    writer.writeheader()
    writer.writerows(rows)
    column = str((run_context or {}).get("external") or "grouping")
    safe_column = "".join(c if c.isalnum() else "_" for c in column).strip("_")
    return dcc.send_string(buffer.getvalue(), f"grouping_{safe_column or 'table'}.csv")


# ── Step 3: write the last run into the mapping row ──────────────────────────


_GROUPING_TOKENS = (
    EventLogSpecialHandling.GROUP_VALUES.string,
    EventLogSpecialHandling.GROUP_VALUES_EMBEDDING.string,
)
_GROUPING_RESULT_CACHE_MAX = 4
# Last successful run per review run (method, token, mapping, categories),
# filled by run_grouping_method and read by apply_grouping_to_mapping.
_GROUPING_RESULT_CACHE: OrderedDict[tuple, dict] = OrderedDict()


def _grouping_result_put(key, result: dict) -> None:
    """Remember one review run's last result in the bounded server cache (LRU)."""
    if key is None:
        return
    _GROUPING_RESULT_CACHE.pop(key, None)
    _GROUPING_RESULT_CACHE[key] = result
    while len(_GROUPING_RESULT_CACHE) > _GROUPING_RESULT_CACHE_MAX:
        _GROUPING_RESULT_CACHE.popitem(last=False)


def _config_parameters(config, defaults) -> dict:
    """Non-default fields of a grouping config (similarity_threshold always).

    Args:
        config: The config of the run.
        defaults: A default instance of the same config class.

    Returns:
        ``field name -> value`` for every field that differs from the
        default, plus ``similarity_threshold`` so the yml shows the key
        setting even when it is the default.
    """
    parameters = {
        field.name: getattr(config, field.name)
        for field in fields(config)
        if getattr(config, field.name) != getattr(defaults, field.name)
    }
    return {"similarity_threshold": config.similarity_threshold, **parameters}


def grouping_token(method: str, config, mapping: dict[str, str]) -> dict:
    """Build the parameterized grouping token for one run.

    difflib and embedding are reproducible, so their method and
    parameters are written and the pipeline recomputes the groups.
    Taxonomy and LLM have no pipeline token (ADR 0014 Decision 10): their
    result is frozen as ``custom_overrides`` under ``GROUP_VALUES`` with
    ``similarity_threshold: 1.0``, so the difflib pass merges nothing on
    its own and the overrides decide every known value — the pipeline
    makes no LLM call.

    Args:
        method: One of ``_GROUPING_METHODS``.
        config: The grouper config of the run (``grouper.config``).
        mapping: The run's result (``original -> canonical``).

    Returns:
        A single-key token ``{TOKEN: {parameters}}``.
    """
    if method == "difflib":
        return {
            EventLogSpecialHandling.GROUP_VALUES.string: _config_parameters(
                config, ValueGroupingConfig()
            )
        }
    if method == "embedding":
        return {
            EventLogSpecialHandling.GROUP_VALUES_EMBEDDING.string: _config_parameters(
                config, EmbeddingValueGroupingConfig()
            )
        }
    return {
        EventLogSpecialHandling.GROUP_VALUES.string: {
            "similarity_threshold": 1.0,
            "custom_overrides": dict(sorted(mapping.items())),
        }
    }


def result_categories(method: str, config) -> list[str] | None:
    """Category list of a run for the frozen artifact's provenance."""
    if method == "llm":
        return list(config.categories)
    if method == "taxonomy" and config.rules:
        return list(config.rules)
    return None


def replace_grouping_token(tokens: list, new_token: dict) -> list:
    """Swap any grouping token of a cell for ``new_token``; keep the rest.

    Args:
        tokens: Current tokens of the cell (``parse_handling`` result).
        new_token: The grouping token to write.

    Returns:
        The other tokens in their order, then ``new_token``.
    """
    kept = [
        token
        for token in tokens
        if split_special_handling_entry(token)[0] not in _GROUPING_TOKENS
    ]
    return kept + [new_token]


def frozen_grouping_path(
    mapping_config_path: str | None, column: str, identification=None
) -> Path:
    """Path of the frozen grouping artifact of one mapping row.

    One external column can carry several mapping rows, so the row's
    identification is part of the name:
    ``<config dir>/frozen_grouping/frozen_grouping_<column>__id<ident>.yml``
    (without identification: the legacy name ``frozen_grouping_<column>.yml``).

    Args:
        mapping_config_path: Path of the loaded mapping configuration yml.
        column: External column name of the mapping row.
        identification: The row's identification.

    Returns:
        The artifact path, existing or not.
    """
    base = Path(mapping_config_path or PIPELINE_CONFIG_PATH or ".")
    safe = "".join(c if c.isalnum() else "_" for c in column.casefold()).strip("_")
    safe = safe or "column"
    ident = _ident_key(identification)
    suffix = f"__id{ident}" if ident is not None else ""
    return base.parent / "frozen_grouping" / f"frozen_grouping_{safe}{suffix}.yml"


def frozen_llm_answers(
    paths: list[Path],
    model: str | None,
    categories: list[str],
    instructions: str | None = None,
) -> dict[str, str]:
    """Earlier LLM answers of a row, reusable for the current run.

    Read from the first existing artifact of ``paths``; reused only when it
    was made with the same model, the same categories (case-insensitive)
    and the same instruction — otherwise its answers belong to another
    question. Values filed under
    ``other_label`` are not reused (they may stem from the min_share cut).

    Args:
        paths: Candidate artifacts, preferred first.
        model: Model of the current run.
        categories: Categories of the current run.

    Returns:
        ``value -> category`` (current spelling) for the memo, or ``{}``.
    """
    path = next((candidate for candidate in paths if candidate.exists()), None)
    if path is None:
        return {}
    try:
        mapping = load_frozen_grouping(path)
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"[grouping-cache] frozen artifact ignored  path={path}  {exc}")
        return {}
    if (document.get("model") or None) != (model or None):
        return {}
    if (document.get("instructions") or "").strip() != (instructions or "").strip():
        return {}
    saved = {str(name).casefold() for name in document.get("categories") or []}
    allowed = {name.casefold(): name for name in categories}
    if saved != set(allowed):
        return {}
    return {
        value: allowed[target.casefold()]
        for value, target in mapping.items()
        if target.casefold() in allowed
    }


_LLM_MEMO_MAX = 8
# Raw LLM answers (value -> category | None) per row, model and category
# set, so a repeated "Run grouping" in the same session asks only new values.
_LLM_MEMO: OrderedDict[tuple, dict] = OrderedDict()


def _llm_memo_key(run_context: dict, model: str | None, config) -> tuple:
    return (
        _grouping_cache_key(run_context),
        model or "",
        tuple(sorted(name.casefold() for name in config.categories)),
        bool(config.allow_new_categories),
        (getattr(config, "instructions", None) or "").strip(),
    )


def seed_llm_memo(grouper, run_context: dict, model: str | None) -> int:
    """Pre-fill the LLM grouper's memo; return how many values it knows.

    Sources: earlier runs of this session (same row, model and categories)
    and the row's frozen artifact (``frozen_llm_answers``; skipped in
    exploration mode, where the category list is open). Known values are
    answered without a client call (``LlmValueGrouper`` memo).
    """
    known: dict = {}
    if not grouper.config.allow_new_categories:
        external = str(run_context.get("external") or "")
        known.update(
            frozen_llm_answers(
                [
                    frozen_grouping_path(
                        run_context.get("filepath"),
                        external,
                        run_context.get("identification"),
                    ),
                    frozen_grouping_path(run_context.get("filepath"), external),
                ],
                model,
                list(grouper.config.categories),
                getattr(grouper.config, "instructions", None),
            )
        )
    known.update(_LLM_MEMO.get(_llm_memo_key(run_context, model, grouper.config), {}))
    grouper._classified.update(known)
    return len(known)


def remember_llm_memo(grouper, run_context: dict, model: str | None) -> None:
    """Keep the run's LLM answers for the next run (bounded LRU)."""
    key = _llm_memo_key(run_context, model, grouper.config)
    _LLM_MEMO.pop(key, None)
    _LLM_MEMO[key] = dict(grouper._classified)
    while len(_LLM_MEMO) > _LLM_MEMO_MAX:
        _LLM_MEMO.popitem(last=False)


@app.callback(
    Output("mg-tbl-col", "data", allow_duplicate=True),
    Output("mg-grouping-apply-msg", "children"),
    Output("mg-grouping-yml", "children"),
    Input("mg-btn-grouping-apply", "n_clicks"),
    State("mg-store-grouping-run", "data"),
    State("mg-tbl-col", "data"),
    prevent_initial_call=True,
)
def apply_grouping_to_mapping(n_clicks, run_context, rows):
    """Write the last run as grouping token into the mapping row (unsaved).

    Replaces any GROUP_VALUES* token of the row the dialog was opened on
    with the token of the last run (``grouping_token``) and keeps the
    frozen result as ``frozen_grouping_<column>__id<ident>.yml`` for the
    record (with categories and, for LLM runs, the model as provenance); for
    LLM runs it is also the backup answer source of later runs
    (``seed_llm_memo``). The
    mapping yml changes only when the user presses "Save" below the table.
    """
    if not n_clicks or not run_context:
        raise dash.exceptions.PreventUpdate
    result = _GROUPING_RESULT_CACHE.get(_grouping_cache_key(run_context))
    if result is None:
        return (
            dash.no_update,
            html.Span(
                "⚠️  Run the grouping first (“Run grouping” in step 2).",
                className="mg-warn",
            ),
            "",
        )
    rows = list(rows or [])
    ident = _ident_key(run_context.get("identification"))
    index = next(
        (
            i
            for i, row in enumerate(rows)
            if _ident_key(row.get("identification")) == ident
        ),
        None,
    )
    if index is None:
        return (
            dash.no_update,
            html.Span(
                "⚠️  The mapping row is no longer in the table.", className="mg-warn"
            ),
            "",
        )
    tokens = replace_grouping_token(handling_tokens(rows[index]), result["token"])
    snippet = yaml.safe_dump(
        {"special_handling": tokens}, allow_unicode=True, sort_keys=False
    )
    cell = format_handling(tokens)
    if parse_handling(cell) != tokens:
        return (
            dash.no_update,
            html.Span(
                "⚠️  The column table cannot hold this token — copy it from"
                " “Show as yml” into the configuration instead.",
                className="mg-warn",
            ),
            snippet,
        )
    rows[index] = with_handling(rows[index], tokens)

    external = str(run_context.get("external") or "")
    try:
        path = frozen_grouping_path(
            run_context.get("filepath"), external, run_context.get("identification")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        save_frozen_grouping(
            result["mapping"],
            external or "column",
            path,
            categories=result.get("categories"),
            model=result.get("model") or None,
            instructions=result.get("instructions") or None,
        )
        frozen_note = f" Frozen result kept at {_short_path(path)}."
    except (OSError, ValueError) as exc:
        print(f"[grouping-apply] frozen artifact FAILED:\n{traceback.format_exc()}")
        frozen_note = f" (Frozen artifact not written: {exc})"
    print(
        f"[grouping-apply] row={ident}  method={result['method']}"
        f"  token={next(iter(result['token']))}"
    )
    return (
        rows,
        ok(
            f"{result['method']} written into row {ident}. Close the dialog and"
            " press “Save” below the column table to store it in the yml." + frozen_note
        ),
        snippet,
    )


# ── Step 3: evaluation against the gold sample ───────────────────────────────


_NO_EVALUATION = ({"display": "none"}, "", [])


def gold_evaluation(mapping: dict[str, str], run_context: dict, other_label: str):
    """Score one run against the column's gold sample (step 3).

    Uses ``compare_to_gold_sample`` on the run's mapping; the evaluation stays hidden
    when no sample file exists or no entry has a final label yet.

    Args:
        mapping: The run's grouping result (``value -> canonical``).
        run_context: Armed run context (``mg-store-grouping-run`` data).
        other_label: The run's other-bucket label.

    Returns:
        The 3-tuple (evaluation style, metrics line, disagreement rows).
    """
    external = str(run_context.get("external") or "")
    path = resolve_gold_sample_path(
        run_context.get("filepath"), external, run_context.get("granularity")
    )
    if not path.exists():
        return _NO_EVALUATION
    sample = _gold_current_gold_sample(run_context, path)
    report = compare_to_gold_sample(mapping, sample, other_label)
    if report["gold_labelled"] == 0:
        return _NO_EVALUATION
    line = (
        f"F1 {report['gold_f1']:.1%} · precision {report['gold_precision']:.1%}"
        f" · recall {report['gold_recall']:.1%} — "
        f"{report['gold_evaluated']} of {report['gold_labelled']} gold values"
        f" evaluated, {report['gold_other_share']:.1%} in the other bucket ·"
        f" {report['gold_wrongly_merged_pair_count']} wrongly merged,"
        f" {report['gold_wrongly_split_pair_count']} wrongly split pair(s)."
    )
    rows = [
        {"kind": "wrongly merged", "left": left, "right": right}
        for left, right in report["gold_wrongly_merged_pairs"]
    ] + [
        {"kind": "wrongly split", "left": left, "right": right}
        for left, right in report["gold_wrongly_split_pairs"]
    ]
    return {"display": "block"}, line, rows


def gold_categories(gold_sample: GoldSample) -> list[str]:
    """Distinct final gold labels, most frequent first (ties by first use).

    Labels that differ only in case or surrounding whitespace count as one
    category (same comparison as the gold evaluation, ``_gold_label_key``);
    the first spelling in the file is kept.

    Args:
        gold_sample: The loaded sample.

    Returns:
        Category names for the taxonomy or LLM method.
    """
    labels = [entry.label for entry in gold_sample.entries if entry.label]
    counts: Counter = Counter()
    spelling: dict[str, str] = {}
    first_seen: dict[str, int] = {}
    for index, label in enumerate(labels):
        key = _gold_label_key(label)
        counts[key] += 1
        spelling.setdefault(key, label.strip())
        first_seen.setdefault(key, index)
    ordered = sorted(counts, key=lambda key: (-counts[key], first_seen[key]))
    return [spelling[key] for key in ordered]


@app.callback(
    Output("mg-txt-llm-categories", "value"),
    Output("mg-txt-taxonomy-rules", "value"),
    Output("mg-gold-msg", "children", allow_duplicate=True),
    Input("mg-btn-gold-to-categories", "n_clicks"),
    Input("mg-btn-gold-to-rules", "n_clicks"),
    State("mg-store-grouping-run", "data"),
    prevent_initial_call=True,
)
def gold_labels_to_categories(categories_clicks, rules_clicks, run_context):
    """Fill the LLM categories or taxonomy rules from the gold labels.

    The "Use gold labels" button next to each input decides which one is
    filled. LLM: one category per line. Taxonomy: one rule per category
    with the lower-cased label as a starting stem — refine the stems by hand.
    """
    trigger = dash.ctx.triggered_id
    if not run_context or not (categories_clicks or rules_clicks):
        raise dash.exceptions.PreventUpdate
    method = "llm" if trigger == "mg-btn-gold-to-categories" else "taxonomy"
    external = str(run_context.get("external") or "")
    path = resolve_gold_sample_path(
        run_context.get("filepath"), external, run_context.get("granularity")
    )
    if not path.exists():
        return dash.no_update, dash.no_update, _gold_missing_hint(external, path)
    try:
        categories = gold_categories(_gold_current_gold_sample(run_context, path))
    except Exception as exc:
        return dash.no_update, dash.no_update, err(exc)
    if not categories:
        return (
            dash.no_update,
            dash.no_update,
            html.Span(
                "⚠️  No final labels yet — finish the gold sample first.",
                className="mg-warn",
            ),
        )
    if method == "llm":
        return (
            "\n".join(categories),
            dash.no_update,
            ok(f"{len(categories)} categories taken from the gold labels."),
        )
    rules = yaml.safe_dump(
        {category: [category.casefold()] for category in categories},
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=None,
    )
    return (
        dash.no_update,
        rules,
        ok(
            f"{len(categories)} categories taken from the gold labels — refine the"
            " stems: each label is only a starting stem."
        ),
    )


@app.callback(
    Output("mg-txt-llm-categories", "value", allow_duplicate=True),
    Output("mg-msg-derive-categories", "children"),
    Input("mg-btn-derive-categories", "n_clicks"),
    State("mg-store-grouping-run", "data"),
    State("mg-dd-llm-model", "value"),
    State("mg-txt-gold-granularity-hint", "value"),
    State("mg-chk-llm-fold", "value"),
    State("mg-in-other-label", "value"),
    # Dash disables the button while this callback runs and enables it again
    # afterwards, so a second click cannot stack a second LLM run.
    running=[(Output("mg-btn-derive-categories", "disabled"), True, False)],
    prevent_initial_call=True,
)
def derive_categories_from_data(
    n_clicks, run_context, model, granularity_hint, llm_fold, other_label
):
    """Derive the category list from every cached column value (exploration).

    Step 2 support for the LLM method: one exploration run
    (``allow_new_categories=True``) seeded with the final gold labels over
    every step-1 value of the column — the categories a small gold sample
    cannot discover on the unsampled values surface here. Every value is
    classified and the observed categories (except the ``other_label``
    bucket) are collected, most frequent first; the list fills the
    categories textarea and is saved to
    ``value_grouping/categories_<column>.yml`` next to the mapping yml,
    overwriting an earlier derivation. A derivation is a proposal to
    curate, not a finished inventory: chunk prompts only know the seed
    list, so category names may drift between chunks. Progress and
    errors are logged under ``[grouping-derive]``.

    Args:
        n_clicks: Button click count.
        run_context: Armed run context (``mg-store-grouping-run`` data).
        model: LLM of the model dropdown (None: client default model).
        granularity_hint: Granularity instruction, the same text the gold
            passes get, applied to the classification here.
        llm_fold: ``mg-chk-llm-fold`` value — spelling variants are sent
            once when set, like in the method run.
        other_label: Fallback bucket name, excluded from the derived list.

    Returns:
        The categories text for the textarea and the status message.
    """
    if not n_clicks or not run_context:
        raise dash.exceptions.PreventUpdate
    external = str(run_context.get("external") or "")
    gold_path = resolve_gold_sample_path(
        run_context.get("filepath"), external, run_context.get("granularity")
    )
    if not gold_path.exists():
        return dash.no_update, _gold_missing_hint(external, gold_path)
    try:
        seeds = gold_categories(_gold_current_gold_sample(run_context, gold_path))
        if not seeds:
            return (
                dash.no_update,
                html.Span(
                    "⚠️  No final labels yet — finish the gold sample first.",
                    className="mg-warn",
                ),
            )
        values = _grouping_values_cache_get(_grouping_cache_key(run_context))
        if not values:
            return (
                dash.no_update,
                html.Span(
                    "⚠️  No values cached for this column — wait for step 1"
                    " to finish or reopen value grouping.",
                    className="mg-warn",
                ),
            )
        client = _llm_client_for(model)
        if client is None:
            return (
                dash.no_update,
                html.Span(
                    "⚠️  No api key configured (get_llm_client() is None) —"
                    " category derivation is disabled.",
                    className="mg-warn",
                ),
            )
        other = (other_label or "").strip() or "Other"
        config = LlmValueGroupingConfig(
            categories=seeds,
            instructions=(granularity_hint or "").strip() or None,
            allow_new_categories=True,
            min_share=0.0,
            other_label=other,
        )
        grouper = ParallelLlmGrouper(
            LlmValueGrouper(client, config), _parallel_requests()
        )
        print(
            f"[grouping-derive] start  external='{external}'"
            f"  values={len(values)}  seeds={len(seeds)}"
            f"  model={model or 'default'}"
        )
        mark = time.monotonic()
        if llm_fold:
            mapping, _ = group_with_spelling_fold(grouper, values)
        else:
            mapping = grouper.group(values)
        counts: Counter = Counter()
        first_seen: dict[str, int] = {}
        for index, category in enumerate(mapping.values()):
            if category == other:
                continue
            counts[category] += 1
            first_seen.setdefault(category, index)
        categories = sorted(counts, key=lambda name: (-counts[name], first_seen[name]))
        seed_keys = {_gold_label_key(seed) for seed in seeds}
        new_count = sum(
            1 for category in categories if _gold_label_key(category) not in seed_keys
        )
        path = resolve_categories_artifact_path(run_context.get("filepath"), external)
        payload = {
            "source": str(run_context.get("filepath") or ""),
            "column": external,
            "model": str(model or ""),
            "categories": categories,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "# This file was developed with AI assistance.\n"
            + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        print(
            f"[grouping-derive] done  external='{external}'"
            f"  categories={len(categories)}  new={new_count}  path={path}"
            f"  | debug: took={time.monotonic() - mark:.1f}s"
        )
        return "\n".join(categories), ok(
            f"Derived {len(categories)} categories ({new_count} beyond the"
            f" gold labels) from {len(mapping)} distinct values — filled the"
            f" field and saved to {_short_path(path)}."
        )
    except Exception as exc:
        print(f"[grouping-derive] FAILED:\n{traceback.format_exc()}")
        return dash.no_update, err(exc)


# ── Gold sample probe callbacks (ADR 0014): load, two LLM passes, fill, save


def _gold_pass_response(
    run_context: dict,
    slot: str,
    n_clicks: int,
    granularity_hint: str | None,
    model: str | None = None,
) -> tuple:
    """Run one LLM annotation pass server-side and re-render the section.

    Worker shared by the two thin pass callbacks: loads the run's sample
    (server cache first), checks the client seam, then fills the pass slot
    via ``label_gold_sample`` (resume semantics: a full slot triggers no
    client call). Progress and errors are logged under ``[grouping-gold]``.

    Args:
        run_context: Armed run context (``mg-store-grouping-run`` data).
        slot: Pass slot to fill, ``"label_a"`` or ``"label_b"``.
        n_clicks: Button click count of the triggering action.
        granularity_hint: Current value of the editable
            ``mg-txt-gold-granularity-hint`` textarea — whatever the
            person has it set to right now, column-specific wording and
            all, not a lookup from ``_GRANULARITY_HINTS``.

    Returns:
        The 3-tuple (message, stats line, open table rows).

    Raises:
        dash.exceptions.PreventUpdate: If the trigger is idle (no click or
            no run context).
    """
    if not n_clicks or not run_context:
        raise dash.exceptions.PreventUpdate
    external = str(run_context.get("external") or "")
    path = resolve_gold_sample_path(
        run_context.get("filepath"), external, run_context.get("granularity")
    )
    if not path.exists():
        print(f"[grouping-gold] no sample  path={path}")
        return _gold_missing_hint(external, path), "", []
    try:
        sample = _gold_current_gold_sample(run_context, path)
        client = _llm_client_for(model)
        if client is None:
            hint = html.Span(
                "⚠️  No api key configured (get_llm_client() is None) —"
                " the LLM annotation passes are disabled.",
                className="mg-warn",
            )
            return _gold_section_payload(sample, hint)
        open_count = sum(1 for entry in sample.entries if getattr(entry, slot) is None)
        print(
            f"[grouping-gold] pass {slot} start  external='{external}'"
            f"  open={open_count}  cfg={run_context.get('filepath')}"
            f"  | debug: thread={threading.get_ident()}  n_clicks={n_clicks}"
            f"  sample_hash={id(sample) % 1000000}"
        )
        mark = time.monotonic()
        sample = label_gold_sample(
            sample,
            client,
            slot,
            _GOLD_PASS_ANNOTATORS[slot],
            granularity_hint=(granularity_hint or "").strip() or None,
        )
        _gold_remember_gold_sample(run_context, sample)
        labelled = sum(
            1 for entry in sample.entries if getattr(entry, slot) is not None
        )
        print(
            f"[grouping-gold] pass {slot} done  labelled={labelled}"
            f"  | debug: took={time.monotonic() - mark:.1f}s"
        )
        return _gold_section_payload(
            sample,
            ok(
                f"Pass {_GOLD_PASS_ANNOTATORS[slot]} labelled {labelled}"
                f" of {len(sample.entries)} entries ({path.name})."
            ),
        )
    except Exception as exc:
        print(f"[grouping-gold] FAILED:\n{traceback.format_exc()}")
        return err(exc), "", []


@app.callback(
    Output("mg-gold-msg", "children", allow_duplicate=True),
    Output("mg-gold-stats", "children", allow_duplicate=True),
    Output("mg-tbl-gold-entries", "data", allow_duplicate=True),
    Input("mg-btn-gold-pass-a", "n_clicks"),
    State("mg-store-grouping-run", "data"),
    State("mg-txt-gold-granularity-hint", "value"),
    State("mg-dd-llm-model", "value"),
    prevent_initial_call=True,
)
def run_gold_pass_a(n_clicks, run_context, granularity_hint, model):
    """Run annotation pass A ("Annotation A (LLM)") on the gold sample."""
    return _gold_pass_response(
        run_context, "label_a", n_clicks, granularity_hint, model
    )


@app.callback(
    Output("mg-gold-msg", "children", allow_duplicate=True),
    Output("mg-gold-stats", "children", allow_duplicate=True),
    Output("mg-tbl-gold-entries", "data", allow_duplicate=True),
    Input("mg-btn-gold-pass-b", "n_clicks"),
    State("mg-store-grouping-run", "data"),
    State("mg-txt-gold-granularity-hint", "value"),
    State("mg-dd-llm-model", "value"),
    prevent_initial_call=True,
)
def run_gold_pass_b(n_clicks, run_context, granularity_hint, model):
    """Run annotation pass B ("Annotation B (LLM)") on the gold sample."""
    return _gold_pass_response(
        run_context, "label_b", n_clicks, granularity_hint, model
    )


@app.callback(
    Output("mg-gold-msg", "children", allow_duplicate=True),
    Output("mg-gold-stats", "children", allow_duplicate=True),
    Output("mg-tbl-gold-entries", "data", allow_duplicate=True),
    Input("mg-btn-gold-fill", "n_clicks"),
    State("mg-store-grouping-run", "data"),
    prevent_initial_call=True,
)
def apply_agreed_gold_labels(n_clicks, run_context):
    """Pre-fill the agreed final labels ("Apply agreed") and re-render.

    Runs ``fill_agreed_labels`` on the current sample: entries whose two
    pass labels agree stripped and case-folded get the final label
    pre-filled; disagreements stay open for the human adjudication in the
    table. Needs no LLM client.
    """
    if not n_clicks or not run_context:
        raise dash.exceptions.PreventUpdate
    external = str(run_context.get("external") or "")
    path = resolve_gold_sample_path(
        run_context.get("filepath"), external, run_context.get("granularity")
    )
    if not path.exists():
        print(f"[grouping-gold] no sample  path={path}")
        return _gold_missing_hint(external, path), "", []
    try:
        sample = _gold_current_gold_sample(run_context, path)
        before_open = sum(1 for entry in sample.entries if entry.label is None)
        filled = unify_final_labels(fill_agreed_labels(sample))
        after_open = sum(1 for entry in filled.entries if entry.label is None)
        print(
            f"[grouping-gold] fill  external='{external}'"
            f"  pre-filled={before_open - after_open}"
        )
        if before_open > after_open:
            _gold_remember_gold_sample(run_context, filled)
            return _gold_section_payload(
                filled,
                ok(f"Pre-filled {before_open - after_open} agreed final label(s)."),
            )
        hint = html.Span(
            "⚠️  No agreeing unlabelled pairs — run both annotation passes"
            " first, then adjudicate the disagreements manually.",
            className="mg-warn",
        )
        return _gold_section_payload(filled, hint)
    except Exception as exc:
        print(f"[grouping-gold] FAILED:\n{traceback.format_exc()}")
        return err(exc), "", []


@app.callback(
    Output("mg-gold-msg", "children"),
    Output("mg-gold-stats", "children"),
    Output("mg-tbl-gold-entries", "data"),
    Output("mg-btn-gold-pass-a", "disabled"),
    Output("mg-btn-gold-pass-b", "disabled"),
    Output("mg-gold-details", "open"),
    Output("mg-draw-gold-row", "style"),
    Input("mg-store-grouping-run", "data"),
    prevent_initial_call=True,
)
def load_gold_section(run_context):
    """Load the column's gold sample whenever the run store arms a run.

    Fires on every (re-)armed run store, parallel to the analysis compute
    stage: resolves the sample path by convention, re-reads the disk state
    (unsaved pass labels of a previous session are gone), refreshes the
    server cache and renders the open entries. Pass buttons stay disabled
    while no sample file exists or no api key is configured; the analysis
    sections of the modal are not touched. The section auto-collapses only
    when a sample already exists and has no open entries left — anything
    still to do (no sample yet, or open entries) keeps it expanded. The
    "Draw gold sample" control (``mg-draw-gold-row``) is offered only while
    no file exists yet, so it can never silently overwrite one.
    """
    if not run_context:
        raise dash.exceptions.PreventUpdate
    external = str(run_context.get("external") or "")
    path = resolve_gold_sample_path(
        run_context.get("filepath"), external, run_context.get("granularity")
    )
    if not path.exists():
        print(f"[grouping-gold] no sample  path={path}")
        return (
            _gold_missing_hint(external, path),
            "",
            [],
            True,
            True,
            True,
            {"display": "block"},
        )
    try:
        sample = unify_final_labels(load_gold_sample(path))
    except Exception as exc:
        print(f"[grouping-gold] FAILED:\n{traceback.format_exc()}")
        return err(exc), "", [], True, True, True, {"display": "none"}
    _gold_remember_gold_sample(run_context, sample)
    open_rows = [row for row in gold_table_records(sample) if not row["label"].strip()]
    done = bool(sample.entries) and not open_rows
    if _gold_labeller_client() is None:
        hint = html.Span(
            "⚠️  No api key configured (get_llm_client() is None) —"
            " the LLM annotation passes are disabled.",
            className="mg-warn",
        )
        return (
            *_gold_section_payload(sample, hint),
            True,
            True,
            not done,
            {"display": "none"},
        )
    print(
        f"[grouping-gold] loaded  external='{external}'"
        f"  entries={len(sample.entries)}  open={len(open_rows)}"
    )
    return (
        *_gold_section_payload(
            sample,
            ok(
                f"Gold sample loaded from {_short_path(path)} —"
                f" {len(open_rows)} open"
                f" entr{'y' if len(open_rows) == 1 else 'ies'} of"
                f" {len(sample.entries)}."
            ),
        ),
        False,
        False,
        not done,
        {"display": "none"},
    )


@app.callback(
    Output("mg-gold-msg", "children", allow_duplicate=True),
    Output("mg-gold-stats", "children", allow_duplicate=True),
    Output("mg-tbl-gold-entries", "data", allow_duplicate=True),
    Output("mg-btn-gold-pass-a", "disabled", allow_duplicate=True),
    Output("mg-btn-gold-pass-b", "disabled", allow_duplicate=True),
    Output("mg-gold-details", "open", allow_duplicate=True),
    Output("mg-draw-gold-row", "style", allow_duplicate=True),
    Input("mg-btn-draw-gold", "n_clicks"),
    State("mg-store-grouping-run", "data"),
    State("mg-in-gold-sample-size", "value"),
    prevent_initial_call=True,
)
def draw_gold_sample(n_clicks, run_context, sample_size):
    """Draw a fresh, unlabelled gold sample from the cached input values.

    One-time bootstrap for a column with no gold-sample file yet: draws
    ``sample_size`` distinct values (``draw_gold_sample_values``, a fixed
    seed for reproducibility) from the step-1 values cache and writes them
    as a new, unlabelled ``GoldSample`` (``save_gold_sample``) at the
    conventional path. Offered only while no file exists yet
    (``mg-draw-gold-row`` is hidden by ``load_gold_section`` once one does),
    so a second click can never silently overwrite already-collected
    labels; a client who still manages to click it with a file already on
    disk is refused rather than risking that overwrite.
    """
    if not n_clicks or not run_context:
        raise dash.exceptions.PreventUpdate
    external = str(run_context.get("external") or "")
    path = resolve_gold_sample_path(
        run_context.get("filepath"), external, run_context.get("granularity")
    )
    if path.exists():
        raise dash.exceptions.PreventUpdate
    values = _grouping_values_cache_get(_grouping_cache_key(run_context))
    if not values:
        return (
            err("No cached input values for this column — reopen step 1 first."),
            "",
            [],
            True,
            True,
            True,
            {"display": "block"},
        )
    try:
        count = int(sample_size) if sample_size else 40
    except (TypeError, ValueError):
        count = 40
    count = max(5, min(count, 500))
    drawn = draw_gold_sample_values(values, count=count, seed=42)
    sample = GoldSample(
        source=str(run_context.get("filepath") or ""),
        column=external,
        annotators=[],
        entries=[GoldSampleEntry(value=value) for value in drawn],
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_gold_sample(sample, path)
    except OSError as exc:
        print(f"[grouping-gold] draw FAILED:\n{traceback.format_exc()}")
        return err(exc), "", [], True, True, True, {"display": "block"}
    _gold_remember_gold_sample(run_context, sample)
    print(
        f"[grouping-gold] drawn  external='{external}'"
        f"  entries={len(sample.entries)}  path={path}"
    )
    no_client = _gold_labeller_client() is None
    message = (
        html.Span(
            "⚠️  No api key configured (get_llm_client() is None) —"
            " the LLM annotation passes are disabled.",
            className="mg-warn",
        )
        if no_client
        else ok(
            f"Drew {len(drawn)} values into a fresh gold sample at"
            f" {_short_path(path)} — label them with the two"
            " annotation passes below."
        )
    )
    return (
        *_gold_section_payload(sample, message),
        no_client,
        no_client,
        True,
        {"display": "none"},
    )


@app.callback(
    Output("mg-gold-msg", "children", allow_duplicate=True),
    Output("mg-gold-stats", "children", allow_duplicate=True),
    Output("mg-tbl-gold-entries", "data", allow_duplicate=True),
    Output(STORE_DIRTY, "data", allow_duplicate=True),
    Output(STORE_SAVE_REQUEST, "data", allow_duplicate=True),
    Input("mg-btn-gold-save", "n_clicks"),
    # ADR 0049: the popup's "Save" requests this flow
    Input(STORE_SAVE_REQUEST, "data"),
    State("mg-store-grouping-run", "data"),
    State("mg-tbl-gold-entries", "data"),
    State(STORE_DIRTY, "data"),
    prevent_initial_call=True,
)
def save_gold_section(n_clicks, request, run_context, table_rows, dirty):
    """Persist the adjudicated sample ("Save") to the gold-sample yml.

    Merges the operator's final labels from the table into the current
    sample (the table input is authoritative: it may overwrite and clear
    existing final labels), then writes it via ``save_gold_sample`` to
    the resolved path. This action writes the gold-sample yml only; the
    mapping row is changed by "Write to mapping row" in step 3.
    """
    dirty_key = "mg-btn-gold-save"
    # ADR 0049: idle on a renderer page-mount (no click, no popup request)
    if unsaved.is_mount_fire(n_clicks, request):
        raise dash.exceptions.PreventUpdate
    # ADR 0049: idle when the popup requested another surface's save, not ours
    if unsaved.requested_keys(request) and dirty_key not in unsaved.requested_keys(
        request
    ):
        raise dash.exceptions.PreventUpdate
    if not run_context:
        raise dash.exceptions.PreventUpdate
    external = str(run_context.get("external") or "")
    path = resolve_gold_sample_path(
        run_context.get("filepath"), external, run_context.get("granularity")
    )
    if not path.exists():
        print(f"[grouping-gold] no sample  path={path}")
        return (
            _gold_missing_hint(external, path),
            "",
            [],
            dash.no_update,
            dash.no_update,
        )
    try:
        sample = _gold_current_gold_sample(run_context, path)
        before_open = sum(1 for entry in sample.entries if entry.label is None)
        sample = unify_final_labels(apply_final_labels(sample, table_rows))
        saved_path = save_gold_sample(sample, path)
        _gold_remember_gold_sample(run_context, sample)
        remaining = sum(1 for entry in sample.entries if entry.label is None)
        final_count = len(sample.entries) - remaining
        print(
            f"[grouping-gold] saved  path={saved_path}"
            f"  final={final_count}  open={remaining}"
        )
        message = ok(
            f"Gold sample saved to {saved_path} —"
            f" {before_open - remaining} newly adjudicated,"
            f" {final_count} final-labelled,"
            f" {remaining} remain open."
        )
        # ADR 0049: saved — the surface is clean, the request is acknowledged
        return (
            *_gold_section_payload(sample, message),
            unsaved.mark_clean(dirty, dirty_key),
            unsaved.request_done(request, dirty_key),
        )
    except Exception as exc:
        print(f"[grouping-gold] FAILED:\n{traceback.format_exc()}")
        return err(exc), "", [], dash.no_update, dash.no_update


# ── Unsaved-changes guard, column + gold surfaces (ADR 0049) ──────────────────


@app.callback(
    Output("mg-tbl-col", "data", allow_duplicate=True),
    Input("mg-tbl-col", "data_timestamp"),
    State("mg-tbl-col", "data"),
    prevent_initial_call=True,
)
def classify_generic_resources(_timestamp, data):
    """A row set to the generic RESOURCE shows its subtype classification.

    ``data_timestamp`` bumps only on user edits, so this write does not
    trigger itself again.
    """
    if _timestamp is None:
        raise dash.exceptions.PreventUpdate
    rows = with_resource_classification(data)
    if rows is None:
        raise dash.exceptions.PreventUpdate
    return rows


@app.callback(
    Output(STORE_DIRTY, "data", allow_duplicate=True),
    Input("mg-tbl-col", "data_timestamp"),
    State(STORE_DIRTY, "data"),
    prevent_initial_call=True,
)
def watch_col_surface(_timestamp, dirty):
    """Mark the column surface dirty on a user cell edit (ADR 0049).

    ``data_timestamp`` bumps only on client-side edits, so file loads and
    the save flush never re-dirty the surface. A renderer page-mount fires
    this watch with the layout default (``None``) — not a user edit.
    """
    if _timestamp is None:
        # renderer page-mount: value-less fire
        raise dash.exceptions.PreventUpdate
    return unsaved.mark_dirty(dirty, "mg-btn-save-col")


@app.callback(
    Output(STORE_DIRTY, "data", allow_duplicate=True),
    Input("mg-tbl-gold-entries", "data_timestamp"),
    State(STORE_DIRTY, "data"),
    prevent_initial_call=True,
)
def watch_gold_surface(_timestamp, dirty):
    """Mark the gold sample surface dirty on a user cell edit (ADR 0049)."""
    if _timestamp is None:
        # renderer page-mount: value-less fire
        raise dash.exceptions.PreventUpdate
    return unsaved.mark_dirty(dirty, "mg-btn-gold-save")


# Server-side writes the table timestamps cannot see: add row, notes and
# special-handling write-backs, assistant proposals, grouping apply, the
# extraction dialog's "Add as mapping row", and the gold sample's draw /
# annotation passes / fill (ADR 0049)
unsaved.register_button_watch(app, "mg-btn-add-col", "mg-btn-save-col")
unsaved.register_button_watch(app, "mg-btn-update-notes", "mg-btn-save-col")
unsaved.register_button_watch(app, "mg-btn-update-handling", "mg-btn-save-col")
unsaved.register_button_watch(app, "mg-btn-propose-col", "mg-btn-save-col")
unsaved.register_button_watch(app, "mg-btn-grouping-apply", "mg-btn-save-col")
unsaved.register_button_watch(app, "mg-ext-btn-add", "mg-btn-save-col")
unsaved.register_button_watch(app, "mg-btn-draw-gold", "mg-btn-gold-save")
unsaved.register_button_watch(app, "mg-btn-gold-pass-a", "mg-btn-gold-save")
unsaved.register_button_watch(app, "mg-btn-gold-pass-b", "mg-btn-gold-save")
unsaved.register_button_watch(app, "mg-btn-gold-fill", "mg-btn-gold-save")
