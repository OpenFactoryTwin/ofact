# callbacks/step_result_callbacks.py
# This file was developed with AI assistance.
"""Callbacks for viewing pipeline step results as DataFrames and the factory
layout.

The modal has one tab per pipeline step — Adapter, Preprocessing, State Model
(user, 2026-12-02); the dropdown in its header lists the results of the active
tab: the sources for Adapter and Preprocessing, "Summary", "Process Model
Results" and "Layout" (the embedded ``factory_visualization`` microfrontend;
its ``fv-*`` ids exist exactly once, in the modal) for the State Model.

Usage example:
    groups = result_groups(executor)  # {"raw": [...], "prep": [...], "sm": [...]}
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import dash
from dash import Input, Output, State, ctx, no_update
from dash.exceptions import PreventUpdate

from ..dash_app import app
from ..ui.review_layout import STEP_SHAPE_BAR
from ..utils import state_model_views

# ── Visibility constants ──────────────────────────────────────────────────────
_MODAL_SHOW = {"display": "block"}
_MODAL_HIDE = {"display": "none"}
_SECTION_SHOW = {"padding": "16px 24px"}
_SECTION_HIDE = {"display": "none"}
_TAB_ACTIVE = "mg-subtab-active"
_TAB_INACTIVE = "mg-subtab-inactive"

# Tabs of the modal: group key -> results of one pipeline step
GROUPS = ("raw", "prep", "sm")
# State Model results that are no table
PROCESS_MODEL_KEY = "pm::results"
LAYOUT_KEY = "sm::layout"

_MAX_ROWS = 5_000

# ── Shared output list ────────────────────────────────────────────────────────
# Unpack with *_MODAL_OUTPUTS in every callback that opens or closes the modal.
_TAB_OUTPUTS = [
    Output(f"mg-btn-step-tab-{group}", prop, allow_duplicate=True)
    for prop in ("className", "disabled")
    for group in GROUPS
]
_SECTION_OUTPUTS = [
    Output("mg-step-result-table", "data", allow_duplicate=True),
    Output("mg-step-result-table", "columns", allow_duplicate=True),
    Output("mg-step-result-shape", "children", allow_duplicate=True),
    Output("mg-step-result-shape", "style", allow_duplicate=True),
    Output("mg-step-result-table-section", "style", allow_duplicate=True),
    Output("mg-step-result-graph-section", "style", allow_duplicate=True),
    Output("mg-step-result-layout-section", "style", allow_duplicate=True),
]
_MODAL_OUTPUTS = [
    Output("mg-step-result-modal", "style", allow_duplicate=True),
    Output("mg-dd-step-result-source", "options", allow_duplicate=True),
    Output("mg-dd-step-result-source", "value", allow_duplicate=True),
    Output("mg-step-result-info", "children", allow_duplicate=True),
    *_TAB_OUTPUTS,
    *_SECTION_OUTPUTS,
]


def section_view(key: Optional[str], records: list, columns: list, shape: str) -> tuple:
    """Content of the modal for the selected result (fills _SECTION_OUTPUTS).

    Args:
        key: The selected result; ``pm::results`` shows the process model
            graphs, ``sm::layout`` the factory layout, every other key a table.
        records: Table records (table results only).
        columns: Table columns (table results only).
        shape: Size text of the table.

    Returns:
        Table data and columns, size text and style, and the styles of the
        table, graph and layout sections.
    """
    if key == PROCESS_MODEL_KEY:
        return [], [], "", _SECTION_HIDE, _SECTION_HIDE, _SECTION_SHOW, _SECTION_HIDE
    if key == LAYOUT_KEY:
        return [], [], "", _SECTION_HIDE, _SECTION_HIDE, _SECTION_HIDE, _SECTION_SHOW
    return (
        records,
        columns,
        shape,
        STEP_SHAPE_BAR,
        _SECTION_SHOW,
        _SECTION_HIDE,
        _SECTION_HIDE,
    )


def tab_view(groups: dict, active: Optional[str]) -> tuple:
    """Class names and disabled flags of the tabs (fills _TAB_OUTPUTS).

    Args:
        groups: Results per tab (:func:`result_groups`).
        active: The active tab.

    Returns:
        One class name per tab, then one disabled flag per tab (no results).
    """
    return (
        *[_TAB_ACTIVE if group == active else _TAB_INACTIVE for group in GROUPS],
        *[not groups.get(group) for group in GROUPS],
    )


def _empty_modal(message: str) -> tuple:
    """The open modal without results (message in the header)."""
    tabs = (*[_TAB_INACTIVE] * len(GROUPS), *[True] * len(GROUPS))
    return (
        _MODAL_SHOW,
        [],
        None,
        message,
        *tabs,
        *section_view(None, [], [], ""),
    )


# Pre-built responses (each fills exactly _MODAL_OUTPUTS)
_MODAL_CLOSE = (_MODAL_HIDE, *([no_update] * (len(_MODAL_OUTPUTS) - 1)))
_MODAL_NO_EXEC = _empty_modal("⚠️  Pipeline not initialized.")
_MODAL_NO_DATA = _empty_modal("No results yet — run a step first.")


# ── Executor access ───────────────────────────────────────────────────────────
def _get_executor():
    from ..utils import pipeline_runner

    return pipeline_runner._executor


# ── Key normalisation ─────────────────────────────────────────────────────────
def _normalize_key(key) -> str:
    if hasattr(key, "source_name"):
        return str(key.source_name)
    if hasattr(key, "name"):
        return str(key.name)
    if isinstance(key, (frozenset, set)):
        return ", ".join(getattr(k, "source_name", str(k)) for k in key)
    return str(key)


# ── Data resolution ───────────────────────────────────────────────────────────
def _get_raw_logs(executor) -> Optional[dict[str, object]]:
    raw = getattr(executor, "_raw_event_logs", None)
    return (
        {_normalize_key(k): v for k, v in raw.items()}
        if isinstance(raw, dict)
        else None
    )


def _get_preprocessed(executor) -> Optional[dict | object]:
    raw = getattr(executor, "_preprocessed_logs", None) or getattr(
        executor, "_preprocessed_event_logs", None
    )
    if isinstance(raw, dict):
        return {_normalize_key(k): v for k, v in raw.items()}
    return raw


def _df_from_value(value) -> Optional[pd.DataFrame]:
    """Extract a DataFrame from any common container / wrapper type."""
    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, (list, tuple)):
        frames = [x for x in value if isinstance(x, pd.DataFrame)]
        return pd.concat(frames, ignore_index=True) if frames else None
    for attr in (
        "event_log",
        "preprocessed_event_log",
        "standardized_event_log",
        "result",
        "df",
        "data",
        "dataframe",
    ):
        candidate = getattr(value, attr, None)
        if isinstance(candidate, pd.DataFrame):
            return candidate
    for method in ("get_event_log", "get_dataframe", "to_dataframe"):
        fn = getattr(value, method, None)
        if callable(fn):
            try:
                result = fn()
                if isinstance(result, pd.DataFrame):
                    return result
            except Exception:
                pass
    return None


# ── Results per tab ───────────────────────────────────────────────────────────
def group_of(key: Optional[str]) -> Optional[str]:
    """The tab a result key belongs to (``pm::`` results are State Model ones)."""
    if not key:
        return None
    prefix = key.split("::", 1)[0]
    return "sm" if prefix == "pm" else prefix if prefix in GROUPS else None


def result_groups(executor) -> dict[str, list[dict]]:
    """Dropdown options per tab: Adapter, Preprocessing and State Model results.

    Args:
        executor: The pipeline step executor.

    Returns:
        ``{"raw": [...], "prep": [...], "sm": [...]}`` (an empty list for a
        step without results).
    """
    groups: dict[str, list[dict]] = {group: [] for group in GROUPS}
    for k in _get_raw_logs(executor) or {}:
        groups["raw"].append({"label": str(k), "value": f"raw::{k}"})

    preprocessed = _get_preprocessed(executor)
    if isinstance(preprocessed, dict):
        for k in preprocessed:
            groups["prep"].append({"label": str(k), "value": f"prep::{k}"})
    elif preprocessed is not None:
        groups["prep"].append({"label": "Result", "value": "prep::__single__"})

    has_state_model = getattr(executor, "_state_model", None) is not None
    if has_state_model:
        # static views of the State Model (user, 2026-12-02)
        groups["sm"].extend(
            {"label": label, "value": value}
            for label, value in (
                ("Overview", "sm::summary"),
                ("Resources", "sm::resources"),
                ("Processes", "sm::processes"),
            )
        )
    status = dict(getattr(executor, "status", {}) or {})
    if status.get("ProcessModelUpdate") == "done":
        # right after the processes (user, 2026-12-02)
        groups["sm"].append(
            {"label": "Process Model Results", "value": PROCESS_MODEL_KEY}
        )
    if has_state_model:
        groups["sm"].extend(
            {"label": label, "value": value}
            for label, value in (("Orders", "sm::orders"), ("Checks", "sm::checks"))
        )
        groups["sm"].append({"label": "Layout", "value": LAYOUT_KEY})
    return groups


def _build_options(executor) -> tuple[list[dict], Optional[str]]:
    """All results in tab order and the first one (used to preselect a source)."""
    options = [option for group in result_groups(executor).values() for option in group]
    return options, (options[0]["value"] if options else None)


# ── Table loader ──────────────────────────────────────────────────────────────
def _load_table(key: str, executor) -> tuple[list, list, str]:
    """Return (records, columns, shape_text) for the selected source key."""
    df: Optional[pd.DataFrame] = None

    if key.startswith("raw::"):
        df = _df_from_value((_get_raw_logs(executor) or {}).get(key[5:]))

    elif key.startswith("prep::"):
        src = key[6:]
        preprocessed = _get_preprocessed(executor)
        if src == "__single__":
            df = (
                preprocessed
                if isinstance(preprocessed, pd.DataFrame)
                else _df_from_value(preprocessed[0])
                if isinstance(preprocessed, (list, tuple)) and preprocessed
                else None
            )
        elif isinstance(preprocessed, dict):
            df = _df_from_value(preprocessed.get(src))

    elif key in state_model_views.VIEWS:
        state_model = getattr(executor, "_state_model", None)
        if state_model is not None:
            try:
                df = state_model_views.VIEWS[key](state_model)
            except Exception as error:  # noqa: BLE001 — the modal stays usable
                return [], [], f"This view is not available: {error}"

    if df is None or df.empty:
        return [], [], "No tabular data available."

    display = df.head(_MAX_ROWS)
    records = display.where(pd.notna(display), None).to_dict("records")
    columns = [{"name": str(c), "id": str(c)} for c in display.columns]
    shape = f"{df.shape[0]:,} rows × {df.shape[1]} columns"
    if df.shape[0] > _MAX_ROWS:
        shape += f" (first {_MAX_ROWS:,} shown)"
    return records, columns, shape


def _section(key: Optional[str], executor) -> tuple:
    """The content of the modal for one result key."""
    if key in (None, PROCESS_MODEL_KEY, LAYOUT_KEY):
        return section_view(key, [], [], "")
    return section_view(key, *_load_table(key, executor))


# ── Core helper: build a complete modal-open response ─────────────────────────
def _open_modal(executor, *, preselect: Optional[str] = None, info: str = "") -> tuple:
    groups = result_groups(executor)
    options = [option for group in groups.values() for option in group]
    if not options:
        return _MODAL_NO_DATA

    known = {option["value"] for option in options}
    key = preselect if preselect in known else options[0]["value"]
    tab = group_of(key)
    badge = f"{info}  {len(options)} result(s) available".strip()
    return (
        _MODAL_SHOW,
        groups[tab],
        key,
        badge,
        *tab_view(groups, tab),
        *_section(key, executor),
    )


# ══════════════════════════════════════════════════════════════════════════════
# Callbacks
# ══════════════════════════════════════════════════════════════════════════════


@app.callback(
    *_MODAL_OUTPUTS,
    Input("mg-btn-show-step-result", "n_clicks"),
    Input("mg-btn-close-step-result", "n_clicks"),
    Input("mg-step-result-backdrop", "n_clicks"),
    prevent_initial_call=True,
)
def toggle_step_result_modal(_open, _close, _backdrop):
    if ctx.triggered_id in ("mg-btn-close-step-result", "mg-step-result-backdrop"):
        return _MODAL_CLOSE
    executor = _get_executor()
    return _MODAL_NO_EXEC if executor is None else _open_modal(executor)


@app.callback(
    Output("mg-dd-step-result-source", "options", allow_duplicate=True),
    Output("mg-dd-step-result-source", "value", allow_duplicate=True),
    *_TAB_OUTPUTS,
    *[Input(f"mg-btn-step-tab-{group}", "n_clicks") for group in GROUPS],
    prevent_initial_call=True,
)
def switch_step_tab(*_clicks):
    """A tab shows the results of its step in the dropdown, the first selected."""
    tab = str(ctx.triggered_id or "").removeprefix("mg-btn-step-tab-")
    executor = _get_executor()
    if executor is None or tab not in GROUPS:
        raise PreventUpdate
    groups = result_groups(executor)
    options = groups[tab]
    return (
        options,
        options[0]["value"] if options else None,
        *tab_view(groups, tab),
    )


@app.callback(
    *_SECTION_OUTPUTS,
    Input("mg-dd-step-result-source", "value"),
    prevent_initial_call=True,
)
def on_source_selected(key: str):
    if not key:
        raise PreventUpdate
    executor = _get_executor()
    if executor is None:
        raise PreventUpdate
    return _section(key, executor)


@app.callback(
    *_MODAL_OUTPUTS,
    Input("mg-btn-view-result-gen", "n_clicks"),
    State("mg-store-dag-src-idx", "data"),
    State("mg-tbl-src", "data"),
    State("mg-store-dag-node-key", "data"),
    prevent_initial_call=True,
)
def open_result_from_dag_node(_gen, _src_row_idx, _src_data, node_key):
    executor = _get_executor()
    if executor is None:
        return _MODAL_NO_EXEC

    preselect: Optional[str] = None
    if ctx.triggered_id == "mg-btn-view-result-gen":
        preselect = "sm::summary"

    return _open_modal(
        executor, preselect=preselect, info=f"Node: {node_key or '—'}  |"
    )


@app.callback(
    *_MODAL_OUTPUTS,
    Input("mg-store-dag-right-click", "data"),
    prevent_initial_call=True,
)
def open_result_on_rightclick(rc_data):
    if not rc_data or not isinstance(rc_data, dict):
        raise PreventUpdate
    cd = rc_data.get("cd", [])
    if not cd or len(cd) < 3:
        raise PreventUpdate

    label, src_name = str(cd[1]), str(cd[2])
    executor = _get_executor()
    if executor is None:
        return _MODAL_NO_EXEC

    preselect: Optional[str] = None
    if label == "Adapter":
        options, _ = _build_options(executor)
        preselect = next(
            (
                o["value"]
                for o in options
                if o["value"].startswith("raw::")
                and (not src_name or src_name.lower() in o["value"].lower())
            ),
            None,
        )

    return _open_modal(executor, preselect=preselect, info=f"→ {label} ({src_name})  |")


# ── Adapter column extraction ─────────────────────────────────────────────────


@app.callback(
    Output("mg-store-adapter-columns", "data", allow_duplicate=True),
    Input("mg-store-exec-state", "data"),
    prevent_initial_call=True,
)
def extract_adapter_columns(exec_state: dict):
    """After the Adapter step: persist column names per source for the column-mapping UI."""
    if not exec_state or exec_state.get("Adapter") != "done":
        raise PreventUpdate
    executor = _get_executor()
    if executor is None:
        raise PreventUpdate
    raw = _get_raw_logs(executor)
    if not raw:
        return {}
    result = {
        src: [str(c) for c in df.columns]
        for src, value in raw.items()
        if (df := _df_from_value(value)) is not None and len(df.columns) > 0
    }
    return result or no_update


@app.callback(
    Output("mg-dd-col-external", "options"),
    Input("mg-dd-col-source", "value"),
    Input("mg-store-adapter-columns", "data"),
    Input("mg-dd-col-external", "search_value"),
    State("mg-dd-col-external", "value"),
    prevent_initial_call=True,
)
def update_external_column_options(
    selected_source, col_map, search_value, current_value
):
    base: list[dict] = (
        [{"label": c, "value": c} for c in col_map[selected_source]]
        if col_map and selected_source and selected_source in col_map
        else []
    )
    # Preserve custom value if it is not in the base list
    extra = (
        [{"label": current_value, "value": current_value}]
        if current_value and not any(o["value"] == current_value for o in base)
        else []
    )
    if not search_value or not search_value.strip():
        return extra + base
    query = search_value.strip()
    if any(o["value"] == query for o in base):
        return extra + base
    return [{"label": f'✏️  "{query}"  (custom)', "value": query}] + extra + base


@app.callback(
    Output("mg-tbl-col", "dropdown_conditional", allow_duplicate=True),
    Output("mg-tbl-col", "columns", allow_duplicate=True),
    Input("mg-store-adapter-columns", "data"),
    Input("mg-store-view", "data"),
    State("mg-tbl-col", "columns"),
    State("mg-tbl-src", "data"),
    State("mg-tbl-col", "data"),  # ← NEW
    prevent_initial_call=True,
)
def update_col_table_external_dropdown(
    col_map, _view, current_columns, src_data, col_data
):
    src_map = col_map or {}
    complete_map: dict = {
        name: src_map.get(name, [])
        for row in (src_data or [])
        if (name := str(row.get("source", "")).strip())
    }
    for row in col_data or []:  # sources aus den Mapping-Rows
        if name := str(row.get("source", "")).strip():
            complete_map.setdefault(name, src_map.get(name, []))
    for key, cols in src_map.items():
        complete_map.setdefault(key, cols)

    if not complete_map:
        raise PreventUpdate

    from ..utils.dataframe_utils import build_external_dropdown_conditional

    dropdown_conditional = build_external_dropdown_conditional(complete_map, col_data)

    updated, changed = [], False
    for col in current_columns or []:
        if col.get("id") == "external" and col.get("presentation") != "dropdown":
            updated.append({**col, "presentation": "dropdown"})
            changed = True
        else:
            updated.append(col)

    return dropdown_conditional, (updated if changed else dash.no_update)
