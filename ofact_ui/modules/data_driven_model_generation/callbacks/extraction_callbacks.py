# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the callback module of the value extraction review modal.

Workflow (layout in ``extraction_modal``): the modal opens from the
special-handling editor (EXTRACT_VALUE + "Update" on a saved row,
``column_callbacks.update_handling`` fills ``mg-ext-store-row``); it loads the column's values
through the shared loader (``utils.column_values``) and shows them in step
1; step 2 fills the rule from a template; "Test rule" runs the
``ValueExtractor`` on the cached values and lists the result in step 3,
misses first, plus the rule as yml; "Write to mapping row" puts the rule
as EXTRACT_VALUE token into the special_handling of the row the dialog was
opened on — the yml changes only when the user presses "Save" there.

Usage example: import this module once next to ``column_callbacks`` so the
callbacks register on the shared app.
"""

from __future__ import annotations

import traceback
from collections import Counter

import dash
import yaml
from dash import Input, Output, State, html

from styles import COL_NODE, TITLE_COLOR

from ofact.env.data_integration.preprocessing.preprocessing.value_extraction import (
    RULE_TEMPLATES,
    ValueExtractionConfig,
    ValueExtractor,
    suggest_extraction_rule,
)
from ..dash_app import app
from ..ui.components import err, ok
from ..utils.column_values import (
    VALUES_CACHE,
    ColumnValuesError,
    ident_key,
    load_column_values,
    run_cache_key,
)
from ..utils.dataframe_utils import (
    format_handling,
    handling_tokens,
    parse_handling,
    with_handling,
)

_HIDDEN = {"display": "none"}
_SHOWN = {"display": "block"}


class ExtractionInputError(ValueError):
    """Missing or invalid rule input in step 2; shown as a hint, not a crash."""


# ── Pure helpers (testable without Dash) ──────────────────────────────────────


def parse_default(text: str | None, value_type: str):
    """Convert the default input to the rule's type.

    Args:
        text: Raw input; blank means "no default" (empty cell).
        value_type: Rule type (``str``, ``float``, ``int``, ``bool``).

    Returns:
        None for blank input, a number for numeric types, the text otherwise.

    Raises:
        ExtractionInputError: If a numeric type gets a non-numeric default.
    """
    if text is None or not str(text).strip():
        return None
    text = str(text).strip()
    if value_type in ("float", "int"):
        try:
            number = float(text.replace(",", "."))
        except ValueError as exc:
            raise ExtractionInputError(
                f"default {text!r} is not a number (type {value_type})."
            ) from exc
        return int(number) if value_type == "int" else number
    return text


def build_extraction_config(params: dict) -> ValueExtractionConfig:
    """Build the rule from the step 2 inputs.

    Args:
        params: ``name``, ``pattern``, ``type``, ``occurrence``, ``unit``,
            ``default`` (text) and ``options`` (checklist values).

    Returns:
        The validated rule.

    Raises:
        ExtractionInputError: On a missing pattern or invalid input.
    """
    pattern = params.get("pattern") or ""
    if not pattern.strip():
        raise ExtractionInputError("Enter a pattern or choose a template.")
    value_type = params.get("type") or "float"
    options = params.get("options") or []
    try:
        return ValueExtractionConfig(
            name=(params.get("name") or "").strip() or "feature",
            pattern=pattern,
            type=value_type,
            occurrence=params.get("occurrence") or "first",
            unit=(params.get("unit") or "").strip() or None,
            ignore_case="ignore_case" in options,
            normalize_whitespace="normalize_whitespace" in options,
            default=parse_default(params.get("default"), value_type),
        )
    except ValueError as exc:
        raise ExtractionInputError(str(exc)) from exc


def _display(extracted) -> str:
    """Render an extracted value for the table (176.0 -> "176")."""
    if extracted is None:
        return ""
    if isinstance(extracted, float):
        return f"{extracted:g}"
    return str(extracted)


def _is_hit(extracted, config: ValueExtractionConfig) -> bool:
    """True if the rule found the feature (bool: True; others: a match)."""
    if config.type == "bool":
        return extracted is True
    return extracted is not None and extracted != config.default


def extraction_rows(
    values: list[str], config: ValueExtractionConfig
) -> tuple[list[dict], dict]:
    """Apply the rule to the column values and build the step 3 table.

    Args:
        values: Non-null column values (with duplicates).
        config: The rule from step 2.

    Returns:
        Rows ``{"hit", "extracted", "count", "value"}`` — misses first, then
        by frequency — and stats ``{"distinct", "distinct_hits", "total",
        "total_hits"}``.
    """
    counts = Counter(values)
    mapping = ValueExtractor(config).extract(values)
    rows = []
    for value, extracted in mapping.items():
        hit = _is_hit(extracted, config)
        rows.append(
            {
                "hit": "✓" if hit else "–",
                "extracted": _display(extracted),
                "count": counts[value],
                "value": value,
                "_hit": hit,
            }
        )
    rows.sort(key=lambda row: (row["_hit"], -row["count"], row["value"]))
    stats = {
        "distinct": len(rows),
        "distinct_hits": sum(row["_hit"] for row in rows),
        "total": len(values),
        "total_hits": sum(row["count"] for row in rows if row["_hit"]),
    }
    for row in rows:
        del row["_hit"]
    return rows, stats


def stats_line(config: ValueExtractionConfig, stats: dict) -> str:
    """One status line for step 3."""
    distinct = stats["distinct"] or 1
    total = stats["total"] or 1
    return (
        f"{config.name}: hit in {stats['distinct_hits']} of {stats['distinct']}"
        f" distinct texts ({stats['distinct_hits'] / distinct:.0%}) ·"
        f" {stats['total_hits']} of {stats['total']} rows"
        f" ({stats['total_hits'] / total:.0%})."
    )


def token_parameters(config: ValueExtractionConfig) -> dict:
    """Parameters of the EXTRACT_VALUE token for one rule (defaults omitted).

    Args:
        config: The tested rule.

    Returns:
        ``{"name", "pattern", "type", ...}`` — only non-default settings, so
        the yml stays short.
    """
    parameters: dict = {
        "name": config.name,
        "pattern": config.pattern,
        "type": config.type,
    }
    if config.occurrence != "first":
        parameters["occurrence"] = config.occurrence
    if config.unit:
        parameters["unit"] = config.unit
    if config.default is not None:
        parameters["default"] = config.default
    if not config.ignore_case:
        parameters["ignore_case"] = False
    if not config.normalize_whitespace:
        parameters["normalize_whitespace"] = False
    return parameters


def rule_yml(config: ValueExtractionConfig) -> str:
    """The rule as it appears in the yml (``special_handling`` entry)."""
    return yaml.safe_dump(
        {"special_handling": [{"EXTRACT_VALUE": token_parameters(config)}]},
        allow_unicode=True,
        sort_keys=False,
    )


def replace_extraction_token(tokens: list, config: ValueExtractionConfig) -> list:
    """Swap the row's EXTRACT_VALUE token for the tested rule; keep the rest.

    Args:
        tokens: Current tokens of the row's cell (``parse_handling`` result).
        config: The tested rule.

    Returns:
        The other tokens in their order, then the rule as parameterized
        EXTRACT_VALUE token.
    """
    kept = [
        token
        for token in tokens
        if not (
            token == "EXTRACT_VALUE"
            or (isinstance(token, dict) and "EXTRACT_VALUE" in token)
        )
    ]
    return kept + [{"EXTRACT_VALUE": token_parameters(config)}]


# ── Callbacks ─────────────────────────────────────────────────────────────────


def _title(external: str, column: str = "") -> str:
    base = "Value extraction"
    if external and column:
        return f"{base} — {external} → {column}"
    return f"{base} — {external or column}" if (external or column) else base


@app.callback(
    Output("mg-ext-modal", "style", allow_duplicate=True),
    Output("mg-ext-title", "children", allow_duplicate=True),
    Output("mg-ext-msg", "children", allow_duplicate=True),
    Output("mg-ext-tbl-input", "data", allow_duplicate=True),
    Output("mg-ext-msg-test", "children", allow_duplicate=True),
    Output("mg-ext-output-wrap", "style", allow_duplicate=True),
    Output("mg-ext-msg-add", "children", allow_duplicate=True),
    Output("mg-ext-store-run", "data"),
    Input("mg-ext-store-row", "data"),
    State("mg-store-filepath", "data"),
    State("mg-store-project-path", "data"),
    prevent_initial_call=True,
)
def open_extraction(row_store, filepath, project_path):
    """Open the modal with a loading hint, clear old results, arm the run.

    Triggered by ``mg-ext-store-row`` (written by ``update_handling``); its
    ``ts`` rides along so a repeated "Update" re-opens the same row.
    """
    if not row_store:
        raise dash.exceptions.PreventUpdate
    external = str(row_store.get("external") or "")
    loading = html.Span(
        [
            html.I(className="fas fa-spinner fa-spin me-2"),
            "Loading the column values (source, preprocessing, standardization)…",
        ],
        style={"color": COL_NODE, "fontSize": "13px"},
    )
    return (
        _SHOWN,
        _title(external),
        loading,
        [],
        "",
        _HIDDEN,
        "",
        {
            "identification": row_store.get("identification"),
            "external": external,
            "filepath": filepath or "",
            "project_path": project_path or "",
            "n_clicks": row_store.get("ts"),  # re-opens even for the same row
        },
    )


@app.callback(
    Output("mg-ext-modal", "style"),
    Output("mg-ext-title", "children"),
    Output("mg-ext-msg", "children"),
    Output("mg-ext-tbl-input", "data"),
    Input("mg-ext-store-run", "data"),
    prevent_initial_call=True,
)
def load_extraction_values(run_context):
    """Step 1: load the column's texts via the shared loader and cache them."""
    if not run_context:
        raise dash.exceptions.PreventUpdate
    external = str(run_context.get("external") or "")
    try:
        from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
            frequency_report,
        )

        loaded = load_column_values(run_context, log_prefix="[extraction]")
        VALUES_CACHE.put(run_cache_key(run_context), loaded.values)
        records = [
            {"value": value, "count": count, "share": f"{share:.2%}"}
            for value, count, share in frequency_report(loaded.values)
        ]
        note = (
            f"{len(records)} distinct text(s) over {len(loaded.values)} row(s)."
            " Continue with step 2."
            if loaded.values
            else f"No non-null values for '{loaded.column}'."
        )
        return (
            _SHOWN,
            _title(external, loaded.column),
            html.Span(
                f"Source '{loaded.source_name}' → '{loaded.column}' · {note}",
                style={"color": TITLE_COLOR, "fontSize": "13px"},
            ),
            records,
        )
    except ColumnValuesError as exc:
        return _SHOWN, _title(external), err(exc), []
    except Exception as exc:
        print(f"[extraction] FAILED:\n{traceback.format_exc()}")
        return _SHOWN, _title(external), err(exc), []


@app.callback(
    Output("mg-ext-modal", "style", allow_duplicate=True),
    Input("mg-ext-btn-close", "n_clicks"),
    prevent_initial_call=True,
)
def close_extraction(n_clicks):
    """Hide the modal; the row store survives."""
    return _HIDDEN


def _extraction_llm_client():
    """Return the LLM client for one rule-suggestion call.

    Same lazy-import seam as ``column_callbacks._gold_labeller_client``:
    keeps the LLM client package out of module import time and the
    injection in this callback layer (``value_extraction`` never imports
    an LLM client, mirroring ADR 0014 Decision 10 for grouping).

    Returns:
        Any client with ``complete(messages, **kwargs) -> str``, or None
        when the environment has no api key configured.
    """
    from ofact.cross_cutting.llm.client import get_llm_client

    return get_llm_client()


@app.callback(
    Output("mg-ext-in-name", "value", allow_duplicate=True),
    Output("mg-ext-in-pattern", "value", allow_duplicate=True),
    Output("mg-ext-dd-type", "value", allow_duplicate=True),
    Output("mg-ext-in-unit", "value", allow_duplicate=True),
    Output("mg-ext-msg-suggest", "children"),
    Input("mg-ext-btn-suggest", "n_clicks"),
    State("mg-ext-in-suggest-desc", "value"),
    State("mg-ext-store-run", "data"),
    prevent_initial_call=True,
)
def suggest_extraction_rule_llm(n_clicks, description, run):
    """Step 2: draft name/pattern/type/unit from a description via LLM.

    Exploratory suggestion only — fills the fields, nothing else. The
    user still has to press "Test rule" to see whether it actually
    matches the column's values; a repeat click can give a different
    pattern, unlike the fixed ``RULE_TEMPLATES``.

    Args:
        n_clicks: Button clicks.
        description: What to extract, in the user's own words.
        run: Armed run context (``mg-ext-store-run`` data), used to find
            the cached input values from step 1.

    Returns:
        name/pattern/type/unit for the step-2 fields (``dash.no_update``
        on failure) and a status line.
    """
    no_fields = (dash.no_update,) * 4
    if not n_clicks:
        raise dash.exceptions.PreventUpdate
    if not description or not description.strip():
        return *no_fields, html.Span(
            "⚠️  Describe the feature first (e.g. “the diameter in mm”).",
            className="mg-warn",
        )
    if not run:
        return *no_fields, html.Span(
            "⚠️  No run armed — reopen the modal.", className="mg-warn"
        )
    values = VALUES_CACHE.get(run_cache_key(run))
    if not values:
        return *no_fields, html.Span(
            "⚠️  No values cached — wait for step 1 or reopen the modal.",
            className="mg-warn",
        )
    try:
        client = _extraction_llm_client()
        suggestion = suggest_extraction_rule(description, values, client)
        return (
            suggestion["name"],
            suggestion["pattern"],
            suggestion["type"],
            suggestion.get("unit", ""),
            ok(
                "LLM suggestion filled in below — adjust if needed, then"
                ' press "Test rule" to verify it against the column\'s'
                " values."
            ),
        )
    except ValueError as exc:
        return *no_fields, html.Span(f"⚠️  {exc}", className="mg-warn")
    except Exception as exc:
        print(f"[extraction] suggest FAILED:\n{traceback.format_exc()}")
        return *no_fields, err(exc)


@app.callback(
    Output("mg-ext-in-name", "value", allow_duplicate=True),
    Output("mg-ext-in-pattern", "value", allow_duplicate=True),
    Output("mg-ext-dd-type", "value", allow_duplicate=True),
    Output("mg-ext-in-unit", "value", allow_duplicate=True),
    Output("mg-ext-dd-occurrence", "value"),
    Input("mg-ext-dd-template", "value"),
    prevent_initial_call=True,
)
def apply_extraction_template(template_key):
    """Fill the rule inputs from the chosen template; clearing keeps them."""
    template = RULE_TEMPLATES.get(template_key)
    if template is None:
        raise dash.exceptions.PreventUpdate
    return (
        template["name"],
        template["pattern"],
        template["type"],
        template.get("unit", ""),
        template.get("occurrence", "first"),
    )


@app.callback(
    Output("mg-ext-msg-test", "children"),
    Output("mg-ext-output-wrap", "style"),
    Output("mg-ext-tbl-output", "data"),
    Output("mg-ext-yml", "children"),
    Input("mg-ext-btn-test", "n_clicks"),
    State("mg-ext-in-name", "value"),
    State("mg-ext-in-pattern", "value"),
    State("mg-ext-dd-type", "value"),
    State("mg-ext-dd-occurrence", "value"),
    State("mg-ext-in-unit", "value"),
    State("mg-ext-in-default", "value"),
    State("mg-ext-chk-options", "value"),
    State("mg-ext-store-run", "data"),
    prevent_initial_call=True,
)
def test_extraction_rule(
    n_clicks, name, pattern, value_type, occurrence, unit, default, options, run
):
    """Step 3: apply the rule to the cached texts and list the result."""
    if not n_clicks or not run:
        raise dash.exceptions.PreventUpdate
    values = VALUES_CACHE.get(run_cache_key(run))
    if not values:
        return (
            html.Span(
                "⚠️  No values cached — wait for step 1 or reopen the modal.",
                className="mg-warn",
            ),
            _HIDDEN,
            [],
            "",
        )
    try:
        config = build_extraction_config(
            {
                "name": name,
                "pattern": pattern,
                "type": value_type,
                "occurrence": occurrence,
                "unit": unit,
                "default": default,
                "options": options,
            }
        )
        rows, stats = extraction_rows(values, config)
        return ok(stats_line(config, stats)), _SHOWN, rows, rule_yml(config)
    except ExtractionInputError as exc:
        return html.Span(f"⚠️  {exc}", className="mg-warn"), _HIDDEN, [], ""
    except Exception as exc:
        print(f"[extraction] FAILED:\n{traceback.format_exc()}")
        return err(exc), _HIDDEN, [], ""


@app.callback(
    Output("mg-tbl-col", "data", allow_duplicate=True),
    Output("mg-ext-msg-add", "children"),
    Input("mg-ext-btn-add", "n_clicks"),
    State("mg-ext-in-name", "value"),
    State("mg-ext-in-pattern", "value"),
    State("mg-ext-dd-type", "value"),
    State("mg-ext-dd-occurrence", "value"),
    State("mg-ext-in-unit", "value"),
    State("mg-ext-in-default", "value"),
    State("mg-ext-chk-options", "value"),
    State("mg-ext-store-run", "data"),
    State("mg-tbl-col", "data"),
    prevent_initial_call=True,
)
def write_extraction_to_row(
    n_clicks, name, pattern, value_type, occurrence, unit, default, options, run, rows
):
    """Write the rule into the row the dialog was opened on (unsaved).

    Class, attribute and the other mapping fields stay as the row has them;
    only the row's EXTRACT_VALUE token is replaced (``replace_extraction_token``).
    """
    if not n_clicks or not run:
        raise dash.exceptions.PreventUpdate
    rows = list(rows or [])
    ident = ident_key(run.get("identification"))
    index = next(
        (
            i
            for i, row in enumerate(rows)
            if ident_key(row.get("identification")) == ident
        ),
        None,
    )
    if index is None:
        return dash.no_update, html.Span(
            "⚠️  The mapping row is no longer in the table.", className="mg-warn"
        )
    try:
        config = build_extraction_config(
            {
                "name": name,
                "pattern": pattern,
                "type": value_type,
                "occurrence": occurrence,
                "unit": unit,
                "default": default,
                "options": options,
            }
        )
    except ExtractionInputError as exc:
        return dash.no_update, html.Span(f"⚠️  {exc}", className="mg-warn")
    tokens = replace_extraction_token(handling_tokens(rows[index]), config)
    cell = format_handling(tokens)
    if parse_handling(cell) != tokens:
        return dash.no_update, html.Span(
            "⚠️  The column table cannot hold this parameterized token — copy the"
            " rule from “Show as yml” into the configuration instead.",
            className="mg-warn",
        )
    rows[index] = with_handling(rows[index], tokens)
    return rows, ok(
        f"Rule {config.name} written into row {ident}. Close the dialog and"
        " press “Save” below the column table to store it in the yml."
    )
