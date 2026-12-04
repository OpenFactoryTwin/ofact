# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Value extraction review modal: read one feature out of a free-text column.

Three steps, like the value grouping modal: 1 input values (the column's
free texts), 2 rule (guide, template, pattern and type), 3 output (what the
rule extracts from every text, misses first) and "Write to mapping row", which
puts the tested rule into the row's special_handling; only "Save" writes it
to the yml.
Callbacks live in ``extraction_callbacks``.

The modal opens from the special-handling editor (EXTRACT_VALUE + "Update"
on a saved row, ``column_callbacks.update_handling``).

Usage example: ``col_mapping_panel`` places ``*extraction_modal()`` at the end
of the panel.
"""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dash_table, dcc, html

from ofact.env.data_integration.preprocessing.preprocessing.value_extraction import (
    RULE_TEMPLATES,
)
from styles import (
    COL_NODE,
    DD_STYLE,
    MODAL_BACKDROP,
    TITLE_COLOR,
)
from ..review_layout import (
    label_with_details,
    CODE_BLOCK,
    MODAL_DIALOG_WIDE,
    SECTION_RULE,
    STEP_BOX,
    info,
    param,
    step_header,
    sub_heading,
    table_style,
)


_RULE_GUIDE = """
**When is a rule the right tool?** When the feature is always *written the same
way*: `M176x4`, `ø190`, `200 x 100 x 5 mm`, `20°`, `[WKZ]`. If the meaning
depends on context ("20°" of the seal, not of the part), a rule can only cover
the cases where the context words are next to it, e.g. `Dichtung (\\d+)\\s*°`.

**How the rule works**

- Line breaks become spaces first — `Dichtung` ↵ `20°` matches `Dichtung 20°`.
- The part in **round brackets** `( )` is what gets extracted; without
  brackets the whole match is. Use `(?:...)` for brackets that should not
  extract.
- `\\d+` = digits, `(?:[.,]\\d+)?` = optional decimals, `\\s*` = optional
  spaces, `[øØ]` = one of these characters, `\\b` = word start.
- Upper/lower case is ignored by default.

**Workflow:** pick a template, press *Test rule*, look at the misses at the top
of step 3, adjust the pattern, test again.
"""


def _step_input() -> html.Div:
    """Step 1: the column's free texts with their frequency."""
    return html.Div(
        style=STEP_BOX,
        children=[
            step_header(
                "1",
                "Input values",
                "All distinct texts of the column with their frequency.",
            ),
            dash_table.DataTable(
                id="mg-ext-tbl-input",
                columns=[
                    {"name": "Text", "id": "value"},
                    {"name": "Count", "id": "count"},
                    {"name": "Share", "id": "share"},
                ],
                page_size=8,
                sort_action="none",
                filter_action="native",
                editable=False,
                style_table={"maxHeight": "260px", "overflowY": "auto"},
                **_pre_line(table_style()),
            ),
        ],
    )


def _step_rule() -> html.Div:
    """Step 2: guide, template, rule parameters and the test button."""
    return html.Div(
        style=STEP_BOX,
        children=[
            step_header(
                "2",
                "Rule",
                "Start from a template, adapt the pattern, then test it."
                " Nothing is computed until you press “Test rule”.",
            ),
            info(_RULE_GUIDE, markdown=True),
            sub_heading("Choose a rule"),
            param(
                "template",
                dcc.Dropdown(
                    id="mg-ext-dd-template",
                    options=[
                        {"label": template["label"], "value": key}
                        for key, template in RULE_TEMPLATES.items()
                    ],
                    value=None,
                    placeholder="Choose a template (or write your own rule)…",
                    clearable=True,
                    style={**DD_STYLE, "width": "360px"},
                ),
                "Fills name, pattern, type and unit; adapt them afterwards.",
            ),
            param(
                "describe the feature (LLM suggestion)",
                html.Div(
                    [
                        html.Div(
                            style={
                                "display": "flex",
                                "gap": "8px",
                                "flexWrap": "wrap",
                                "alignItems": "flex-start",
                            },
                            children=[
                                dcc.Input(
                                    id="mg-ext-in-suggest-desc",
                                    type="text",
                                    placeholder="e.g. the diameter in mm",
                                    debounce=True,
                                    style={"flex": "1", "minWidth": "220px"},
                                ),
                                dbc.Button(
                                    [
                                        html.I(className="fas fa-magic me-1"),
                                        "Suggest rule",
                                    ],
                                    id="mg-ext-btn-suggest",
                                    n_clicks=0,
                                    color="info",
                                    outline=True,
                                    size="sm",
                                ),
                            ],
                        ),
                        info(
                            "Sends this description and a sample of the"
                            " cached input values (step 1) to the LLM; fills"
                            " name/pattern/type/unit below — still needs"
                            " “Test rule” to verify, exploratory and not"
                            " reproducible like a template."
                        ),
                    ]
                ),
                "",
            ),
            html.Div(
                id="mg-ext-msg-suggest",
                className="mg-status-msg",
                style={"marginBottom": "6px"},
            ),
            sub_heading("Extraction parameters"),
            param(
                "name",
                dcc.Input(
                    id="mg-ext-in-name",
                    type="text",
                    placeholder="e.g. diameter_mm",
                    style={"width": "260px"},
                ),
                "Name of the feature (used in logs and in the yml).",
            ),
            param(
                "pattern",
                dcc.Input(
                    id="mg-ext-in-pattern",
                    type="text",
                    placeholder=r"e.g. [øØ]\s*(\d+(?:[.,]\d+)?)",
                    debounce=True,
                    style={"width": "100%", "fontFamily": "monospace"},
                ),
                "Regular expression; the part in ( ) is extracted.",
            ),
            html.Div(
                style={"display": "flex", "gap": "16px", "flexWrap": "wrap"},
                children=[
                    param(
                        "type",
                        dcc.Dropdown(
                            id="mg-ext-dd-type",
                            options=[
                                {"label": "number (float)", "value": "float"},
                                {"label": "integer (int)", "value": "int"},
                                {"label": "text (str)", "value": "str"},
                                {"label": "present yes/no (bool)", "value": "bool"},
                            ],
                            value="float",
                            clearable=False,
                            style={**DD_STYLE, "width": "190px"},
                        ),
                        "Numbers accept a decimal comma.",
                    ),
                    param(
                        "occurrence",
                        dcc.Dropdown(
                            id="mg-ext-dd-occurrence",
                            options=[
                                {"label": "first", "value": "first"},
                                {"label": "last", "value": "last"},
                                {"label": "min (numbers)", "value": "min"},
                                {"label": "max (numbers)", "value": "max"},
                            ],
                            value="first",
                            clearable=False,
                            style={**DD_STYLE, "width": "160px"},
                        ),
                        "Which hit counts if there are several.",
                    ),
                    param(
                        "unit",
                        dcc.Input(
                            id="mg-ext-in-unit",
                            type="text",
                            placeholder="e.g. mm",
                            style={"width": "90px"},
                        ),
                        "Documentation only.",
                    ),
                    param(
                        "default",
                        dcc.Input(
                            id="mg-ext-in-default",
                            type="text",
                            placeholder="empty",
                            style={"width": "90px"},
                        ),
                        "Value when nothing is found.",
                    ),
                ],
            ),
            sub_heading("Options"),
            param(
                "options",
                dcc.Checklist(
                    id="mg-ext-chk-options",
                    options=[
                        {"label": " ignore upper/lower case", "value": "ignore_case"},
                        {
                            "label": " join line breaks before matching",
                            "value": "normalize_whitespace",
                        },
                    ],
                    value=["ignore_case", "normalize_whitespace"],
                ),
                "Both on is the usual choice.",
            ),
            dbc.Button(
                [html.I(className="fas fa-play me-2"), "Test rule"],
                id="mg-ext-btn-test",
                n_clicks=0,
                color="primary",
                size="sm",
                style={"marginTop": "4px"},
            ),
        ],
    )


def _step_output() -> html.Div:
    """Step 3: what the rule extracts from every text, misses first."""
    return html.Div(
        style=STEP_BOX,
        children=[
            step_header(
                "3",
                "Extracted values (output)",
                "Texts without a hit are listed first — adjust the rule in"
                " step 2 and test again until the misses are the right ones.",
            ),
            dcc.Loading(
                type="dot",
                color=COL_NODE,
                children=html.Div(
                    id="mg-ext-msg-test",
                    className="mg-status-msg",
                    style={"marginBottom": "6px"},
                ),
            ),
            html.Div(
                id="mg-ext-output-wrap",
                style={"display": "none"},
                children=[
                    dash_table.DataTable(
                        id="mg-ext-tbl-output",
                        columns=[
                            {"name": "Hit", "id": "hit"},
                            {"name": "Extracted", "id": "extracted"},
                            {"name": "Count", "id": "count"},
                            {"name": "Text", "id": "value"},
                        ],
                        page_size=10,
                        sort_action="native",
                        filter_action="native",
                        editable=False,
                        style_table={"maxHeight": "320px", "overflowY": "auto"},
                        **_pre_line(table_style()),
                    ),
                    _add_to_mapping(),
                ],
            ),
        ],
    )


def _add_to_mapping() -> html.Div:
    """Write the tested rule into the mapping row the dialog was opened on."""
    return html.Div(
        style=SECTION_RULE,
        children=[
            label_with_details(
                [html.I(className="fas fa-plus-circle me-2"), "Use this rule"],
                "Writes the rule as EXTRACT_VALUE token into the special_handling"
                " of this mapping row (an earlier EXTRACT_VALUE of the row is"
                " replaced, other tokens stay). Nothing is saved until you"
                " press “Save” below the column table.",
                style={"fontSize": "13px", "fontWeight": "bold", "color": TITLE_COLOR},
            ),
            dbc.Button(
                [html.I(className="fas fa-pen me-2"), "Write to mapping row"],
                id="mg-ext-btn-add",
                n_clicks=0,
                color="success",
                size="sm",
            ),
            html.Div(
                id="mg-ext-msg-add",
                className="mg-status-msg",
                style={"marginTop": "6px"},
            ),
            html.Details(
                style={"marginTop": "6px"},
                children=[
                    html.Summary(
                        "Show as yml",
                        style={"cursor": "pointer", "fontSize": "12px"},
                    ),
                    html.Pre(id="mg-ext-yml", style=CODE_BLOCK),
                ],
            ),
        ],
    )


def _pre_line(style: dict) -> dict:
    """Keep the line breaks of free texts visible in table cells."""
    return {**style, "style_cell": {**style["style_cell"], "whiteSpace": "pre-line"}}


def extraction_modal() -> list:
    """The modal and its stores (placed at the end of the column panel)."""
    return [
        html.Div(
            id="mg-ext-modal",
            style={"display": "none"},
            children=html.Div(
                style=MODAL_BACKDROP,
                children=html.Div(
                    style=MODAL_DIALOG_WIDE,
                    children=[
                        html.Label(
                            [
                                html.I(className="fas fa-search me-2"),
                                html.Span(id="mg-ext-title"),
                            ],
                            className="mg-label",
                            style={
                                "fontSize": "14px",
                                "fontWeight": "bold",
                                "color": COL_NODE,
                            },
                        ),
                        html.Div(
                            id="mg-ext-msg",
                            className="mg-status-msg",
                            style={"marginBottom": "10px"},
                        ),
                        _step_input(),
                        _step_rule(),
                        _step_output(),
                        html.Hr(style={"margin": "14px 0 10px"}),
                        html.Div(
                            style={
                                "display": "flex",
                                "justifyContent": "flex-end",
                            },
                            children=[
                                dbc.Button(
                                    [html.I(className="fas fa-times me-2"), "Close"],
                                    id="mg-ext-btn-close",
                                    n_clicks=0,
                                    color="secondary",
                                    size="sm",
                                ),
                            ],
                        ),
                    ],
                ),
            ),
        ),
        dcc.Store(id="mg-ext-store-row", storage_type="session"),
        dcc.Store(id="mg-ext-store-run", storage_type="session"),
    ]
