# This file was developed with AI assistance.
"""Column Mapping panel."""

from __future__ import annotations

import pandas as pd
import dash_bootstrap_components as dbc
from dash import dash_table, dcc, html

from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    get_special_handling_options,
)
from ofact.env.data_integration.config import (
    EVENT_LOG_ATTRIBUTES,
    EVENT_LOG_CLASSES,
)
from styles import ANTHRACITE, DD_STYLE, WHITE
from ..components import dd, labeled, src_options_from_df
from ..tables import grouped_table
from .extraction_modal import extraction_action, extraction_modal


def _param(label, component, hint: str) -> html.Div:
    """One labelled parameter input with a one-line explanation.

    Args:
        label: Parameter name shown above the input (a string, or e.g.
            ``_label_with_action()`` for a label with a button).
        component: The Dash input component.
        hint: One-line explanation shown below the input; pass "" and
            put a longer explanation behind ``_info()`` inside
            ``component`` instead of cluttering every field with one.

    Returns:
        A Div holding label, input and (if given) hint.
    """
    children = [
        html.Label(
            label,
            className="mg-label",
            style={
                "fontSize": "12px",
                "fontWeight": "bold",
                "marginBottom": "2px",
            },
        ),
        component,
    ]
    if hint:
        children.append(html.Div(hint, style={"fontSize": "11px", "color": "#7f8c8d"}))
    return html.Div(style={"marginBottom": "8px"}, children=children)


def _label_with_action(
    label: str,
    button_id: str,
    icon: str = "fas fa-tags",
    text: str = "Use gold labels",
) -> html.Span:
    """Parameter label with a small action button right next to it.

    Args:
        label: Parameter name.
        button_id: Id of the button.
        icon: Font Awesome class for the button icon.
        text: Button text (defaults to the gold-labels action).

    Returns:
        A Span holding label text and button on one line.
    """
    return html.Span(
        [
            label,
            dbc.Button(
                [html.I(className=f"{icon} me-1"), text],
                id=button_id,
                n_clicks=0,
                color="info",
                outline=True,
                size="sm",
                style={
                    "marginLeft": "8px",
                    "padding": "0 6px",
                    "fontSize": "11px",
                },
            ),
        ],
        style={"display": "inline-flex", "alignItems": "center"},
    )


_STEP_BOX = {
    "border": "1px solid #dfe6e9",
    "borderRadius": "8px",
    "padding": "12px 14px",
    "marginTop": "12px",
}


def _step_header(
    number: str, title: str, hint: str, badge_color: str = "#2980b9"
) -> html.Div:
    """Numbered workflow step title with a one-line explanation.

    Args:
        number: Step number shown in the badge ("1", "2", "3"; "0.1" for a
            one-time pre-step done before the numbered workflow).
        title: Step title.
        hint: One line on what to do in this step; move anything longer
            into ``_info()`` right after this header instead.
        badge_color: Badge background; a muted color (see ``PRESTEP_COLOR``)
            marks a pre-step as distinct from the main 1-2-3 flow.

    Returns:
        A Div holding badge, title and hint.
    """
    return html.Div(
        style={
            "marginBottom": "10px",
            "paddingBottom": "6px",
            "borderBottom": f"2px solid {badge_color}",
        },
        children=[
            html.Span(
                number,
                style={
                    "display": "inline-block",
                    "minWidth": "30px",
                    "padding": "2px 8px",
                    "marginRight": "10px",
                    "borderRadius": "14px",
                    "backgroundColor": badge_color,
                    "color": WHITE,
                    "fontSize": "13px",
                    "fontWeight": "bold",
                    "textAlign": "center",
                },
            ),
            html.Span(
                title,
                style={
                    "fontSize": "16px",
                    "fontWeight": "bold",
                    "color": "#1a2733",
                },
            ),
            html.Div(
                hint,
                style={
                    "fontSize": "11px",
                    "color": "#7f8c8d",
                    "marginTop": "3px",
                },
            ),
        ],
    )


PRESTEP_COLOR = "#7f8c8d"


def _sub_heading(text: str) -> html.Div:
    """Bold sub-heading grouping related fields inside one step.

    Deliberately heavier than the field labels and buttons around it
    (dark color, left accent bar) — a sub-heading has to win the eye
    over a colored button next to it, not lose to it.
    """
    return html.Div(
        text,
        style={
            "fontSize": "13px",
            "fontWeight": "bold",
            "color": "#1a2733",
            "textTransform": "uppercase",
            "letterSpacing": "0.03em",
            "marginTop": "14px",
            "marginBottom": "8px",
            "paddingTop": "4px",
            "paddingLeft": "8px",
            "borderLeft": "4px solid #2980b9",
        },
    )


def _info(text: str, markdown: bool = False) -> html.Details:
    """Collapsible "ⓘ Details" note, closed by default.

    For an explanation that is correct to have, but too long to show
    unconditionally next to every field — expand on demand instead of
    cluttering the step.

    Args:
        text: The explanation.
        markdown: Render ``text`` as Markdown instead of plain text.

    Returns:
        A Details element; closed until the person clicks "Details".
    """
    return html.Details(
        style={"marginTop": "2px", "marginBottom": "6px"},
        children=[
            html.Summary(
                [html.I(className="fas fa-info-circle me-1"), "Details"],
                style={
                    "cursor": "pointer",
                    "fontSize": "11px",
                    "color": "#2980b9",
                    "display": "inline-block",
                },
            ),
            (
                dcc.Markdown(text, style={"fontSize": "11px", "color": "#2c3e50"})
                if markdown
                else html.Div(text, style={"fontSize": "11px", "color": "#2c3e50"})
            ),
        ],
    )


def _table_style() -> dict:
    """Shared DataTable styling of the workflow tables."""
    return {
        "style_cell": {
            "textAlign": "left",
            "padding": "3px 8px",
            "fontSize": "12px",
            "whiteSpace": "normal",
        },
        "style_header": {
            "backgroundColor": ANTHRACITE,
            "color": WHITE,
            "fontWeight": "bold",
            "fontSize": "12px",
        },
    }


def _step_input() -> html.Div:
    """Step 1: the original values of the column (read-only)."""
    return html.Div(
        style=_STEP_BOX,
        children=[
            _step_header(
                "1",
                "Input values",
                "All distinct values of the column with their frequency.",
            ),
            dash_table.DataTable(
                id="mg-tbl-grouping-freq",
                columns=[
                    {"name": "Value", "id": "value"},
                    {"name": "Count", "id": "count"},
                    {"name": "Share", "id": "share"},
                ],
                page_size=10,
                sort_action="none",
                filter_action="none",
                editable=False,
                style_table={"maxHeight": "240px", "overflowY": "auto"},
                **_table_style(),
            ),
        ],
    )


_METHOD_GUIDE = """
**Quick decision**

1. Are the target categories known?
   - **No** → only spelling variants (case, typos, punctuation)? **difflib**.
     Otherwise (synonyms, paraphrases) → **embedding**.
   - **Yes** → do the values contain clear keywords for each category?
     **taxonomy**. Otherwise → **LLM**.

| Method | Choose when | Avoid when | Needs |
|---|---|---|---|
| **Lexical (difflib)** | Same terms written differently: case, spaces, punctuation, small typos | Synonyms or paraphrases ('Fräsen' vs. 'Milling') | Nothing |
| **Semantic (embedding)** | Free text with paraphrases; categories not known yet — explore what belongs together | You need fixed, explainable target categories | `[embeddings]` extra; first run loads the model |
| **Rule-based (taxonomy)** | Categories known and recognisable by word stems (e.g. 'dreh' in 'Plandrehen') | Meaning is not visible in the words | Rules: category → stems |
| **LLM classification** | Categories known, but neither keywords nor similarity capture the meaning | No api key; very many values (cost, time) | Category list + api key |

Tip: start cheap (difflib → taxonomy) and move to embedding or LLM only if
the result in step 3 is not good enough.
"""


def _method_guide() -> html.Details:
    """Collapsible guide: which method fits which column (closed by default)."""
    return html.Details(
        open=False,
        style={"marginBottom": "10px"},
        children=[
            html.Summary(
                [html.I(className="fas fa-compass me-2"), "Which method should I use?"],
                style={
                    "cursor": "pointer",
                    "fontSize": "12px",
                    "fontWeight": "bold",
                    "color": "#2980b9",
                },
            ),
            dcc.Markdown(
                _METHOD_GUIDE,
                style={"fontSize": "12px", "color": "#2c3e50", "marginTop": "6px"},
            ),
        ],
    )


def _step_method() -> html.Div:
    """Step 2: choose the method, read when it fits, set its parameters.

    Only the chosen method's parameters are shown; nothing is computed until
    "Run grouping" is pressed.
    """
    return html.Div(
        style=_STEP_BOX,
        children=[
            _step_header(
                "2",
                "Method and parameters",
                "Pick the method that fits the column, then set its parameters."
                " Nothing is computed until you press “Run grouping”.",
            ),
            _sub_heading("Method"),
            _method_guide(),
            dcc.Dropdown(
                id="mg-dd-grouping-method",
                options=[
                    {"label": "Lexical (difflib)", "value": "difflib"},
                    {"label": "Semantic (embedding)", "value": "embedding"},
                    {"label": "Rule-based (taxonomy)", "value": "taxonomy"},
                    {"label": "LLM classification", "value": "llm"},
                ],
                value=None,
                placeholder="Choose a method…",
                clearable=True,
                style={**DD_STYLE, "width": "260px"},
            ),
            dcc.Markdown(
                id="mg-grouping-method-help",
                style={
                    "fontSize": "12px",
                    "marginTop": "6px",
                    "marginBottom": "8px",
                    "color": "#2c3e50",
                },
            ),
            _sub_heading("Parameters"),
            html.Div(
                id="mg-params-none",
                children="Choose a method to see its parameters.",
                style={"fontSize": "12px", "color": "#7f8c8d"},
            ),
            # ── difflib ──
            html.Div(
                id="mg-params-difflib",
                style={"display": "none"},
                children=[
                    _param(
                        "similarity_threshold",
                        dcc.Input(
                            id="mg-in-difflib-threshold",
                            type="number",
                            min=0,
                            max=1,
                            step=0.05,
                            value=0.85,
                        ),
                        "Minimum string similarity (0–1). Higher = stricter,"
                        " fewer merges.",
                    ),
                    _param(
                        "strip_parenthetical_suffix",
                        dcc.Checklist(
                            id="mg-chk-difflib-paren",
                            options=[
                                {"label": " ignore trailing '(...)'", "value": "on"}
                            ],
                            value=[],
                        ),
                        "Compare 'Drehen (CNC)' and 'Drehen' as equal.",
                    ),
                ],
            ),
            # ── embedding ──
            html.Div(
                id="mg-params-embedding",
                style={"display": "none"},
                children=[
                    _param(
                        "similarity_threshold",
                        dcc.Input(
                            id="mg-in-embedding-threshold",
                            type="number",
                            min=0,
                            max=1,
                            step=0.05,
                            value=0.75,
                        ),
                        "Minimum cosine similarity (0–1). Higher = stricter,"
                        " more and smaller groups.",
                    ),
                    _param(
                        "linkage",
                        dcc.Dropdown(
                            id="mg-dd-embedding-linkage",
                            options=[
                                {"label": "leader", "value": "leader"},
                                {"label": "single", "value": "single"},
                            ],
                            value="leader",
                            clearable=False,
                            style={**DD_STYLE, "width": "160px"},
                        ),
                        "leader: values must be similar to the group's most"
                        " frequent value (no chaining). single: transitive —"
                        " A~B and B~C merge A and C.",
                    ),
                    _param(
                        "fold_similarity_threshold",
                        dcc.Input(
                            id="mg-in-embedding-fold",
                            type="number",
                            min=0,
                            max=1,
                            step=0.05,
                            value=0.85,
                        ),
                        "difflib pre-fold of spelling variants before embedding"
                        " (saves time).",
                    ),
                    _param(
                        "embed_normalized",
                        dcc.Checklist(
                            id="mg-chk-embedding-normalized",
                            options=[
                                {"label": " embed normalized text", "value": "on"}
                            ],
                            value=[],
                        ),
                        "Embed lower-cased, punctuation-free text instead of the"
                        " originals.",
                    ),
                ],
            ),
            # ── gold sample setup (taxonomy, llm) ──
            html.Div(
                id="mg-grouping-gold-section",
                style={
                    "display": "none",
                    "marginTop": "4px",
                    "borderBottom": "1px dashed #dfe6e9",
                    "paddingBottom": "10px",
                    "marginBottom": "10px",
                },
                children=[
                    _step_header(
                        "0.1",
                        "Gold sample setup",
                        "One-time per column: fills the categories below and"
                        " enables the gold evaluation in step 3, for any"
                        " method.",
                        badge_color=PRESTEP_COLOR,
                    ),
                    _info(
                        "Reference labels for this column: a sample is drawn"
                        " from the input values, labelled by two independent"
                        " LLM passes, agreeing pairs are pre-filled, and"
                        " everything left over is adjudicated by you below."
                    ),
                    html.Div(
                        id="mg-gold-msg",
                        className="mg-status-msg",
                        style={"marginBottom": "6px"},
                    ),
                    html.Div(
                        [
                            dbc.Button(
                                [
                                    html.I(className="fas fa-robot me-2"),
                                    "Annotation A (LLM)",
                                ],
                                id="mg-btn-gold-pass-a",
                                n_clicks=0,
                                color="primary",
                                outline=True,
                                size="sm",
                                disabled=True,
                            ),
                            dbc.Button(
                                [
                                    html.I(className="fas fa-robot me-2"),
                                    "Annotation B (LLM)",
                                ],
                                id="mg-btn-gold-pass-b",
                                n_clicks=0,
                                color="primary",
                                outline=True,
                                size="sm",
                                disabled=True,
                            ),
                            dbc.Button(
                                [
                                    html.I(className="fas fa-check-double me-2"),
                                    "Apply agreed",
                                ],
                                id="mg-btn-gold-fill",
                                n_clicks=0,
                                color="secondary",
                                size="sm",
                            ),
                            dbc.Button(
                                [
                                    html.I(className="fas fa-save me-2"),
                                    "Save",
                                ],
                                id="mg-btn-gold-save",
                                n_clicks=0,
                                color="success",
                                size="sm",
                            ),
                        ],
                        style={
                            "display": "flex",
                            "flexWrap": "wrap",
                            "gap": "8px",
                            "marginBottom": "6px",
                        },
                    ),
                    html.Div(
                        id="mg-gold-stats",
                        style={
                            "fontSize": "12px",
                            "color": "#2c3e50",
                            "marginBottom": "6px",
                        },
                    ),
                    dash_table.DataTable(
                        id="mg-tbl-gold-entries",
                        columns=[
                            {
                                "name": "Value",
                                "id": "value",
                                "editable": False,
                            },
                            {
                                "name": "Label A",
                                "id": "label_a",
                                "editable": False,
                            },
                            {
                                "name": "Label B",
                                "id": "label_b",
                                "editable": False,
                            },
                            {
                                "name": "Final label",
                                "id": "label",
                                "editable": True,
                            },
                        ],
                        page_size=10,
                        sort_action="none",
                        filter_action="none",
                        editable=True,
                        style_table={
                            "maxHeight": "240px",
                            "overflowY": "auto",
                        },
                        style_cell={
                            "textAlign": "left",
                            "padding": "3px 8px",
                            "fontSize": "12px",
                            "whiteSpace": "normal",
                        },
                        style_header={
                            "backgroundColor": ANTHRACITE,
                            "color": WHITE,
                            "fontWeight": "bold",
                            "fontSize": "12px",
                        },
                    ),
                    _info(
                        "Only entries without a final label stay listed; both"
                        ' passes must run before "Apply agreed" can pre-fill'
                        " the agreeing pairs. Writes are confined to the"
                        " gold-sample yml — the mapping configuration stays"
                        " read-only (ADR 0014)."
                    ),
                ],
            ),
            # ── taxonomy ──
            html.Div(
                id="mg-params-taxonomy",
                style={"display": "none"},
                children=[
                    _sub_heading("Categories"),
                    _param(
                        _label_with_action(
                            "rules (YAML: category -> stems)",
                            "mg-btn-gold-to-rules",
                        ),
                        dcc.Textarea(
                            id="mg-txt-taxonomy-rules",
                            placeholder=(
                                "Turning: [dreh]\nMilling: [fräs]\nInspection: [prüf]"
                            ),
                            style={
                                "width": "100%",
                                "height": "90px",
                                "fontSize": "12px",
                            },
                        ),
                        "A stem matches inside a word ('dreh' hits 'Plandrehen')."
                        " First listed category wins; unmatched values stay as"
                        " they are.",
                    ),
                ],
            ),
            # ── llm ──
            html.Div(
                id="mg-params-llm",
                style={"display": "none"},
                children=[
                    _sub_heading("Categories"),
                    _param(
                        _label_with_action(
                            "categories (one per line)",
                            "mg-btn-gold-to-categories",
                        ),
                        html.Div(
                            [
                                dcc.Textarea(
                                    id="mg-txt-llm-categories",
                                    placeholder="Turning\nMilling\nInspection",
                                    style={
                                        "width": "100%",
                                        "height": "90px",
                                        "fontSize": "12px",
                                    },
                                ),
                                _info(
                                    "Target categories the LLM assigns each value to."
                                ),
                            ]
                        ),
                        "",
                    ),
                    _param(
                        "allow_new_categories",
                        html.Div(
                            [
                                dcc.Checklist(
                                    id="mg-chk-llm-new",
                                    options=[
                                        {
                                            "label": " let the LLM invent categories",
                                            "value": "on",
                                        }
                                    ],
                                    value=[],
                                ),
                                _info(
                                    "Exploration only. Off: answers outside"
                                    " the list go to other_label."
                                ),
                            ]
                        ),
                        "",
                    ),
                ],
            ),
            # ── shared post-processing (embedding, taxonomy, llm) ──
            html.Div(
                id="mg-params-common",
                style={"display": "none"},
                children=[
                    _sub_heading("Grouping limits"),
                    _param(
                        _label_with_action(
                            "min_share",
                            "mg-btn-suggest-min-share",
                            icon="fas fa-magic",
                            text="Suggest",
                        ),
                        html.Div(
                            [
                                dcc.Slider(
                                    id="mg-sl-min-share",
                                    min=0,
                                    max=100,
                                    step=0.1,
                                    value=0,
                                    marks={pct: f"{pct}%" for pct in range(0, 101, 10)},
                                    tooltip={
                                        "placement": "bottom",
                                        "always_visible": False,
                                        "template": "{value}%",
                                    },
                                ),
                                html.Div(
                                    id="mg-msg-suggest-min-share",
                                    style={
                                        "fontSize": "11px",
                                        "color": "#2980b9",
                                        "minHeight": "14px",
                                    },
                                ),
                            ],
                            style={"width": "420px", "paddingTop": "4px"},
                        ),
                        "Groups below this share of all values collapse into"
                        " other_label. 0% = off.",
                    ),
                    _sub_heading("Fallback category"),
                    _param(
                        "other_label",
                        dcc.Input(id="mg-in-other-label", type="text", value="Other"),
                        "Name for small/leftover groups — the category every"
                        " method above files unmatched or cut values under.",
                    ),
                ],
            ),
            dbc.Button(
                [html.I(className="fas fa-play me-2"), "Run grouping"],
                id="mg-btn-grouping-method-run",
                n_clicks=0,
                color="primary",
                size="sm",
                disabled=True,
                style={"marginTop": "4px"},
            ),
        ],
    )


def _step_output() -> html.Div:
    """Step 3: groups of the last run and, if a gold sample exists, its score."""
    return html.Div(
        style=_STEP_BOX,
        children=[
            _step_header(
                "3",
                "Groups (output)",
                "Each group with its member values; below, the score against"
                " the gold sample if one exists. Change method or parameters"
                " in step 2 and run again to compare.",
            ),
            dcc.Loading(
                type="dot",
                color="#2980b9",
                children=html.Div(
                    id="mg-grouping-method-msg",
                    className="mg-status-msg",
                    style={"marginBottom": "6px"},
                ),
            ),
            html.Div(
                id="mg-grouping-groups-wrap",
                style={"display": "none"},
                children=[
                    dash_table.DataTable(
                        id="mg-tbl-grouping-groups",
                        columns=[
                            {"name": "Group", "id": "group"},
                            {"name": "Values (members)", "id": "values"},
                            {"name": "Count", "id": "count"},
                            {"name": "Share", "id": "share"},
                        ],
                        page_size=10,
                        sort_action="none",
                        filter_action="none",
                        editable=False,
                        style_table={"maxHeight": "260px", "overflowY": "auto"},
                        **_table_style(),
                    ),
                    html.Div(
                        "Sorted by size (largest first); the last row is the"
                        " other bucket — values cut by min_share.",
                        style={
                            "fontSize": "12px",
                            "color": "#7f8c8d",
                            "marginTop": "4px",
                        },
                    ),
                    dbc.Button(
                        [
                            html.I(className="fas fa-download me-2"),
                            "Download grouping table",
                        ],
                        id="mg-btn-dl-grouping",
                        n_clicks=0,
                        color="secondary",
                        outline=True,
                        size="sm",
                        style={"marginTop": "8px"},
                    ),
                    dcc.Download(id="mg-dl-grouping"),
                ],
            ),
            html.Div(
                id="mg-grouping-eval-wrap",
                style={
                    "display": "none",
                    "marginTop": "12px",
                    "borderTop": "1px dashed #dfe6e9",
                    "paddingTop": "10px",
                },
                children=[
                    html.Label(
                        [
                            html.I(className="fas fa-vial me-2"),
                            "Evaluation against gold sample",
                        ],
                        className="mg-label",
                        style={
                            "fontSize": "13px",
                            "fontWeight": "bold",
                            "color": "#2c3e50",
                        },
                    ),
                    html.Div(
                        "Pairwise check against the final gold labels. Low"
                        " precision = too much merged; low recall = too much"
                        " split.",
                        style={
                            "fontSize": "11px",
                            "color": "#7f8c8d",
                            "marginBottom": "4px",
                        },
                    ),
                    html.Div(
                        id="mg-grouping-eval",
                        style={
                            "fontSize": "13px",
                            "color": "#2c3e50",
                            "marginBottom": "6px",
                        },
                    ),
                    dash_table.DataTable(
                        id="mg-tbl-grouping-eval",
                        columns=[
                            {"name": "Error", "id": "kind"},
                            {"name": "Value A", "id": "left"},
                            {"name": "Value B", "id": "right"},
                        ],
                        page_size=10,
                        sort_action="none",
                        filter_action="native",
                        editable=False,
                        style_table={"maxHeight": "260px", "overflowY": "auto"},
                        **_table_style(),
                    ),
                ],
            ),
        ],
    )


def col_mapping_panel(col_df: pd.DataFrame, src_df: pd.DataFrame) -> html.Div:
    return html.Div(
        style={"padding": "20px"},
        children=[
            # ── Add-row toolbar ───────────────────────────────────────────────────
            html.Div(
                style={
                    "display": "flex",
                    "alignItems": "flex-end",
                    "gap": "8px",
                    "marginBottom": "10px",
                    "flexWrap": "wrap",
                },
                children=[
                    labeled(
                        "Source",
                        dd(
                            "mg-dd-col-source",
                            src_options_from_df(src_df),
                            "Source…",
                            "180px",
                        ),
                    ),
                    labeled(
                        "External column",
                        dcc.Dropdown(
                            id="mg-dd-col-external",
                            options=[],
                            placeholder="Select or type column…",
                            clearable=True,
                            searchable=True,
                            style={**DD_STYLE, "width": "220px", "fontSize": "13px"},
                        ),
                    ),
                    labeled(
                        "Ref. Identification",
                        dcc.Dropdown(
                            id="mg-dd-col-ref-identification",
                            options=[],
                            placeholder="Reference…",
                            clearable=True,
                            searchable=True,
                            style={**DD_STYLE, "width": "200px", "fontSize": "13px"},
                        ),
                    ),
                    labeled(
                        "📝 Notes (info box)",
                        dbc.Input(
                            id="mg-input-col-notes",
                            placeholder="Description / notes…",
                            style={"width": "210px", "borderColor": "#8e44ad"},
                        ),
                    ),
                    labeled(
                        "Class",
                        dd("mg-dd-col-class", EVENT_LOG_CLASSES, "Class…", "190px"),
                    ),
                    labeled(
                        "Attribute",
                        dd(
                            "mg-dd-col-attribute",
                            EVENT_LOG_ATTRIBUTES,
                            "Attribute…",
                            "210px",
                        ),
                    ),
                    labeled(
                        "MG",
                        dcc.Checklist(
                            id="mg-check-col-mg",
                            options=[{"label": "", "value": "mg"}],
                            value=["mg"],
                            inputStyle={
                                "width": "18px",
                                "height": "18px",
                                "cursor": "pointer",
                                "accentColor": "#2980b9",
                                "marginTop": "6px",
                            },
                        ),
                    ),
                    labeled(
                        "DI",
                        dcc.Checklist(
                            id="mg-check-col-di",
                            options=[{"label": "", "value": "di"}],
                            value=["di"],
                            inputStyle={
                                "width": "18px",
                                "height": "18px",
                                "cursor": "pointer",
                                "accentColor": "#2980b9",
                                "marginTop": "6px",
                            },
                        ),
                    ),
                    html.Div(
                        style={"paddingBottom": "2px"},
                        children=[
                            dbc.Button(
                                [html.I(className="fas fa-plus me-2"), "Add Mapping"],
                                id="mg-btn-add-col",
                                n_clicks=0,
                                color="success",
                                className="me-2",
                            ),
                            dbc.Button(
                                [
                                    html.I(className="fas fa-robot me-2"),
                                    "Propose Mapping",
                                ],
                                id="mg-btn-propose-col",
                                n_clicks=0,
                                color="info",
                                className="me-2",
                            ),
                            dbc.Button(
                                [html.I(className="fas fa-save me-2"), "Save"],
                                id="mg-btn-save-col",
                                n_clicks=0,
                                color="success",
                            ),
                        ],
                    ),
                ],
            ),
            # ── Special-handling editor (modal) ───────────────────────────────────
            html.Div(
                id="mg-handling-modal",
                style={"display": "none"},  # toggled by callback
                children=html.Div(
                    style={  # backdrop
                        "position": "fixed",
                        "top": 0,
                        "left": 0,
                        "width": "100vw",
                        "height": "100vh",
                        "backgroundColor": "rgba(0,0,0,0.45)",
                        "zIndex": 1000,
                        "display": "flex",
                        "alignItems": "center",
                        "justifyContent": "center",
                    },
                    children=html.Div(
                        style={  # dialog
                            "backgroundColor": "#fff",
                            "borderRadius": "10px",
                            "padding": "24px",
                            "width": "440px",
                            "boxShadow": "0 8px 30px rgba(0,0,0,0.25)",
                        },
                        children=[
                            html.Label(
                                [
                                    html.I(className="fas fa-cog me-2"),
                                    "Special handling for selected mapping",
                                ],
                                className="mg-label",
                                style={
                                    "fontSize": "14px",
                                    "fontWeight": "bold",
                                    "color": "#2980b9",
                                    "marginBottom": "10px",
                                    "display": "block",
                                },
                            ),
                            dcc.Dropdown(
                                id="mg-handling-dropdown",
                                options=[
                                    {"label": v, "value": v}
                                    for v in get_special_handling_options()
                                ],
                                multi=True,
                                clearable=True,
                                placeholder="Select handling tokens…",
                                style={**DD_STYLE, "width": "100%", "fontSize": "13px"},
                            ),
                            html.Div(
                                style={
                                    "display": "flex",
                                    "justifyContent": "flex-end",
                                    "gap": "8px",
                                    "marginTop": "18px",
                                },
                                children=[
                                    dbc.Button(
                                        "Cancel",
                                        id="mg-btn-cancel-handling",
                                        n_clicks=0,
                                        color="secondary",
                                    ),
                                    dbc.Button(
                                        [
                                            html.I(className="fas fa-check me-2"),
                                            "Update",
                                        ],
                                        id="mg-btn-update-handling",
                                        n_clicks=0,
                                        color="info",
                                    ),
                                ],
                            ),
                        ],
                    ),
                ),
            ),
            dcc.Store(id="mg-store-handling-row"),
            dcc.Loading(
                type="dot",
                color="#2980b9",
                children=html.Div(id="mg-msg-col", className="mg-status-msg"),
            ),
            # ── Source file preview — first 10 rows, collapsible ───────────────
            # source_callbacks.load_source_preview:
            #   Input   dd-col-source
            #   State   tbl-src (data), store-project-path
            #   Output  div-src-preview.style, hdr-src-preview.children,
            #           src-preview-table.columns/.data, msg-src-preview.children,
            #           store-src-preview-collapsed
            dcc.Store(id="mg-store-src-preview-collapsed", data=False),
            html.Div(
                id="mg-div-src-preview",
                style={"display": "none", "marginBottom": "12px"},
                children=[
                    html.Div(
                        style={"marginBottom": "6px"},
                        children=[
                            html.Button(
                                id="mg-btn-toggle-src-preview",
                                n_clicks=0,
                                title="Show / hide the file preview",
                                # Negative margin keeps the title flush with the
                                # panel edge while the click area stays large.
                                style={
                                    "display": "flex",
                                    "alignItems": "center",
                                    "gap": "8px",
                                    "background": "none",
                                    "border": "none",
                                    "padding": "4px 8px",
                                    "margin": "-4px -8px",
                                    "borderRadius": "4px",
                                    "cursor": "pointer",
                                },
                                children=[
                                    html.Span(
                                        "▾",
                                        id="mg-span-src-preview-caret",
                                        style={
                                            "fontSize": "18px",
                                            "lineHeight": "1",
                                            "width": "20px",
                                            "textAlign": "center",
                                            "color": "#1a6fa8",
                                        },
                                    ),
                                    html.H5(
                                        id="mg-hdr-src-preview",
                                        children="File preview",
                                        style={
                                            "margin": "0",
                                            "fontSize": "14px",
                                            "color": "#2c3e50",
                                            "fontWeight": "600",
                                        },
                                    ),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        id="mg-div-src-preview-body",
                        children=[
                            dash_table.DataTable(
                                id="mg-src-preview-table",
                                page_size=10,
                                style_table={
                                    "overflowX": "auto",
                                    "maxHeight": "280px",
                                    "overflowY": "auto",
                                },
                                style_cell={
                                    "textAlign": "left",
                                    "padding": "3px 8px",
                                    "fontSize": "12px",
                                    "minWidth": "100px",
                                    "width": "150px",
                                    "maxWidth": "240px",
                                    "whiteSpace": "normal",
                                    "textOverflow": "ellipsis",
                                    "overflow": "hidden",
                                },
                                style_header={
                                    "backgroundColor": ANTHRACITE,
                                    "color": WHITE,
                                    "fontWeight": "bold",
                                    "fontSize": "12px",
                                },
                            ),
                            html.Div(
                                id="mg-msg-src-preview",
                                className="mg-status-msg",
                                style={"marginTop": "4px"},
                            ),
                        ],
                    ),
                ],
            ),
            grouped_table("mg-tbl-col", col_df),
            # ── Value grouping analysis action (ADR 0014 review loop) ─────────────
            # column_callbacks.show_grouping_action gates visibility on the active
            # row; run_grouping_analysis opens the modal (read-only, no apply)
            html.Div(
                id="mg-grouping-action",
                style={"display": "none", "marginTop": "8px"},
                children=[
                    dbc.Button(
                        [
                            html.I(className="fas fa-chart-bar me-2"),
                            "Value grouping analysis",
                        ],
                        id="mg-btn-grouping",
                        n_clicks=0,
                        color="primary",
                        outline=True,
                        size="sm",
                    ),
                    html.Span(
                        "read-only review — nothing is written to the yml",
                        style={
                            "fontSize": "12px",
                            "color": "#7f8c8d",
                            "marginLeft": "8px",
                        },
                    ),
                ],
            ),
            # ── Value extraction action (reads one feature out of free text) ──────
            extraction_action(),
            # ── Notes editor ──────────────────────────────────────────────────────
            html.Div(
                id="mg-notes-panel",
                style={"display": "none"},
                children=[
                    html.Hr(style={"margin": "12px 0 8px"}),
                    html.Div(
                        style={
                            "display": "flex",
                            "alignItems": "flex-start",
                            "gap": "10px",
                        },
                        children=[
                            html.Div(
                                style={"flex": "1"},
                                children=[
                                    html.Label(
                                        [
                                            html.I(className="fas fa-sticky-note me-2"),
                                            "Notes for selected mapping",
                                        ],
                                        className="mg-label",
                                        style={
                                            "fontSize": "13px",
                                            "fontWeight": "bold",
                                            "color": "#8e44ad",
                                            "marginBottom": "6px",
                                        },
                                    ),
                                    dbc.Textarea(
                                        id="mg-notes-textarea",
                                        placeholder="Notes / description for this mapping entry…",
                                        style={"width": "100%", "height": "72px"},
                                        className="mg-notes-textarea",
                                    ),
                                ],
                            ),
                            html.Div(
                                style={"paddingTop": "22px"},
                                children=[
                                    dbc.Button(
                                        [
                                            html.I(className="fas fa-pen me-2"),
                                            "Update Notes",
                                        ],
                                        id="mg-btn-update-notes",
                                        n_clicks=0,
                                        color="info",
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            dcc.Store(id="mg-store-active-row"),
            # ── Value grouping analysis modal (ADR 0014 review loop) ─────────────
            # workflow: 1 input values (load_grouping_values), 2 method
            # and parameters + gold sample setup for taxonomy/llm
            # (toggle_grouping_method), 3 groups with gold evaluation
            # (run_grouping_method); closed by close_grouping_analysis
            html.Div(
                id="mg-grouping-modal",
                style={"display": "none"},
                children=html.Div(
                    id="mg-grouping-backdrop",
                    style={
                        "position": "fixed",
                        "top": 0,
                        "left": 0,
                        "width": "100vw",
                        "height": "100vh",
                        "backgroundColor": "rgba(0,0,0,0.45)",
                        "zIndex": 1000,
                        "display": "flex",
                        "alignItems": "center",
                        "justifyContent": "center",
                    },
                    children=html.Div(
                        style={
                            "backgroundColor": "#fff",
                            "borderRadius": "10px",
                            "padding": "24px",
                            "width": "880px",
                            "maxHeight": "85vh",
                            "overflowY": "auto",
                            "boxShadow": "0 8px 30px rgba(0,0,0,0.25)",
                        },
                        children=[
                            html.Label(
                                [
                                    html.I(className="fas fa-chart-bar me-2"),
                                    html.Span(id="mg-grouping-title"),
                                ],
                                className="mg-label",
                                style={
                                    "fontSize": "14px",
                                    "fontWeight": "bold",
                                    "color": "#2980b9",
                                },
                            ),
                            html.Div(
                                id="mg-grouping-msg",
                                className="mg-status-msg",
                                style={"marginBottom": "10px"},
                            ),
                            _step_input(),
                            _step_method(),
                            _step_output(),
                            html.Hr(style={"margin": "14px 0 10px"}),
                            html.Div(
                                style={
                                    "display": "flex",
                                    "justifyContent": "flex-end",
                                },
                                children=[
                                    dbc.Button(
                                        [
                                            html.I(className="fas fa-times me-2"),
                                            "Close",
                                        ],
                                        id="mg-btn-grouping-close",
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
            dcc.Store(id="mg-store-grouping-row"),
            dcc.Store(id="mg-store-grouping-run"),
            # ── Value extraction modal (reads one feature out of free text) ───────
            *extraction_modal(),
        ],
    )
