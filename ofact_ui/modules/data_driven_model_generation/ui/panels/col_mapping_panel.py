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
from styles import (
    ANTHRACITE,
    BORDER,
    COL_NODE,
    COL_WORKSTATION,
    DD_STYLE,
    GREY,
    MODAL_BACKDROP,
    MODAL_DIALOG,
    TITLE_COLOR,
    WHITE,
)
from ofact.cross_cutting.llm.client import (
    available_models,
    default_text_model,
)
from ..components import dd, labeled, src_options_from_df
from ..tables import grouped_table
from ..review_layout import (
    label_with_details,
    CODE_BLOCK,
    MODAL_DIALOG_WIDE,
    MODAL_FOOTER,
    SECTION_RULE,
    STEP_BOX as _STEP_BOX,
    info as _info,
    param as _param,
    step_header as _step_header,
    sub_heading as _sub_heading,
    table_style as _table_style,
)
from .extraction_modal import extraction_modal


def _action_button(button_id: str, icon: str, text: str) -> dbc.Button:
    """Small outlined action button for a parameter label line.

    Args:
        button_id: Id of the button.
        icon: Font Awesome class for the button icon.
        text: Button text.

    Returns:
        The button as rendered next to parameter labels.
    """
    return dbc.Button(
        [html.I(className=f"{icon} me-1"), text],
        id=button_id,
        n_clicks=0,
        color="info",
        outline=True,
        size="sm",
        style={"marginLeft": "8px", "padding": "0 6px", "fontSize": "11px"},
    )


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
    return _label_with_actions(label, [(button_id, icon, text)])


def _label_with_actions(
    label: str,
    actions: list[tuple[str, str, str]],
) -> html.Span:
    """Parameter label with one small action button per action next to it.

    Args:
        label: Parameter name.
        actions: ``(button_id, icon, text)`` per button, left to right.

    Returns:
        A Span holding label text and buttons on one line.
    """
    return html.Span(
        [label, *(_action_button(*action) for action in actions)],
        style={"display": "inline-flex", "alignItems": "center"},
    )


def _model_dropdown(component_id: str, value: str) -> dcc.Dropdown:
    """Model picker of the LLM steps (list from ``llm_models`` in .env)."""
    models = available_models()
    if value not in models:
        models = [value, *models]
    return dcc.Dropdown(
        id=component_id,
        options=[{"label": name, "value": name} for name in models],
        value=value,
        clearable=False,
        searchable=True,
        style={**DD_STYLE, "width": "100%"},
    )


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
                    "color": COL_NODE,
                },
            ),
            dcc.Markdown(
                _METHOD_GUIDE,
                style={"fontSize": "12px", "color": TITLE_COLOR, "marginTop": "6px"},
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
                    "color": TITLE_COLOR,
                },
            ),
            _sub_heading("Parameters"),
            html.Div(
                id="mg-params-none",
                children="Choose a method to see its parameters.",
                style={"fontSize": "12px", "color": GREY},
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
            # ── LLM settings (taxonomy, llm): shared by gold sample and LLM ──
            html.Div(
                id="mg-llm-settings",
                style={"display": "none"},
                children=[
                    _sub_heading("LLM settings"),
                    _param(
                        "model",
                        _model_dropdown("mg-dd-llm-model", default_text_model()),
                        "Used by the gold-sample annotation passes and the LLM"
                        " classification; faster models answer each block of"
                        " values sooner.",
                    ),
                    _param(
                        "granularity",
                        html.Div(
                            [
                                dcc.Dropdown(
                                    id="mg-dd-gold-granularity",
                                    options=[
                                        {
                                            "label": "Coarse — group variants of the same underlying item together",
                                            "value": "coarse",
                                        },
                                        {
                                            "label": "Detailed — every variant is its own group",
                                            "value": "detailed",
                                        },
                                    ],
                                    value="coarse",
                                    clearable=False,
                                    style={
                                        **DD_STYLE,
                                        "width": "100%",
                                    },
                                ),
                                _info(
                                    "Coarse and detailed are"
                                    " two separate gold-sample"
                                    " files for this column —"
                                    " switching re-loads (or"
                                    " draws) the matching one"
                                    " below. The box beneath"
                                    " spells out what counts"
                                    ' as "just a variant" for'
                                    " this column — it is a"
                                    " generic starting point,"
                                    " edit it to your use case"
                                    " before running a pass."
                                ),
                            ]
                        ),
                        "",
                    ),
                    _param(
                        "granularity instruction (editable)",
                        dcc.Textarea(
                            id="mg-txt-gold-granularity-hint",
                            value=(
                                "Fasse Varianten desselben"
                                " Grundelements, die sich nur"
                                " in einzelnen Kenn- oder"
                                " Parameterwerten"
                                " unterscheiden, in eine"
                                " Gruppe zusammen — nur die"
                                " Grundbezeichnung zählt als"
                                " Inhalt. (Beispiel, an den"
                                " Use Case anpassen: bei"
                                " Rohrleitungsteilen zählen"
                                " Größe, Druckstufe oder"
                                " Winkel nicht als eigener"
                                " Inhalt.)"
                            ),
                            style={
                                "width": "100%",
                                "height": "70px",
                                "fontSize": "12px",
                            },
                        ),
                        "Sent with every LLM request — the"
                        " gold-sample passes and the LLM"
                        " classification; reset to a"
                        " generic default whenever you"
                        " switch granularity above.",
                    ),
                ],
            ),
            # ── gold sample setup (taxonomy, llm) ──
            html.Div(
                id="mg-grouping-gold-section",
                style={
                    "display": "none",
                    "marginTop": "4px",
                    "borderBottom": f"1px dashed {BORDER}",
                    "paddingBottom": "10px",
                    "marginBottom": "10px",
                },
                children=[
                    html.Details(
                        id="mg-gold-details",
                        open=True,
                        children=[
                            html.Summary(
                                "Gold sample setup",
                                style={
                                    "fontSize": "13px",
                                    "fontWeight": "bold",
                                    "color": TITLE_COLOR,
                                    "textTransform": "uppercase",
                                    "letterSpacing": "0.03em",
                                    "cursor": "pointer",
                                    "paddingTop": "4px",
                                    "paddingBottom": "8px",
                                    "paddingLeft": "8px",
                                    "borderLeft": f"4px solid {GREY}",
                                },
                            ),
                            html.Div(
                                style={"marginTop": "6px"},
                                children=[
                                    _info(
                                        "Reference labels for this column: a"
                                        " sample is drawn from the input"
                                        " values, labelled by two independent"
                                        " LLM passes, agreeing pairs are"
                                        " pre-filled, and everything left"
                                        " over is adjudicated by you below."
                                    ),
                                    html.Div(
                                        id="mg-gold-msg",
                                        className="mg-status-msg",
                                        style={"marginBottom": "6px"},
                                    ),
                                    html.Div(
                                        id="mg-draw-gold-row",
                                        style={
                                            "display": "none",
                                            "marginBottom": "8px",
                                        },
                                        children=[
                                            html.Div(
                                                style={
                                                    "display": "flex",
                                                    "gap": "8px",
                                                    "alignItems": "center",
                                                    "flexWrap": "wrap",
                                                },
                                                children=[
                                                    html.Label(
                                                        "sample size",
                                                        className="mg-label",
                                                        style={
                                                            "fontSize": "12px",
                                                            "fontWeight": "bold",
                                                            "marginBottom": "0",
                                                        },
                                                    ),
                                                    dcc.Input(
                                                        id="mg-in-gold-sample-size",
                                                        type="number",
                                                        min=5,
                                                        max=500,
                                                        step=1,
                                                        value=40,
                                                        style={"width": "80px"},
                                                    ),
                                                    dbc.Button(
                                                        [
                                                            html.I(
                                                                className="fas fa-dice me-2"
                                                            ),
                                                            "Draw gold sample",
                                                        ],
                                                        id="mg-btn-draw-gold",
                                                        n_clicks=0,
                                                        color="info",
                                                        outline=True,
                                                        size="sm",
                                                    ),
                                                ],
                                            ),
                                            html.Div(
                                                "Draws this many distinct"
                                                " values at random"
                                                " (deterministic seed) and"
                                                " writes a fresh, unlabelled"
                                                " gold-sample file — the two"
                                                " LLM annotation passes below"
                                                " fill it in.",
                                                style={
                                                    "fontSize": "11px",
                                                    "color": GREY,
                                                    "marginTop": "2px",
                                                },
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        [
                                            dbc.Button(
                                                [
                                                    html.I(
                                                        className="fas fa-robot me-2"
                                                    ),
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
                                                    html.I(
                                                        className="fas fa-robot me-2"
                                                    ),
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
                                                    html.I(
                                                        className="fas fa-check-double me-2"
                                                    ),
                                                    "Apply agreed",
                                                ],
                                                id="mg-btn-gold-fill",
                                                n_clicks=0,
                                                color="secondary",
                                                size="sm",
                                            ),
                                            dbc.Button(
                                                [
                                                    html.I(
                                                        className="fas fa-save me-2"
                                                    ),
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
                                            "color": TITLE_COLOR,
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
                                        **_table_style(),
                                    ),
                                    _info(
                                        "All entries stay listed and the"
                                        ' "Final label" column is editable;'
                                        " emptying it and saving re-opens the"
                                        " entry. Both passes must run"
                                        ' before "Apply agreed" can pre-fill'
                                        " the agreeing pairs. These actions"
                                        " write the gold-sample yml only —"
                                        " the mapping row is changed in"
                                        " step 3 (“Write to mapping row”)."
                                    ),
                                ],
                            ),
                        ],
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
                        _label_with_actions(
                            "categories (one per line)",
                            [
                                (
                                    "mg-btn-gold-to-categories",
                                    "fas fa-tags",
                                    "Use gold labels",
                                ),
                                (
                                    "mg-btn-derive-categories",
                                    "fas fa-database",
                                    "Derive from data",
                                ),
                            ],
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
                                html.Div(id="mg-msg-derive-categories"),
                                _info(
                                    "Target categories the LLM assigns each"
                                    ' value to. "Use gold labels" copies the'
                                    ' gold-sample labels; "Derive from data"'
                                    " runs one exploration over all cached"
                                    " column values (seeded with the gold"
                                    " labels), fills this field and saves the"
                                    " list to value_grouping/"
                                    "categories_<column>.yml next to the"
                                    " mapping yml — a proposal to curate,"
                                    " not a finished inventory."
                                ),
                            ]
                        ),
                        "",
                    ),
                    _param(
                        "merge_spelling_variants",
                        html.Div(
                            [
                                dcc.Checklist(
                                    id="mg-chk-llm-fold",
                                    options=[
                                        {
                                            "label": " merge spelling variants first",
                                            "value": "on",
                                        }
                                    ],
                                    value=["on"],
                                ),
                                _info(
                                    "On: values that differ only in upper/lower"
                                    " case or spaces ('Fräsen', 'fräsen',"
                                    " 'Fräsen ') go to the LLM once, as their"
                                    " most frequent spelling; the answer applies"
                                    " to all variants. Fewer values, fewer"
                                    " requests. Off: every spelling is asked"
                                    " separately."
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
                    _sub_heading("Fallback category"),
                    _param(
                        "other_label",
                        html.Div(
                            [
                                dcc.Input(
                                    id="mg-in-other-label",
                                    type="text",
                                    value="Other",
                                ),
                                _info(
                                    "Name for small/leftover groups — the"
                                    " category every method above files"
                                    " unmatched or cut values under."
                                ),
                            ]
                        ),
                        "",
                    ),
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
                                        "color": COL_NODE,
                                        "minHeight": "14px",
                                    },
                                ),
                                _info(
                                    "Groups below this share of all values"
                                    " collapse into other_label. 0% = off."
                                ),
                            ],
                            style={"width": "420px", "paddingTop": "4px"},
                        ),
                        "",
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
                "Each group with its member values and, if one exists, the"
                " score against the gold sample. Change method or parameters"
                " in step 2 and run again to compare; write the result you"
                " want to keep into the mapping row.",
            ),
            dcc.Loading(
                type="dot",
                color=COL_NODE,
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
                            "color": GREY,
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
                    _use_grouping(),
                ],
            ),
            html.Div(
                id="mg-grouping-eval-wrap",
                style={**SECTION_RULE, "display": "none"},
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
                            "color": TITLE_COLOR,
                        },
                    ),
                    html.Div(
                        "Pairwise check against the final gold labels. Low"
                        " precision = too much merged; low recall = too much"
                        " split.",
                        style={
                            "fontSize": "11px",
                            "color": GREY,
                            "marginBottom": "4px",
                        },
                    ),
                    html.Div(
                        id="mg-grouping-eval",
                        style={
                            "fontSize": "13px",
                            "color": TITLE_COLOR,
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


def _use_grouping() -> html.Div:
    """Step 3: write the last run as grouping token into the mapping row."""
    return html.Div(
        style=SECTION_RULE,
        children=[
            label_with_details(
                [html.I(className="fas fa-plus-circle me-2"), "Use this grouping"],
                "Writes the last run into the special_handling of this mapping"
                " row. difflib / embedding: the method and its parameters"
                " (GROUP_VALUES / GROUP_VALUES_EMBEDDING) — the pipeline"
                " recomputes the groups. Taxonomy / LLM: the result as"
                " custom_overrides under GROUP_VALUES — frozen, so the"
                " pipeline makes no LLM call. The result is also kept as"
                " frozen_grouping_<column>__id<row>.yml next to the"
                " configuration; later LLM runs of this row with the same model,"
                " categories and instruction reuse its answers instead of"
                " asking again."
                " The mapping yml changes only when you press “Save” below"
                " the column table.",
                style={"fontSize": "13px", "fontWeight": "bold", "color": TITLE_COLOR},
            ),
            dbc.Button(
                [html.I(className="fas fa-pen me-2"), "Write to mapping row"],
                id="mg-btn-grouping-apply",
                n_clicks=0,
                color="success",
                size="sm",
            ),
            html.Div(
                id="mg-grouping-apply-msg",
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
                    html.Pre(
                        id="mg-grouping-yml",
                        style={**CODE_BLOCK, "maxHeight": "240px", "overflowY": "auto"},
                    ),
                ],
            ),
        ],
    )


def _handling_modal() -> html.Div:
    """Special-handling token editor (opened by a click on special_handling).

    Choosing EXTRACT_VALUE or GROUP_VALUES* and pressing "Update" opens the
    matching review dialog (``column_callbacks.update_handling``) — for
    saved rows only, otherwise a "save first" hint is shown.
    """
    return html.Div(
        id="mg-handling-modal",
        style={"display": "none"},  # toggled by callback
        children=html.Div(
            style=MODAL_BACKDROP,
            children=html.Div(
                style={**MODAL_DIALOG, "width": "440px"},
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
                            "color": COL_NODE,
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
                        "EXTRACT_VALUE und GROUP_VALUES* öffnen nach"
                        " „Update“ ihren Review-Dialog – die Zeile muss"
                        " dafür gespeichert sein.",
                        style={"fontSize": "12px", "color": GREY, "marginTop": "8px"},
                    ),
                    html.Div(
                        style=MODAL_FOOTER,
                        children=[
                            dbc.Button(
                                "Cancel",
                                id="mg-btn-cancel-handling",
                                n_clicks=0,
                                color="secondary",
                            ),
                            dbc.Button(
                                [html.I(className="fas fa-check me-2"), "Update"],
                                id="mg-btn-update-handling",
                                n_clicks=0,
                                color="info",
                            ),
                        ],
                    ),
                ],
            ),
        ),
    )


def _notes_modal() -> html.Div:
    """Notes editor pop-up (opened by a click on the Notes column)."""
    return html.Div(
        id="mg-notes-panel",
        style={"display": "none"},  # toggled by show_notes_panel
        children=html.Div(
            style=MODAL_BACKDROP,
            children=html.Div(
                style={**MODAL_DIALOG, "width": "480px"},
                children=[
                    html.Label(
                        [
                            html.I(className="fas fa-sticky-note me-2"),
                            "Notes for selected mapping",
                        ],
                        className="mg-label",
                        style={
                            "fontSize": "14px",
                            "fontWeight": "bold",
                            "color": COL_WORKSTATION,
                            "marginBottom": "10px",
                            "display": "block",
                        },
                    ),
                    dbc.Textarea(
                        id="mg-notes-textarea",
                        placeholder="Notes / description for this mapping entry…",
                        style={
                            "width": "100%",
                            "height": "110px",
                            "borderColor": COL_WORKSTATION,
                        },
                        className="mg-notes-textarea",
                    ),
                    html.Div(
                        style=MODAL_FOOTER,
                        children=[
                            dbc.Button(
                                "Cancel",
                                id="mg-btn-cancel-notes",
                                n_clicks=0,
                                color="secondary",
                            ),
                            dbc.Button(
                                [html.I(className="fas fa-pen me-2"), "Update Notes"],
                                id="mg-btn-update-notes",
                                n_clicks=0,
                                color="info",
                            ),
                        ],
                    ),
                ],
            ),
        ),
    )


def _grouping_modal() -> html.Div:
    """Value grouping modal (ADR 0014 review loop, writing).

    Workflow: 1 input values (load_grouping_values), 2 method and
    parameters + gold sample setup for taxonomy/llm
    (toggle_grouping_method), 3 groups with gold evaluation
    (run_grouping_method) and "Write to mapping row"
    (apply_grouping_to_mapping); opened by update_handling, closed by
    close_grouping_analysis.
    """
    return html.Div(
        id="mg-grouping-modal",
        style={"display": "none"},
        children=html.Div(
            id="mg-grouping-backdrop",
            style=MODAL_BACKDROP,
            children=html.Div(
                style=MODAL_DIALOG_WIDE,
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
                            "color": COL_NODE,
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
                        style={"display": "flex", "justifyContent": "flex-end"},
                        children=[
                            dbc.Button(
                                [html.I(className="fas fa-times me-2"), "Close"],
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
                            style={"width": "210px", "borderColor": COL_WORKSTATION},
                        ),
                    ),
                    labeled(
                        "MODEL CLASS",
                        dd(
                            "mg-dd-col-class",
                            EVENT_LOG_CLASSES,
                            "Model class…",
                            "190px",
                        ),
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
                                "accentColor": COL_NODE,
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
                                "accentColor": COL_NODE,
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
            # ── Adapter hint — external columns need the executed Adapter ──
            # column_callbacks.set_external_columns_hint:
            #   Input   dd-col-source, store-adapter-columns
            #   Output  msg-col-adapter.children
            html.Div(
                id="mg-msg-col-adapter",
                className="mg-status-msg",
                style={"marginBottom": "6px"},
            ),
            # ── Special-handling editor (modal) ───────────────────────────────────
            _handling_modal(),
            dcc.Store(id="mg-store-handling-row", storage_type="session"),
            dcc.Loading(
                type="dot",
                color=COL_NODE,
                children=html.Div(id="mg-msg-col", className="mg-status-msg"),
            ),
            # ── Source file preview — first 10 rows, collapsible ───────────────
            # source_callbacks.load_source_preview:
            #   Input   dd-col-source
            #   State   tbl-src (data), store-project-path
            #   Output  div-src-preview.style, hdr-src-preview.children,
            #           src-preview-table.columns/.data, msg-src-preview.children,
            #           store-src-preview-collapsed
            dcc.Store(
                id="mg-store-src-preview-collapsed", storage_type="session", data=False
            ),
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
                                            "color": COL_NODE,
                                        },
                                    ),
                                    html.H5(
                                        id="mg-hdr-src-preview",
                                        children="File preview",
                                        style={
                                            "margin": "0",
                                            "fontSize": "14px",
                                            "color": TITLE_COLOR,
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
            # ── Notes editor (modal, opened by a click on the Notes column) ───────
            _notes_modal(),
            dcc.Store(id="mg-store-active-row", storage_type="session"),
            # ── Value grouping modal (opened via special handling) ────────────────
            _grouping_modal(),
            dcc.Store(id="mg-store-grouping-row", storage_type="session"),
            dcc.Store(id="mg-store-grouping-run", storage_type="session"),
            # ── Value extraction modal (opened via special handling) ──────────────
            *extraction_modal(),
        ],
    )
