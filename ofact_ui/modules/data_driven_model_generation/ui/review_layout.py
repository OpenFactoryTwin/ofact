# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Shared layout pieces of the review modals (value grouping, value extraction).

Numbered workflow steps (``step_header`` inside a ``STEP_BOX``), uppercase
sub-section headings (``sub_heading``), collapsed-by-default explanations
(``info``), labelled parameter inputs with their "Details" right behind
the label (``param``, ``label_with_details``) and the common DataTable styling (``table_style``), so both
modals look and read the same.
"""

from __future__ import annotations

from dash import dcc, html

from styles import (
    ANTHRACITE,
    BG_PLOT,
    BG_TBL_EVEN,
    BORDER,
    CARD,
    COL_NODE,
    GREY,
    MODAL_DIALOG,
    TITLE_COLOR,
    WHITE,
)


_DETAILS_TEXT = {"fontSize": "11px", "color": TITLE_COLOR}
_SUMMARY_STYLE = {
    "cursor": "pointer",
    "fontSize": "11px",
    "color": COL_NODE,
    "display": "inline-block",
}
# Inline "Details" right after a label: opens as a small overlay, so the
# fields below do not jump.
_INLINE_DETAILS = {"position": "relative", "display": "inline-block"}
_INLINE_DETAILS_BODY = {
    "position": "absolute",
    "zIndex": 20,
    "top": "100%",
    "left": 0,
    "width": "380px",
    "padding": "6px 8px",
    "backgroundColor": WHITE,
    "border": f"1px solid {BORDER}",
    "borderRadius": "4px",
    "boxShadow": "0 4px 12px rgba(0,0,0,0.15)",
}
_LABEL_ROW = {
    "display": "flex",
    "alignItems": "baseline",
    "gap": "8px",
    "flexWrap": "wrap",
    "marginBottom": "2px",
}


def _details_summary() -> html.Summary:
    return html.Summary(
        [html.I(className="fas fa-info-circle me-1"), "Details"], style=_SUMMARY_STYLE
    )


def _details_text(text: str, markdown: bool = False):
    return (
        dcc.Markdown(text, style=_DETAILS_TEXT)
        if markdown
        else html.Div(text, style=_DETAILS_TEXT)
    )


def inline_details(bodies: list) -> html.Details:
    """ "Details" link for a label row; the bodies open as an overlay."""
    return html.Details(
        style=_INLINE_DETAILS,
        children=[_details_summary(), html.Div(bodies, style=_INLINE_DETAILS_BODY)],
    )


def label_with_details(label, text: str, style: dict | None = None) -> html.Div:
    """A section label with its "Details" link right behind it."""
    return html.Div(
        style=_LABEL_ROW,
        children=[
            html.Label(
                label,
                className="mg-label",
                style={**(style or {}), "marginBottom": "0"},
            ),
            inline_details([_details_text(text)]),
        ],
    )


def _split_details(component) -> tuple:
    """Pull ``info()`` notes out of a plain wrapper Div.

    Returns:
        ``(control, bodies)``: the component without its Details notes and
        the notes' text bodies.
    """
    children = getattr(component, "children", None)
    if (
        not isinstance(component, html.Div)
        or getattr(component, "id", None) is not None
        or not isinstance(children, list)
    ):
        return component, []
    kept, bodies = [], []
    for child in children:
        if isinstance(child, html.Details):
            bodies.extend(child.children[1:])
        else:
            kept.append(child)
    if not bodies:
        return component, []
    if len(kept) == 1 and getattr(component, "style", None) is None:
        return kept[0], bodies
    component.children = kept
    return component, bodies


def param(label, component, hint: str = "") -> html.Div:
    """One labelled parameter: label · Details (· checkbox), input below.

    Explanations are never shown permanently: the ``hint``, ``info()``
    notes inside a wrapper Div and the option text of a single checkbox
    all go into one "Details" link right behind the label. A single
    checkbox sits in the label row itself, without its own text.

    Args:
        label: Parameter name (a string, or e.g. a label with a button).
        component: The Dash input component (may wrap ``info()`` notes).
        hint: Short explanation; goes into "Details".

    Returns:
        A Div holding the label row and (unless inline) the input.
    """
    control, bodies = _split_details(component)
    if hint:
        bodies = [_details_text(hint), *bodies]
    options = getattr(control, "options", None)
    inline_checkbox = (
        isinstance(control, dcc.Checklist)
        and isinstance(options, list)
        and len(options) == 1
    )
    if inline_checkbox:
        text = str(options[0].get("label") or "").strip()
        if text:
            bodies = [_details_text(f"On: {text}"), *bodies]
        control.options = [{**options[0], "label": ""}]
        control.inputStyle = {
            **(getattr(control, "inputStyle", None) or {}),
            "cursor": "pointer",
        }
    row = [
        html.Label(
            label,
            className="mg-label",
            style={"fontSize": "12px", "fontWeight": "bold", "marginBottom": "0"},
        )
    ]
    if bodies:
        row.append(inline_details(bodies))
    if inline_checkbox:
        row.append(control)
    children = [html.Div(row, style=_LABEL_ROW)]
    if not inline_checkbox:
        children.append(control)
    return html.Div(style={"marginBottom": "8px"}, children=children)


# ── Compositions of existing styles, shared by the review modals ────────────
STEP_BOX = {**CARD, "padding": "12px 14px", "marginTop": "12px", "marginBottom": "0"}
SECTION_RULE = {
    "marginTop": "12px",
    "borderTop": f"1px dashed {BORDER}",
    "paddingTop": "10px",
}
CODE_BLOCK = {
    "fontSize": "12px",
    "backgroundColor": BG_PLOT,
    "padding": "8px",
    "whiteSpace": "pre-wrap",
}
HINT_TEXT = {"fontSize": "11px", "color": GREY}
MODAL_DIALOG_WIDE = {
    **MODAL_DIALOG,
    "width": "880px",
    "maxHeight": "85vh",
    "overflowY": "auto",
}
MODAL_FOOTER = {
    "display": "flex",
    "justifyContent": "flex-end",
    "gap": "8px",
    "marginTop": "18px",
}
STEP_SHAPE_BAR = {
    "padding": "5px 24px",
    "fontSize": "11px",
    "color": "#888",
    "backgroundColor": "#f8f9fa",
    "borderBottom": "1px solid #dce1e7",
    "flexShrink": "0",
}


def step_header(
    number: str, title: str, hint: str, badge_color: str = COL_NODE
) -> html.Div:
    """Numbered workflow step title with a one-line explanation.

    Args:
        number: Step number shown in the badge ("1", "2", "3"; "0.1" for a
            one-time pre-step done before the numbered workflow).
        title: Step title.
        hint: One line on what to do in this step.
        badge_color: Background color of the number badge and the rule
            beneath the heading; ``GREY`` marks a pre-step as distinct from
            the main 1-2-3 flow.

    Returns:
        A Div holding badge, title and hint, set off with a bottom rule so
        the heading reads above the buttons and inputs that follow it.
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
                style={"fontSize": "16px", "fontWeight": "bold", "color": TITLE_COLOR},
            ),
            html.Div(
                hint,
                style={"fontSize": "11px", "color": GREY, "marginTop": "3px"},
            ),
        ],
    )


def sub_heading(text: str) -> html.Div:
    """Uppercase, left-accented heading for a sub-section within a step.

    Rendered as a small banner (tinted background, left accent bar) so it
    reads as a clear section break and wins the eye over the colored
    buttons and inputs around it, not loses to them.
    """
    return html.Div(
        text,
        style={
            "fontSize": "13px",
            "fontWeight": "bold",
            "color": TITLE_COLOR,
            "textTransform": "uppercase",
            "letterSpacing": "0.04em",
            "marginTop": "16px",
            "marginBottom": "10px",
            "padding": "6px 10px",
            "backgroundColor": BG_TBL_EVEN,
            "borderLeft": f"5px solid {COL_NODE}",
            "borderRadius": "0 4px 4px 0",
        },
    )


def info(text: str, markdown: bool = False) -> html.Details:
    """Collapsible "Details" note, closed by default.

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
        children=[_details_summary(), _details_text(text, markdown)],
    )


def table_style() -> dict:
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
