# This file was developed with AI assistance.
"""Reusable atomic UI components."""

from __future__ import annotations

import traceback

import pandas as pd
from dash import dcc, html

from styles import DD_STYLE


def ok(msg: str) -> html.Span:
    return html.Span(f"✅  {msg}", className="mg-ok")


def err(exc: Exception) -> html.Div:
    """Show error with type, message, AND last traceback line."""
    tb = traceback.format_exc()
    # If called outside except block, format_exc returns "NoneType: None\n"
    if "NoneType: None" in tb:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))

    # Extract the most useful lines
    tb_lines = tb.strip().splitlines()
    # Last 5 lines usually contain the actual error location
    short_tb = "\n".join(tb_lines[-5:]) if len(tb_lines) > 5 else tb

    exc_type = type(exc).__name__
    exc_msg = str(exc) if str(exc) and str(exc) != "None" else repr(exc)

    # Print full traceback to terminal for debugging
    print(f"\n{'=' * 60}")
    print(f"PIPELINE ERROR: {exc_type}: {exc_msg}")
    print(tb)
    print(f"{'=' * 60}\n")

    return html.Div(
        [
            html.Span(f"❌  {exc_type}: {exc_msg}", className="mg-err"),
            html.Details(
                [
                    html.Summary("Show traceback", className="mg-err-summary"),
                    html.Pre(short_tb, className="mg-err-pre"),
                ]
            ),
        ]
    )


def no_path_warning() -> html.Span:
    return html.Span(
        "⚠️  No file loaded. Open or create a file first.",
        className="mg-warn",
    )


def labeled(label: str, component) -> html.Div:
    return html.Div([html.Label(label, className="mg-label"), component])


def dd(
    comp_id: str, opts: list, placeholder: str, width: str = "180px"
) -> dcc.Dropdown:
    options = (
        [{"label": v, "value": v} for v in opts]
        if opts and isinstance(opts[0], str)
        else opts or []
    )
    return dcc.Dropdown(
        id=comp_id,
        options=options,
        placeholder=placeholder,
        clearable=True,
        searchable=True,
        style={**DD_STYLE, "width": width},
    )


def breadcrumb(path: str) -> html.Div:
    parts = path.split(" › ")
    crumbs = []
    for i, p in enumerate(parts):
        if i == len(parts) - 1:
            crumbs.append(html.Span(p, className="mg-breadcrumb-current"))
        else:
            crumbs.append(html.Span(p))
        if i < len(parts) - 1:
            crumbs.append(html.Span(" › ", className="mg-breadcrumb-sep"))
    return html.Div(crumbs, className="mg-breadcrumb")


def src_options_from_df(src_df: pd.DataFrame) -> list[dict]:
    if "source" not in src_df.columns:
        return []
    return [
        {"label": str(v), "value": str(v)}
        for v in src_df["source"].dropna().unique()
        if str(v).strip()
    ]
