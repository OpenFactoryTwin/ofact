# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the info icon of the frontend: a short explanation on hover.

Explanations of a parameter sit in an info icon right next to it instead of a
text block on the page (user, 2026-12-01).

Usage example:
    info_icon("sa-s1-fail-seed-info", "Start value of the random failures.")
"""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import html


def info_icon(icon_id: str, text: str) -> html.Span:
    """An info icon that shows *text* as tooltip on hover.

    Args:
        icon_id: Unique id of the icon (the tooltip target).
        text: Short explanation for non-technical users.

    Returns:
        The icon with its tooltip.
    """
    return html.Span(
        [
            html.I(
                className="fa-solid fa-circle-info",
                id=icon_id,
                style={"fontSize": "0.8em", "color": "#6c757d", "cursor": "help"},
            ),
            dbc.Tooltip(text, target=icon_id, placement="right"),
        ],
        className="ms-1",
    )
