# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
Base classes and shared helpers for editor UI components.

This module provides the foundation for all reusable editor components:
``EditorComponent`` (abstract base) and the ``field()`` helper that wraps a
label around any Dash component, matching the existing ``_field`` pattern
from ``pipeline_panel.py``.

Usage example:
    from ofact_ui.modules.manual_model_generation.components.base import field
    from dash import dcc, html

    my_field = field("Name", dcc.Input(id="edit-name", style=INPUT_FULL))

@contact persons: Christian Schwede & Adrian Freiter
@last update: 2026-09-07
"""

from __future__ import annotations

from dash import html

from styles import INPUT_STYLE, LABEL_STYLE

INPUT_FULL: dict = {**INPUT_STYLE, "width": "100%", "boxSizing": "border-box"}


class EditorComponent:
    """Abstract base for all editor UI components.

    Subclasses implement ``render()`` to return a Dash layout element.

    Args:
        component_id: Unique ID prefix for this component's sub-elements.

    Attributes:
        component_id: The unique ID prefix.
    """

    def __init__(self, component_id: str):
        self.component_id = component_id

    def render(self) -> html.Div:
        """Return the Dash layout element for this component."""
        raise NotImplementedError


def field(label: str, component, tooltip: str | None = None) -> html.Div:
    """Wrap a label and optional tooltip around a Dash component.

    Mirrors the ``_field`` helper from ``pipeline_panel.py`` but adds
    optional tooltip support via ``title`` attribute.

    Args:
        label: Human-readable label text.
        component: Any Dash component (dcc.Input, dcc.Dropdown, etc.).
        tooltip: Optional help text shown on hover.

    Returns:
        ``html.Div`` containing the label and component.
    """
    label_el = html.Label(label, style={**LABEL_STYLE, "marginBottom": "3px"})
    # Always assign so .title is readable (unset Dash props throw on access).
    label_el.title = tooltip
    return html.Div(
        style={"marginBottom": "6px", "width": "100%"},
        children=[label_el, component],
    )
