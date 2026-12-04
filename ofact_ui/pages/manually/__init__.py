# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Manually page — URL route for the app.

This page composes the manual_model_generation module in standalone mode, so its
full level 3 process model panel renders (StateModel picker, process
network + overview graphs, right-click editing, save). The project itself
is not picked here: it comes from the shared project store fed by the
sidebar. The factory_visualization microfrontend is not composed here: it
lives in the data_driven_model_generation "Layout" sub-tab and the scenario_analytics
page.

Usage example:
    from pages.manually import create_layout

    layout = create_layout()
"""

from dash import html
from dash.development.base_component import Component

from modules.manual_model_generation import (
    create_layout as _mad_create_layout,
)

NAV_ID = "nav-manually"
ROUTES = ("/model-generation/manually",)
IS_DEFAULT = False


def create_layout(standalone: bool = False) -> Component:
    """Return the Manually page layout fragment for the combined app.

    The manual_model_generation module is rendered in standalone mode regardless of
    the page-level *standalone* flag, because this page owns the full
    level 3 panel rather than embedding it into the data_driven_model_generation
    pipeline. The panel picks only the StateModel file; the project comes
    from the shared project store (sidebar).
    """
    return html.Div(
        [
            _mad_create_layout(standalone=True),
        ]
    )
