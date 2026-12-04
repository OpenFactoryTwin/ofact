# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Scenario analytics page — URL route for the app.

This page composes the scenario_management module (CRUD, file selection,
the layout skeleton including the shared physical-model popup) with the
analytics module (callback-rendered KPI/charts/simulation content). The
factory_visualization microfrontend is NOT embedded here — its single
instance lives inside the shared Physical Model popup of the SM layout
builder (combined app) resp. the data_driven_model_generation "Layout" sub-tab.

Usage example:
    from pages.scenario_analytics import create_layout

    layout = create_layout()
"""

from dash import html
from dash.development.base_component import Component

from modules.analytics import create_layout as _an_create_layout
from modules.scenario_management import create_layout as _sm_create_layout

NAV_ID = "nav-scenario"
ROUTES = ("/scenario-analytics",)
IS_DEFAULT = False


def create_layout(standalone: bool = False) -> Component:
    """Return the scenario_analytics page layout fragment for the combined app.

    Composes scenario_management (layout skeleton incl. the shared
    physical-model popup) + analytics (callback-rendered content into SM
    placeholders).
    """
    return html.Div(
        [
            _sm_create_layout(standalone=standalone),
            _an_create_layout(standalone=standalone),
        ]
    )
