# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Factory visualization page — URL route for the app.

This page renders the factory_visualization module. The
module draws its data from the data_driven_model_generation "Run All" pipeline: the
``mg-store-state-model-resources`` store must have fired (and the shared
replay singleton be populated) in the same browser session, so a direct
visit without a prior Run All shows the waiting placeholder — matching the
Manually page precedent for module data dependencies. The microfrontend's
user-facing homes are the data_driven_model_generation "Layout" sub-tab and the
scenario_analytics physical-model area; this bare route has no sidebar
entry by design and stays reachable as a deep link for tests and E2E
checks.

Usage example:
    from pages.factory_visualization import create_layout

    layout = create_layout()
"""

from dash import html
from dash.development.base_component import Component

from modules.factory_visualization import create_layout as _fv_create_layout

NAV_ID = "nav-factory-visualization"
ROUTES = ("/factory-visualization",)
IS_DEFAULT = False


def create_layout(standalone: bool = False) -> Component:
    """Return the factory_visualization page layout fragment for the combined app.

    The *standalone* flag is accepted for shell-compatibility only: the
    module layout takes no such flag (the waiting-placeholder state covers
    the missing-project case).
    """
    return html.Div(
        [
            _fv_create_layout(),
        ]
    )
