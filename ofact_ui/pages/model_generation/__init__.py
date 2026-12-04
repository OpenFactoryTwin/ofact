# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Model generation page — URL routes for the app.

This page composes the data_driven_model_generation module (the pipeline panel) with the
manual_model_generation module (embedded, ``standalone=False`` so MAD renders into the
pipeline-panel placeholder instead of showing its own project picker). The
factory_visualization microfrontend is no longer composed separately: it is
embedded in the data_driven_model_generation "Layout" sub-tab.
The module is mode-driven (buttons), not URL-driven, so both routes render the
same layout fragment.

Usage example:
    from pages.data_driven_model_generation import create_layout

    layout = create_layout()
"""

from dash import html
from dash.development.base_component import Component

from modules.manual_model_generation import (
    create_layout as _mad_create_layout,
)
from modules.data_driven_model_generation import (
    create_layout as _mg_create_layout,
)

NAV_ID = "nav-model-gen"
ROUTES = (
    "/model-generation",
    "/model-generation/from-data",
)
IS_DEFAULT = False  # the landing page is the default (user, 2026-12-02)


def create_layout(standalone: bool = False) -> Component:
    """Return the data_driven_model_generation page layout fragment for the combined app.

    Composes data_driven_model_generation (pipeline panel) + manual_model_generation (embedded,
    ``standalone=False`` so the pipeline-panel placeholder is used). The
    factory_visualization microfrontend sits inside the "Layout" sub-tab of
    the data_driven_model_generation module.
    """
    return html.Div(
        [
            _mg_create_layout(standalone=standalone),
            _mad_create_layout(standalone=False),
        ]
    )
