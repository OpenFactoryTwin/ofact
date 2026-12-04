# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the layout factory of the data_driven_model_generation plugin.

Thin wrapper around the existing ``data_driven_model_generation.ui.layout`` so the module
satisfies the ADR 0003 plugin interface without duplicating layout code.

Usage example:
    from ofact_ui.modules.data_driven_model_generation.layout import create_layout

    app.layout = create_layout()
"""

from dash.development.base_component import Component

from .ui.layout import create_layout as _create_layout


def create_layout(standalone: bool = True) -> Component:
    """Return the data_driven_model_generation top-level layout fragment.

    When *standalone* is False the in-module project picker starts hidden
    and its show-callback never un-hides it (the sidebar owns selection).
    """
    return _create_layout(standalone=standalone)
