# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the layout factory of the manual_model_generation plugin.

When *standalone* is True the full ``model_adaption_panel()`` is returned
(the ``Manually`` view). When *standalone* is False an empty ``html.Div`` is
returned — the real layout fragments live inside data_driven_model_generation's
``pipeline_panel.py`` (embedded mode, the ``From Data`` view).

Usage example:
    from ofact_ui.modules.manual_model_generation.layout import create_layout

    app.layout = create_layout()
"""

from dash import html
from dash.development.base_component import Component


def create_layout(standalone: bool = True) -> Component:
    """Return the manual_model_generation top-level layout fragment.

    In standalone mode the full parameter-editing panel is rendered. In
    embedded mode (``standalone=False``) the panel lives in data_driven_model_generation's
    pipeline panel, so an empty div is returned here.
    """
    if standalone:
        from .panel import model_adaption_panel

        return model_adaption_panel()
    return html.Div()
