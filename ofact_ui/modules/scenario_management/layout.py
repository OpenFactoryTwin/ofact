# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the layout factory of the scenario_management plugin.

SM owns the full LayoutBuilder layout (ADR 0007). The engine is shared with
scenario_analytics (temporary coupling until T-0031).

Usage example:
    from ofact_ui.modules.scenario_management.layout import create_layout

    app.layout = create_layout()
"""

from dash.development.base_component import Component

from ofact_ui.modules.scenario_analytics.layout import _engine


def create_layout(standalone: bool = True) -> Component:
    """Return the scenario_management top-level layout fragment.

    When *standalone* is False the in-module project picker starts hidden
    and its show-callback never un-hides it (the sidebar owns selection).
    """
    from ofact_ui.modules.scenario_analytics.layouts.builder import LayoutBuilder

    engine = _engine()
    return LayoutBuilder(engine.config, None, standalone=standalone).build()
