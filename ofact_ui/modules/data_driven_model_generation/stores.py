# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the store declaration of the data_driven_model_generation plugin.

Returns the ``dcc.Store`` components owned by the data_driven_model_generation module
(ADR 0003 store ownership). The layout files are the single source of truth;
``get_stores`` builds the layout and collects the ``mg-store-*`` instances
from the component tree. Shared stores (project, state-model reference) live
in ``modules/shared/state/store.py``; the ``fl-*`` factory stores belong to
the factory_visualization module and are excluded by the ``mg-store-*``
prefix filter.

Usage example:
    from ofact_ui.modules.data_driven_model_generation.stores import get_stores

    stores = get_stores()
"""

from dash import dcc
from dash.development.base_component import Component

from .layout import create_layout


def get_stores() -> list[dcc.Store]:
    """Return the module-local dcc.Store components of data_driven_model_generation."""
    layout = create_layout()
    components = _walk(layout)
    mg_stores = [c for c in components if isinstance(c, dcc.Store)]
    return [
        s for s in mg_stores if isinstance(s.id, str) and s.id.startswith("mg-store-")
    ]


def _walk(component: Component) -> list[Component]:
    """Return all Dash components in the subtree, depth-first."""
    found = [component]
    children = getattr(component, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            if isinstance(child, Component):
                found.extend(_walk(child))
    elif isinstance(children, Component):
        found.extend(_walk(children))
    return found
