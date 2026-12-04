# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the store declaration of the scenario_management plugin.

SM owns all non-factory stores from the LayoutBuilder plus the three
static stores (per ADR 0007). The ``fl-*`` factory stores belong to
factory_visualization and are excluded.

Usage example:
    from ofact_ui.modules.scenario_management.stores import get_stores

    stores = get_stores()
"""

from dash import dcc

from ofact_ui.modules.scenario_analytics.layout import _engine


def get_stores() -> list[dcc.Store]:
    """Return the module-local dcc.Store components of scenario_management."""
    from ofact_ui.modules.scenario_analytics.layouts.builder import LayoutBuilder

    engine = _engine()
    builder = LayoutBuilder(engine.config, None)
    stores = [
        store for store in builder._create_stores() if not _is_factory_store(store)
    ]
    stores.append(dcc.Store(id="sa-settings-state-store", data=None))
    return stores


def _is_factory_store(component: dcc.Store) -> bool:
    """Return True for ``sa-s{i}-fl-*`` stores owned by factory_visualization."""
    cid = component.id
    return isinstance(cid, str) and "-fl-" in cid
