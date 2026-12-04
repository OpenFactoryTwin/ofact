# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the store declaration of the analytics plugin.

Per ADR 0007, analytics owns the two static stores that track the
currently-selected viewer prefix (data viewer + order pool viewer). All
scenario-column stores come from the ``LayoutBuilder`` and are owned by
``scenario_management``; the ``fl-*`` factory stores belong to
``factory_visualization``.

Usage example:
    from ofact_ui.modules.analytics.stores import get_stores

    stores = get_stores()
"""

from dash import dcc


def get_stores() -> list[dcc.Store]:
    """Return the module-local dcc.Store components of analytics."""
    return [
        dcc.Store(id="sa-data-viewer-current-prefix", data=None),
        dcc.Store(id="sa-order-pool-viewer-current-prefix", data=None),
    ]
