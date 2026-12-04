# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the store declaration of the scenario_analytics plugin.

After the ADR 0007 split (T-0030 + T-0031), scenario_analytics is a thin
compatibility wrapper. Store ownership is split: scenario_management owns
the non-factory stores plus ``sa-settings-state-store``; analytics owns
``sa-data-viewer-current-prefix`` and ``sa-order-pool-viewer-current-prefix``.
This function combines both.

Usage example:
    from ofact_ui.modules.scenario_analytics.stores import get_stores

    stores = get_stores()
"""

from dash import dcc


def get_stores() -> list[dcc.Store]:
    """Return scenario_management + analytics stores combined."""
    from ofact_ui.modules.analytics import get_stores as an_get_stores
    from ofact_ui.modules.scenario_management import get_stores as sm_get_stores

    return sm_get_stores() + an_get_stores()
