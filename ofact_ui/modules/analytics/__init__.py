# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Analytics Dash module (plugin).

Exposes the ADR 0003 plugin interface. Analytics owns the
simulation→results→KPI/visualization pipeline (per ADR 0007). The
``create_layout()`` returns an empty ``html.Div()`` — the visible layout
is owned by ``scenario_management`` (the ``LayoutBuilder``); analytics
content is callback-rendered into SM's placeholder containers.

Usage example:
    from ofact_ui.modules.analytics import create_layout
    from ofact_ui.modules.analytics import register_callbacks
    from ofact_ui.modules.analytics import get_stores

    register_callbacks(app)
"""

from .layout import create_layout
from .register import register_callbacks
from .stores import get_stores

__all__ = ["create_layout", "register_callbacks", "get_stores"]
