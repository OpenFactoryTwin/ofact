# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Scenario analytics Dash module (plugin).

Exposes the ADR 0003 plugin interface so the module runs both standalone on
Port 8051 (see ``run_standalone.py``). The ``DashboardEngine`` itself stays in ``engine.py`` and is used through
the interface, not exported here.

Usage example:
    from ofact_ui.modules.scenario_analytics import create_layout
    from ofact_ui.modules.scenario_analytics import register_callbacks
    from ofact_ui.modules.scenario_analytics import get_stores

    app.layout = create_layout()
    register_callbacks(app)
"""

from .layout import create_layout
from .register import register_callbacks
from .stores import get_stores

__all__ = ["create_layout", "register_callbacks", "get_stores"]
