# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the layout factory of the scenario_analytics plugin.

After the ADR 0007 split (T-0030), the full LayoutBuilder layout is owned by
``scenario_management``. ``scenario_analytics`` returns an empty Div because
its callbacks render content into placeholder containers that live in the
SM-owned layout. The ``DashboardEngine`` is still built lazily once
(``_engine()``) and shared with ``register.py``, ``stores.py`` and
``run_standalone.py``.

Usage example:
    from ofact_ui.modules.scenario_analytics.layout import create_layout

    app.layout = create_layout()
"""

import functools
from pathlib import Path
from typing import TYPE_CHECKING

from dash.development.base_component import Component

if TYPE_CHECKING:
    from .engine import DashboardEngine

_CONFIG_PATH = Path(__file__).parent / "dashboard_config.yaml"


@functools.lru_cache(maxsize=1)
def _engine() -> "DashboardEngine":
    """Build the scenario_analytics engine once and cache it."""
    from .engine import DashboardEngine

    return DashboardEngine(config_path=str(_CONFIG_PATH))


def create_layout(standalone: bool = True) -> Component:
    """Delegate to scenario_management's layout.

    After the ADR 0007 split (T-0030 + T-0031) the full LayoutBuilder layout
    is owned by ``scenario_management``; analytics callbacks render content
    into placeholder containers in the SM layout. This function delegates
    so callers that still import from ``scenario_analytics`` get the real
    layout.
    """
    from ofact_ui.modules.scenario_management.layout import (
        create_layout as sm_create_layout,
    )

    return sm_create_layout(standalone=standalone)
