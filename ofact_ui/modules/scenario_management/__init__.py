# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the scenario_management module package (ADR 0003 plugin).

Re-exports the three-part ADR 0003 plugin interface.

Usage example:
    from ofact_ui.modules.scenario_management import (
        create_layout, register_callbacks, get_stores,
    )

    app.layout = create_layout()
    register_callbacks(app)
"""

from .layout import create_layout
from .register import register_callbacks
from .stores import get_stores

__all__ = ["create_layout", "register_callbacks", "get_stores"]
