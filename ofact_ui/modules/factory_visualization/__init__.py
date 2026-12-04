# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Factory visualization Dash module (plugin, React microfrontend).

Exposes the ADR 0003 plugin interface ``create_layout``, ``register_callbacks``
and ``get_stores`` so the module runs both standalone (``run_standalone.py``). The React microfrontend (T-0015) is
embedded via an ``iframe``; a ``postMessage`` bridge (clientside callbacks plus
a thin Python validator) exchanges state in both directions.

Usage example:
    from ofact_ui.modules.factory_visualization import create_layout
    from ofact_ui.modules.factory_visualization import register_callbacks

    app.layout = create_layout()
    register_callbacks(app)
"""

from .callbacks import register_callbacks
from .layout import create_layout
from .stores import get_stores

__all__ = ["create_layout", "register_callbacks", "get_stores"]
