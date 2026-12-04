# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Model adaption Dash module (plugin).

Exposes the ADR 0003 plugin interface ``create_layout``,
``register_callbacks`` and ``get_stores`` so the module runs both standalone
(``standalone=True``, the ``Manually`` view) and embedded inside
data_driven_model_generation's ``From Data`` view (``standalone=False``).

Usage example:
    from ofact_ui.modules.manual_model_generation import create_layout
    from ofact_ui.modules.manual_model_generation import register_callbacks
    from ofact_ui.modules.manual_model_generation import get_stores

    app.layout = create_layout()
    register_callbacks(app)
"""

from .register import register_callbacks
from .layout import create_layout
from .stores import get_stores

__all__ = ["create_layout", "register_callbacks", "get_stores"]
