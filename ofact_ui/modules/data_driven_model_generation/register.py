# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the callback registration of the data_driven_model_generation plugin.

The ``callbacks/*.py`` modules bind their ``@app.callback`` decorators to
the module-global Dash instance in ``dash_app`` at import time, so importing
the package is what registers them. This wrapper keeps the ADR 0003
``register_callbacks(app)`` contract without re-implementing registration
logic.

Usage example:
    from ofact_ui.modules.data_driven_model_generation import register_callbacks

    register_callbacks(app)
"""

from dash import Dash


def register_callbacks(app: Dash, standalone: bool = True) -> None:
    """Register all data_driven_model_generation callbacks on *app*.

    The callback modules bind to the module-global instance
    ``dash_app.app`` via relative imports. Importing ``callbacks``
    triggers the ``@app.callback`` decorators at module load time.

    When *standalone* is False the in-module project picker is never
    shown (the sidebar owns project selection).
    """
    from . import callbacks  # noqa: F401

    from .callbacks import file_callbacks

    file_callbacks.STANDALONE = standalone
