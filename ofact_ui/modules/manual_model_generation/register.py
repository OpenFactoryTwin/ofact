# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the callback registration of the manual_model_generation plugin.

The ``callbacks`` module binds its ``@app.callback`` decorators to the
module-global Dash instance in ``data_driven_model_generation.dash_app`` at import time,
so importing the module is what registers them. This wrapper keeps the
ADR 0003 ``register_callbacks(app)`` contract.

Usage example:
    from ofact_ui.modules.manual_model_generation import register_callbacks

    register_callbacks(app)
"""


def register_callbacks(app: object, standalone: bool = True) -> None:
    """Register all manual_model_generation callbacks on *app*.

    Importing :mod:`.callbacks` binds the module-level ``@app.callback``
    decorators to ``data_driven_model_generation.dash_app.app``. The *standalone* flag is
    accepted for interface compliance — the module-local StateModel picker
    reads the shared project store either way, so registration is an
    import no-op.
    """
    from . import callbacks  # noqa: F401
    # resource_duplication keeps no callbacks on this page anymore: the
    # "duplicate resource" dialog moved to the Scenario Analytics
    # Resource Area (E-018); only its pure helpers stay in this module.
