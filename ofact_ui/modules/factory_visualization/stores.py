# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the store declaration of the factory_visualization plugin.

Returns the ``dcc.Store`` components owned by the factory_visualization module
(ADR 0003 store ownership): the postMessage bridge state mirrors and the
playback speed store (T-0023). Shared stores (project, state-model reference)
live in ``modules/shared/state/store.py``.

Usage example:
    from ofact_ui.modules.factory_visualization.stores import get_stores

    stores = get_stores()
"""

from dash import dcc

from .layout import _create_stores


def get_stores() -> list[dcc.Store]:
    """Return the fv-local dcc.Store components of factory_visualization."""
    return _create_stores()
