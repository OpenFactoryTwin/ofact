# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the store declaration of the manual_model_generation plugin (ADR 0003).

Returns the ``dcc.Store`` components owned by manual_model_generation for the level
3 process model view: the right-click payload store, the selected-process
store and the pending-edit store of the edit modal. They are created here
(factory semantics, single source of truth) and embedded into the panel
layout like factory_visualization does; ``mg-ma-interval-rc`` stays a plain
layout component of the panel. The edit-refresh signal
``mg-ma-store-refresh`` is owned by the shared header component
(``components/manually_header.py``) because every picker mount needs it;
shared stores (project, state-model reference) live in
``modules/shared/state/store.py``; the ``mg-store-*`` stores stay owned by
data_driven_model_generation.

Usage example:
    from ofact_ui.modules.manual_model_generation.stores import get_stores

    stores = get_stores()
"""

from dash import dcc


def _create_stores() -> list[dcc.Store]:
    """Return fresh mad-local dcc.Store components of the level 3 view.

    Each call returns new component instances so layout embedding (panel)
    and registry reads (``get_stores``) never share mutated objects.
    """
    return [
        # Right-click payload written by the clientside poll callback
        # (paired with mg-ma-interval-rc in the panel layout).
        dcc.Store(id="mg-ma-store-rc", data=None, storage_type="session"),
        # Process name from the network graph's clickData (node click).
        dcc.Store(id="mg-ma-store-selected-process", data=None, storage_type="session"),
        # Pending edit {action, process} set by the context menu callback and
        # read by the group-to-target cascade and the apply callback (MG
        # precedent: mg-store-dag-node-key).
        dcc.Store(id="mg-ma-store-pending-edit", data=None, storage_type="session"),
    ]


def get_stores() -> list[dcc.Store]:
    """Return the module-local dcc.Store components of manual_model_generation.

    The three panel-local ``mg-ma-store-*`` stores of the level 3 process
    model view: right-click payload, selected process name and the pending
    edit (action + process) of the open edit modal. The refresh signal
    ``mg-ma-store-refresh`` is not part of them — it lives in the shared
    ``manually_header`` component.
    """
    return _create_stores()
