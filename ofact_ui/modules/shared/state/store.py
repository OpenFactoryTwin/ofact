# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Shared dcc.Store ID constants (ADR 0003).

This file declares the canonical IDs for stores that are read/written by two
or more modules. Module-local stores are owned by each module's
``get_stores()`` and are not declared here.

Usage example:
    from ofact_ui.modules.shared.state.store import STORE_PROJECT

    project_store = dcc.Store(id=STORE_PROJECT, storage_type="session")
"""

STORE_PROJECT = "shared-project"
STORE_STATE_MODEL_REF = "shared-state-model-ref"

# Unsaved-changes guard (ADR 0049): the dirty flag per surface (key = the
# surface's save-button id), the deferred navigation target the guard stores
# while the popup is open, and the popup's save request to the dirty surface.
STORE_DIRTY = "shared-dirty"
STORE_UNSAVED_PENDING = "shared-unsaved-pending"
STORE_SAVE_REQUEST = "shared-save-request"
