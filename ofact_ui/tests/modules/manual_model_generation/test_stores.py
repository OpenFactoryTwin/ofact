# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the store declaration test suite for the mad level 3 view.

Covers the ADR 0003 plugin contract of ``stores.get_stores``: the three
panel-local ``mg-ma-store-*`` ids, their initial data, unique ids and the
factory semantics (fresh instances per call) that the panel embedding
relies on. The refresh store is owned by the shared header component and
pinned in ``test_manually_header.py``.

Usage example:
    python -m pytest ofact_ui/tests/modules/manual_model_generation/test_stores.py -q
"""

from __future__ import annotations

from dash import dcc

from ofact_ui.modules.manual_model_generation.stores import get_stores


def test_get_stores_declares_the_three_panel_local_stores():
    assert [store.id for store in get_stores()] == [
        "mg-ma-store-rc",
        "mg-ma-store-selected-process",
        "mg-ma-store-pending-edit",
    ]


def test_all_declared_components_are_dcc_stores():
    assert all(isinstance(store, dcc.Store) for store in get_stores())


def test_rc_selected_process_and_pending_edit_stores_default_to_none():
    stores = {s.id: s for s in get_stores()}
    assert stores["mg-ma-store-rc"].data is None
    assert stores["mg-ma-store-selected-process"].data is None
    assert stores["mg-ma-store-pending-edit"].data is None


def test_each_call_returns_fresh_instances():
    first = get_stores()
    second = get_stores()
    assert [s.id for s in first] == [s.id for s in second]
    assert all(a is not b for a, b in zip(first, second))


def test_store_ids_are_unique():
    ids = [store.id for store in get_stores()]
    assert len(ids) == len(set(ids))
