# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the unsaved-changes guard (ADR 0049).

Usage example:
    pytest -q ofact_ui/tests/modules/shared/test_unsaved.py
"""

import layout
import json

import dash
import pytest
from dash import dcc, html, Input, Output
from dash.exceptions import PreventUpdate
from dash.development.base_component import Component

from ofact_ui.modules.shared import unsaved
from ofact_ui.modules.shared.state.store import (
    STORE_DIRTY,
    STORE_SAVE_REQUEST,
    STORE_UNSAVED_PENDING,
)


# ── payload helpers ───────────────────────────────────────────────────────────


def test_mark_and_clean_one_key_at_a_time():
    dirty = unsaved.mark_dirty(None, "sa-s1-sc-save")
    assert dirty == {"sa-s1-sc-save": True}
    dirty = unsaved.mark_dirty(dirty, "mg-btn-save-col")
    assert unsaved.is_dirty(dirty)
    assert unsaved.dirty_keys(dirty) == ["mg-btn-save-col", "sa-s1-sc-save"]
    dirty = unsaved.mark_clean(dirty, "sa-s1-sc-save")
    assert dirty == {"mg-btn-save-col": True}
    dirty = unsaved.mark_clean(dirty, "mg-btn-save-col")
    assert dirty == {} and not unsaved.is_dirty(dirty)


def test_is_dirty_treats_falsy_flags_and_none_as_clean():
    assert not unsaved.is_dirty(None)
    assert not unsaved.is_dirty({})
    assert not unsaved.is_dirty({"mg-btn-save-col": False})


def test_request_lifecycle_from_popup_to_acknowledged_save():
    dirty = {"sa-s1-sc-save": True, "sa-s2-sc-save": True}
    request = unsaved.request_save(dirty)
    assert unsaved.requested_keys(request) == ["sa-s1-sc-save", "sa-s2-sc-save"]
    request = unsaved.request_done(request, "sa-s1-sc-save")
    assert unsaved.requested_keys(request) == ["sa-s2-sc-save"]
    request = unsaved.request_done(request, "sa-s2-sc-save")
    assert request is None


def test_keys_missing_save_waits_for_the_still_dirty_keys():
    request = unsaved.request_save({"sa-s1-sc-save": True, "sa-s2-sc-save": True})
    assert unsaved.keys_missing_save(request, {"sa-s1-sc-save": True}) == [
        "sa-s1-sc-save"
    ]
    assert unsaved.keys_missing_save(request, {}) == []


def test_pending_payload_round_trip():
    pending = unsaved.pending_for("/model-generation")
    assert pending == {"kind": "nav", "pathname": "/model-generation"}
    assert unsaved.pending_kind(pending) == "nav"
    assert unsaved.pending_pathname(pending) == "/model-generation"
    assert unsaved.pending_pathname(None) is None


def test_pending_action_carries_the_owning_modules_switch():
    pending = unsaved.pending_action({"action": "mg-ma-load", "file": "m.pkl"})
    assert pending == {"kind": "action", "action": "mg-ma-load", "file": "m.pkl"}
    assert unsaved.pending_kind(pending) == "action"
    assert unsaved.pending_pathname(pending) is None


def test_pending_kind_reads_legacy_payloads_as_nav():
    assert unsaved.pending_kind({"pathname": "/x"}) == "nav"
    assert unsaved.pending_kind(None) == "nav"


# ── shell layout (stores + guard popup) ────────────────────────────────────────


def _walk(component):
    """All components of the tree, depth-first."""
    yield component
    children = getattr(component, "children", None)
    if isinstance(children, Component):
        yield from _walk(children)
    elif isinstance(children, list):
        for child in children:
            if isinstance(child, Component):
                yield from _walk(child)


def _store_ids(shell):
    return {comp.id for comp in _walk(shell) if isinstance(comp, dcc.Store) and comp.id}


def test_guard_stores_are_mounted_in_the_shell():
    assert {
        STORE_DIRTY,
        STORE_UNSAVED_PENDING,
        STORE_SAVE_REQUEST,
        "last-routed-path",
    } <= _store_ids(layout.create_layout())


def _label_text(children) -> str:
    """The text of component children, flattened depth-first."""
    if isinstance(children, str):
        return children
    if isinstance(children, list):
        return " ".join(_label_text(c) for c in children)
    if isinstance(children, Component):
        return _label_text(getattr(children, "children", None))
    return ""


def test_guard_popup_mounts_closed_with_three_choices():
    modal = layout.unsaved_guard_modal()
    assert modal.id == layout.UNSAVED_MODAL_ID
    assert modal.is_open is False
    buttons = {
        getattr(b, "id", None): _label_text(b.children)
        for b in _walk(modal)
        if type(b).__name__ == "Button"
    }
    assert buttons[layout.UNSAVED_SAVE_ID].count("Save") == 1
    assert buttons[layout.UNSAVED_IGNORE_ID].count("Ignore") == 1
    assert buttons[layout.UNSAVED_CANCEL_ID].count("Cancel") == 1


def test_guard_popup_is_part_of_the_shell():
    shell = layout.create_layout()
    assert any(
        getattr(comp, "id", None) == layout.UNSAVED_MODAL_ID for comp in _walk(shell)
    )


# ── button watch (ADR 0049 revision 2026-11-28) ───────────────────────────────


def test_is_mount_fire_detects_a_clickless_requestless_invocation():
    """Only a click-less and request-less invocation is a renderer mount-fire."""
    assert unsaved.is_mount_fire(None, None) is True
    assert unsaved.is_mount_fire(None, {}) is True
    # a dbc.Button(n_clicks=0) mounts with 0
    assert unsaved.is_mount_fire(0, None) is True
    assert unsaved.is_mount_fire(1, None) is False
    assert unsaved.is_mount_fire(2, {"keys": ["mg-btn-save-src"]}) is False


@pytest.mark.parametrize("default", [None, 0])
def test_register_button_watch_stays_idle_on_a_renderer_mount_fire(default):
    """A page-mount fires the watch with the button's layout default (None).

    ``prevent_initial_call=True`` does not suppress these fires — the output
    (the shell dirty store) lives outside the mounted page chunk — so the
    body-side guard keeps the surface clean.
    """
    app = dash.Dash("test-button-watch-mount")

    @app.callback(Output(STORE_DIRTY, "data"), Input("base-trigger", "n_clicks"))
    def _base(_):
        return {}

    app.layout = html.Div(
        [
            html.Button(id="mg-btn-add-src"),
            html.Button(id="base-trigger"),
            dcc.Store(id=STORE_DIRTY),
        ]
    )
    unsaved.register_button_watch(app, "mg-btn-add-src", "mg-btn-save-src")

    client = app.server.test_client()
    deps = json.loads(client.get("/_dash-dependencies").data)
    dep = next(
        d for d in deps if d["inputs"] and d["inputs"][0]["id"] == "mg-btn-add-src"
    )

    body = {
        "output": dep["output"],
        "outputs": {"id": STORE_DIRTY, "property": "data"},
        "inputs": [
            {
                "id": "mg-btn-add-src",
                "property": "n_clicks",
                "value": default,
            }
        ],
        "changedPropIds": ["mg-btn-add-src.n_clicks"],
        "state": [{"id": STORE_DIRTY, "property": "data", "value": {}}],
    }
    resp = client.post("/_dash-update-component", json=body)
    assert resp.status_code == 204


def test_single_trigger_suppresses_a_multi_input_fire():
    """Renderer page-mounts deliver every appearing input at once.

    Only a single-prop change is a user edit; the mount-fire (and a
    population write) changes several inputs in one invocation and the
    watch must stay idle for it.
    """
    app = dash.Dash("test-single-trigger")

    @app.callback(
        Output(STORE_DIRTY, "data"),
        Input("edit-a", "value"),
        Input("edit-b", "value"),
        prevent_initial_call=True,
    )
    def _watch(_a, _b):
        if not unsaved.single_trigger():
            raise PreventUpdate
        return unsaved.mark_dirty(None, "the-save-button")

    app.layout = html.Div(
        [
            dcc.Input(id="edit-a"),
            dcc.Input(id="edit-b"),
            dcc.Store(id=STORE_DIRTY),
        ]
    )
    client = app.server.test_client()
    deps = json.loads(client.get("/_dash-dependencies").data)
    dep = next(d for d in deps if d["inputs"] and d["inputs"][0]["id"] == "edit-a")

    def post(changed):
        body = {
            "output": dep["output"],
            "outputs": {"id": STORE_DIRTY, "property": "data"},
            "inputs": [
                {"id": i["id"], "property": i["property"], "value": "x"}
                for i in dep["inputs"]
            ],
            "changedPropIds": changed,
        }
        return client.post("/_dash-update-component", json=body)

    # both appearing inputs at once: a renderer mount-fire
    assert post(["edit-a.value", "edit-b.value"]).status_code == 204
    # one changed prop: a user edit
    resp = post(["edit-a.value"])
    assert json.loads(resp.data)["response"][STORE_DIRTY]["data"] == {
        "the-save-button": True
    }


def test_register_button_watch_marks_the_surface_dirty():
    """A click on a registered structural-edit button marks its surface dirty.

    The tiny app needs one non-duplicate `shared-dirty` writer before the
    helper's `allow_duplicate` callback may register (Dash constraint).
    """
    app = dash.Dash("test-button-watch")

    @app.callback(Output(STORE_DIRTY, "data"), Input("base-trigger", "n_clicks"))
    def _base(_):
        return {}

    app.layout = html.Div(
        [
            html.Button(id="mg-btn-add-src"),
            html.Button(id="base-trigger"),
            dcc.Store(id=STORE_DIRTY),
        ]
    )
    unsaved.register_button_watch(app, "mg-btn-add-src", "mg-btn-save-src")

    client = app.server.test_client()
    deps = json.loads(client.get("/_dash-dependencies").data)
    dep = next(
        d for d in deps if d["inputs"] and d["inputs"][0]["id"] == "mg-btn-add-src"
    )

    def items(entries):
        values = {"mg-btn-add-src.n_clicks": 1, f"{STORE_DIRTY}.data": {}}
        return [
            {
                "id": e["id"],
                "property": e["property"],
                "value": values[f"{e['id']}.{e['property']}"],
            }
            for e in entries
        ]

    body = {
        "output": dep["output"],
        # Single-output callbacks take one spec dict, not a list (Dash 4.4.1)
        "outputs": {"id": STORE_DIRTY, "property": "data"},
        "inputs": items(dep["inputs"]),
        "changedPropIds": ["mg-btn-add-src.n_clicks"],
        "state": items(dep.get("state", [])),
    }
    resp = client.post("/_dash-update-component", json=body)
    result = json.loads(resp.data)["response"][STORE_DIRTY]["data"]
    assert result == {"mg-btn-save-src": True}
