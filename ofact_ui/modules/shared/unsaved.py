# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the payload helpers of the unsaved-changes guard (ADR 0049).

All three guard stores hold JSON-serialisable payloads: the dirty store maps
``{surface key: True}`` (the surface key is the id of the surface's save
button), the pending store holds either ``{"kind": "nav", "pathname": ...}``
for a deferred navigation target or ``{"kind": "action", ...}`` for a
deferred in-page switch of an owning module, and the save request holds
``{"keys": [...]}`` for the surfaces the popup asked to save. These helpers
are the single place that knows these payload shapes.

Usage example:
    from ofact_ui.modules.shared.state.store import STORE_DIRTY
    from ofact_ui.modules.shared.unsaved import mark_dirty

    @app.callback(
        Output(STORE_DIRTY, "data", allow_duplicate=True),
        Input("sa-s1-factory-file", "value"),
        State(STORE_DIRTY, "data"),
        prevent_initial_call=True,
    )
    def watch(factory_file, dirty):
        return mark_dirty(dirty, "sa-s1-sc-save")
"""

from typing import Optional

from dash import Input, Output, State
from dash.exceptions import PreventUpdate

from ofact_ui.modules.shared.state.store import STORE_DIRTY


def dirty_keys(data: Optional[dict]) -> list[str]:
    """The surface keys currently marked dirty, in stable order.

    Args:
        data: The dirty store payload.

    Returns:
        The dirty surface keys, sorted for reproducibility.
    """
    return sorted(k for k, flag in (data or {}).items() if flag)


def is_dirty(data: Optional[dict]) -> bool:
    """Whether any surface is dirty — the guard asks the popup then."""
    return bool(dirty_keys(data))


def mark_dirty(data: Optional[dict], key: str) -> dict:
    """Return *data* with *key* dirty (the watchdog of that surface)."""
    return {**(data or {}), key: True}


def mark_clean(data: Optional[dict], *keys: str) -> dict:
    """Return *data* without *keys* — empty mapping when nothing is left."""
    return {k: v for k, v in (data or {}).items() if k not in keys}


def request_save(data: Optional[dict]) -> dict:
    """A save request for every dirty key of *data* (popup button "Save")."""
    return {"keys": dirty_keys(data)}


def requested_keys(data: Optional[dict]) -> list[str]:
    """The keys the popup asked to save."""
    return list((data or {}).get("keys", []))


def request_done(data: Optional[dict], key: str) -> Optional[dict]:
    """Acknowledge *key* as saved; ``None`` when no request is left."""
    keys = [k for k in requested_keys(data) if k != key]
    return {"keys": keys} if keys else None


def keys_missing_save(request: Optional[dict], dirty: Optional[dict]) -> list[str]:
    """Requested keys that are still dirty — non-empty means "keep waiting"."""
    still = set(dirty_keys(dirty))
    return [k for k in requested_keys(request) if k in still]


def pending_for(pathname: str) -> dict:
    """The pending payload for a deferred navigation target."""
    return {"kind": "nav", "pathname": pathname}


def pending_action(payload: dict) -> dict:
    """The pending payload for a deferred in-page action (ADR 0049 rollout).

    In-page switches that destroy state (the Manually StateModel picker,
    "New state model") defer through the same popup as a navigation: the
    owning module writes the action here and replays it with its own
    watcher once the popup resolved.

    Args:
        payload: The owning module's action, e.g.
            ``{"action": "mg-ma-load", "file": "model.pkl"}``.

    Returns:
        The pending store payload; ``pending_kind`` reads ``"action"``.
    """
    return {"kind": "action", **payload}


def pending_kind(data: Optional[dict]) -> str:
    """``"nav"`` or ``"action"``; payloads without a kind read as ``"nav"``."""
    return (data or {}).get("kind", "nav")


def pending_pathname(data: Optional[dict]) -> Optional[str]:
    """The deferred navigation target, or ``None`` when the popup is idle."""
    return (data or {}).get("pathname")


def is_mount_fire(clicks: Optional[int], request: Optional[dict]) -> bool:
    """True when the renderer's page-mount fired a guard callback (no user action).

    Dash 4.4.1's renderer fires every callback whose inputs are inside a newly
    mounted layout chunk — a page switch rebuilds ``page-content`` — whenever
    at least one output lives outside that chunk, which every guard writer has
    (the shell guard stores). ``prevent_initial_call=True`` does not suppress
    these: it only covers the app-start call and callbacks whose outputs enter
    the layout together with their inputs. A mount-fire delivers layout
    defaults, so the click-less, request-less invocation can never be a user
    action — save flows stay idle instead of saving, surfaces stay clean.
    The layout default is ``None`` or ``0`` (``dbc.Button(n_clicks=0)``); a
    real click is at least 1 (user, 2026-12-02: a false "unsaved" popup).
    """
    return not clicks and not requested_keys(request)


def single_trigger() -> bool:
    """True when exactly one input prop change triggered this invocation.

    Value watchers use this to tell a user edit (one prop changed) from the
    renderer's mount-fire and from population writes (several props change
    at once). Only call inside a callback; reads ``dash.ctx.triggered``.
    """
    from dash import ctx

    return len(ctx.triggered) == 1


def register_button_watch(app, button_id: str, key: str) -> None:
    """Register a tiny callback that marks *key* dirty on a button click.

    ADR 0049 (revision 2026-11-28): structural table edits performed by
    buttons (add / delete row, write-backs from modals) are server-side data
    writes the table-timestamp watchdog cannot see — each of their buttons
    marks its surface dirty directly.

    A renderer page-mount fires this watch with the button's layout default
    (``n_clicks`` ``None`` or ``0``); that invocation stays idle (see
    ``is_mount_fire``).

    Args:
        app: The Dash app (module- or shell-level).
        button_id: The mutator button id (e.g. ``mg-btn-add-src``).
        key: The surface key (the save button id it belongs to).
    """

    @app.callback(
        Output(STORE_DIRTY, "data", allow_duplicate=True),
        Input(button_id, "n_clicks"),
        State(STORE_DIRTY, "data"),
        prevent_initial_call=True,
    )
    def _mark_dirty(_, dirty, _key=key):
        if not _:
            # renderer page-mount (layout default None or 0): not a click
            raise PreventUpdate
        return mark_dirty(dirty, _key)
