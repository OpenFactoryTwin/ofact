# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the panel layout test suite of the mad level 3 view.

Component tests in the ``test_components.py`` style: the panel is built with
real Dash components (no mocks) and walked like ``data_driven_model_generation/stores.py``
does. Asserted are the contract ids of the plan's id table, the embedded mad
stores with their initial data, the six pattern context menu buttons, the two
pattern modal dropdowns, the hidden defaults of menu, modal and info area and
the preserved legacy back button.

Usage example:
    python -m pytest ofact_ui/tests/modules/manual_model_generation/test_panel.py -q
"""

from __future__ import annotations

import pytest
from dash import dcc, html
from dash.development.base_component import Component

from styles import BTN_BACK
from ofact_ui.modules.manual_model_generation.panel import (
    _MENU_LABELS,
    model_adaption_panel,
)
from ofact_ui.modules.manual_model_generation.process_editing import (
    CONTEXT_MENU_OPERATIONS,
)

_EXPECTED_IDS = {
    "mg-ma-dd-state-model",
    "mg-ma-panel-new",
    "mg-ma-input-new-name",
    "mg-ma-btn-new-create",
    "mg-ma-btn-save",
    "mg-ma-msg",
    "mg-ma-node-info",
    "mg-ma-process-network",
    "mg-ma-process-overview",
    "mg-ma-interval-rc",
    "mg-ma-ctx-menu",
    "mg-ma-modal-edit",
    "mg-ma-modal-title",
    "mg-ma-modal-backdrop",
    "mg-ma-btn-apply",
    "mg-ma-btn-cancel",
    "btn-back-from-model-adaption",
}


def _walk(component: Component) -> list[Component]:
    """Return all Dash components in the subtree, depth-first."""
    found = [component]
    children = getattr(component, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            if isinstance(child, Component):
                found.extend(_walk(child))
    elif isinstance(children, Component):
        found.extend(_walk(children))
    return found


def _cid(component: Component) -> object | None:
    """Return the component id, None if the component declares none."""
    return getattr(component, "id", None)


@pytest.fixture
def panel() -> html.Div:
    return model_adaption_panel()


@pytest.fixture
def tree(panel: html.Div) -> list[Component]:
    return _walk(panel)


@pytest.fixture
def by_id(tree: list[Component]) -> dict[str, Component]:
    return {c.id: c for c in tree if isinstance(_cid(c), str)}


def test_panel_declares_all_contract_ids(by_id: dict[str, Component]):
    assert _EXPECTED_IDS <= set(by_id)


def test_literal_ids_are_unique(tree: list[Component]):
    ids = [c.id for c in tree if isinstance(_cid(c), str)]
    assert len(ids) == len(set(ids))


def test_panel_embeds_the_panel_local_stores_exactly_once(tree: list[Component]):
    """The three graph-related stores stay in the panel body.

    The refresh store is not one of them: it lives in the shared header
    (see ``test_panel_mounts_the_shared_header``) and must still appear
    exactly once in the whole panel tree. The factotum chat stores ride
    with the chat window mount.
    """
    store_ids = [c.id for c in tree if isinstance(c, dcc.Store)]
    mad_stores = [sid for sid in store_ids if sid.startswith("mg-ma-store-")]
    assert sorted(mad_stores) == [
        "mg-ma-store-loaded-ref",
        "mg-ma-store-pending-edit",
        "mg-ma-store-rc",
        "mg-ma-store-refresh",
        "mg-ma-store-selected-process",
    ]
    assert store_ids.count("mg-ma-store-refresh") == 1
    assert store_ids.count("mg-ma-store-loaded-ref") == 1


def test_panel_mounts_the_shared_header(tree: list[Component], by_id: dict):
    """The header (title, picker, create row, Save/Back, msg) is mounted once."""
    titles = [
        c for c in tree if getattr(c, "children", None) == "Manual Model Generation"
    ]
    assert len(titles) == 1
    assert type(titles[0]) is html.H3
    assert by_id["mg-ma-msg"].id == "mg-ma-msg"
    assert by_id["mg-ma-btn-save"].children == "💾  Save"
    assert by_id["btn-back-from-model-adaption"].children == "← Pipeline"


def test_panel_mounts_the_factotum_widget_and_chat(tree: list[Component], by_id: dict):
    """The Manually route carries its own agent widget plus chat window."""
    assert "factotum-btn" in by_id
    assert "factotum-chat" in by_id


def test_embedded_store_initial_data(tree: list[Component]):
    stores = {c.id: c for c in tree if isinstance(c, dcc.Store)}
    assert stores["mg-ma-store-refresh"].data == 0
    assert stores["mg-ma-store-rc"].data is None
    assert stores["mg-ma-store-selected-process"].data is None
    assert stores["mg-ma-store-pending-edit"].data is None


def test_each_panel_build_embeds_fresh_store_instances():
    first = _walk(model_adaption_panel())
    second = _walk(model_adaption_panel())
    first_stores = [c for c in first if isinstance(c, dcc.Store)]
    second_stores = [c for c in second if isinstance(c, dcc.Store)]
    assert all(a is not b for a, b in zip(first_stores, second_stores))


def test_ctx_menu_declares_pattern_buttons_for_all_six_operations(
    tree: list[Component],
):
    buttons = {
        c.id["action"]: c
        for c in tree
        if isinstance(_cid(c), dict) and c.id.get("type") == "mg-ma-ctx-btn"
    }
    assert set(buttons) == set(CONTEXT_MENU_OPERATIONS)


def test_menu_labels_match_context_menu_operations(tree: list[Component]):
    assert set(_MENU_LABELS) == set(CONTEXT_MENU_OPERATIONS)


def test_ctx_buttons_carry_their_menu_label(tree: list[Component]):
    buttons = [
        c
        for c in tree
        if isinstance(_cid(c), dict) and c.id.get("type") == "mg-ma-ctx-btn"
    ]
    assert {b.children for b in buttons} == set(_MENU_LABELS.values())


def test_edit_modal_declares_group_and_target_dropdowns(tree: list[Component]):
    dropdowns = {
        c.id["key"]: c
        for c in tree
        if isinstance(_cid(c), dict) and c.id.get("type") == "mg-ma-modal-dd"
    }
    assert set(dropdowns) == {"group", "target"}
    assert all(isinstance(dd, dcc.Dropdown) for dd in dropdowns.values())


def test_edit_modal_apply_and_cancel_are_plain_buttons(by_id: dict, tree: list):
    apply_btn = by_id["mg-ma-btn-apply"]
    cancel_btn = by_id["mg-ma-btn-cancel"]
    assert isinstance(apply_btn, html.Button)
    assert isinstance(cancel_btn, html.Button)


def test_edit_modal_card_does_not_clip_open_dropdown_menus(by_id: dict):
    modal = by_id["mg-ma-modal-edit"]
    _backdrop, card = modal.children
    assert "overflow" not in card.style
    header_band, _body, footer = card.children
    assert header_band.style["borderRadius"] == "10px 10px 0 0"
    assert footer.style["borderRadius"] == "0 0 10px 10px"


def test_menu_modal_and_node_info_are_hidden_initially(by_id: dict):
    assert by_id["mg-ma-ctx-menu"].style["display"] == "none"
    assert by_id["mg-ma-modal-edit"].style["display"] == "none"
    assert by_id["mg-ma-node-info"].style["display"] == "none"


def test_rc_interval_polls_every_200ms(by_id: dict[str, Component]):
    interval = by_id["mg-ma-interval-rc"]
    assert isinstance(interval, dcc.Interval)
    assert interval.interval == 200
    assert interval.disabled is False


def test_process_network_and_overview_are_graphs(by_id: dict[str, Component]):
    assert isinstance(by_id["mg-ma-process-network"], dcc.Graph)
    assert isinstance(by_id["mg-ma-process-overview"], dcc.Graph)


def test_back_button_is_preserved_as_in_the_legacy_panel(by_id: dict):
    back = by_id["btn-back-from-model-adaption"]
    assert back.children == "← Pipeline"
    assert back.style == BTN_BACK
