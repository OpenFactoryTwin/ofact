# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the StateModel adaption chat of the Factotum (ADR 0043, T-0195).

The current StateModel is the hand-made t_shirt factory; the LLM is a stub.

Usage example:
    pytest -q ofact_ui/tests/modules/factotum/test_adaption_chat.py
"""

import json
from pathlib import Path

import pytest

from ofact.planning_services.scenario_generation.adaption_proposals import (
    NewResourceProposal,
)
from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.agent_control_v2.config.default_scenario import (
    derive_scenario_config,
)
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.factotum.agent import adaption_reply, apply_adaption
from ofact_ui.modules.factotum.panel import chat_window
from ofact_ui.modules.shared import current_agent_model, current_state_model

_FACTORY = (
    Path(__file__).resolve().parents[4]
    / "projects/t_shirt/models/state/t_shirt_factory.xlsx"
)


class _NoLLM:
    def complete(self, messages, **kwargs):
        return json.dumps({"kind": "unsupported"})


def _load():
    return deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )


@pytest.fixture
def current():
    state_model = _load()
    current_state_model.set_current(state_model, "t_shirt_factory", _FACTORY)
    current_agent_model.clear()
    yield state_model
    current_state_model.clear()
    current_agent_model.clear()


def _names(state_model) -> set:
    return {
        r.external_identifications["static_model"][0].lstrip("_")
        for r in state_model.get_all_resources()
    }


def _ids(component) -> set:
    found = {getattr(component, "id", None)}
    children = getattr(component, "children", None)
    for child in children if isinstance(children, list) else [children]:
        if child is not None and not isinstance(child, str):
            found |= _ids(child)
    return found


def test_chat_has_the_adaption_store_and_buttons():
    assert {
        "factotum-store-adaption",
        "factotum-adaption-actions",
        "factotum-btn-apply-adaption",
        "factotum-btn-discard-adaption",
    } <= _ids(chat_window())


def test_request_gives_a_proposal_and_changes_nothing(current):
    before = _names(current)
    text, payload = adaption_reply("Füge einen zweiten DTG-Drucker hinzu", _NoLLM())
    assert payload == {
        "kind": "new_resource",
        "name": "dtg_printer2_ws",
        "template": "dtg_printer_ws",
    }
    assert "dtg_printer2_ws" in text
    assert _names(current) == before


def test_unsupported_kind_is_answered_without_proposal(current):
    text, payload = adaption_reply("Lege ein neues Produkt an", _NoLLM())
    assert payload == {} and "noch nicht" in text


def test_other_text_goes_to_the_normal_reply(current):
    assert adaption_reply("Wie starte ich die Pipeline?", _NoLLM()) is None


def test_no_current_model_goes_to_the_normal_reply():
    current_state_model.clear()
    assert adaption_reply("zweiter DTG-Drucker", _NoLLM()) is None


def test_confirm_applies_like_the_card_and_marks_unsaved(current):
    _, payload = adaption_reply("zweiter DTG-Drucker", _NoLLM())
    answer = apply_adaption(payload)
    card = _load()
    NewResourceProposal(name="dtg_printer2_ws", template="dtg_printer_ws").apply(
        StateModelAdaption(card)
    )
    assert _names(current) == _names(card)
    ref = current_state_model.get_current_ref()
    assert not current_state_model.describe(ref).saved
    assert "Übernommen" in answer


def test_confirm_lets_the_current_agent_model_follow(current):
    agents = derive_scenario_config(current, "t", "t.xlsx").to_dict()["agents"]
    current_agent_model.set_current(agents, "t_shirt_factory")
    _, payload = adaption_reply("zweiter DTG-Drucker", _NoLLM())
    apply_adaption(payload)
    pools = [
        [name.lstrip("_") for name in agent["resources"]]
        for agent in current_agent_model.get_current().agents["resource_agents"]
    ]
    assert any({"dtg_printer_ws", "dtg_printer2_ws"} <= set(pool) for pool in pools)


def test_confirm_twice_does_not_add_twice(current):
    _, payload = adaption_reply("zweiter DTG-Drucker", _NoLLM())
    apply_adaption(payload)
    answer = apply_adaption(payload)
    assert "Nicht übernommen" in answer
    assert sorted(_names(current)).count("dtg_printer2_ws") == 1
