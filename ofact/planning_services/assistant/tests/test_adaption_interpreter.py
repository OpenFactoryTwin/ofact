# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the Factotum adaption interpreter and applying its proposals (ADR 0043).

The fixture is the hand-made t_shirt StateModel; the LLM is a stub at the client
boundary (no network call).

Usage example:
    pytest -q ofact/planning_services/assistant/tests/test_adaption_interpreter.py
"""

import json

import pytest

from ofact.paths import ROOT_DIR
from ofact.planning_services.assistant.adaption_interpreter import (
    interpret_adaption,
    new_resource_name,
)
from ofact.planning_services.assistant.apply import apply_adaption_proposals
from ofact.planning_services.scenario_generation.adaption_proposals import (
    NewResourceProposal,
)
from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.repository_services.persistence import deserialize_state_model

_FACTORY = ROOT_DIR / "projects/t_shirt/models/state/t_shirt_factory.xlsx"


class _StubLLM:
    """Client boundary stub: returns a fixed answer and records the request."""

    def __init__(self, answer: dict):
        self.answer = answer
        self.messages = None

    def complete(self, messages, **kwargs):
        self.messages = messages
        return json.dumps(self.answer)


@pytest.fixture
def state_model():
    return deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )


def _names(state_model) -> set:
    return {
        r.external_identifications["static_model"][0].lstrip("_")
        for r in state_model.get_all_resources()
    }


def test_second_dtg_printer_is_a_new_resource_from_the_template(state_model):
    result = interpret_adaption("Füge einen zweiten DTG-Drucker hinzu", state_model)
    assert result.origin == "deterministic"
    assert (result.proposal.template, result.proposal.name) == (
        "dtg_printer_ws",
        "dtg_printer2_ws",
    )
    assert result.proposal.validate(state_model) == []


def test_new_product_is_recognised_as_not_supported(state_model):
    result = interpret_adaption("Lege ein neues Produkt Hoodie an", state_model)
    assert (result.proposal, result.kind) == (None, "new_product")
    assert "not supported" in result.message


def test_no_rule_and_no_llm_gives_no_proposal(state_model):
    result = interpret_adaption("Wie spät ist es?", state_model)
    assert (result.proposal, result.origin) == (None, "none")


def test_llm_fallback_fills_the_proposal(state_model):
    llm = _StubLLM({"kind": "new_resource", "template": "screen_printer_ws"})
    result = interpret_adaption(
        "Wir brauchen mehr Siebdruck-Kapazität", state_model, llm
    )
    assert result.origin == "llm"
    assert (result.proposal.template, result.proposal.name) == (
        "screen_printer_ws",
        "screen_printer2_ws",
    )
    assert "screen_printer_ws" in llm.messages[0]["content"]


def test_llm_with_an_unknown_resource_gives_no_proposal(state_model):
    llm = _StubLLM({"kind": "new_resource", "template": "laser_ws"})
    result = interpret_adaption("Wir brauchen einen Laser", state_model, llm)
    assert result.proposal is None and "unknown resource" in result.message


def test_chit_chat_is_not_sent_to_the_llm(state_model):
    llm = _StubLLM({"kind": "new_resource", "template": "dtg_printer_ws"})
    assert interpret_adaption("Danke dir!", state_model, llm).proposal is None
    assert llm.messages is None


def test_llm_without_adaption_kind_passes_the_text_on(state_model):
    llm = _StubLLM({"kind": "unsupported", "template": None})
    result = interpret_adaption("Welche Station ist ausgelastet?", state_model, llm)
    assert (result.proposal, result.kind, result.message) == (None, None, "")


def test_new_names_skip_names_in_use(state_model):
    StateModelAdaption(state_model).duplicate_resource(
        "dtg_printer_ws", "dtg_printer2_ws"
    )
    assert new_resource_name("dtg_printer_ws", state_model) == "dtg_printer3_ws"


def test_applying_works_like_the_card(state_model):
    proposal = interpret_adaption("zweiter DTG-Drucker", state_model).proposal
    apply_adaption_proposals(state_model, [proposal])
    card = deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )
    NewResourceProposal(name="dtg_printer2_ws", template="dtg_printer_ws").apply(
        StateModelAdaption(card)
    )
    assert _names(state_model) == _names(card)


def test_applying_refuses_findings_without_change(state_model):
    before = _names(state_model)
    with pytest.raises(ValueError, match="already in use"):
        apply_adaption_proposals(
            state_model,
            [NewResourceProposal(name="dtg_printer_ws", template="screen_printer_ws")],
        )
    assert _names(state_model) == before
