# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the generic proposal card of the Factotum (ADR 0044, T-0221).

Usage example:
    pytest -q ofact_ui/tests/modules/factotum/test_proposal_card.py
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import pytest

from ofact.planning_services.scenario_generation import adaption_proposals as ap
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.factotum.agent import apply_adaption, proposal_card_data
from ofact_ui.modules.factotum.panel import proposal_card
from ofact_ui.modules.shared import current_agent_model, current_state_model

_FACTORY = (
    Path(__file__).resolve().parents[4]
    / "projects/t_shirt/models/state/t_shirt_factory.xlsx"
)
_PAYLOAD = {
    "kind": "new_resource",
    "name": "dtg_printer2_ws",
    "template": "dtg_printer_ws",
}


@dataclass
class _Note(ap.StateModelAdaptionProposal):
    """Attach a note to the StateModel.

    Attributes:
        text: The note.
    """

    kind: ClassVar[str] = "note_t0221"
    text: str

    def validate(self, state_model):
        return []

    def apply(self, adaption):
        pass


@pytest.fixture
def note_kind():
    ap.register_kind(_Note)
    yield
    ap._KINDS.pop("note_t0221")


def _texts(component) -> list[str]:
    found = [component] if isinstance(component, str) else []
    children = getattr(component, "children", None)
    for child in children if isinstance(children, list) else [children]:
        if child is not None:
            found += _texts(child)
    return found


def test_card_follows_the_schema_of_the_kind():
    card = proposal_card_data(_PAYLOAD)
    assert card["title"].startswith("Vorschlag – A new resource")
    assert [row[0] for row in card["rows"]] == ["name", "template"]
    assert card["rows"][1][2].startswith("Existing resource to copy")


def test_card_renders_title_values_and_meanings():
    texts = _texts(proposal_card(proposal_card_data(_PAYLOAD)))
    assert "dtg_printer_ws" in texts
    assert any(t.startswith("Static model name") for t in texts)


def test_unknown_kind_is_shown_with_its_raw_parameters():
    card = proposal_card_data({"kind": "teleport", "where": "moon"})
    assert card == {"title": "Vorschlag – teleport", "rows": [("where", "moon", "")]}


def test_a_new_kind_gets_a_card_without_extra_code(note_kind):
    card = proposal_card_data({"kind": "note_t0221", "text": "check DTG"})
    assert card["title"] == "Vorschlag – Attach a note to the StateModel."
    assert card["rows"] == [("text", "check DTG", "The note.")]


def test_a_kind_without_name_is_confirmed_generically(note_kind):
    state_model = deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )
    current_state_model.set_current(state_model, "t_shirt_factory", _FACTORY)
    current_agent_model.clear()
    try:
        answer = apply_adaption({"kind": "note_t0221", "text": "check DTG"})
    finally:
        current_state_model.clear()
    assert answer.startswith("Übernommen: note_t0221")


def test_old_single_payload_is_a_queue_of_one():
    from ofact_ui.modules.factotum.agent import proposal_queue

    assert proposal_queue(_PAYLOAD) == [_PAYLOAD]
    assert proposal_queue(None) == []


def test_button_label_follows_the_proposal():
    from ofact_ui.modules.factotum.agent import button_label

    assert button_label(_PAYLOAD) == "Übernehmen"
    assert button_label({"kind": "simulate_variant"}) == "Simulieren"


def test_proposals_are_decided_in_order():
    from ofact_ui.modules.factotum.agent import decide_first

    verification = {"kind": "simulate_variant", "column": "S1", "adaption": _PAYLOAD}
    answer, rest, check_id = decide_first([_PAYLOAD, verification], confirm=False)
    assert answer.startswith("Verworfen")
    assert rest == [verification] and check_id is None
    assert "Nächster Vorschlag: Prüfung per Simulation – Spalte S1" in answer


def test_every_proposal_of_an_answer_is_returned(note_kind):
    from ofact.cross_cutting.llm.model import (
        AssistantReply,
        ScriptedLLM,
        ToolCall,
    )
    from ofact_ui.modules.factotum.agent import assistant_reply

    state_model = deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )
    current_state_model.set_current(state_model, "t_shirt_factory", _FACTORY)

    def propose(text):
        return ToolCall(
            text,
            "propose_adaption",
            {"kind": "note_t0221", "parameters": {"text": text}},
        )

    llm = ScriptedLLM(
        [
            AssistantReply(tool_calls=(propose("a"), propose("b"))),
            AssistantReply(text="two notes"),
        ]
    )
    try:
        _, _, _, payloads = assistant_reply("?", [], llm=llm)
    finally:
        current_state_model.clear()
    assert [p["text"] for p in payloads] == ["a", "b"]


def test_card_shows_the_warning_of_a_station_storage_copy():
    state_model = deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )
    current_state_model.set_current(state_model, "t_shirt_factory", _FACTORY)
    try:
        card = proposal_card_data(
            {
                "kind": "new_resource",
                "name": "white_color_buffer2_s",
                "template": "white_color_buffer_s",
            }
        )
    finally:
        current_state_model.clear()
    assert "station 'screen_printer_ws'" in card["warnings"][0]
    assert any("⚠" in text for text in _texts(proposal_card(card)))
