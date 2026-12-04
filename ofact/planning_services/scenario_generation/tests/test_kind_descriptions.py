# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the self-description of StateModel adaption kinds (T-0220).

Usage example:
    pytest -q ofact/planning_services/tests/test_kind_descriptions.py
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Optional

import pytest

from ofact.planning_services.scenario_generation import adaption_proposals as ap
from ofact.twin.repository_services.persistence import deserialize_state_model

_FACTORY = (
    Path(__file__).resolve().parents[4]
    / "projects/t_shirt/models/state/t_shirt_factory.xlsx"
)


@pytest.fixture(scope="module")
def state_model():
    return deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )


def test_new_resource_describes_its_parameters():
    described = ap.describe_kind("new_resource")
    properties = described["parameters"]["properties"]
    assert described["description"].startswith("A new resource")
    assert described["parameters"]["required"] == ["name"]
    assert properties["template"]["type"] == "string"
    assert properties["length"]["type"] == "number"
    assert properties["processes"] == {
        "type": "array",
        "items": {"type": "string"},
        "description": properties["processes"]["description"],
    }
    assert properties["name"]["description"] == "Static model name of the new resource."


def test_private_fields_are_not_parameters():
    properties = ap.describe_kind("new_resource")["parameters"]["properties"]
    assert not [name for name in properties if name.startswith("_")]


def test_a_new_kind_describes_itself_without_extra_code():
    @dataclass
    class _Rename(ap.StateModelAdaptionProposal):
        """Rename a Resource.

        Attributes:
            resource: Static model name of the Resource.
            new_name: The new name.
            note: A free text.
        """

        kind: ClassVar[str] = "rename_resource_t0220"
        resource: str
        new_name: str
        note: Optional[str] = None

        def validate(self, state_model):
            return []

        def apply(self, adaption):
            pass

    ap.register_kind(_Rename)
    try:
        described = ap.describe_kind("rename_resource_t0220")
        assert described["parameters"]["required"] == ["resource", "new_name"]
        assert described["parameters"]["properties"]["new_name"]["description"] == (
            "The new name."
        )
        assert "rename_resource_t0220" in [d["kind"] for d in ap.kind_descriptions()]
    finally:
        ap._KINDS.pop("rename_resource_t0220")


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError):
        ap.describe_kind("teleport")


def test_new_resource_prepares_template_by_name_and_a_free_name(state_model):
    prepared = ap.NewResourceProposal.prepare(
        {"template": "Direct to Garment Printer"}, state_model
    )
    assert prepared == {"template": "dtg_printer_ws", "name": "dtg_printer2_ws"}


def test_prepare_keeps_a_given_name(state_model):
    prepared = ap.NewResourceProposal.prepare(
        {"template": "dtg_printer_ws", "name": "dtg_b_ws"}, state_model
    )
    assert prepared["name"] == "dtg_b_ws"


def test_a_resource_name_with_spaces_is_rejected_with_a_suggestion(state_model):
    proposal = ap.NewResourceProposal(
        name="Direct to Garment Printer 2", template="dtg_printer_ws"
    )
    findings = proposal.validate(state_model)
    assert len(findings) == 1
    assert "no static model name" in findings[0]
    assert "'dtg_printer2_ws'" in findings[0]


def test_static_model_names_with_hyphen_and_dot_are_accepted(state_model):
    proposal = ap.NewResourceProposal(
        name="dtg-printer.2_ws", template="dtg_printer_ws"
    )
    assert proposal.validate(state_model) == []


def test_copying_a_storage_of_a_station_gives_a_warning(state_model):
    proposal = ap.NewResourceProposal(
        name="white_color_buffer2_s", template="white_color_buffer_s"
    )
    warnings = proposal.warnings(state_model)
    assert proposal.validate(state_model) == []  # allowed
    assert len(warnings) == 1 and "station 'screen_printer_ws'" in warnings[0]


@pytest.mark.parametrize(
    "template", ["black_t_shirt_storage_s", "dtg_printer_ws", "main_warehouse_w"]
)
def test_warehouse_storages_stations_and_warehouses_give_no_warning(
    state_model, template
):
    proposal = ap.NewResourceProposal(name="copy_x", template=template)
    assert proposal.warnings(state_model) == []
