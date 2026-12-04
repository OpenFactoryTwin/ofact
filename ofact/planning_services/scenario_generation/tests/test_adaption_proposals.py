# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the StateModel adaption kinds (ADR 0043, T-0194).

Fixtures are the t_shirt StateModels: ``t_shirt_factory.xlsx`` (hand-made, work
stations) for the template case and ``generated_model.xlsx`` (pipeline result,
plain stationary resources) for a resource without template.

Usage example:
    pytest -q ofact/planning_services/tests/test_adaption_proposals.py
"""

from pathlib import Path

import pytest

from ofact.planning_services.scenario_generation.adaption_proposals import (
    NewResourceProposal,
    adaption_kinds,
    proposal_from_dict,
)
from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.agent_control_v2.config.default_scenario import (
    derive_scenario_config,
)
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact.twin.state_model.entities import StationaryResource

_STATE = (
    Path(__file__).resolve().parents[4] / "projects" / "t_shirt" / "models" / "state"
)
# frozen copy: Model Generation runs in the UI overwrite models/state (T-0329)
_FROZEN = Path(__file__).resolve().parents[4] / "projects" / "t_shirt" / "test_data"


def _load(name: str):
    return deserialize_state_model(
        source_file_path=_STATE / f"{name}.xlsx", deserialization_required=True
    )


@pytest.fixture
def factory():
    return _load("t_shirt_factory")


@pytest.fixture
def generated():
    return deserialize_state_model(
        source_file_path=_FROZEN / "generated_model.xlsx", deserialization_required=True
    )


def _static_name(obj):
    return obj.external_identifications["static_model"][0].lstrip("_")


def _resource(state_model, name):
    return next(
        (r for r in state_model.get_all_resources() if _static_name(r) == name), None
    )


def _new_dtg_printer(**overrides) -> NewResourceProposal:
    parameters = {
        "name": "dtg_printer2_ws_sr",
        "entity_type": "dtg_printer_et",
        "availability_plan": "dtg_printer_ws_ap",
        "position": (5, 5),
        "length": 1,
        "width": 1,
    }
    return NewResourceProposal(**(parameters | overrides))


def _bound_processes(state_model, resource) -> set:
    return {
        _static_name(process)
        for process in state_model.get_all_processes()
        if process.get_transition_model() is not None
        and (
            resource in process.get_transition_model().possible_origins
            or resource in process.get_transition_model().possible_destinations
        )
    }


def test_new_resource_is_a_registered_kind():
    assert "new_resource" in adaption_kinds()


def test_unsupported_kind_is_refused():
    with pytest.raises(ValueError, match="not supported yet"):
        proposal_from_dict({"kind": "new_product", "name": "hoodie"})


def test_proposal_from_dict_builds_the_kind():
    proposal = proposal_from_dict(
        {"kind": "new_resource", "name": "x_ws", "template": "dtg_printer_ws"}
    )
    assert isinstance(proposal, NewResourceProposal)


def test_validate_without_template_lists_the_missing_attributes(generated):
    findings = NewResourceProposal(name="x_ws").validate(generated)
    assert findings == [
        "without template required: entity_type, availability_plan, position, "
        "length, width"
    ]


def test_validate_refuses_a_name_in_use(generated):
    findings = _new_dtg_printer(name="dtg_printer_ws_sr").validate(generated)
    assert findings == ["resource name 'dtg_printer_ws_sr' is already in use"]


def test_validate_refuses_an_unknown_template(factory):
    findings = NewResourceProposal(name="x_ws", template="nope_ws").validate(factory)
    assert findings == ["unknown template resource 'nope_ws'"]


def test_template_duplicates_the_resource_and_moves_it(factory):
    proposal = NewResourceProposal(
        name="dtg_printer2_ws", template="dtg_printer_ws", position=(70, 55)
    )
    assert proposal.validate(factory) == []
    proposal.apply(StateModelAdaption(factory))
    copy = _resource(factory, "dtg_printer2_ws")
    source = _resource(factory, "dtg_printer_ws")
    assert copy.position == (70, 55)
    assert _bound_processes(factory, copy) == _bound_processes(factory, source)


def test_without_template_a_stationary_resource_is_created(generated):
    proposal = _new_dtg_printer()
    assert proposal.validate(generated) == []
    proposal.apply(StateModelAdaption(generated))
    resource = _resource(generated, "dtg_printer2_ws_sr")
    assert type(resource) is StationaryResource
    assert resource.position == (5, 5)
    assert resource.plant is generated.get_plant()
    assert _static_name(resource.availability_plan) == "dtg_printer2_ws_sr_ap"


def test_without_template_binds_as_main_and_further_resource(generated):
    _new_dtg_printer().apply(StateModelAdaption(generated))
    resource = _resource(generated, "dtg_printer2_ws_sr")
    # transports to and from the printer hold only the AGV (T-0324)
    assert _bound_processes(generated, resource) == {
        "dtg_printing_vap",
        "white_t_shirt_vap",
    }


def test_without_template_binds_only_the_selected_processes(generated):
    _new_dtg_printer(processes=["dtg_printing_vap"]).apply(
        StateModelAdaption(generated)
    )
    resource = _resource(generated, "dtg_printer2_ws_sr")
    assert _bound_processes(generated, resource) == {"dtg_printing_vap"}


def test_without_template_refuses_work_stations(factory):
    proposal = _new_dtg_printer(
        name="dtg_printer3_ws", availability_plan="dtg_printer_pep"
    )
    with pytest.raises(ValueError, match="need a template"):
        proposal.apply(StateModelAdaption(factory))


def test_apply_is_idempotent(generated):
    proposal = _new_dtg_printer()
    adaption = StateModelAdaption(generated)
    proposal.apply(adaption)
    proposal.apply(adaption)
    names = [_static_name(r) for r in generated.get_all_resources()]
    assert names.count("dtg_printer2_ws_sr") == 1


def test_agent_model_update_adds_the_resource_to_its_pool(generated):
    config = derive_scenario_config(generated, "generated", "generated_model.xlsx")
    proposal = _new_dtg_printer()
    proposal.apply(StateModelAdaption(generated))
    updated = proposal.agent_model_update(config)
    pools = [
        [name.lstrip("_") for name in agent.resources]
        for agent in updated.agents.resource_agents
    ]
    assert ["dtg_printer_ws_sr", "dtg_printer2_ws_sr"] in pools
