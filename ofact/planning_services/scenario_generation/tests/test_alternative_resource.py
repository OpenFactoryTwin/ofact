# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the alternative resource of a Process (T-0279, ADR 0043).

Fixtures are the t_shirt StateModels without and with flexibility: the flexibility
model lets *screen printing (basic)* also run on the Direct to Garment Printer.

Usage example:
    pytest -q ofact/planning_services/tests/test_alternative_resource.py
"""

import tempfile
from pathlib import Path

import pytest

from ofact.planning_services.scenario_generation.adaption_proposals import (
    AlternativeResourceProposal,
    adaption_kinds,
    proposal_from_dict,
)
from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
from ofact.twin.repository_services.persistence import (
    deserialize_state_model,
    serialize_state_model,
)
from ofact.twin.state_model.model import StateModel

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt" / "models"
_PROCESS, _RESOURCE, _ALTERNATIVE = (
    "screen_printing_vap",
    "screen_printer_ws",
    "dtg_printer_ws",
)


def _load(name: str):
    return deserialize_state_model(
        source_file_path=_T_SHIRT / "state" / f"{name}.xlsx",
        deserialization_required=True,
    )


@pytest.fixture
def no_flexibility():
    return _load("t_shirt_factory_no_flexibility")


def _process(state_model, name="screen printing (basic)"):
    return next(p for p in state_model.get_all_processes() if p.name == name)


def _structure(state_model):
    process = _process(state_model)
    groups = sorted(
        (
            sorted(et.name for et in group.resources),
            sorted(et.name for et in group.main_resources),
        )
        for group in process.get_resource_model().resource_groups
    )
    transition_model = process.get_transition_model()
    return (
        groups,
        sorted(r.name for r in transition_model.possible_origins),
        sorted(r.name for r in transition_model.possible_destinations),
    )


def _add(state_model):
    return StateModelAdaption(state_model).add_alternative_resource(
        _PROCESS, _RESOURCE, _ALTERNATIVE
    )


def test_the_alternative_gives_the_structure_of_the_flexibility_model(no_flexibility):
    _add(no_flexibility)

    assert _structure(no_flexibility) == _structure(
        _load("t_shirt_factory_flexibility")
    )


def test_remove_restores_the_resource_and_transition_model(no_flexibility):
    before = _structure(no_flexibility)
    _add(no_flexibility)

    StateModelAdaption(no_flexibility).remove_alternative_resource(
        _PROCESS, _RESOURCE, _ALTERNATIVE
    )

    assert _structure(no_flexibility) == before


def test_the_added_alternative_is_listed(no_flexibility):
    adaption = StateModelAdaption(no_flexibility)
    assert adaption.alternative_resources(_PROCESS) == []

    _add(no_flexibility)

    assert adaption.alternative_resources(_PROCESS) == [(_RESOURCE, _ALTERNATIVE)]


def test_a_group_of_the_base_model_cannot_be_removed():
    flexibility = _load("t_shirt_factory_flexibility")

    with pytest.raises(ValueError, match="no added alternative"):
        StateModelAdaption(flexibility).remove_alternative_resource(
            _PROCESS, _RESOURCE, _ALTERNATIVE
        )


def test_main_resources_of_a_process(no_flexibility):
    names = [
        r.name for r in StateModelAdaption(no_flexibility).main_resources(_PROCESS)
    ]

    assert names == ["Screen Printer"]


@pytest.mark.parametrize(
    "process, resource, alternative, finding",
    [
        ("no_such_vap", _RESOURCE, _ALTERNATIVE, "unknown process"),
        (_PROCESS, "no_such_ws", _ALTERNATIVE, "unknown resource"),
        (_PROCESS, _RESOURCE, "no_such_ws", "unknown alternative"),
        (_PROCESS, _ALTERNATIVE, "label_attacher_ws", "no main resource"),
        (_PROCESS, _RESOURCE, _RESOURCE, "same entity type"),
    ],
)
def test_findings_name_the_problem(
    no_flexibility, process, resource, alternative, finding
):
    findings = StateModelAdaption(no_flexibility).alternative_resource_findings(
        process, resource, alternative
    )

    assert finding in findings[0]


def test_an_alternative_already_added_is_a_finding(no_flexibility):
    _add(no_flexibility)

    findings = StateModelAdaption(no_flexibility).alternative_resource_findings(
        _PROCESS, _RESOURCE, _ALTERNATIVE
    )

    assert "already a main resource" in findings[0]


def test_a_transformation_naming_the_resource_type_is_refused(no_flexibility):
    adaption = StateModelAdaption(no_flexibility)
    agv = adaption.main_resources("main part unloading")[0]
    process = _process(no_flexibility, "main part unloading")

    findings = adaption.alternative_resource_findings(
        process.name, agv.external_identifications["static_model"][0], _ALTERNATIVE
    )

    assert "transformation or quality model" in findings[0]


def test_failed_add_leaves_the_model_unchanged(no_flexibility):
    before = _structure(no_flexibility)

    with pytest.raises(ValueError):
        StateModelAdaption(no_flexibility).add_alternative_resource(
            _PROCESS, _RESOURCE, _RESOURCE
        )

    assert _structure(no_flexibility) == before


def test_the_alternative_survives_a_copy(no_flexibility, tmp_path):
    _add(no_flexibility)
    no_flexibility.to_pickle(tmp_path / "copy.pkl")

    copy = StateModel.from_pickle(tmp_path / "copy.pkl")

    assert StateModelAdaption(copy).alternative_resources(_PROCESS) == [
        (_RESOURCE, _ALTERNATIVE)
    ]


def test_the_alternative_survives_saving_and_reloading(no_flexibility):
    _add(no_flexibility)
    with tempfile.TemporaryDirectory() as tmp_dir:
        source = Path(tmp_dir) / "source.pkl"
        no_flexibility.to_pickle(source)
        target = Path(tmp_dir) / "saved.xlsx"
        serialize_state_model(
            state_model=StateModel.from_pickle(source),
            target_file_path=target,
            serialization_required=True,
            dynamics=False,
        )
        reloaded = deserialize_state_model(
            source_file_path=target, deserialization_required=True
        )

    assert _structure(reloaded) == _structure(no_flexibility)
    assert StateModelAdaption(reloaded).alternative_resources(_PROCESS) == [
        (_RESOURCE, _ALTERNATIVE)
    ]


def test_the_kind_is_registered_and_applies(no_flexibility):
    proposal = proposal_from_dict(
        {
            "kind": "alternative_resource",
            "process": _PROCESS,
            "resource": _RESOURCE,
            "alternative": _ALTERNATIVE,
        }
    )
    assert "alternative_resource" in adaption_kinds()
    assert proposal.validate(no_flexibility) == []

    proposal.apply(StateModelAdaption(no_flexibility))
    proposal.apply(StateModelAdaption(no_flexibility))

    assert len(_structure(no_flexibility)[0]) == 2


def test_the_alternative_must_be_held_by_a_resource_agent():
    config = ScenarioConfig.from_file(
        _T_SHIRT / "scenarios" / "t_shirt_no_flexibility_screen_printer_failures.yaml"
    )
    held = AlternativeResourceProposal(_PROCESS, _RESOURCE, _ALTERNATIVE)
    unheld = AlternativeResourceProposal(_PROCESS, _RESOURCE, "no_agent_ws")

    assert held.agent_findings(config) == []
    assert "no resource agent holds" in unheld.agent_findings(config)[0]
