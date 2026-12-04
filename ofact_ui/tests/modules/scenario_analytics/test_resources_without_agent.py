# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the agent completion of a Scenario Analytics run (T-0327).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_resources_without_agent.py
"""

import ofact.twin.state_model.entities as ent
import ofact.twin.state_model.process_models as pm
from ofact.env.data_integration.tests.test_process_time_model_review import (
    _minimal_process,
)
from ofact.twin.agent_control_v2.config.scenario_config import (
    AgentModel,
    ResourceAgentSpec,
)
from ofact_ui.modules.analytics.callbacks.simulation import (
    join_resources_without_agent,
)

_PRINTER = ent.EntityType("dtg_printer_et")


def _resource(name: str, entity_type: ent.EntityType) -> ent.StationaryResource:
    resource = ent.StationaryResource(name, entity_type)
    resource.external_identifications = {"static_model": [f"_{name}"]}
    return resource


def _agents() -> AgentModel:
    return AgentModel(
        resource_agents=(
            ResourceAgentSpec(name="printer_agent", resources=("dtg_printer_ws_sr",)),
        )
    )


def _printing() -> object:
    process = _minimal_process()
    process.resource_controller.resource_model.resource_groups = [
        pm.ResourceGroup(resources=[_PRINTER], main_resources=[_PRINTER])
    ]
    return process


def test_an_added_printer_joins_the_agent_of_its_entity_type():
    resources = [
        _resource("dtg_printer_ws_sr", _PRINTER),
        _resource("dtg_printer2_ws_sr", _PRINTER),
    ]

    agents, notes = join_resources_without_agent(_agents(), resources, [_printing()])

    assert agents.resource_agents[0].resources == (
        "dtg_printer_ws_sr",
        "dtg_printer2_ws_sr",
    )
    assert notes == ["dtg_printer2_ws_sr joins printer_agent (same Entity Type)"]


def test_an_agentless_main_resource_is_named_in_a_warning():
    cutter = ent.EntityType("cutter_et")
    process = _minimal_process()
    process.resource_controller.resource_model.resource_groups = [
        pm.ResourceGroup(resources=[cutter], main_resources=[cutter])
    ]
    resources = [
        _resource("dtg_printer_ws_sr", _PRINTER),
        _resource("cutter_ws", cutter),
    ]

    agents, notes = join_resources_without_agent(_agents(), resources, [process])

    assert agents == _agents()
    assert notes == ["cutter_ws has no Resource Agent: its Processes cannot run"]


def test_a_resource_of_no_agent_type_and_no_main_role_is_left_alone():
    storage = _resource("storage_place_ws", ent.EntityType("storage_et"))

    agents, notes = join_resources_without_agent(
        _agents(), [_resource("dtg_printer_ws_sr", _PRINTER), storage], [_printing()]
    )

    assert (agents, notes) == (_agents(), [])
