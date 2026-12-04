# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024-2026
# This file was developed with AI assistance.
"""This file is the v2 BicycleWorld SimulationStarter module.

It subclasses the v2 ``SimulationStarter`` (ADR 0012) and wires the BicycleWorld
v2 class attributes. The v2 ``MappingAgents`` maps the v2 non-order agent class
(``ResourceAgent``) and OMITS the order types: ``OrderPoolAgent`` is built
explicitly by ``SimulationStarter.build_order_pool_agent`` (Decision 2), and
``OrderAgent`` is created on release by the OPA via ``OrderAgentFactory`` (R7).
The remaining v1 non-order agent types (WorkStation, Warehouse, Transport,
SchedulingCoordinator, InformationService, Preference) have no v2 port yet;
they are added here as their v2 agent classes land.

Usage example::

    starter = SimulationStarterBicycleWorld(
        xmpp_server_ip_address="localhost", xmpp_server_rest_api_port=":5280",
        xmpp_server_shared_secret="secret",
        xmpp_server_rest_api_users_endpoint="/users",
        project_path="projects/bicycle_world")
    starter.simulate(digital_twin=sm, agents_file_name="t_shirt.xlsx",
                     release_config=rc, order_agent_factory=factory,
                     order_target_quantity=19)
"""

from __future__ import annotations

from ofact.env.simulation.event_discrete import EventDiscreteSimulation
from ofact.twin.agent_control.organization import ThreePhasedAgents
from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
from ofact.twin.agent_control_v2.simulate import SimulationStarter
from ofact.twin.agent_control_v2.settings import (
    XMPP_SERVER_IP_ADDRESS,
    XMPP_ALL_AGENTS_PASSWORD,
)
from ofact.twin.repository_services.deserialization.agents_importer import (
    MapperMethods,
)
from ofact.twin.repository_services.deserialization.basic_file_loader import (
    Mapping,
    convert_str_to_dict,
    convert_str_to_list,
)


class _ResourceAgentFromExcel(ResourceAgent):
    """Thin Excel-to-v2 construction adapter for resource agent rows (R7 interim).

    The v1 ``agents.xlsx`` carries v1 resource type names (``WorkStationAgent``,
    ``WarehouseAgent``, ``TransportAgent``) with v1-style columns. v2 collapses
    these into a single ``ResourceAgent`` (resource-agent-v2-concept §1), but
    its ``__init__(name, **kwargs)`` is incompatible with the v1 Excel
    deserializer: ``old_basic_file_loader.get_class_parameters`` KeyErrors on
    the ``**kwargs`` parameter. This adapter exposes Excel-compatible explicit
    parameters and forwards them to ``ResourceAgent``. The resulting agent is a
    v2 ``ResourceAgent`` MVP stub (hardcoded capabilities); the Excel
    ``resources``/``processes``/``preferences`` columns are NOT wired yet.
    Interim until a v2 Excel-to-agent bridge lands (R7 follow-up).
    """

    def __init__(
        self,
        name: str = "",
        password_xmpp_server: str = XMPP_ALL_AGENTS_PASSWORD,
        ip_address_xmpp_server: str = XMPP_SERVER_IP_ADDRESS,
    ) -> None:
        password_xmpp_server = XMPP_ALL_AGENTS_PASSWORD
        ip_address_xmpp_server = XMPP_SERVER_IP_ADDRESS
        print(password_xmpp_server, ip_address_xmpp_server)
        super().__init__(
            name=name,
            password_xmpp_server=password_xmpp_server,
            ip_address_xmpp_server=ip_address_xmpp_server,
        )


class _SkippedExcelRow:
    """Sentinel for Excel agent rows v2 does not port (R7).

    Constructed by the deserializer, then dropped by the
    ``isinstance(..., DigitalTwinAgent)`` filter in ``AgentsObjects``
    (agents_importer.py:333). Used for order types (built explicitly by the OPA
    / ``OrderAgentFactory``) and for v1 types without a v2 port
    (``SchedulingCoordinatorAgent``, ``InformationServiceAgent``,
    ``Preference``).

    The deserializer replicates rows with ``amount > 1`` (only ``OrderAgent`` in
    this Excel, overridden to ``order_agent_amount``) via ``duplicate()`` +
    ``adapt_duplicate()`` (old_basic_file_loader.duplicate_object). The
    duplicates are filtered out at agents_importer.py:333 like the original, so
    a shallow copy + no-op adapt are sufficient.
    """

    def __init__(self, name: str = "") -> None:
        self.name = name

    def duplicate(self, external_name: bool = False) -> "_SkippedExcelRow":
        return _SkippedExcelRow(self.name)

    def adapt_duplicate(self, agent_number: int) -> None:
        return None


class MappingAgents(Mapping):
    """v2 BicycleWorld agent mapping (ADR 0012 Decision 2 + R7 interim).

    v1 resource type names (``WorkStationAgent``/``WarehouseAgent``/
    ``TransportAgent``) collapse to a thin ``_ResourceAgentFromExcel`` adapter
    (v2 ``ResourceAgent`` MVP stub; Excel resource columns are NOT wired yet).
    Order types are OMITTED: ``OrderPoolAgent`` is built explicitly by
    ``SimulationStarter.build_order_pool_agent`` (Decision 2); ``OrderAgent`` is
    created on release by the OPA via ``OrderAgentFactory`` (R7).
    ``SchedulingCoordinatorAgent``, ``InformationServiceAgent`` and
    ``Preference`` have no v2 port yet and are mapped to a filtered-out sentinel
    (R7 follow-up).
    """

    mappings = {
        "ResourceAgent": ResourceAgent,
        # v1 resource type names collapse to the v2 ResourceAgent (concept §1).
        "WorkStationAgent": _ResourceAgentFromExcel,
        "WarehouseAgent": _ResourceAgentFromExcel,
        "TransportAgent": _ResourceAgentFromExcel,
        # Order types: built explicitly by the OPA / OrderAgentFactory (R7).
        # SchedulingCoordinator/InformationService/Preference: no v2 port yet.
        "OrderPoolAgent": _SkippedExcelRow,
        "OrderAgent": _SkippedExcelRow,
        "SchedulingCoordinatorAgent": _SkippedExcelRow,
        "InformationServiceAgent": _SkippedExcelRow,
        "Preference": _SkippedExcelRow,
    }

    object_columns = {
        "state_model": None,
        "organization": MapperMethods.determine_agents,
        "change_handler": MapperMethods.determine_change_handler,
        "address_book": convert_str_to_dict,
        "processes": convert_str_to_dict,
        "resources": convert_str_to_list,
        "preferences": convert_str_to_list,
        "possible_processes": MapperMethods.determine_possible_processes,
        "entity_type_to_store": convert_str_to_list,
        "process_provider": MapperMethods.determine_process_provider,
        "entity_provider": convert_str_to_dict,
        "transport_provider": MapperMethods.determine_transport_provider,
        "value_added_processes": MapperMethods.determine_value_added_processes,
        "order_pool": MapperMethods.get_order_pool,
        "reference_objects": convert_str_to_list,
    }

    to_be_defined_object_columns = {
        "state_model": MapperMethods.determine_digital_twin,
        "organization": MapperMethods.determine_agents,
        "change_handler": MapperMethods.determine_change_handler,
        "address_book": convert_str_to_dict,
        "processes": convert_str_to_dict,
        "resources": convert_str_to_list,
        "preferences": convert_str_to_list,
        "possible_processes": MapperMethods.determine_possible_processes,
        "entity_type_to_store": convert_str_to_list,
        "process_provider": MapperMethods.determine_process_provider,
        "entity_provider": MapperMethods.determine_entity_provider,
        "transport_provider": MapperMethods.determine_transport_provider,
        "value_added_processes": MapperMethods.determine_value_added_processes,
        "order_pool": MapperMethods.get_order_pool,
        "reference_objects": convert_str_to_list,
    }


class SimulationStarterBicycleWorld(SimulationStarter):
    """v2 BicycleWorld SimulationStarter (ADR 0012).

    Sets the v2 class attributes mirroring the v1 ``SimulationStarterBicycleWorld``
    configuration. The OPA is built explicitly with ``ReleaseConfig`` +
    ``OrderAgentFactory`` by the base (Decision 2); order types stay out of
    ``MappingAgents`` (R7). The SPADE lifecycle requires a live XMPP server and
    is not CI-exercised (ADR 0012 Decision 4).
    """

    mapping_class_agents = MappingAgents
    environment_class = EventDiscreteSimulation
    agents_organization = ThreePhasedAgents
