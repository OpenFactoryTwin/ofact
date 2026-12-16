# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024-2026
# This file was developed with AI assistance.
"""This file is the v2 SimulationStarter module.

It mirrors the v1 launch lifecycle (SPADE version detection, logging, agent
creation, register, start, simulation loop, stop, store) but uses v2 agent
classes and constructs the restructured ``OrderPoolAgent`` explicitly with a
``ReleaseConfig`` + ``OrderAgentFactory`` (ADR 0012, Decision 2). Order types are
omitted from ``mapping_class_agents`` (subclass responsibility) so no
``OrderAgent`` is pre-created (R7, ADR 0011 Decision 5).

``ScenarioSimulation`` (ADR 0021) builds and runs a scenario from a
``ScenarioConfig`` on the in-process runtime, without any v1 import.

The SPADE start / simulation loop / stop steps are wired but require a live XMPP
server to execute; they are not exercised in CI (ADR 0012 Decision 4). The
testable core is ``build_order_pool_agent``.

Usage example::

    starter = SimulationStarterBicycleWorld(
        xmpp_server_ip_address="localhost", xmpp_server_rest_api_port=":5280",
        xmpp_server_shared_secret="secret",
        xmpp_server_rest_api_users_endpoint="/users",
        project_path="projects/bicycle_world")
    starter.simulate(digital_twin=sm, agents_file_name="t_shirt.xlsx",
                     release_config=rc, order_agent_factory=factory)
"""

from __future__ import annotations

import socket
import traceback

import spade

import importlib.metadata
import inspect

from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

from ofact.helpers import setup_dual_logger
from ofact.twin.agent_control_v2.utils.order_agent_factory import (
    OrderAgentFactory,
    SpadeOrderAgentFactory,
)
from ofact.twin.agent_control_v2.config.release_config import ReleaseConfig

if TYPE_CHECKING:
    from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
    from ofact.twin.state_model.model import StateModel

logger = setup_dual_logger()

try:
    from importlib.metadata import version as _spade_version

    SPADE_VERSION = _spade_version("spade")
except Exception:  # pragma: no cover
    SPADE_VERSION = "unknown"

try:
    _SPADE_VER: tuple[int, ...] = tuple(
        int(x) for x in importlib.metadata.version("spade").split(".")[:3]
    )
except importlib.metadata.PackageNotFoundError:
    _SPADE_VER = (4, 0, 0)

SPADE_GTE_410 = _SPADE_VER >= (4, 1, 0)  # True für 4.1.x
SPADE_GTE_414 = _SPADE_VER >= (4, 1, 4)  # True für 4.1.4+

logger.debug(
    "SPADE %s  (GTE_410=%s, GTE_414=%s)",
    ".".join(str(v) for v in _SPADE_VER),
    SPADE_GTE_410,
    SPADE_GTE_414,
)

# ── Feature flags (robuster als reine Versionsnummern) ─────────────────────
#   inspect prüft die echte Signatur zur Laufzeit
_SPADE_RUN_HAS_EMBEDDED: bool = (
    "embedded_xmpp_server" in inspect.signature(spade.run).parameters
)


def is_port_in_use(host: str, port: int) -> bool:
    """Returns True if something is already listening on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        result = sock.connect_ex((host, port))
        logger.debug(
            "Port check %s:%s -> connect_ex=%s (%s)",
            host,
            port,
            result,
            "IN USE" if result == 0 else "free",
        )
        return result == 0


def _compat_reset_container() -> None:
    """
    Resets the SPADE container.
    4.0.3: Container() is a singleton with .reset()
    4.1.4: may differ – fall through silently if unavailable
    """
    try:
        spade.container.Container().reset()
        logger.debug("SPADE container reset OK.")
    except Exception as exc:
        logger.debug("Container.reset() skipped: %s", exc)


def _compat_spade_run(coro, *, embedded_xmpp_server: bool = False) -> None:
    """
    Version-safe wrapper for spade.run().

    4.0.3 → spade.run(coro)
    4.1.4 → spade.run(coro, embedded_xmpp_server=<bool>)
    """
    if _SPADE_RUN_HAS_EMBEDDED:
        spade.run(coro, embedded_xmpp_server=embedded_xmpp_server)
    else:
        spade.run(coro)


def run_agent_simulation(main_func, embedded_xmpp_server: bool = True):
    result = {}

    async def wrapper():
        logger.debug("wrapper() started, awaiting main_func ...")
        try:
            result["state_model"] = await main_func
            logger.debug("main_func completed successfully.")
        except Exception:
            logger.error("Exception inside wrapper:\n%s", traceback.format_exc())
            raise

    logger.debug("Resetting SPADE container ...")
    _compat_reset_container()  # ← Shim statt direktem Call

    server_running = is_port_in_use("localhost", 5222)
    logger.info("XMPP server on localhost:5222? -> %s", server_running)

    try:
        if server_running:
            logger.info("Connecting to EXISTING XMPP server.")
            _compat_spade_run(wrapper(), embedded_xmpp_server=False)  # ← Shim
        elif embedded_xmpp_server:
            logger.info("Starting EMBEDDED XMPP server.")
            _compat_spade_run(wrapper(), embedded_xmpp_server=True)  # ← Shim
        else:
            raise RuntimeError(
                "No XMPP server on localhost:5222 and embedded_xmpp_server=False."
            )
    except Exception:
        logger.error("spade.run() failed:\n%s", traceback.format_exc())
        raise

    state_model = result.get("state_model")
    logger.debug(
        "Returning state_model=%s", type(state_model).__name__ if state_model else None
    )
    return state_model


class SimulationStarter:
    """v2 simulation launcher base class (ADR 0012).

    Projects specialise by subclassing and overriding ``mapping_class_agents``,
    ``environment_class`` and ``agents_organization``. The ``OrderPoolAgent`` is
    constructed explicitly with a ``ReleaseConfig`` + ``OrderAgentFactory``
    (Decision 2); order types stay out of ``mapping_class_agents`` so the OPA is
    the sole owner of Order-Agent creation (R7).

    The SPADE start / simulation loop / stop shell is wired but not
    CI-exercised; ``build_order_pool_agent`` and ``_individualize_agents``
    (incl. ``_update_agents_model_initial``) are unit-tested.
    """

    mapping_class_agents: Optional[type] = (
        None  # v2 MappingAgents subclass (subclass overrides)
    )
    environment_class: Optional[type] = (
        None  # EventDiscreteSimulation (subclass overrides)
    )
    agents_organization: Optional[type] = None  # Agents (subclass overrides)

    def __init__(
        self,
        xmpp_server_ip_address,
        xmpp_server_rest_api_port,
        xmpp_server_shared_secret,
        xmpp_server_rest_api_users_endpoint,
        project_path,
        path_to_models: str = "",
    ):
        self.mode = "SIMULATION"
        self.host = self.get_host(xmpp_server_ip_address, xmpp_server_rest_api_port)
        self.xmpp_server_ip_address = xmpp_server_ip_address
        self.xmpp_server_shared_secret = xmpp_server_shared_secret
        self.xmpp_server_rest_api_users_endpoint = xmpp_server_rest_api_users_endpoint
        self.project_path = str(project_path)
        self.path_to_models = path_to_models

    @classmethod
    def get_host(cls, xmpp_server_ip_address, xmpp_server_rest_api_port):
        return "http://" + xmpp_server_ip_address + xmpp_server_rest_api_port

    # -- NEW, testable (ADR 0012 Decision 2) ---------------------------------
    def build_order_pool_agent(
        self,
        digital_twin,
        release_config: ReleaseConfig,
        order_agent_factory: OrderAgentFactory,
        name: str = "order_pool_agent",
    ):
        """Construct the OrderPoolAgent explicitly with config + factory.

        Per ADR 0012 Decision 2 the OPA is NOT built via the generic
        ``mapping_class_agents``/``AgentsObjects`` path; it is constructed here
        with its ``ReleaseConfig`` + ``OrderAgentFactory`` so it can create
        Order Agents on release. Order types are absent from the mapping so the
        OPA is the sole owner of Order-Agent creation (R7).
        """
        from ofact.twin.agent_control_v2.agents.order_pool import OrderPoolAgent

        return OrderPoolAgent(
            name,
            state_model=digital_twin,
            release_config=release_config,
            order_agent_factory=order_agent_factory,
        )

    def build_release_config(self) -> ReleaseConfig:
        """Default ReleaseConfig (release on first candidate); subclass overrides.

        ``ReleaseConfig`` has six required sections; only ``criterion`` carries
        non-default state here (``ImmediateConfig`` = release on the first
        candidate). The other sections default via ``from_dict``.
        """
        return ReleaseConfig.from_dict({"criterion": {"type": "IMMEDIATE"}})

    def build_order_agent_factory(self) -> OrderAgentFactory:
        """Default OrderAgentFactory (SPADE); subclass overrides."""
        return SpadeOrderAgentFactory()

    # -- non-OPA agents via mapping (R7: subclass mapping omits order types) -
    def build_non_opa_agents(
        self,
        digital_twin,
        empty_agents_model,
        change_handler,
        order_agent_amount,
        agents_xlsx_path,
        start_time_simulation,
    ):
        """Build non-OPA agents via AgentsObjects using the subclass mapping.

        The subclass ``mapping_class_agents`` omits order types (R7), so no
        OrderAgent is pre-created here; the OPA creates them on release.
        """
        from ofact.twin.repository_services.deserialization.agents_importer import (
            AgentsObjects,
            MapperMethods,
        )
        from ofact.twin.repository_services.deserialization.agent_model_yaml_deserialization import (
            AgentsModelYamlDeserialization,
        )

        MapperMethods(
            digital_twin=digital_twin,
            agents=empty_agents_model,
            change_handler=change_handler,
        )
        if ".xlsx" in str(agents_xlsx_path):
            agents_objects = AgentsObjects(
                path=agents_xlsx_path,
                digital_twin=digital_twin,
                empty_agents_model=empty_agents_model,
                mapping_class=type(self).mapping_class_agents,
                order_agent_amount=order_agent_amount,
            )
        else:
            agents_objects = AgentsModelYamlDeserialization(
                config_path=agents_xlsx_path,
                state_model=digital_twin,
                empty_agents_model=empty_agents_model,
                change_handler=change_handler,
            )
        return agents_objects.get_agents(), agents_objects

    # -- lifecycle shell (template method; requires live XMPP, not CI-run) ---
    def simulate(
        self,
        digital_twin: StateModel,
        agents_file_name: Optional[str] = None,
        digital_twin_update_paths: Optional[dict] = None,
        progress_tracker: Optional[Any] = None,
        order_agent_amount: Optional[int] = None,
        start_time_simulation: Optional[datetime] = None,
        simulation_end: Optional[Tuple] = None,
        order_target_quantity: int = 40,
        digital_twin_result_path: Optional[Union[str, Path]] = None,
        release_config: Optional[ReleaseConfig] = None,
        order_agent_factory: Optional[OrderAgentFactory] = None,
    ):
        """Launch: build -> register -> start -> run -> store -> stop (ADR 0012)."""

        return run_agent_simulation(
            self._execute_simulation(
                digital_twin,
                agents_file_name,
                digital_twin_update_paths,
                progress_tracker,
                order_agent_amount,
                start_time_simulation,
                simulation_end,
                order_target_quantity,
                digital_twin_result_path,
                release_config,
                order_agent_factory,
            )
        )

    async def _execute_simulation(
        self,
        digital_twin,
        agents_file_name,
        digital_twin_update_paths,
        progress_tracker,
        order_agent_amount,
        start_time_simulation,
        simulation_end,
        order_target_quantity,
        digital_twin_result_path,
        release_config,
        order_agent_factory,
    ):
        """Async core: env -> agents (OPA explicit + non-OPA mapping) -> run -> store -> stop."""
        import traceback

        try:
            env, change_handler, agents_model, agents_objects, scenario_name = (
                self._set_up_simulation_environment(
                    order_target_quantity,
                    order_agent_amount,
                    digital_twin_update_paths,
                    agents_file_name,
                    progress_tracker,
                    start_time_simulation,
                    digital_twin,
                    simulation_end,
                )
            )
            # OPA built explicitly with config+factory (Decision 2); injected into agents_model.
            rc = (
                release_config
                if release_config is not None
                else self.build_release_config()
            )
            factory = (
                order_agent_factory
                if order_agent_factory is not None
                else self.build_order_agent_factory()
            )
            from ofact.twin.agent_control_v2.agents.order_pool import OrderPoolAgent

            opa = self.build_order_pool_agent(digital_twin, rc, factory)
            agents_model.agents[OrderPoolAgent] = [opa]

            all_agents = await self._register_agents(
                env, agents_model, instance=scenario_name
            )
            change_handler.start_simulation()
            await self.run_simulation(agents_model)
            if digital_twin_result_path is not None:
                self._store_results(digital_twin, digital_twin_result_path)
            await self._stop_simulation(all_agents, agents_objects)
            return digital_twin
        except Exception:
            traceback.print_exc()
            raise

    def _set_up_simulation_environment(
        self,
        order_target_quantity,
        order_agent_amount,
        digital_twin_update_paths,
        agents_file_name,
        progress_tracker,
        start_time_simulation,
        digital_twin,
        simulation_end,
    ):
        if simulation_end is None:
            simulation_end = (None, [300])
        simulation_end = (
            simulation_end[0],
            tuple(list(simulation_end[1]) + [order_target_quantity]),
        )
        digital_twin = self._update_digital_twin(
            digital_twin, digital_twin_update_paths, start_time_simulation
        )
        if agents_file_name is None:
            raise Exception
        scenario_name = agents_file_name.split(".")[0]
        agents_xlsx_path = Path(
            self.project_path
            + f"{self.path_to_models}/models/agents/{agents_file_name}"
        )
        empty_agents_model = type(self).agents_organization(
            progress_tracker=progress_tracker, simulation_end=simulation_end
        )
        env, change_handler = self._initialize_environment(
            start_time_simulation, digital_twin, empty_agents_model
        )
        agents_model, agents_objects = self.build_non_opa_agents(
            digital_twin,
            empty_agents_model,
            change_handler,
            order_agent_amount,
            agents_xlsx_path,
            start_time_simulation,
        )
        self._set_processes_to_stop(env, agents_model)
        return env, change_handler, agents_model, agents_objects, scenario_name

    def _update_digital_twin(
        self, digital_twin, digital_twin_update_paths, start_time_simulation
    ):
        if not digital_twin_update_paths:
            return digital_twin
        from ofact.planning_services.model_generation.resource_settings import (
            get_schedules_resource,
            update_digital_twin_schedules,
        )

        resource_schedule_path = Path(
            self.project_path
            + f"{self.path_to_models}/models/resource/{digital_twin_update_paths['resource_schedule']}"
        )
        resources = digital_twin.get_all_resources()
        update_digital_twin_schedules(
            resources,
            get_schedules_resource(resource_schedule_path),
            start_time_stamp=start_time_simulation,
        )
        return digital_twin

    def _initialize_environment(
        self, start_time_simulation, digital_twin, empty_agents_model
    ):
        from ofact.twin.change_handler.change_handler import ChangeHandlerSimulation

        if start_time_simulation is None:
            start_time_simulation = datetime.now()
        env = type(self).environment_class(
            change_handler=None,
            start_time=start_time_simulation,
            processes_to_stop=set(),
        )
        change_handler = ChangeHandlerSimulation(
            digital_twin=digital_twin, environment=env, agents=empty_agents_model
        )
        env.add_change_handler(change_handler)
        return env, change_handler

    def _set_processes_to_stop(self, environment, agents_model):
        """v2 adaptation: no pre-created OrderDigitalTwin agent (R7).

        v1 read loading processes from the first OrderDigitalTwin agent; v2
        creates no OrderAgent up front (the OPA creates them on release). The
        environment stops on ``simulation_end``; override to populate
        ``processes_to_stop`` from the state model if needed.
        """
        pass

    def _individualize_agents(self, environment, agents_model, instance):
        for agent_list in list(agents_model.agents.values()):
            for agent in agent_list:
                agent.add_instance_suffix(instance)
        agent_names = [
            agent.name.lower()
            for agent_list in list(agents_model.agents.values())
            for agent in agent_list
        ]
        self._update_agents_model_initial(environment, agents_model)
        return agent_names

    def _update_agents_model_initial(self, environment, agents_model):
        """Initialize the agents model without the v1 OrderPool agent setters.

        v1's ``Agents.update_initial`` unconditionally calls the v1
        ``OrderPoolDigitalTwinAgent`` setters (``set_orders_limit``,
        ``set_order_agent_target_quantity``, ``set_progress_tracker``) on
        whatever agent matches ``"OrderPool"`` — including the v2
        ``OrderPoolAgent``, which does not have them (ADR 0012 Decision 2:
        the v2 OPA receives all parameters via ``ReleaseConfig`` /
        ``OrderAgentFactory``, not via v1 setters). This v2 equivalent keeps
        the parts of the v1 initialization the v2 runtime still consumes —
        the agent-name mapping (``get_agent_by_name``, used by the change
        handler), the responder name lists and the round-management
        registration (used by ``UrgencyBasedRelease``) — and sets the
        environment time limit directly instead of via the v1 setters.
        The round-management list mirrors the v1 exclusion of the v1 order
        pool agent: the v2 ``OrderPoolAgent`` is tick-driven and does not
        participate in the round sync (``ready_for_next_round``).
        """
        from ofact.twin.agent_control_v2.agents.order_pool import OrderPoolAgent

        agents_model._agent_name_agent_mapping = {
            agent.name: agent
            for agent_type, agent_lst in agents_model.agents.items()
            for agent in agent_lst
        }
        (
            agents_model.responder_requester_agent_names,
            agents_model.responder_provider_agent_names,
        ) = agents_model.get_updated_responder_agents()
        round_management_lst = [
            agent.name
            for agent_lst in agents_model.agents.values()
            for agent in agent_lst
            if not isinstance(agent, OrderPoolAgent)
        ]
        agents_model.round_management.update_initial(
            round_management_lst,
            agents_model.responder_requester_agent_names,
            agents_model.responder_provider_agent_names,
        )
        self._set_environment_simulation_end(environment, agents_model)

    def _set_environment_simulation_end(self, environment, agents_model):
        """Set the environment time limit from ``agents_model.simulation_end``.

        The v1 path delegates to the v1 ``OrderPoolDigitalTwinAgent`` setters;
        in v2 the environment owns the time limit directly. ``None`` type
        (v2's default) means no explicit end: the OPA's ``TerminationConfig``
        (ADR 0010) governs termination instead.
        """
        type_, param = agents_model.simulation_end
        if type_ is None:
            return
        if getattr(type_, "name", None) == "TIME_LIMIT":
            environment.set_time_limit(param[1])
        else:
            raise NotImplementedError(
                f"v2 simulation starter only supports TIME_LIMIT, got {type_}"
            )

    async def _register_agents(self, environment, agents_model, instance):
        from ofact.twin.agent_control_v2.administration import start_agent_control

        agent_names = self._individualize_agents(
            environment, agents_model, instance=instance
        )
        return await start_agent_control(
            mode=self.mode,
            host=self.host,
            secret=self.xmpp_server_shared_secret,
            endpoint=self.xmpp_server_rest_api_users_endpoint,
            agent_names=agent_names,
            agents_model=agents_model,
        )

    async def run_simulation(self, agents_model):
        """Await the v2 OrderPoolAgent until finished (replaces v1's OrderPoolDigitalTwinAgent wait)."""
        import spade

        from ofact.twin.agent_control_v2.agents.order_pool import OrderPoolAgent

        opa = [
            a
            for t, agents in agents_model.agents.items()
            if t is OrderPoolAgent
            for a in agents
        ]
        if opa:
            await spade.wait_until_finished(opa[0])

    def _store_results(self, digital_twin, digital_twin_result_path):
        from ofact.planning_services.model_generation.persistence import (
            serialize_state_model,
        )

        serialize_state_model(
            state_model=digital_twin,
            target_file_path=digital_twin_result_path,
            dynamics=True,
        )

    async def _stop_simulation(self, all_agents, agents_objects):
        from ofact.twin.agent_control_v2.administration import stop_agent_control

        await stop_agent_control(all_agents)
        del agents_objects  # singleton object with weak references


# =====================================================================================================================
# Scenario starter (ADR 0021) — no v1 import on this path
# =====================================================================================================================

_OBSERVER = "scenario_observer"


def main_part_lead_times(state_model: Any) -> dict:
    """Lead time per main part from the actual-PEs: first start to last end.

    A main part is a part involved as main entity of an actual-PE.

    Returns:
        part name and identification -> lead time (``timedelta``).
    """
    from ofact.twin.state_model.processes import ProcessExecution

    spans: dict = {}
    for pe in state_model.get_process_executions_list():
        if pe.event_type != ProcessExecution.EventTypes.ACTUAL:
            continue
        for entry in pe.parts_involved or []:
            node = entry[1] if len(entry) > 1 else None
            if node is None or not node.transformation_type_main_entity():
                continue
            key = (entry[0].name, entry[0].identification)
            start, end = spans.get(key, (pe.executed_start_time, pe.executed_end_time))
            spans[key] = (
                min(start, pe.executed_start_time),
                max(end, pe.executed_end_time),
            )
    return {key: end - start for key, (start, end) in spans.items()}


def duplicate_vap_name_warnings(state_model: Any) -> list[str]:
    """Warnings for value-added Processes that share a name (E-025 F22).

    The v2 agents request and look up value-added Processes by name, so two of them with
    one name are mixed up (an Order may run the other variant and stay open). Other
    Processes (e.g. several ``good_receipt``) are not requested by name.
    """
    from collections import defaultdict

    from ofact.twin.state_model.processes import ValueAddedProcess

    by_name = defaultdict(list)
    for process in state_model.get_all_processes():
        if isinstance(process, ValueAddedProcess):
            ids = (process.external_identifications or {}).get("static_model") or []
            by_name[process.name].append(str(ids[0]).lstrip("_") if ids else "?")
    return [
        f"value-added Process name {name!r} is used by {len(ids)} Processes "
        f"({', '.join(ids)}); the agents address Processes by name, so Orders may run "
        "the wrong one — give each a unique name"
        for name, ids in by_name.items()
        if len(ids) > 1
    ]


class ScenarioRun:
    """Result of a scenario run: the agents, the change handler and timing."""

    def __init__(self, simulation: "ScenarioSimulation", end_tick: int, wall: float):
        self.state_model = simulation.state_model
        self.change_handler = simulation.change_handler
        self.order_pool_agent = simulation.order_pool_agent
        self.resource_agents = simulation.resource_agents
        self.order_agents = simulation.order_agent_factory.agents
        self.warnings = (
            list(simulation.warnings)
            + self._deferred_warnings()
            + self._open_warnings(simulation)
        )
        self.end_tick = end_tick  # -1: the clock had nothing left before the time limit
        self.wall_clock_seconds = wall

    def deferred_orders(self) -> list:
        """OrderAgents whose Order failed and was deferred (T-0209)."""
        return [
            a
            for a in self.order_agents
            if getattr(a, "deferred_reason", None) is not None
        ]

    def _deferred_warnings(self) -> list[str]:
        warnings = []
        for agent in self.deferred_orders():
            order = getattr(agent, "order", None)
            name = getattr(order, "identification", None) or agent.name
            warnings.append(f"Order {name} deferred: {agent.deferred_reason}")
        return warnings

    def _open_warnings(self, simulation: "ScenarioSimulation") -> list[str]:
        """Orders neither finished nor deferred at the end, with their open step (F22b).

        The open step is the in-flight (else the requested / eligible) VAP of the Order;
        if the engine blocks a planned ProcessExecution of the Order, its reason is named.
        """
        blocked = {}
        engine = getattr(getattr(simulation, "change_handler", None), "engine", None)
        for handle in getattr(engine, "_waiting", ()):
            order = getattr(handle.process_execution, "order", None)
            reason = getattr(handle.blocker, "reason", None)
            if order is not None and reason is not None:
                blocked.setdefault(
                    id(order),
                    f"{handle.process_execution.process.name} waits – {reason.value}",
                )
        warnings = []
        for agent in self.order_agents:
            order = getattr(agent, "order", None)
            if getattr(agent, "deferred_reason", None) is not None:
                continue
            if order is not None and order.delivery_date_actual is not None:
                continue
            if order is None and getattr(agent, "completed", False):
                continue
            steps = []
            for record in agent.order_progress.iter_records():
                for instances in record.vap_progress.values():
                    steps += [
                        f"{i.vap_name} ({i.state.name.lower()})"
                        for i in instances
                        if i.state.name in ("EXECUTING", "REQUESTED", "ELIGIBLE")
                    ]
            name = getattr(order, "identification", None) or agent.name
            detail = blocked.get(id(order)) or ", ".join(steps[:2]) or "not started"
            warnings.append(f"Order {name} open: {detail}")
        return warnings

    def kpis(self) -> dict:
        """Orders finished / deferred, mean and max lead time of the main parts, wall clock."""
        lead_times = list(main_part_lead_times(self.state_model).values())
        seconds = [t.total_seconds() for t in lead_times]
        deferred = self.deferred_orders()
        return {
            "order_agents": len(self.order_agents),
            "orders_finished": sum(
                bool(a.completed) and a not in deferred for a in self.order_agents
            ),
            "orders_deferred": len(deferred),
            "main_parts": len(seconds),
            "mean_lead_time_s": sum(seconds) / len(seconds) if seconds else None,
            "max_lead_time_s": max(seconds) if seconds else None,
            "wall_clock_s": round(self.wall_clock_seconds, 2),
        }


class ScenarioSimulation:
    """Builds and runs a v2 simulation from a ``ScenarioConfig`` (ADR 0019, 0020, 0021).

    In-process runtime: one ``SimulationClock``, the in-process Directory
    Facilitator, ``ChangeHandlerSimulationV2`` with the v2 simulation execution,
    one ResourceAgent per agent entry (capabilities derived from the StateModel)
    and the order pool agent, which creates the OrderAgents.

    Example:
        config = ScenarioConfig.from_file("t_shirt_v2.yaml")
        run = ScenarioSimulation(config, state_model).run()
        print(run.end_tick, run.wall_clock_seconds)
    """

    def __init__(self, config: "ScenarioConfig", state_model: Optional[Any] = None):
        self.config = config
        self.state_model = state_model
        self.clock = None
        self.change_handler = None
        self.resource_agents: list = []
        self.order_pool_agent = None
        self.order_agent_factory = None
        self.warnings: list[str] = []
        self._route_planner = None  # set if the scenario enables route planning
        self._previous_kinds: Optional[tuple[str, str]] = None

    # ---------- build ----------

    def build(self) -> "ScenarioSimulation":
        """Load the StateModel (if not given), resolve the scenario and create all parts.

        Raises:
            ScenarioConfigError: invalid StateModel references.
            NotImplementedError: a runtime other than in-process.
        """
        from ofact.twin.agent_control_v2.agents.order_pool import OrderPoolAgent
        from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
        from ofact.twin.agent_control_v2.config.scenario_config import (
            TimeProviderKind,
            TransportKind,
        )
        from ofact.twin.agent_control_v2.services.planned_utilization import (
            PlannedUtilization,
        )
        from ofact.twin.agent_control_v2.services.stock_provider import StockProvider
        from ofact.twin.agent_control_v2.services.work_order_resolver import (
            WorkOrderResolver,
        )
        from ofact.twin.agent_control_v2.utils.contact_provider import (
            InProcessDirectory,
        )
        from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock
        from ofact.twin.change_handler.change_handler_v2 import (
            ChangeHandlerSimulationV2,
        )

        config = self.config
        runtime = config.runtime
        if (
            runtime.time_provider is not TimeProviderKind.IN_PROCESS
            or runtime.transport is not TransportKind.IN_PROCESS
        ):
            raise NotImplementedError(
                "ScenarioSimulation runs the in-process runtime only (ADR 0019)"
            )
        if self.state_model is None:
            self.state_model = self._load_state_model()
        plan_warnings = []
        plan_path = config.availability_plan_path()
        if plan_path is not None:
            # the scenario's Availability Plan belongs to its State Model (ADR 0053)
            from ofact.twin.agent_control_v2.utils.availability_plan import (
                apply_availability_plan,
            )

            plan_warnings = apply_availability_plan(
                self.state_model, plan_path, config.scenario.start
            )
        resolved = config.resolve(self.state_model)
        self.warnings = (
            plan_warnings
            + list(resolved.warnings)
            + duplicate_vap_name_warnings(self.state_model)
        )
        for warning in self.warnings:
            logger.warning(warning)

        self._use_in_process_providers()
        self.clock = SimulationClock(config.scenario.start, config.scenario.tick)
        self.clock.activate()
        InProcessDirectory().activate()
        StockProvider(self.state_model).activate()
        WorkOrderResolver(self.state_model).activate()
        PlannedUtilization(self.state_model).activate()
        failures = self.config.failures
        self.change_handler = ChangeHandlerSimulationV2(
            self.state_model,
            self.clock,
            policy=resolved.engine,
            failure_seed=failures.seed if failures.enabled else None,
            **self._route_planning_options(config),
        )
        self._activate_working_time_planning(resolved.engine)
        self.resource_agents = [
            ResourceAgent(
                agent.name,
                config=agent.config,
                resources=agent.resources,
                processes=agent.processes,
                state_model=self.state_model,
                change_handler=self.change_handler,
            )
            for agent in resolved.resource_agents
        ]
        self.order_agent_factory = SpadeOrderAgentFactory(config=config.order_agent)
        self.order_pool_agent = OrderPoolAgent(
            config.agents.order_pool.name,
            state_model=self.state_model,
            release_config=config.release,
            system_config=config.system,
            order_agent_factory=self.order_agent_factory,
        )
        return self

    def _route_planning_options(self, config: ScenarioConfig) -> dict:
        """Return the engine option ``route_planner`` if the scenario enables it (ADR 0062).

        Raises:
            ValueError: route planning with a tick other than one second.
        """
        settings = config.route_planning
        if not settings.enabled:
            return {}
        if config.scenario.tick != timedelta(seconds=1):
            raise ValueError(
                "engine.route_planning needs a tick of one second, "
                f"got {config.scenario.tick}"
            )
        from ofact.env.simulation.v2.routing import RoutePlanner

        planner = RoutePlanner.from_state_model(
            self.state_model,
            horizon=settings.horizon,
            station_capacity=settings.station_capacity,
            queue_depth=settings.queue_depth,
        )
        self._route_planner = planner
        return {"route_planner": planner}

    def _load_state_model(self):
        from ofact.planning_services.model_generation.persistence import (
            deserialize_state_model,
        )

        path = self.config.state_model_path()
        return deserialize_state_model(path, persistence_format=path.suffix[1:])

    def _use_in_process_providers(self) -> None:
        """Agents created from here on use the in-process clock and directory."""
        import ofact.twin.agent_control_v2.agents.basic as basic

        from ofact.twin.agent_control_v2.utils.shared_ssl_context import (
            install_shared_ssl_context,
        )

        self._previous_kinds = (basic.TIME_PROVIDER_KIND, basic.CONTACT_PROVIDER_KIND)
        basic.TIME_PROVIDER_KIND = basic.IN_PROCESS
        basic.CONTACT_PROVIDER_KIND = basic.IN_PROCESS
        install_shared_ssl_context()  # the in-process spade clients never use TLS (ADR 0025)

    # ---------- run ----------

    def run(self) -> ScenarioRun:
        """Build (if needed), run until the scenario end and stop all agents."""
        import asyncio
        import time

        if self.clock is None:
            self.build()
        started = time.perf_counter()
        try:
            end_tick = asyncio.run(self._run())
        finally:
            self._tear_down()
        if self._route_planner is not None:
            self.warnings += self._route_planner.warnings  # transports without route
        return ScenarioRun(self, end_tick, time.perf_counter() - started)

    async def _run(self) -> int:
        end = self.config.scenario.end
        wake_tick = (
            self.clock.to_ticks(end.time_limit) if end.time_limit is not None else -1
        )
        self.clock.register(_OBSERVER)
        # with all_orders_finished too, the time limit is a deadline: the run
        # ends earlier when nothing is left (ADR 0054)
        finished = self.clock.wait(
            _OBSERVER, wake_tick=wake_tick, deadline=end.all_orders_finished
        )
        for agent in self.resource_agents:
            await agent.start()
        await self.order_pool_agent.start()
        try:
            end_tick = await finished
        except Exception:
            # an error while time advanced ends the run with that error (T-0209)
            await self._stop_agents()
            raise
        if end_tick == -1:  # ended because nothing was left: report the last tick
            end_tick = self.clock.current_tick
        self.clock.deregister(_OBSERVER)
        await self._stop_agents()
        return end_tick

    def _activate_working_time_planning(self, policy) -> None:
        """Let the resource agents plan against the working times (ADR 0055)."""
        from ofact.env.simulation.v2.working_times import WorkingTimeCalendar
        from ofact.twin.agent_control_v2.services.working_time_planning import (
            WorkingTimePlanning,
        )

        calendar = getattr(self.change_handler, "working_times", None)
        if not isinstance(calendar, WorkingTimeCalendar):
            return
        overtime = (
            self.clock.to_ticks(policy.max_overtime)
            if policy.max_overtime is not None
            else None
        )
        WorkingTimePlanning(calendar, policy.working_time_start, overtime).activate()

    async def _stop_agents(self) -> None:
        for agent in [
            self.order_pool_agent,
            *self.order_agent_factory.agents,
            *self.resource_agents,
        ]:
            await agent.stop()

    def _tear_down(self) -> None:
        import ofact.twin.agent_control_v2.agents.basic as basic
        from ofact.twin.agent_control_v2.services.planned_utilization import (
            PlannedUtilization,
        )
        from ofact.twin.agent_control_v2.services.stock_provider import StockProvider
        from ofact.twin.agent_control_v2.services.work_order_resolver import (
            WorkOrderResolver,
        )
        from ofact.twin.agent_control_v2.utils.contact_provider import (
            InProcessDirectory,
        )
        from ofact.twin.agent_control_v2.utils.shared_ssl_context import (
            uninstall_shared_ssl_context,
        )
        from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock

        from ofact.twin.agent_control_v2.services.working_time_planning import (
            WorkingTimePlanning,
        )

        WorkingTimePlanning.deactivate()
        SimulationClock.deactivate()
        InProcessDirectory.deactivate()
        StockProvider.deactivate()
        WorkOrderResolver.deactivate()
        PlannedUtilization.deactivate()
        if self._previous_kinds is not None:
            basic.TIME_PROVIDER_KIND, basic.CONTACT_PROVIDER_KIND = self._previous_kinds
            self._previous_kinds = None
            uninstall_shared_ssl_context()
