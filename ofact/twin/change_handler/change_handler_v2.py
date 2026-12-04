# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the change handler of the v2 simulation (ADR 0020 section 7, ADR 0019).

``ChangeHandlerSimulationV2`` connects agents, StateModel and the v2 simulation
execution: a submitted plan-PE is stored and admitted to the engine in the same
call (no batch, no round barrier); the actual-PE is stored through the inherited
StateModel write path; the engine's feedback (started, finished, failed,
deadlock) is routed by direct call to the agent that submitted the plan-PE.
Time comes from the ``SimulationClock``; the engine is registered there as an
external event source.

Example:
    change_handler = ChangeHandlerSimulationV2(state_model, clock)
    change_handler.submit(plan_pe, receiver=resource_agent, deviation_tolerance_time_delta=timedelta(minutes=5))
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Any, Optional

# Imports Part 2: PIP Imports
import numpy as np

# Imports Part 3: Project Imports
from ofact.env.simulation.v2.completion import ActualCompletion
from ofact.env.simulation.v2.engine import SimulationExecution
from ofact.env.simulation.v2.failures import ResourceFailureClock
from ofact.env.simulation.v2.ledgers import Ledgers
from ofact.twin.change_handler.change_handler import ChangeHandler
from ofact.twin.change_handler.reactions import Action, ProcessExecutionAction
from ofact.twin.change_handler.state_model_consistency.validation.single_validator import (
    validate_object,
)

if TYPE_CHECKING:
    from ofact.env.simulation.v2.claim import BlockingReason
    from ofact.env.simulation.v2.events import ExecutionFeedback
    from ofact.env.simulation.v2.policy import ExecutionPolicy
    from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock
    from ofact.twin.state_model.model import StateModel
    from ofact.twin.state_model.processes import ProcessExecution


# dispatched parts and further resources stay open in a plan-PE; the engine
# assigns them at start (ADR 0020 section 4, ADR 0022)
_OPEN_IN_PLAN = frozenset({"parts_involved", "resources_used"})


def _ensure_plan_consistency(planned_process_execution: ProcessExecution) -> None:
    """Raise if a plan-PE misses more than its dispatched parts and resources.

    Raises:
        ValueError: an attribute other than the dispatched parts is missing.
    """
    _, missing = validate_object(planned_process_execution)
    missing = [attribute for attribute in missing if attribute not in _OPEN_IN_PLAN]
    if missing:
        raise ValueError(
            f"plan-PE '{planned_process_execution.get_name()}' misses {missing}"
        )


class ChangeHandlerSimulationV2(ChangeHandler):
    """Change handler between v2 agents, the StateModel and the v2 simulation execution.

    Args:
        state_model: the StateModel of the simulation run.
        clock: the time master (ADR 0019).
        agents: agent model (optional, kept for the base class).
        policy: engine policy (start mode, delays, failure policy).
        failure_seed: switches resource failures on with this seed (ADR 0036);
            None: no failures.
        engine_options: further keyword arguments for ``SimulationExecution``
            (e.g. ``duration_model``, ``availability``).
    """

    def __init__(
        self,
        state_model: StateModel,
        clock: SimulationClock,
        agents: Any = None,
        policy: Optional[ExecutionPolicy] = None,
        failure_seed: Optional[int] = None,
        **engine_options,
    ) -> None:
        self._clock = clock
        self._receivers: dict[int, ExecutionFeedback] = {}  # id(plan-PE) -> receiver
        self.ledgers = Ledgers.from_state_model(state_model)
        self._failure_clock: Optional[ResourceFailureClock] = None
        if failure_seed is not None:
            self._failure_clock = ResourceFailureClock.from_resources(
                state_model.get_all_resources(), failure_seed, clock.to_ticks
            )
            engine_options["failure_clock"] = self._failure_clock
        if "availability" not in engine_options:
            # the working times of the resources (ADR 0055); none: always available
            from ofact.env.simulation.v2.working_times import WorkingTimeCalendar

            calendar = WorkingTimeCalendar.from_resources(
                state_model.get_all_resources(), clock.to_tick
            )
            if calendar is not None:
                engine_options["availability"] = calendar
        # the agents plan against the same working times (ADR 0055)
        self.working_times = engine_options.get("availability")
        engine = SimulationExecution(
            self.ledgers,
            time=clock,
            feedback=self,
            policy=policy,
            completion=ActualCompletion(
                clock, self.ledgers.material, sink=self._store_actual
            ),
            **engine_options,
        )
        super().__init__(state_model, environment=engine, agents=agents)
        self.engine: SimulationExecution = engine
        clock.add_event_source(engine)

    # ---------- agents -> simulation ----------

    def submit(
        self,
        planned_process_execution: ProcessExecution,
        receiver: Optional[ExecutionFeedback] = None,
        deviation_tolerance_time_delta: Optional[timedelta] = None,
        notification_time_delta: Optional[timedelta] = None,
    ) -> None:
        """Store a plan-PE and admit it to the engine in the same call.

        Args:
            planned_process_execution: plan-PE to execute.
            receiver: agent that receives the feedback (``ExecutionFeedback``).
            deviation_tolerance_time_delta: allowed start delay.
            notification_time_delta: stored for the later deviation feedback.
        """
        _ensure_plan_consistency(planned_process_execution)
        if receiver is not None:
            self._receivers[id(planned_process_execution)] = receiver
        self._state_model.add_process_execution(
            process_execution=planned_process_execution
        )
        self.engine.execute_process_execution(
            planned_process_execution,
            deviation_tolerance_time_delta=deviation_tolerance_time_delta,
            notification_time_delta=notification_time_delta,
        )

    def act(self, action: Action) -> None:
        """Handle a ``ProcessExecutionAction``; its interface behaviour receives the feedback."""
        if action.type_ != Action.Types.PROCESS_EXECUTION:
            raise NotImplementedError(f"action type {action.type_}")
        action: ProcessExecutionAction
        self.submit(
            action.planned_process_execution,
            receiver=action.env_interface_behaviour
            if action.ape_subscription
            else None,
            deviation_tolerance_time_delta=action.deviation_tolerance_time_delta,
            notification_time_delta=action.notification_time_delta,
        )

    def cancel(self, planned_process_execution: ProcessExecution) -> bool:
        """Cancel a plan-PE that has not started (see ``SimulationExecution.cancel``)."""
        return self.engine.cancel(planned_process_execution)

    # ---------- time (clock is the master) ----------

    def get_current_time(self):
        """Return the calendar time of the clock's current tick."""
        return self._clock.to_datetime(self._clock.current_tick)

    def get_current_time64(self):
        """Return the current time as ``numpy.datetime64`` (seconds)."""
        return np.datetime64(self.get_current_time().replace(microsecond=0), "s")

    def set_current_time(self, new_current_time) -> None:
        """Not supported: the ``SimulationClock`` is the only time master."""
        raise NotImplementedError("time is advanced by the SimulationClock only")

    def planned_events_queue_empty(self) -> bool:
        """True if the engine has nothing admitted, running or pending."""
        return self.engine.planned_events_queue_empty()

    # ---------- simulation -> StateModel ----------

    def _store_actual(self, actual_process_execution: ProcessExecution) -> None:
        """Store an actual-PE in the StateModel (feedback follows via ``on_finished``)."""
        self._single_object_consistency_handler.ensure_process_execution_consistency(
            actual_process_execution, True
        )
        self._state_model.add_process_execution(
            process_execution=actual_process_execution
        )
        if self.observer is not None:
            self.observer.update_kpi()

    # ---------- ExecutionFeedback: resource failures -> StateModel (ADR 0036) ----------

    def on_resource_failed(self, failure: Any, tick: int) -> None:
        """Enter the failure into the resource's AvailabilityPlan; agents get no message.

        The entry ends at the expected repair end until the repair is over.
        """
        availability_plan = getattr(failure.resource, "availability_plan", None)
        if availability_plan is None:
            return
        expected_end = tick + self._failure_clock.expected_repair_ticks(
            failure.resource
        )
        availability_plan.block_failure_period(
            self._time_stamp(tick), self._time_stamp(expected_end)
        )

    def on_resource_repaired(self, failure: Any, tick: int) -> None:
        """Correct the failure entry to the actual repair end."""
        availability_plan = getattr(failure.resource, "availability_plan", None)
        if availability_plan is None:
            return
        availability_plan.update_failure_period_end(
            self._time_stamp(failure.failure_tick), self._time_stamp(tick)
        )

    def _time_stamp(self, tick: int) -> np.datetime64:
        """Return the tick as time stamp of the AvailabilityPlan."""
        return np.datetime64(self._clock.to_datetime(tick), "ns")

    # ---------- ExecutionFeedback: simulation -> agents ----------

    def on_started(self, process_execution: Any, tick: int) -> None:
        """Forward the start to the submitting agent."""
        receiver = self._receivers.get(id(process_execution))
        if receiver is not None:
            receiver.on_started(process_execution, tick)

    def on_finished(self, process_execution: Any, actual: Any, tick: int) -> None:
        """Forward the finish (with the stored actual-PE) to the submitting agent."""
        receiver = self._receivers.pop(id(process_execution), None)
        if receiver is not None:
            receiver.on_finished(process_execution, actual, tick)

    def on_failed(
        self, process_execution: Any, reason: BlockingReason, tick: int
    ) -> None:
        """Forward the failure to the submitting agent (it may replace the plan-PE)."""
        receiver = self._receivers.get(id(process_execution))
        if receiver is not None:
            receiver.on_failed(process_execution, reason, tick)

    def on_deadlock(self, report: list, tick: int) -> None:
        """Forward the deadlock report to every agent with a plan-PE in it."""
        receivers = {}
        for process_execution, _ in report:
            receiver = self._receivers.get(id(process_execution))
            if receiver is not None:
                receivers[id(receiver)] = receiver
        for receiver in receivers.values():
            receiver.on_deadlock(report, tick)
