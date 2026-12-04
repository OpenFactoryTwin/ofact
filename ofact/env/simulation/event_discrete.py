"""
This file encapsulates the event discrete simulation, triggered from the change handler, that passes process_executions
and later maybe orders and other objects to the simulation.
On the way back to the agents, the actual process_executions and orders are passed to the agents
(also through the change handler)
Note: for the shop_floor (if only sensor data available, the agent calls a service)
@last update: 16.1.2026
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

import logging
from copy import deepcopy
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Union, Optional, Dict, List, Tuple

import numpy as np

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
from ofact.env.environment import Environment
from ofact.env.simulation.entity_queue import EntitiesEventsQueue, ConveyorBeltsQueue
from ofact.env.simulation.resource_execution_order import ResourceExecutionOrder
from ofact.env.helper import np_datetime64_to_datetime

from ofact.twin.state_model.entities import (
    Resource,
    StationaryResource,
    WorkStation,
    Warehouse,
    Storage,
    ConveyorBelt,
    NonStationaryResource,
    ActiveMovingResource,
    PassiveMovingResource,
)
from ofact.twin.state_model.processes import (
    ProcessExecution,
    ValueAddedProcess,
    Process,
    TransitionController,
    get_process_transition_type,
)
from ofact.twin.state_model.sales import Order

try:
    from ofact.twin.path_planning.rt_interface import RoutingService
except ModuleNotFoundError as e:
    RoutingService = None
    print(e)

if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel
    from ofact.twin.state_model.time import (
        AvailabilityPlan,
        AvailabilityPlanConveyorBelt,
    )

    from ofact.twin.change_handler.change_handler import ChangeHandlerSimulation

    resources_type_hinting = Union[
        Resource,
        StationaryResource,
        WorkStation,
        Warehouse,
        Storage,
        ConveyorBelt,
        NonStationaryResource,
        ActiveMovingResource,
        PassiveMovingResource,
    ]
else:
    resources_type_hinting = None

logger = logging.getLogger("event_discrete_simulation")


def _update_possible_start_time_stamp(
    possible_start_time_stamp, possible_start_time_stamp_entity
):
    if possible_start_time_stamp_entity is None:
        return possible_start_time_stamp

    if possible_start_time_stamp is None:
        possible_start_time_stamp = possible_start_time_stamp_entity
    elif possible_start_time_stamp_entity > possible_start_time_stamp:
        possible_start_time_stamp = possible_start_time_stamp_entity

    return possible_start_time_stamp


class EventDiscreteSimulation(Environment):
    """
    The event discrete simulation goes from event to event and effect the environment/ digital_twin.
    After each event batch, the simulation stops.
    Event batch: Events that are handled at the same time (same second are handled with one stop after execution)
    """

    def __init__(
        self,
        change_handler: ChangeHandlerSimulation,
        start_time,
        processes_to_stop: set[Process],
    ):
        super(EventDiscreteSimulation, self).__init__(
            change_handler=change_handler, start_time=start_time
        )
        self.change_handler: ChangeHandlerSimulation

        # all processes where the simulation stops
        self.processes_to_stop = processes_to_stop

        self.from_plan = False  # sample or get expected lead time

        self.simulation_queue_empty_counter = 0

        self.waiting_times_resources = {}

        # for differences between PLAN and ACTUAL process executions
        self._entity_event_queue_mapper: dict[
            resources_type_hinting, Union[EntitiesEventsQueue, ConveyorBeltsQueue]
        ] = {
            Resource: EntitiesEventsQueue,
            StationaryResource: EntitiesEventsQueue,
            Storage: EntitiesEventsQueue,
            WorkStation: EntitiesEventsQueue,
            Warehouse: EntitiesEventsQueue,
            ConveyorBelt: ConveyorBeltsQueue,
            NonStationaryResource: EntitiesEventsQueue,
            ActiveMovingResource: EntitiesEventsQueue,
            PassiveMovingResource: EntitiesEventsQueue,
        }

        # using the process_executions_plan as reference
        self._entity_events_queues: Dict[
            Union[AvailabilityPlan, AvailabilityPlanConveyorBelt],
            Union[EntitiesEventsQueue, ConveyorBeltsQueue],
        ] = {}

        self.process_executions_in_entity_event_queues = []

        self._new_process_executions_batch: dict[Order, list[ProcessExecution]] = {}
        self._predecessor_process_executions: dict[
            ProcessExecution, list[ProcessExecution]
        ] = {}

        # Fixed execution order per resource - never reordered after initial insertion
        self._resource_execution_orders: Dict[
            Union[AvailabilityPlan, AvailabilityPlanConveyorBelt],
            ResourceExecutionOrder,
        ] = {}
        self._part_execution_orders: Dict[Any, ResourceExecutionOrder] = {}

    def get_simulation_output(self) -> Dict:
        """return information about the simulation run"""
        simulation_output = {}
        return simulation_output

    def check_simulation_queue_empty(self):
        return self._planned_events_queue.empty()

    def plan_order_release(self, order: Order):
        """
        Store a planned order in the planned events queue to release them later
        and be sure that the order is released at the time (since the simulation stops).
        """
        self._planned_events_queue.store_order(order)

    def execute_process_execution(
        self,
        process_execution: ProcessExecution,
        deviation_tolerance_time_delta: Optional[timedelta] = None,
        notification_time_delta: Optional[timedelta] = None,
    ):
        print(
            "Execute process",
            process_execution.order.identification,
            process_execution.get_process_name(),
            process_execution.executed_start_time,
            process_execution.executed_end_time,
        )
        self._planned_events_queue.store_process_execution(
            process_execution=process_execution,
            type_="PLAN",
            deviation_tolerance_time_delta=deviation_tolerance_time_delta,
            notification_time_delta=notification_time_delta,
        )

        # update the dynamic attributes with planned process_execution effects
        process_execution.execute()
        self._new_process_executions_batch.setdefault(
            process_execution.order, []
        ).append(process_execution)

        # Register PE in fixed resource execution order
        self._register_pe_in_resource_order(process_execution)

    def _register_pe_in_resource_order(self, process_execution: ProcessExecution):
        """Register a PLAN PE in the fixed execution order for each of its resources."""
        resources = process_execution.get_resources()
        for resource in resources:
            key = resource.availability_plan
            if key not in self._resource_execution_orders:
                self._resource_execution_orders[key] = ResourceExecutionOrder()
            self._resource_execution_orders[key].add_plan_pe(
                process_execution=process_execution,
                start_time=process_execution.executed_start_time,
            )

        parts = process_execution.get_parts()
        for part in parts:
            if part not in self._part_execution_orders:
                self._part_execution_orders[part] = ResourceExecutionOrder()
            self._part_execution_orders[part].add_plan_pe(
                process_execution=process_execution,
                start_time=process_execution.executed_start_time,
            )

    def _initial_handling_round(self):
        new_process_execution_dict, self._new_process_executions_batch = (
            self._new_process_executions_batch,
            {},
        )
        for _, process_executions in new_process_execution_dict.items():
            process_executions.sort(key=lambda p: p.executed_start_time)

            entities_process_executions = {}
            for process_execution in process_executions:
                self._set_process_execution_in_entity_events_queues(
                    process_execution=process_execution,
                    start_time=process_execution.executed_start_time,
                    event_type="PLAN",
                )
                entities = process_execution.get_entities()
                for entity in entities:
                    entities_process_executions.setdefault(entity, []).append(
                        process_execution
                    )

            for (
                entity,
                entity_process_executions,
            ) in entities_process_executions.items():
                if len(entity_process_executions) > 1:
                    for i in range(len(entity_process_executions) - 1, 0, -1):
                        if (
                            entity_process_executions[i]
                            in self._predecessor_process_executions
                        ):
                            if (
                                entity_process_executions[i - 1]
                                in self._predecessor_process_executions[
                                    entity_process_executions[i]
                                ]
                            ):
                                continue
                        self._predecessor_process_executions.setdefault(
                            entity_process_executions[i], []
                        ).append(entity_process_executions[i - 1])

    async def simulate(self):
        self._initial_handling_round()

        if self._simulation_end_arrived():
            await self._end_simulation()
            return None

        queue_empty_stop = await self._queue_empty_stop()
        if queue_empty_stop:
            self.frequency_without_execution += 1
            return None

        self.frequency_without_execution = 0

        process_executions_actual = []
        while True:
            if self._planned_events_queue.empty():
                if process_executions_actual:
                    break
                else:
                    return None

            (
                event_object,
                time_stamp,
                deviation_tolerance_time_delta,
                notification_time_delta,
                objects_for_notification,
            ) = self._planned_events_queue.pop_next_event()

            process_execution_actual, order, time_stamp, objects_for_notification = (
                self.simulate_until_next_stop(
                    event_object,
                    time_stamp,
                    objects_for_notification,
                    deviation_tolerance_time_delta,
                    notification_time_delta,
                )
            )

            if process_execution_actual is not None:
                process_executions_actual.append(process_execution_actual)

            if order is not None:
                self.change_handler.reminder_for_order_release(order=order)

            if self._simulation_end_arrived():
                await self._end_simulation()
                return None

            if not process_executions_actual:
                continue

            process_execution_to_stop = self._process_execution_to_stop(
                process_executions_actual[-1]
            )
            if process_execution_to_stop:
                break

        if objects_for_notification:
            self.change_handler.set_notification_for_executions_ending_soon(
                objects_for_notification
            )
        # for pe in process_executions_actual:
        #     print("Actual PE deposit:", pe.main_resource.name, pe.executed_start_time, pe.executed_end_time,
        #           pe.connected_process_execution.identification)
        self.change_handler.add_actual_process_executions(
            actual_process_executions=process_executions_actual
        )

        print(
            f"{datetime.now().time()} [{'Env':35} | {self.__class__.__name__:35}] Time: {self._current_time} -"
            f" {self._planned_events_queue.get_queue_length()} (Queue Level)"
        )

        return process_executions_actual

    async def _queue_empty_stop(self):
        if not self._planned_events_queue.empty():
            self.simulation_queue_empty_counter = 0
            return False

        self.simulation_queue_empty_counter += 1
        print(
            f"{datetime.now()} [{self.__class__.__name__:35}] Simulation waiting for new process_executions"
        )
        if self.simulation_queue_empty_counter >= 50:
            print(
                "End the simulation because no new events are added to the event_queue ..."
            )
            await self.change_handler.end_simulation(end_simulation_agents=True)

        return True

    def _process_execution_to_stop(self, actual_process_execution):
        if (
            isinstance(actual_process_execution.process, ValueAddedProcess)
            or actual_process_execution.process in self.processes_to_stop
        ):
            process_execution_to_stop = True
        else:
            process_execution_to_stop = False

        return process_execution_to_stop

    def simulate_until_next_stop(
        self,
        event_object,
        time_stamp,
        objects_for_notification,
        deviation_tolerance_time_delta: Optional[timedelta],
        notification_time_delta: Optional[timedelta],
    ):
        """Simulate until actual process_execution is executed"""

        process_execution_actual = None
        order = None
        while event_object is not None:
            if isinstance(event_object, ProcessExecution):
                process_execution_actual = self._handle_process_execution(
                    process_execution=event_object,
                    time_stamp=time_stamp,
                    deviation_tolerance_time_delta=deviation_tolerance_time_delta,
                    notification_time_delta=notification_time_delta,
                )

                if process_execution_actual is not None:
                    break

                (
                    event_object,
                    time_stamp,
                    deviation_tolerance_time_delta,
                    notification_time_delta,
                    objects_for_notification,
                ) = self._planned_events_queue.pop_next_event(time_stamp)

            elif isinstance(event_object, Order):
                break

        return process_execution_actual, order, time_stamp, objects_for_notification

    def _handle_process_execution(
        self,
        process_execution: ProcessExecution,
        time_stamp,
        deviation_tolerance_time_delta: Optional[timedelta],
        notification_time_delta: Optional[timedelta],
    ) -> Optional[ProcessExecution]:
        """Introduce a different handling of actual and plan process_executions"""
        if process_execution.event_type == ProcessExecution.EventTypes.ACTUAL:
            process_execution_actual = self._handle_actual_process_execution(
                process_execution_actual=process_execution,
                deviation_tolerance_time_delta=deviation_tolerance_time_delta,
                end_time=time_stamp,
            )
        else:
            self._handle_plan_process_execution(
                process_execution_plan=process_execution,
                start_time=time_stamp,
                deviation_tolerance_time_delta=deviation_tolerance_time_delta,
                notification_time_delta=notification_time_delta,
            )
            process_execution_actual = None

        return process_execution_actual

    def _handle_plan_process_execution(
        self,
        process_execution_plan: ProcessExecution,
        start_time,
        deviation_tolerance_time_delta: Optional[timedelta],
        notification_time_delta: Optional[timedelta],
        next_event: bool = True,
    ):
        print(
            "PLAN PE:",
            process_execution_plan.get_name(),
            process_execution_plan.order.external_identifications,
            process_execution_plan.executed_start_time,
            process_execution_plan.executed_end_time,
        )

        # Step 0: Fill entity queues if not already present
        already_in_queue = (
            process_execution_plan in self.process_executions_in_entity_event_queues
        )
        if not already_in_queue:
            event_type = "PLAN" if next_event else "PLAN_ACTUAL"
            self._set_process_execution_in_entity_events_queues(
                process_execution=process_execution_plan,
                start_time=start_time,
                event_type=event_type,
            )

        # Step 1: Check fixed resource execution order (predecessors must be completed)
        blocked_until = self._get_blocked_until_time(process_execution_plan, start_time)
        if blocked_until is not None and blocked_until > start_time:
            logger.debug(
                "[ResourceOrder] Shifting '%s (%d)' from %s to %s (predecessor not completed)",
                process_execution_plan.get_process_name(),
                process_execution_plan.identification,
                start_time,
                blocked_until,
            )
            self._planned_events_queue.store_process_execution(
                process_execution=process_execution_plan,
                time_stamp=blocked_until,
                type_="PLAN",
                deviation_tolerance_time_delta=deviation_tolerance_time_delta,
                notification_time_delta=notification_time_delta,
            )
            for resource in process_execution_plan.get_resources():
                eq_key = resource.availability_plan
                if eq_key in self._entity_events_queues:
                    self._entity_events_queues[eq_key].update_event(
                        process_execution_plan, blocked_until
                    )
            if not next_event and not already_in_queue:
                self._remove_process_execution_from_entity_event_queue(
                    process_execution_plan
                )
            return

        # Step 2: Check executability (resource availability, parts availability)
        executable = self.check_plan_process_executability(
            process_execution_plan,
            start_time,
            deviation_tolerance_time_delta,
            notification_time_delta,
            next_event,
        )
        if not executable:
            if not next_event and not already_in_queue:
                self._remove_process_execution_from_entity_event_queue(
                    process_execution_plan
                )
            return

        start_time = start_time.replace(microsecond=0)

        # Step 3: Get process lead time and create ACTUAL PE
        start_time, process_lead_time, from_plan = self._get_process_lead_time(
            process_execution_plan, start_time
        )

        actual_process_execution = self._create_actual_process_execution(
            plan_process_execution=process_execution_plan,
            source_application=process_execution_plan.source_application,
            executed_start_time=start_time,
            process_lead_time=process_lead_time,
            time_execution=True,
            from_plan=from_plan,
            end_time=True,
        )

        self.set_current_time(start_time)

        if not next_event:
            self._planned_events_queue.remove_event(event=process_execution_plan)

        self._planned_events_queue.store_process_execution(
            process_execution=actual_process_execution,
            type_="ACTUAL",
            deviation_tolerance_time_delta=deviation_tolerance_time_delta,
            notification_time_delta=notification_time_delta,
        )

        self._remove_process_execution_from_entity_event_queue(process_execution_plan)
        self._set_process_execution_in_entity_events_queues(
            process_execution=actual_process_execution,
            start_time=start_time,
            event_type="ACTUAL",
            resources_from_plan=True,
        )

    def _get_blocked_until_time(
        self, process_execution: ProcessExecution, start_time: datetime
    ) -> Optional[datetime]:
        """
        Check the fixed resource AND part execution order.
        If any predecessor on any resource or part hasn't finished yet, return its estimated end time.
        """
        max_end = None

        # Check resource execution orders
        for resource in process_execution.get_resources():
            key = resource.availability_plan
            order = self._resource_execution_orders.get(key)
            if order is None:
                continue

            pending_predecessors = order.get_pending_predecessors(process_execution)
            for pred in pending_predecessors:
                end = self._get_predecessor_estimated_end(pred)
                if end is not None and end > start_time:
                    max_end = end if max_end is None else max(max_end, end)

        # Check part execution orders
        for part in process_execution.get_parts():
            order = self._part_execution_orders.get(part)
            if order is None:
                continue

            pending_predecessors = order.get_pending_predecessors(process_execution)
            for pred in pending_predecessors:
                end = self._get_predecessor_estimated_end(pred)
                if end is not None and end > start_time:
                    max_end = end if max_end is None else max(max_end, end)

        return max_end

    def _get_predecessor_estimated_end(
        self, pred: ProcessExecution
    ) -> Optional[datetime]:
        """
        Get the estimated end time of a predecessor PE.
        Priority: ACTUAL end time > MAX entity queue updated end > plan end time.
        """
        # 1. If ACTUAL already exists, use its definitive end time
        actual = pred.get_actual_process_execution()
        if actual is not None:
            return actual.executed_end_time

        # 2. PLAN still waiting - use MAX shifted time across ALL resource queues
        max_end = None
        for resource in pred.get_resources():
            eq_key = resource.availability_plan
            queue = self._entity_events_queues.get(eq_key)
            if queue is None:
                continue
            end = queue.get_updated_end_time(pred)
            if end is not None and (max_end is None or end > max_end):
                max_end = end

        if max_end is not None:
            return max_end

    def _get_process_lead_time(self, process_execution_plan, start_time):
        return start_time, None, self.from_plan

    def _set_process_execution_in_entity_events_queues(
        self, process_execution, start_time, event_type, resources_from_plan=False
    ):
        """
        Set the process_execution in the entity events queues to handle disturbances or
        different lead times in PLAN and ACTUAL process execution.
        """
        process_execution_plan = process_execution.get_plan_process_execution()
        if not resources_from_plan:
            resources = process_execution.get_resources()
        else:
            resources = process_execution_plan.get_resources()

        for resource in resources:
            if resource.availability_plan not in self._entity_events_queues:
                entity_events_queue: EntitiesEventsQueue = (
                    self._entity_event_queue_mapper[resource.__class__]
                )
                self._entity_events_queues[resource.availability_plan] = (
                    entity_events_queue(entity=resource)
                )

            resource_event_queue = self._entity_events_queues[
                resource.availability_plan
            ]
            resource_event_queue.set_entity(entity=resource)
            resource_event_queue.store_process_execution(
                process_execution=process_execution,
                time_stamp=process_execution_plan.executed_start_time,
                type_=event_type,
            )
            resource_event_queue.update_event(
                event=process_execution, time_stamp=start_time
            )

        self.process_executions_in_entity_event_queues.append(process_execution)

    def check_plan_process_executability(
        self,
        process_execution: ProcessExecution,
        start_time,
        deviation_tolerance_time_delta: Optional[timedelta],
        notification_time_delta: Optional[timedelta],
        next_event: bool = True,
    ) -> bool:
        """
        Check if all required entities are available at the start_time.
        If not the process execution is shifted into the future.
        """
        available = True

        # check resources availability
        possible_start_time_stamp_resource = (
            self._get_possible_start_time_stamp_resources(
                process_execution=process_execution, time_now=start_time
            )
        )
        possible_start_time_stamp_part, part_found = (
            self._get_possible_start_time_stamp_parts(
                process_execution=process_execution, time_now=start_time
            )
        )

        possible_start_time_stamp64 = deepcopy(possible_start_time_stamp_resource)
        reason = []
        if possible_start_time_stamp64 is not None:
            reason.append("RESOURCE")
        if possible_start_time_stamp_part is not None:
            reason.append("PART")
            if possible_start_time_stamp64 is None:
                possible_start_time_stamp64 = possible_start_time_stamp_part
            elif possible_start_time_stamp64 < possible_start_time_stamp_part:
                possible_start_time_stamp64 = possible_start_time_stamp_part

        if possible_start_time_stamp64 is None:
            return available

        possible_start_time_stamp = np_datetime64_to_datetime(
            possible_start_time_stamp64
        )

        shifting = False
        event_type = "PLAN"
        if start_time <= possible_start_time_stamp and next_event:
            if deviation_tolerance_time_delta is not None:
                print(
                    f"deviation_tolerance_time_delta:{deviation_tolerance_time_delta}"
                )
            shifting = True
        elif not next_event and part_found:
            current_event = self._planned_events_queue.get_current_time_event_np64(
                process_execution
            )
            if current_event.astype(
                "datetime64[s]"
            ) != possible_start_time_stamp64.astype("datetime64[s]"):
                event_type = "PLAN_ACTUAL"
                shifting = True

        if shifting:
            print(
                f"Shifting '{process_execution.get_process_name()} - {process_execution.identification}' "
                f"from {start_time} to {possible_start_time_stamp} because of {reason}"
            )

            self._planned_events_queue.store_process_execution(
                process_execution=process_execution,
                time_stamp=possible_start_time_stamp,
                type_=event_type,
                deviation_tolerance_time_delta=deviation_tolerance_time_delta,
                notification_time_delta=notification_time_delta,
            )

            resources = process_execution.get_resources()
            for resource in resources:
                resource_event_queue = self._entity_events_queues[
                    resource.availability_plan
                ]
                resource_event_queue.update_event(
                    process_execution, possible_start_time_stamp
                )

            available = False

        return available

    def _get_possible_start_time_stamp_resources(
        self, process_execution: ProcessExecution, time_now
    ) -> Optional[np.datetime64]:
        """If no process_execution before, the return value must be None to avoid a false order."""
        resources = process_execution.get_resources()
        possible_start_time_stamp = None

        for resource in resources:
            entity_events_queue: EntitiesEventsQueue = self._entity_events_queues[
                resource.availability_plan
            ]

            possible_start_time_stamp_resource = (
                entity_events_queue.get_possible_start_time_stamp(
                    process_execution, time_now
                )
            )

            possible_start_time_stamp = _update_possible_start_time_stamp(
                possible_start_time_stamp, possible_start_time_stamp_resource
            )

        return possible_start_time_stamp

    def _get_possible_start_time_stamp_parts(
        self, process_execution: ProcessExecution, time_now
    ) -> tuple[Optional[np.datetime64], bool]:
        """Check parts availability for the process execution."""

        parts = process_execution.get_parts()
        main_resource = process_execution.main_resource
        origin = process_execution.origin
        destination = process_execution.destination
        process_transition_type, intersection = get_process_transition_type(
            origin=origin, destination=destination, class_name=self.__class__.__name__
        )
        possible_start_time_stamp = None
        part_found_general = True
        for part in parts:
            part_found = False
            if (
                process_transition_type == TransitionController.Types.TRANSFER
                and origin is None
            ):
                continue

            if (
                process_transition_type == TransitionController.Types.TRANSFER
                or process_transition_type == TransitionController.Types.NO_TRANSITION
            ):
                part_found, possible_start_time_stamp_part = (
                    self.get_part_availability_time(
                        origin, part, process_execution, time_now
                    )
                )

                if part_found:
                    possible_start_time_stamp = _update_possible_start_time_stamp(
                        possible_start_time_stamp, possible_start_time_stamp_part
                    )
                    continue

            if process_transition_type == TransitionController.Types.TRANSPORT:
                part_found, possible_start_time_stamp_part = (
                    self.get_part_availability_time(
                        main_resource, part, process_execution, time_now
                    )
                )

                if part_found:
                    possible_start_time_stamp = _update_possible_start_time_stamp(
                        possible_start_time_stamp, possible_start_time_stamp_part
                    )
                    continue

            resources = process_execution.get_resources()
            resources = list(set(resources) - {main_resource})

            for resource in resources:
                part_found, possible_start_time_stamp_part = (
                    self.get_part_availability_time(
                        resource, part, process_execution, time_now
                    )
                )
                if part_found:
                    break

            if not part_found:
                part_found_general = False

                if process_execution not in self._predecessor_process_executions:
                    # Fallback: derive predecessors from fixed resource execution order
                    fallback_predecessors = self._get_fallback_predecessors(
                        process_execution
                    )
                    if not fallback_predecessors:
                        raise Exception(
                            f"Part '{part}' not available and no predecessor found for "
                            f"'{process_execution.get_process_name()}'"
                        )
                    predecessor_process_executions = fallback_predecessors
                else:
                    predecessor_process_executions = (
                        self._predecessor_process_executions[process_execution]
                    )

                max_time = time_now
                for predecessor_pe in predecessor_process_executions:
                    end_time = self._get_predecessor_estimated_end(predecessor_pe)
                    if end_time is not None and end_time > max_time:
                        max_time = end_time

                if max_time == time_now:
                    possible_start_time_stamp = max_time + timedelta(seconds=1)
                else:
                    possible_start_time_stamp = max_time
                possible_start_time_stamp = np.datetime64(possible_start_time_stamp)

        return possible_start_time_stamp, part_found_general

    def _get_fallback_predecessors(
        self, process_execution: ProcessExecution
    ) -> List[ProcessExecution]:
        """
        Derive predecessors from resource AND part execution orders
        when no explicit predecessor is registered in _predecessor_process_executions.
        """
        fallback = []

        for resource in process_execution.get_resources():
            key = resource.availability_plan
            order = self._resource_execution_orders.get(key)
            if order is not None:
                pred = order.get_direct_predecessor(process_execution)
                if pred is not None and pred not in fallback:
                    fallback.append(pred)

        # Parts (new)
        for part in process_execution.get_parts():
            order = self._part_execution_orders.get(part)
            if order is not None:
                pred = order.get_direct_predecessor(process_execution)
                if pred is not None and pred not in fallback:
                    fallback.append(pred)

        return fallback

    def get_part_availability_time(self, resource, part, process_execution, time_now):
        possible_start_time_stamp_part = None
        part_found = False
        if resource is None:
            return part_found, possible_start_time_stamp_part

        resource_events_queue = self._entity_events_queues[resource.availability_plan]
        part_found, possible_start_time_stamp_part = (
            resource_events_queue.get_parts_availability_time(
                resource, part, process_execution, time_now
            )
        )

        return part_found, possible_start_time_stamp_part

    def _handle_actual_process_execution(
        self,
        process_execution_actual: ProcessExecution,
        deviation_tolerance_time_delta: Optional[timedelta],
        end_time,
    ):
        """Handle the actual process execution"""

        print(
            "Actual PE:",
            process_execution_actual.executed_start_time,
            process_execution_actual.executed_end_time,
            process_execution_actual.get_name(),
            process_execution_actual.order.identification,
        )

        process_execution_actual.execute()
        self.set_current_time(end_time)

        # Mark the PLAN PE as completed in the fixed resource execution order
        plan_pe = process_execution_actual.connected_process_execution
        self._mark_plan_pe_completed(plan_pe)

        end_time_deviation_from_plan = (
            process_execution_actual.get_end_time_deviation_from_plan()
        )
        negative_deviation_to_handle_within_simulation = False
        if abs(end_time_deviation_from_plan) > timedelta(0):
            negative_deviation_to_handle_within_simulation = True

        self._remove_process_execution_from_entity_event_queue(
            process_execution_actual, resources_from_plan=False
        )
        if not negative_deviation_to_handle_within_simulation:
            return process_execution_actual

        process_executions_to_recheck = []
        resources = process_execution_actual.get_resources()
        possible_new_start_time_stamp = process_execution_actual.executed_end_time
        for resource in resources:
            entity_events_queue: EntitiesEventsQueue = self._entity_events_queues[
                resource.availability_plan
            ]

            event_object, _ = entity_events_queue.get_next_event()
            if event_object:
                if event_object.check_actual():
                    continue
                process_executions_to_recheck.append(
                    (event_object, possible_new_start_time_stamp)
                )

        if process_executions_to_recheck:
            self._try_to_bring_process_executions_forward(process_executions_to_recheck)

        if (
            process_execution_actual.connected_process_execution
            in self._predecessor_process_executions
        ):
            del self._predecessor_process_executions[
                process_execution_actual.connected_process_execution
            ]

        return process_execution_actual

    def _mark_plan_pe_completed(self, plan_pe: ProcessExecution):
        """Mark a PLAN PE as completed in all resource execution orders it belongs to."""
        for resource in plan_pe.get_resources():
            key = resource.availability_plan
            order = self._resource_execution_orders.get(key)
            if order is not None:
                order.mark_completed(plan_pe)

        for part in plan_pe.get_parts():
            order = self._part_execution_orders.get(part)
            if order is not None:
                order.mark_completed(plan_pe)

    def _remove_process_execution_from_entity_event_queue(
        self, process_execution, resources_from_plan=False
    ):
        """Remove the event from the entities event queues."""
        if not resources_from_plan:
            resources = process_execution.get_resources()
        else:
            process_execution_plan = process_execution.get_plan_process_execution()
            resources = process_execution_plan.get_resources()

        for resource in resources:
            entity_events_queue: EntitiesEventsQueue = self._entity_events_queues[
                resource.availability_plan
            ]
            entity_events_queue.remove_event(process_execution)

        self.process_executions_in_entity_event_queues.remove(process_execution)

    def _try_to_bring_process_executions_forward(
        self, process_executions_to_recheck: (List[Tuple[ProcessExecution, datetime]])
    ):
        """
        Iterate through the process executions and try to prioritize them because
        e.g. the process execution ended before the planned end time.
        """
        for process_execution, possibly_new_start_time in process_executions_to_recheck:
            deviation_tolerance_time_delta = (
                self._planned_events_queue.get_deviation_tolerance_time_delta(
                    process_execution
                )
            )
            notification_time_delta = (
                self._planned_events_queue.get_notification_time_delta(
                    process_execution
                )
            )
            self._handle_plan_process_execution(
                process_execution_plan=process_execution,
                start_time=possibly_new_start_time,
                deviation_tolerance_time_delta=deviation_tolerance_time_delta,
                notification_time_delta=notification_time_delta,
                next_event=False,
            )

    # #### SIMULATION END ##########################################################################################

    def _simulation_end_arrived(self):
        simulation_end_arrived = False
        if self._time_limit is not None:
            if self._current_time > self._time_limit:
                simulation_end_arrived = True

        return simulation_end_arrived

    async def _end_simulation(self):
        print(
            f"End the simulation because time limit '{self._time_limit}' reached "
            f"with current time '{self._current_time}'..."
        )
        await self.change_handler.end_simulation(end_simulation_agents=True)

    def _set_waiting_times(self, process_execution):
        waiting_time_delta = (
            process_execution.executed_start_time
            - process_execution.connected_process_execution.executed_start_time
        )
        waiting_time_delta_seconds = waiting_time_delta.seconds
        participating_resources = process_execution.get_resources()
        for participating_resource in participating_resources:
            self.waiting_times_resources.setdefault(participating_resource, []).append(
                waiting_time_delta_seconds
            )


class EventDiscreteWithRoutePlanningSimulation(EventDiscreteSimulation):
    def __init__(
        self,
        change_handler: ChangeHandlerSimulation,
        start_time,
        processes_to_stop: set[Process],
    ):
        super(EventDiscreteWithRoutePlanningSimulation, self).__init__(
            change_handler=change_handler,
            start_time=start_time,
            processes_to_stop=processes_to_stop,
        )

        self._route_planning_service: RoutingService = None
        self._process_executions_in_planning = {}

    def add_change_handler(self, change_handler):
        state_model: StateModel = change_handler.get_state_model()

        if RoutingService is None:
            raise ModuleNotFoundError("The module RoutingService is not found.")

        simulation_end = self._time_limit
        if self._time_limit is None:
            simulation_end = datetime.max  # ToDo: check feasibility
        self._route_planning_service: RoutingService = RoutingService.from_state_model(
            state_model=state_model,
            current_time=self._current_time,
            simulation_end=simulation_end,
        )

        self.change_handler = change_handler

    # def set_current_time(self, new_current_time: datetime):
    #     super().set_current_time(new_current_time)
    #
    #     # update the current time
    #     self._route_planning_service.simulate_until(new_current_time)

    def _get_process_lead_time(self, process_execution_plan, start_time):
        amrs = [
            resource
            for resource in process_execution_plan.get_resources()
            if isinstance(resource, ActiveMovingResource)
        ]

        if not amrs:
            return super()._get_process_lead_time(process_execution_plan, start_time)

        amr = amrs[0]

        work_execution = (
            process_execution_plan.origin == process_execution_plan.destination
        )
        if work_execution:
            print("START1")
            # place the agv in the workstation
            self._route_planning_service.checkout_agv(
                process_execution_plan, self._current_time, amr
            )
            self._process_executions_in_planning[process_execution_plan] = (
                "VALUE_ADDITION",
                amr,
            )
            process_lead_time = None
            from_plan = True
            print("end1")
            return start_time, process_lead_time, from_plan
        print("interim")
        storage_or_retrieval = not (
            isinstance(process_execution_plan.origin, StationaryResource)
            and isinstance(process_execution_plan.destination, StationaryResource)
        )

        if storage_or_retrieval:
            print("end")
            return super()._get_process_lead_time(process_execution_plan, start_time)

        # transport meant

        # try to add the process_execution as transport order to the route planning service
        self._route_planning_service.add_process_execution(
            process_execution_plan, active_moving_resource=amr
        )
        self._process_executions_in_planning[process_execution_plan] = (
            "TRANSPORT",
            amr,
        )  # ToDo: also delete

        start_time, end_time = self._route_planning_service.execute_process_execution(
            process_execution_plan, self._current_time
        )
        process_lead_time = (end_time - start_time).seconds
        print("Process Lead Time:", process_lead_time)
        from_plan = False

        return start_time, process_lead_time, from_plan

    def _handle_actual_process_execution(
        self,
        process_execution_actual: ProcessExecution,
        deviation_tolerance_time_delta: Optional[timedelta],
        end_time,
    ):
        process_execution_plan = process_execution_actual.connected_process_execution
        if process_execution_plan not in self._process_executions_in_planning:
            return super()._handle_actual_process_execution(
                process_execution_actual=process_execution_actual,
                deviation_tolerance_time_delta=deviation_tolerance_time_delta,
                end_time=end_time,
            )
        end_time_before = end_time
        if (
            self._process_executions_in_planning[process_execution_plan][0]
            == "VALUE_ADDITION"
        ):
            # place the agv in the workstation
            end_time = self._route_planning_service.checkin_agv(
                process_execution_plan,
                self._current_time,
                self._process_executions_in_planning[process_execution_plan][1],
            )
        elif (
            self._process_executions_in_planning[process_execution_plan][0]
            == "TRANSPORT"
        ):
            # equal to current time
            end_time = self._route_planning_service.check_delay(
                planned_process_execution=process_execution_plan,
                current_time=self._current_time,
            )
        else:
            raise Exception(
                f"The process execution plan '{process_execution_plan}' is unknown."
            )

        print("Time comparison:", end_time_before, end_time)

        process_execution_actual = super()._handle_actual_process_execution(
            process_execution_actual=process_execution_actual,
            deviation_tolerance_time_delta=deviation_tolerance_time_delta,
            end_time=end_time,
        )

        del self._process_executions_in_planning[process_execution_plan]

        return process_execution_actual

    async def _end_simulation(self):
        import os

        def write_timestamp(filepath: str = "timestamps.txt"):
            with open(filepath, "a") as f:
                f.write(datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")

        write_timestamp()

        self._route_planning_service.print_conclusions()
        await super()._end_simulation()
