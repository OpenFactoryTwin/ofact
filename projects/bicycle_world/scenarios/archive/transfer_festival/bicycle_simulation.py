import os
import sys
from datetime import datetime, timedelta
from operator import itemgetter

from ofact.planning_services.model_generation.static_state_model_generator import (
    StaticStateModelGenerator,
)
from ofact.twin.state_model.processes import (
    ProcessExecution,
    Process,
    WorkOrder,
    ValueAddedProcess,
)
from ofact.twin.state_model.time import AvailabilityPlan
from ofact.settings import ROOT_PATH

sys.setrecursionlimit(10000)  # setting a higher recursion limit for pickling

# ToDo: transports (next step)
# scenarios
scenario = "base_mini"
# scenario = "one_further_agv"
# scenario = "two_further_agv"
# scenario = "three_further_agv"
# scenario = "four_further_agv"
# scenario = "five_further_agv"
# scenario = "six_further_agv"
# scenario = "four_painting"
# scenario = "four_gear"


SYSTEM_LOAD_MAX = 30  # also restricted by the main_part_agvs (responsible for the main_part flow through the production)
MINIMAL_PROCESS_BUFFER_TIMES = 0  # for example for tool exchanges required (seconds)
MINIMAL_PROCESS_BUFFER_TIMES_AFTER_FINISHED = 0
# AMOUNT_WORK_STATIONS (5)
# AMOUNT_ORDERS (currently in the twin_generator) - ToDo: should be in the excel file


file_path = f"projects/bicycle_world/models/bicycle_world_{scenario}"

# digital_twin initialisation
digital_twin_xlsx_path = os.path.join(ROOT_PATH, os.path.normpath(file_path + ".xlsx"))
digital_twin_objects = StaticStateModelGenerator(
    digital_twin_xlsx_path,
    CUSTOMER_GENERATION_FROM_EXCEL=True,
    ORDER_GENERATION_FROM_EXCEL=True,
)

all_digital_twin_objects = digital_twin_objects.get_all_digital_twin_objects()
digital_twin = digital_twin_objects.get_state_model()
# digital_twin.order_pool = digital_twin.order_pool[:5]

# digital_twin_pickle_path = os.path.join(ROOT_PATH, 'projects\\bicycle_world\\models\\bicycle_world.pkl')
# with open(digital_twin_pickle_path, 'wb') as outp:
#     pickle.dump(digital_twin_objects, outp, pickle.HIGHEST_PROTOCOL)

stationary_resources = digital_twin.stationary_resources
work_stations = {
    entity_type: resource_lst
    for entity_type, resource_lst in stationary_resources.items()
    if resource_lst
    if resource_lst[0].__class__.__name__ == "WorkStation"
}
warehouses = [
    elem
    for lst in list(stationary_resources.values())
    for elem in lst
    if elem.__class__.__name__ == "Warehouse"
]
warehouse = warehouses[0]
storages = [
    elem
    for lst in list(stationary_resources.values())
    for elem in lst
    if elem.__class__.__name__ == "Storage"
]
active_moving_resources = digital_twin.active_moving_resources
main_part_agvs = [
    agvs
    for entity_type, agvs in active_moving_resources.items()
    if entity_type.name == "Main Part AGV"
][0]
main_part_agv_et = [
    entity_type
    for entity_type, agvs in active_moving_resources.items()
    if entity_type.name == "Main Part AGV"
][0]
main_part_et = [
    part_entity_type
    for part_entity_type in list(digital_twin.parts.keys())
    if part_entity_type.super_entity_type
    if part_entity_type.super_entity_type.name == "frame"
][0].super_entity_type

value_added_processes = digital_twin.processes[ValueAddedProcess]
feature_process_mapping = {}
for process in value_added_processes:
    if process.feature in feature_process_mapping:
        feature_process_mapping[process.feature].append(process)
    else:
        feature_process_mapping[process.feature] = [process]

# main_part_transport_ptm = ProcessTimeModel(identification_s=None,
#                                            process_time_distribution=NormalDistribution(1, sigma=0.1))
# main_part_transport_tsm = TransitionModel(identification_s=None,
#                                           possible_origins=stationary_resources,
#                                           possible_destinations=stationary_resources)
# main_part_transport_tfm = TransformationModel(identification_s=None,
#                                               root_nodes=[])  # not used and therefore not complete
# no_issues_qm = QualityModel(identification_s=None,
#                             quality_distribution=BernoulliDistribution(0))
# main_part_transport_rg = ResourceModel(identification_s=None,
#                                        resources=[main_part_agv_et],
#                                        main_resources=[main_part_agv_et])
# main_part_transport_process = Process(identification_s=None,
#                                       name="main part transport process",
#                                       process_time_model=main_part_transport_ptm,
#                                       transition_model=main_part_transport_tsm,
#                                       transformation_model=main_part_transport_tfm,
#                                       quality_model=no_issues_qm,
#                                       resource_model=[main_part_transport_rg])
main_part_transport_process = [
    process
    for process in digital_twin.processes[Process]
    if process.name == "main part transport"
][0]

planned_processes_pr = {}
production_orders = []
order_pool = digital_twin.order_pool
production_order_pool = []
for idx1, order in enumerate(order_pool):
    features_with_value_added_processes = [
        feature
        for feature in order.features_requested
        if not feature.is_not_chosen_option
    ]
    value_added_processes_requested = {
        feature: feature_process_mapping[feature]
        for feature in features_with_value_added_processes
    }
    processes_requested = [
        process
        for process_lst in list(value_added_processes_requested.values())
        for process in process_lst
    ]
    amount_processes_requested = len(processes_requested)

    process_execution_planner = AvailabilityPlan(
        name=order.customer.name, work_calendar=None
    )  # ToDo: work_calendar from plant

    # create the production order
    production_order = WorkOrder(
        identification=None,
        value_added_processes_completed={},
        value_added_processes_requested=value_added_processes_requested,
        order=order,
        process_execution_plan=process_execution_planner,
    )
    print("Production order id: ", production_order.identification)
    print("Processes requested: ", processes_requested)
    print("Amount processes requested: ", amount_processes_requested)

    production_orders.append(production_order)
    production_order_pool.append(production_order)
    planned_processes_pr[production_order] = 0

production_order_pool_sorted = sorted(
    [
        (production_order, production_order.order.delivery_date_planned)
        for production_order in production_order_pool
    ],
    key=itemgetter(1),
)
orders_in_production = [
    production_order
    for production_order, delivery_date in production_order_pool_sorted[
        :SYSTEM_LOAD_MAX
    ]
]
production_orders_main_part_agvs = {
    orders_in_production[idx]: main_part_agvs[idx]
    for idx in range(min(len(main_part_agvs), SYSTEM_LOAD_MAX))
}
production_order_main_part = {
    production_order: None for production_order in production_order_pool
}
possible_orders = [
    production_order
    for production_order in list(production_orders_main_part_agvs.keys())
]  # orders with main_part_agv
last_resource_production_orders = {
    production_order: warehouse for production_order in production_order_pool
}
process_execution_production_order_mapping = {}

iteration = 0


def consider_transport(
    start_time,
    end_time,
    determined_production_order,
    production_orders_main_part_agvs,
    last_resource_production_orders,
    work_station,
):
    # transport consideration
    start_time_transport, end_time_transport = None, None
    if last_resource_production_orders[determined_production_order] is not None:
        # last work_station given - check transport needed
        if (
            last_resource_production_orders[determined_production_order].identification
            != work_station.identification
        ):
            if type(start_time) != datetime:
                start_time = start_time.to_pydatetime()
            if type(end_time) != datetime:
                end_time = end_time.to_pydatetime()

            # organize transport
            # iterate through the transport resources -
            # they should have time because they only care about one product
            main_resource = production_orders_main_part_agvs[
                determined_production_order
            ]
            origin = last_resource_production_orders[determined_production_order]
            destination = work_station
            transport_time = main_part_transport_process.get_expected_process_time(
                main_resource, origin, destination
            )
            start_time_transport = start_time
            end_time_transport = start_time + timedelta(seconds=transport_time)
            # start_time postponed/ shifted
            start_time += timedelta(seconds=transport_time)
            end_time += timedelta(seconds=transport_time)

    return start_time_transport, end_time_transport, start_time, end_time


def create_process_execution(
    process_,
    executed_start_time,
    executed_end_time,
    parts_involved,
    resulting_quality,
    resources_used,
    main_resource,
    origin,
    destination,
    order,
    event_type=ProcessExecution.EventTypes.PLAN,
    source_application="RIO bike company",
):
    if type(executed_start_time) != datetime:
        executed_start_time = executed_start_time.to_pydatetime()
    if type(executed_end_time) != datetime:
        executed_end_time = executed_end_time.to_pydatetime()

    process_execution = ProcessExecution(
        event_type=event_type,
        executed_start_time=executed_start_time,
        executed_end_time=executed_end_time,
        process=process_,
        parts_involved=parts_involved,
        resulting_quality=resulting_quality,
        resources_used=resources_used,
        main_resource=main_resource,
        origin=origin,
        destination=destination,
        source_application=source_application,
        order=order,
    )

    digital_twin.add_process_execution(process_execution=process_execution)

    return process_execution


planned_processes_as = {
    work_station: 0
    for work_station_lst in list(work_stations.values())
    for work_station in work_station_lst
}
while production_order_pool:
    # production_order_pool to possible_processes_pool (with time_stamps)
    # random.shuffle(work_stations)
    for entity_type_as, work_station_lst in work_stations.items():
        if len(work_station_lst) > 1:
            selection_needed = True
        else:
            selection_needed = False
        work_station = work_station_lst[
            0
        ]  # random selection - assumption: same settings/ behaviour
        print("iteration ", iteration)
        iteration += 1
        work_station_entity_type = entity_type_as
        process_pool_nested = [
            (production_order, production_order.possible_value_added_processes)
            for production_order in possible_orders
        ]
        # print("requested 1 ",
        #       [str(production_order.identification_s) + " " +
        #        str(list(production_order.value_added_processes_requested.values())[0])
        #        for production_order in production_order_pool])
        process_pool = [
            (production_order, process)
            for (production_order, process_lst) in process_pool_nested
            for process in process_lst
        ]
        possible_processes = [
            (production_order, process)
            for (production_order, process) in process_pool
            if process.resource_model[0]
            .main_resources[0]
            .check_entity_type_match(work_station_entity_type)
        ]

        if possible_processes:
            determined_production_order, determined_process = possible_processes.pop(0)
            # print("possible process name: ", [(production_order.identification_s, possible_process.identification_s)
            #                                   for production_order, possible_process in possible_processes])
        else:
            continue

        best_alternative_option = None
        while True:
            expected_process_time = determined_process.get_expected_process_time(
                work_station, work_station, work_station
            )

            start_time_c = datetime(2022, 8, 30, 8, 0, 6)
            while True:
                best_start_time = None
                start_time_c_begin = start_time_c
                for work_station_s in work_station_lst:
                    if len(work_station_lst) > 1:
                        print
                    start_time_c, end_time_c = (
                        work_station_s._availability_plan.get_next_possible_period(
                            timedelta(seconds=expected_process_time),
                            start_time=start_time_c_begin,
                        )
                    )
                    start_time_c += timedelta(seconds=MINIMAL_PROCESS_BUFFER_TIMES)
                    start_time_c, end_time_c = (
                        work_station_s._availability_plan.get_next_possible_period(
                            timedelta(seconds=expected_process_time),
                            start_time=start_time_c,
                        )
                    )

                    (
                        start_time_transport_c,
                        end_time_transport_c,
                        start_time_c,
                        end_time_c,
                    ) = consider_transport(
                        start_time_c,
                        end_time_c,
                        determined_production_order,
                        production_orders_main_part_agvs,
                        last_resource_production_orders,
                        work_station_s,
                    )

                    blockers, process_executions = (
                        work_station_s._availability_plan._check_clash(
                            start_time_c, end_time_c, issue_id=None
                        )
                    )

                    if best_start_time is None and blockers[0] is None:
                        best_start_time = start_time_c
                        end_time = end_time_c
                        start_time_transport = start_time_transport_c
                        end_time_transport = end_time_transport_c
                        work_station = work_station_s
                    elif best_start_time is None:
                        pass
                    elif start_time_c < best_start_time and blockers[0] is None:
                        best_start_time = start_time_c
                        end_time = end_time_c
                        start_time_transport = start_time_transport_c
                        end_time_transport = end_time_transport_c
                        work_station = work_station_s
                start_time = best_start_time

                if best_start_time:
                    break

                start_time_c = end_time_c

            if start_time_transport:
                blockers, process_executions = (
                    determined_production_order._process_execution_plan._check_clash(
                        start_time_transport, end_time, issue_id=None
                    )
                )
            else:
                blockers, process_executions = (
                    determined_production_order._process_execution_plan._check_clash(
                        start_time, end_time, issue_id=None
                    )
                )

            if (
                blockers[0] is not None
                or not determined_production_order._process_execution_plan._time_schedule.empty
            ):
                if (
                    blockers[0] is not None
                    or not determined_production_order._process_execution_plan._time_schedule.loc[
                        determined_production_order._process_execution_plan._time_schedule[
                            "Start"
                        ]
                        >= end_time
                    ].empty
                ):
                    # determine the earliest start time of the production_order - to ensure that the precedence graph
                    # is considered only the time after the last process of the production order is allowed
                    if not determined_production_order._process_execution_plan._time_schedule.empty:
                        start_time = determined_production_order._process_execution_plan._time_schedule.iloc[
                            -1
                        ]["End"]
                    elif blockers[0] == "out of range":
                        start_time = (
                            determined_production_order._availability_plan.start_time
                        )
                    else:
                        raise ValueError
                    # end_time = start_time + timedelta(seconds=expected_process_time + MINIMAL_PROCESS_BUFFER_TIMES)

                    while True:
                        best_start_time = None
                        start_time_begin = start_time
                        for work_station_s in work_station_lst:
                            if len(work_station_lst) > 1:
                                print
                            start_time_c, end_time_c = (
                                work_station_s._availability_plan.get_next_possible_period(
                                    timedelta(seconds=expected_process_time),
                                    start_time=start_time_begin,
                                )
                            )
                            start_time_c += timedelta(
                                seconds=MINIMAL_PROCESS_BUFFER_TIMES
                            )
                            start_time_c, end_time_c = (
                                work_station_s._availability_plan.get_next_possible_period(
                                    timedelta(seconds=expected_process_time),
                                    start_time=start_time_c,
                                )
                            )

                            (
                                start_time_transport_c,
                                end_time_transport_c,
                                start_time_c,
                                end_time_c,
                            ) = consider_transport(
                                start_time_c,
                                end_time_c,
                                determined_production_order,
                                production_orders_main_part_agvs,
                                last_resource_production_orders,
                                work_station_s,
                            )

                            blockers, process_executions = (
                                work_station_s._availability_plan._check_clash(
                                    start_time_c, end_time_c, issue_id=None
                                )
                            )

                            if best_start_time is None and blockers[0] is None:
                                best_start_time = start_time_c
                                end_time = end_time_c
                                start_time_transport = start_time_transport_c
                                end_time_transport = end_time_transport_c
                                work_station = work_station_s
                            elif best_start_time is None:
                                pass
                            elif start_time_c < best_start_time and blockers[0] is None:
                                best_start_time = start_time_c
                                end_time = end_time_c
                                start_time_transport = start_time_transport_c
                                end_time_transport = end_time_transport_c
                                work_station = work_station_s
                        start_time = best_start_time

                        if best_start_time:
                            break

                        start_time = end_time_c

                    if best_alternative_option is None:
                        best_alternative_option = (
                            start_time,
                            end_time,
                            determined_production_order,
                            determined_process,
                        )
                        best_alternative_transport_process = (
                            start_time_transport,
                            end_time_transport,
                        )
                    elif start_time < best_alternative_option[0]:
                        best_alternative_option = (
                            start_time,
                            end_time,
                            determined_production_order,
                            determined_process,
                        )
                        best_alternative_transport_process = (
                            start_time_transport,
                            end_time_transport,
                        )

                    if not possible_processes:
                        # select the best option
                        determined_production_order, determined_process = (
                            best_alternative_option[2:]
                        )
                        start_time, end_time = best_alternative_option[:2]
                        (start_time_transport, end_time_transport) = (
                            best_alternative_transport_process
                        )
                        blockers = [None]

            if blockers[0] is None:
                # check if production order - process execution planner has a process after the time slot -
                # avoid that problems occur because preconditions are not met
                work_station._availability_plan.block_period(
                    start_time,
                    end_time,
                    determined_production_order.identification,
                    int(
                        str(determined_process.identification)
                        + str(determined_production_order.identification)
                    ),
                    determined_production_order.identification,
                )
                if start_time_transport is not None:
                    determined_production_order._process_execution_plan.block_period(
                        start_time_transport,
                        end_time_transport,
                        production_orders_main_part_agvs[
                            determined_production_order
                        ].identification,
                        main_part_transport_process.identification,
                        determined_production_order.identification,
                    )

                successful, clashing_blocker_names, clashing_process_execution_ids = (
                    determined_production_order._process_execution_plan.block_period(
                        start_time,
                        end_time,
                        work_station.identification,
                        determined_process.identification,
                        determined_production_order.identification,
                    )
                )
                if not successful:
                    raise ValueError

                # create process_execution
                resources_used = [
                    resource
                    for resource in [
                        work_station,
                        production_orders_main_part_agvs[determined_production_order],
                    ]
                    if resource.entity_type
                    in determined_process.resource_model[0].resources
                ]
                main_resource = [
                    resource
                    for resource in resources_used
                    if resource.entity_type
                    in determined_process.resource_model[0].main_resources
                ][0]

                input_entity_types = (
                    determined_process.get_necessary_input_entity_types()
                )
                # different levels
                input_entity_types_without_support = [
                    (input_entity_type, amount)
                    for input_entity_type, amount in input_entity_types
                    if input_entity_type
                    != production_orders_main_part_agvs[
                        determined_production_order
                    ].entity_type
                ]

                input_parts = []
                for input_entity_type, amount in input_entity_types_without_support:
                    if input_entity_type.check_entity_type_match(main_part_et):
                        if (
                            production_order_main_part[determined_production_order]
                            is None
                        ):
                            part = warehouse.get_available_entity(input_entity_type)
                            warehouse.remove_entity(part)
                            production_order_main_part[determined_production_order] = (
                                part
                            )
                            determined_production_order.order.product = part
                            # work_station.add_entity(part)
                            input_parts.append(part)
                        else:
                            # ToDo: use the main_part if already_given
                            input_parts.append(
                                production_order_main_part[determined_production_order]
                            )
                    else:
                        for i in range(int(amount)):
                            if amount > 1:
                                print()
                            part = warehouse.get_available_entity(input_entity_type)
                            warehouse.remove_entity(part)
                            # work_station.add_entity(part)
                            input_parts.append(part)
                available, parts_involved, resources = (
                    determined_process.transformation_model.get_planned_transformations_with_entity_transformation_nodes(
                        input_parts, resources_used
                    )
                )

                resulting_quality = None  # ToDo: quality

                origin = [
                    resource
                    for resource in resources_used
                    if resource in determined_process.get_possible_origins()
                ][0]
                destination = [
                    resource
                    for resource in resources_used
                    if resource in determined_process.get_possible_destinations()
                ][0]

                process_execution = create_process_execution(
                    process_=determined_process,
                    executed_start_time=start_time,
                    executed_end_time=end_time,
                    parts_involved=parts_involved,
                    resulting_quality=1,
                    resources_used=resources_used,
                    main_resource=main_resource,
                    origin=origin,
                    destination=destination,
                    order=determined_production_order.order,
                )

                process_execution_production_order_mapping[process_execution] = (
                    determined_production_order
                )

                # process_execution
                if start_time_transport is not None:
                    main_resource_transport = production_orders_main_part_agvs[
                        determined_production_order
                    ]
                    resources_used_transport = [main_resource_transport]
                    # ToDo: the storages/ buffers shouldn't be relevant/ are abstracted
                    origin_transport = last_resource_production_orders[
                        determined_production_order
                    ]
                    destination_transport = work_station
                    input_parts = [
                        production_order_main_part[determined_production_order]
                    ]
                    available, parts_involved, resources = (
                        main_part_transport_process.transformation_model.get_planned_transformations_with_entity_transformation_nodes(
                            input_parts, resources_used
                        )
                    )

                    process_execution_t = create_process_execution(
                        process_=main_part_transport_process,
                        executed_start_time=start_time_transport,
                        executed_end_time=end_time_transport,
                        parts_involved=parts_involved,
                        resulting_quality=1,  # ToDo: quality
                        resources_used=resources_used_transport,
                        main_resource=main_resource_transport,
                        origin=origin_transport,
                        destination=destination_transport,
                        order=determined_production_order.order,
                    )

                    process_execution_production_order_mapping[process_execution_t] = (
                        determined_production_order
                    )

                    determined_production_order.complete_value_added_process(
                        value_added_process_completed=determined_process,
                        process_executions=[process_execution, process_execution_t],
                    )
                else:
                    determined_production_order.complete_value_added_process(
                        value_added_process_completed=determined_process,
                        process_executions=[process_execution],
                    )

                # print("process name before ", determined_production_order.identification_s, " ",
                #       determined_process.name)
                planned_processes_pr[determined_production_order] += 1
                planned_processes_as[work_station] += 1
                difference_po = (
                    planned_processes_pr[determined_production_order]
                    - determined_production_order._process_execution_plan._time_schedule.shape[
                        0
                    ]
                )
                difference_as = (
                    planned_processes_as[work_station]
                    - work_station._availability_plan._time_schedule.shape[0]
                )
                last_resource_production_orders[determined_production_order] = (
                    work_station
                )
                # print("requested after",
                #       list(determined_production_order.value_added_processes_requested.values())[0])
                if not [
                    elem
                    for lst in list(
                        determined_production_order.value_added_processes_requested.values()
                    )
                    for elem in lst
                    if elem.name != "customer delivery"
                ]:
                    main_resource_transport = production_orders_main_part_agvs[
                        determined_production_order
                    ]
                    resources_used_transport = [main_resource_transport]
                    # ToDo: the storages/ buffers shouldn't be relevant/ are abstracted
                    origin_transport = last_resource_production_orders[
                        determined_production_order
                    ]
                    input_parts = [
                        production_order_main_part[determined_production_order]
                    ]
                    available, parts_involved, resources = (
                        main_part_transport_process.transformation_model.get_planned_transformations_with_entity_transformation_nodes(
                            input_parts, resources_used
                        )
                    )

                    executed_start_time = end_time
                    transport_time = (
                        main_part_transport_process.get_expected_process_time(
                            main_resource, origin_transport, warehouse
                        )
                    )
                    executed_end_time = executed_start_time + timedelta(
                        seconds=max(transport_time, 0)
                    )

                    process_execution_t = create_process_execution(
                        process_=main_part_transport_process,
                        executed_start_time=executed_start_time,
                        executed_end_time=executed_end_time,
                        parts_involved=parts_involved,
                        resulting_quality=1,  # ToDo: quality
                        resources_used=resources_used_transport,
                        main_resource=main_resource_transport,
                        origin=origin_transport,
                        destination=warehouse,
                        order=determined_production_order.order,
                    )
                    process_execution_production_order_mapping[process_execution_t] = (
                        determined_production_order
                    )

                    # customer delivery
                    determined_process = [
                        elem
                        for lst in list(
                            determined_production_order.value_added_processes_requested.values()
                        )
                        for elem in lst
                        if elem.name == "customer delivery"
                    ][0]

                    executed_start_time = executed_end_time
                    customer_delivery_time = (
                        determined_process.get_expected_process_time(
                            warehouse, origin, None
                        )
                    )

                    executed_end_time = executed_start_time + timedelta(
                        seconds=customer_delivery_time
                    )

                    input_parts = [
                        production_order_main_part[determined_production_order]
                    ]
                    available, parts_involved, resources = (
                        determined_process.transformation_model.get_planned_transformations_with_entity_transformation_nodes(
                            input_parts, resources_used
                        )
                    )

                    process_execution = create_process_execution(
                        process_=determined_process,
                        executed_start_time=executed_start_time,
                        executed_end_time=executed_end_time,
                        parts_involved=parts_involved,
                        resulting_quality=1,  # ToDo: quality
                        resources_used=[warehouse],
                        main_resource=warehouse,
                        origin=warehouse,
                        destination=None,
                        order=determined_production_order.order,
                    )
                    process_execution_production_order_mapping[process_execution] = (
                        determined_production_order
                    )

                    determined_production_order.complete_value_added_process(
                        value_added_process_completed=determined_process,
                        process_executions=[process_execution, process_execution_t],
                    )

                    # update the production_order_pool
                    production_order_pool.remove(determined_production_order)
                    if production_order_pool:
                        production_order_pool_sorted = sorted(
                            [
                                (
                                    production_order,
                                    production_order.order.delivery_date_planned,
                                )
                                for production_order in production_order_pool
                            ],
                            key=itemgetter(1),
                        )
                        orders_in_production = [
                            production_order
                            for production_order, delivery_date in production_order_pool_sorted[
                                :SYSTEM_LOAD_MAX
                            ]
                        ]
                        possible_new_production_orders = [
                            production_order
                            for production_order in orders_in_production
                            if production_order
                            not in list(production_orders_main_part_agvs.keys())
                        ]
                        if possible_new_production_orders:
                            new_production_order = possible_new_production_orders[0]
                            new_production_order._availability_plan.start_time = (
                                process_execution.executed_end_time
                                + timedelta(
                                    seconds=MINIMAL_PROCESS_BUFFER_TIMES_AFTER_FINISHED
                                )
                            )
                            production_orders_main_part_agvs[new_production_order] = (
                                production_orders_main_part_agvs[
                                    determined_production_order
                                ]
                            )

                            possible_orders.append(new_production_order)

                        del production_orders_main_part_agvs[
                            determined_production_order
                        ]

                    else:
                        possible_orders = []

                break

            if possible_processes:
                determined_production_order, determined_process = (
                    possible_processes.pop(0)
                )
                # ToDo better selection - sort them - best one should be the first one


def actual_process_execution_creation_procedure(
    next_process_execution, process_orders_in_production, allowed_process_executions
):
    if next_process_execution not in allowed_process_executions:
        if process_orders_in_production < max_production_orders:
            new_production_order = list(
                {
                    production_order
                    for production_order, process_executions in production_order_process_executions.items()
                    for process_execution in process_executions
                    if process_execution.identification
                    == next_process_execution.identification
                }
            )[0]
            allowed_process_executions += production_order_process_executions[
                new_production_order
            ]
            process_orders_in_production += 1
        else:
            process_executions_on_hold.append(next_process_execution)
            return process_executions_on_hold, allowed_process_executions

    process_execution, affected_production_order, executed_end_time = (
        create_actual_process_execution(next_process_execution)
    )

    if not executed_end_time:
        raise ValueError

    if type(process_execution.process) == ValueAddedProcess:
        if not process_execution.process.successors:
            affected_production_order.order.add_delivery_date_actual(executed_end_time)
            allowed_process_executions = new_processes(allowed_process_executions)

            possible_process_executions_on_hold = [
                process_execution_on_hold
                for process_execution_on_hold in process_executions_on_hold
                if process_execution_on_hold in allowed_process_executions
            ]

            return possible_process_executions_on_hold, allowed_process_executions
        return [], allowed_process_executions
    else:
        return [], allowed_process_executions


def create_actual_process_execution(next_process_execution):
    # stop with the

    affected_production_order = process_execution_production_order_mapping[
        next_process_execution
    ]
    affected_main_resource = next_process_execution.main_resource

    if affected_production_order in progress:
        time_progress_production_order = progress[affected_production_order]
    else:
        progress[affected_production_order] = next_process_execution.executed_start_time
        time_progress_production_order = progress[affected_production_order]

    if affected_main_resource in progress:
        time_progress_main_resource = progress[affected_main_resource]
    else:
        progress[affected_main_resource] = next_process_execution.executed_start_time
        time_progress_main_resource = progress[affected_main_resource]

    time_progress = max(time_progress_production_order, time_progress_main_resource)
    process_time = next_process_execution.process.get_process_time(
        main_resource=next_process_execution.main_resource,
        origin=next_process_execution.origin,
        destination=next_process_execution.destination,
    )

    executed_start_time = time_progress
    executed_end_time = time_progress + timedelta(seconds=max(process_time, 0))
    progress[affected_main_resource] = executed_end_time
    progress[affected_production_order] = executed_end_time

    input_parts = [part for part, etn in next_process_execution.parts_involved]
    resources_used = [
        resource_used_tuple[0]
        if isinstance(resource_used_tuple, tuple)
        else resource_used_tuple
        for resource_used_tuple in next_process_execution.resources_used
    ]
    parts_involved, transformed_resources, destroyed_parts = (
        next_process_execution.process.transformation_model.get_transformed_entities(
            input_parts, resources_used
        )
    )

    new_process_execution_dict = {
        "process_": next_process_execution.process,
        "executed_start_time": executed_start_time,
        "executed_end_time": executed_end_time,
        "parts_involved": parts_involved + destroyed_parts,  # better for the kpi calc
        "resulting_quality": 1,
        "resources_used": next_process_execution.resources_used,
        "main_resource": next_process_execution.main_resource,
        "origin": next_process_execution.origin,
        "destination": next_process_execution.destination,
        "order": next_process_execution.order,
        "event_type": ProcessExecution.EventTypes.ACTUAL,
    }

    process_execution = create_process_execution(**new_process_execution_dict)

    process_execution.connect_process_executions(next_process_execution)

    return process_execution, affected_production_order, executed_end_time


def new_processes(allowed_process_executions):
    if allowed_process_executions:
        old_process_execution = allowed_process_executions[0]
        new_production_order = list(
            {
                production_order
                for production_order, process_executions in production_order_process_executions.items()
                for process_execution in process_executions
                if process_execution.identification
                == old_process_execution.identification
            }
        )[0]
        allowed_process_executions += production_order_process_executions[
            new_production_order
        ]

    return allowed_process_executions


process_executions_with_time_stamps = {}
for process_execution in digital_twin.process_executions_components:
    process_executions_with_time_stamps.setdefault(
        process_execution.executed_start_time, []
    ).append(process_execution)

time_stamps = sorted(list(process_executions_with_time_stamps.keys()))

# idea: agv and production order bindings

progress = {}
production_order_process_executions = {
    production_order: [
        item
        for lst in list(production_order.order.feature_process_execution_match.values())
        for item in lst
    ]
    for production_order in production_orders
}
allowed_process_executions = []
process_executions_on_hold = []
max_production_orders = min(len(main_part_agvs), SYSTEM_LOAD_MAX)
process_executions_in_production = 0
for time_stamp in time_stamps:
    next_process_executions = process_executions_with_time_stamps[time_stamp]

    for next_process_execution in next_process_executions:
        possible_process_executions_on_hold, allowed_process_executions = (
            actual_process_execution_creation_procedure(
                next_process_execution,
                process_executions_in_production,
                allowed_process_executions,
            )
        )
        if process_executions_in_production:
            while True:
                next_process_execution = possible_process_executions_on_hold.pop()
                possible_process_executions_on_hold2, allowed_process_executions = (
                    actual_process_execution_creation_procedure(
                        next_process_execution,
                        process_executions_in_production,
                        allowed_process_executions,
                    )
                )
                possible_process_executions_on_hold += (
                    possible_process_executions_on_hold2
                )
                if not possible_process_executions_on_hold:
                    break

[
    print(
        f"PO-ID: {production_order.identification} \n Planned Processes: {processes_planned}"
    )
    for production_order, processes_planned in planned_processes_pr.items()
]

debug = True
# file_path = "DigitalTwin/projects/bicycle_world/models/bicycle_world_debug.xlsx"
#
# # digital_twin initialisation
# digital_twin_xlsx_path = os.path.join(ROOT_PATH, os.path.normpath(file_path))
#
# digital_twin_objects.path = digital_twin_xlsx_path
digital_twin_objects.to_pickle()
