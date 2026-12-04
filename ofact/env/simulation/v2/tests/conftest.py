# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the pytest conftest of the v2 simulation execution tests.

It provides a small factory built from real StateModel objects (no mocks): a
warehouse with t-shirts, a printer (workstation) with a one-slot t-shirt buffer
and an ink storage, an AGV with a one-slot storage place, and two real
processes: an AGV transport warehouse -> printer, the AGV's resource assignments
(pick up at the warehouse, drop off at the printer) and printing (consumes ink).

Example:
    def test_something(mini_factory):
        ledgers = Ledgers.from_state_model(mini_factory.state_model)
"""

from dataclasses import dataclass

import pytest

import ofact.twin.state_model.entities as ent
import ofact.twin.state_model.process_models as pm
import ofact.twin.state_model.processes as pr
from ofact.twin.state_model.model import StateModel

ETN = pm.EntityTransformationNode


@dataclass
class MiniFactory:
    """Real StateModel objects of the small factory."""

    state_model: StateModel
    t_shirt: ent.EntityType
    warehouse: ent.Warehouse
    workstation: ent.WorkStation
    agv: ent.ActiveMovingResource
    shirts: list
    ink: ent.EntityType
    inks: list
    transport_process: pr.Process
    pick_up_process: pr.Process
    drop_off_process: pr.Process
    print_process: pr.Process
    print_ink_node: ETN


@pytest.fixture
def mini_factory() -> MiniFactory:
    t_shirt = ent.EntityType("t_shirt")
    storage_type = ent.EntityType("storage")
    warehouse_type = ent.EntityType("warehouse")
    station_type = ent.EntityType("station")
    agv_type = ent.EntityType("agv")

    warehouse_storage = ent.Storage(
        "warehouse_storage", storage_type, capacity=3, allowed_entity_type=t_shirt
    )
    warehouse = ent.Warehouse(
        "warehouse",
        warehouse_type,
        storage_places={t_shirt: [warehouse_storage]},
        capacity=3,
    )
    buffer = ent.Storage(
        "buffer", storage_type, capacity=1, allowed_entity_type=t_shirt
    )
    ink = ent.EntityType("ink")
    ink_storage = ent.Storage(
        "ink_storage", storage_type, capacity=5, allowed_entity_type=ink
    )
    workstation = ent.WorkStation(
        "printer",
        station_type,
        buffer_stations={t_shirt: [buffer], ink: [ink_storage]},
        capacity=6,
    )
    agv_storage = ent.Storage(
        "agv_storage", storage_type, capacity=1, allowed_entity_type=t_shirt
    )
    agv = ent.ActiveMovingResource(
        "agv", agv_type, storage_places={t_shirt: [agv_storage]}
    )
    shirts = [ent.Part(f"shirt_{i}", t_shirt) for i in range(2)]
    for shirt in shirts:
        warehouse.add_entity(shirt)
    inks = [ent.Part(f"ink_{i}", ink) for i in range(2)]
    for ink_part in inks:
        workstation.add_entity(ink_part)

    transport_process = _process(
        "transport_p",
        seconds=30,
        roots=_main_entity_nodes(t_shirt),
        origins=[warehouse],
        destinations=[workstation],
        resource_type=agv_type,
    )
    pick_up_process = _process(  # resource assignment: warehouse -> AGV
        "pick_up_at_warehouse_p",
        seconds=10,
        roots=_main_entity_nodes(t_shirt),
        origins=[warehouse],
        destinations=[agv],
        resource_type=agv_type,
    )
    drop_off_process = _process(  # resource assignment: AGV -> printer
        "drop_off_at_printer_p",
        seconds=10,
        roots=_main_entity_nodes(t_shirt),
        origins=[agv],
        destinations=[workstation],
        resource_type=agv_type,
    )
    print_roots = _main_entity_nodes(t_shirt)
    ink_node = ETN(ink, 1, ETN.TransformationTypes.INGREDIENT, ETN.IoBehaviours.EXIST)
    output = print_roots[0].children[0]
    ink_node.children = [output]
    output.parents = [print_roots[0], ink_node]
    print_process = _process(
        "print_p",
        seconds=60,
        roots=print_roots + [ink_node],
        origins=[workstation],
        destinations=[workstation],
        resource_type=station_type,
    )
    state_model = StateModel(
        entity_types=[
            t_shirt,
            ink,
            storage_type,
            warehouse_type,
            station_type,
            agv_type,
        ],
        plant=None,
        parts={t_shirt: shirts, ink: inks},
        obstacles=[],
        stationary_resources={
            warehouse_type: [warehouse],
            station_type: [workstation],
            storage_type: [warehouse_storage, buffer, ink_storage],
        },
        passive_moving_resources={},
        active_moving_resources={agv_type: [agv]},
        entity_transformation_nodes=[],
        processes={
            pr.ValueAddedProcess: [],
            pr.Process: [
                transport_process,
                pick_up_process,
                drop_off_process,
                print_process,
            ],
        },
        process_executions=[],
        order_pool=[],
        customer_base=[],
        features=[],
        feature_clusters={},
    )
    return MiniFactory(
        state_model,
        t_shirt,
        warehouse,
        workstation,
        agv,
        shirts,
        ink,
        inks,
        transport_process,
        pick_up_process,
        drop_off_process,
        print_process,
        ink_node,
    )


def _main_entity_nodes(entity_type):
    """Input and output node of a main entity that keeps existing."""
    node_in = ETN(
        entity_type, 1, ETN.TransformationTypes.MAIN_ENTITY, ETN.IoBehaviours.EXIST
    )
    node_out = ETN(
        entity_type,
        1,
        ETN.TransformationTypes.MAIN_ENTITY,
        ETN.IoBehaviours.EXIST,
        parents=[node_in],
    )
    node_in.children = [node_out]
    return [node_in]


def _process(name, seconds, roots, origins, destinations, resource_type):
    """A real process with a single-value lead time."""
    return pr.Process(
        name,
        lead_time_controller=pr.ProcessTimeController(
            pm.SimpleSingleValueDistributedProcessTimeModel(seconds)
        ),
        transition_controller=pr.TransitionController(
            pm.TransitionModel(origins, destinations)
        ),
        quality_controller=pr.QualityController(
            pm.SimpleBernoulliDistributedQualityModel()
        ),
        transformation_controller=pr.TransformationController(
            pm.TransformationModel(roots)
        ),
        resource_controller=pr.ResourceController(
            pm.ResourceModel([pm.ResourceGroup([resource_type], [resource_type])])
        ),
        # transit_entities reads this key (debug code in the StateModel)
        external_identifications={"static_model": [f"_{name}"]},
    )


# ---------- factory with a carrier (ADR 0022, E-017 T-0122) ----------


@dataclass
class CarrierFactory:
    """Real StateModel objects of a factory whose AGV carries the t-shirt (like t_shirt)."""

    state_model: StateModel
    t_shirt: ent.EntityType
    warehouse: ent.Warehouse
    workstation: ent.WorkStation
    agv: ent.ActiveMovingResource
    shirts: list
    processes: dict


def _carried_nodes(entity_type, carrier_type):
    """Main entity that keeps existing, with the carrier as SUPPORT node."""
    main_in = ETN(
        entity_type, 1, ETN.TransformationTypes.MAIN_ENTITY, ETN.IoBehaviours.EXIST
    )
    support = ETN(
        carrier_type, 1, ETN.TransformationTypes.SUPPORT, ETN.IoBehaviours.EXIST
    )
    main_out = ETN(
        entity_type,
        1,
        ETN.TransformationTypes.MAIN_ENTITY,
        ETN.IoBehaviours.EXIST,
        parents=[main_in, support],
    )
    main_in.children = [main_out]
    support.children = [main_out]
    return [main_in, support]


def _process_with_group(name, seconds, roots, origins, destinations, group):
    process = _process(name, seconds, roots, origins, destinations, group[0])
    process.resource_controller = pr.ResourceController(
        pm.ResourceModel([pm.ResourceGroup(list(group), [group[0]])])
    )
    return process


@pytest.fixture
def agv_carrier_factory() -> CarrierFactory:
    """Warehouse (0,0) with t-shirts, printer (10,0) without shirt storage, one AGV
    waiting at the printer. The shirt stays on the AGV: access, loading, move,
    printing with the AGV as support, unloading at the warehouse."""
    t_shirt = ent.EntityType("t_shirt")
    storage_type = ent.EntityType("storage")
    warehouse_type = ent.EntityType("warehouse")
    station_type = ent.EntityType("station")
    agv_type = ent.EntityType("agv")
    warehouse_storage = ent.Storage(
        "warehouse_storage", storage_type, capacity=3, allowed_entity_type=t_shirt
    )
    warehouse = ent.Warehouse(
        "warehouse",
        warehouse_type,
        storage_places={t_shirt: [warehouse_storage]},
        capacity=3,
    )
    workstation = ent.WorkStation("printer", station_type, buffer_stations={})
    workstation.position = (10, 0)
    agv_storage = ent.Storage(
        "agv_storage", storage_type, capacity=1, allowed_entity_type=t_shirt
    )
    agv = ent.ActiveMovingResource(
        "agv", agv_type, storage_places={t_shirt: [agv_storage]}
    )
    agv.position = (10, 0)  # waits at the printer
    shirts = [ent.Part(f"shirt_{i}", t_shirt) for i in range(2)]
    for shirt in shirts:
        warehouse.add_entity(shirt)
    stations = [warehouse, workstation]
    processes = {
        "access_p": _process(
            "access_p", 20, _main_entity_nodes(agv_type), stations, stations, agv_type
        ),
        "loading_p": _process_with_group(
            "loading_p",
            10,
            _carried_nodes(t_shirt, agv_type),
            [warehouse],
            [agv],
            (agv_type,),
        ),
        "move_p": _process_with_group(
            "move_p",
            30,
            _carried_nodes(t_shirt, agv_type),
            stations,
            stations,
            (agv_type,),
        ),
        "print_on_agv_p": _process_with_group(
            "print_on_agv_p",
            60,
            _carried_nodes(t_shirt, agv_type),
            [workstation],
            [workstation],
            (station_type, agv_type),
        ),
        "unloading_p": _process_with_group(
            "unloading_p",
            10,
            _carried_nodes(t_shirt, agv_type),
            [agv],
            [warehouse],
            (agv_type,),
        ),
    }
    state_model = StateModel(
        entity_types=[t_shirt, storage_type, warehouse_type, station_type, agv_type],
        plant=None,
        parts={t_shirt: shirts},
        obstacles=[],
        stationary_resources={
            warehouse_type: [warehouse],
            station_type: [workstation],
            storage_type: [warehouse_storage],
        },
        passive_moving_resources={},
        active_moving_resources={agv_type: [agv]},
        entity_transformation_nodes=[],
        processes={pr.ValueAddedProcess: [], pr.Process: list(processes.values())},
        process_executions=[],
        order_pool=[],
        customer_base=[],
        features=[],
        feature_clusters={},
    )
    return CarrierFactory(
        state_model, t_shirt, warehouse, workstation, agv, shirts, processes
    )


@pytest.fixture
def box_carrier_factory() -> CarrierFactory:
    """Like ``agv_carrier_factory`` with a box as carrier: the box is the main resource
    of loading, move and unloading; its move needs an AGV as further resource
    (transporter), which the simulation execution assigns (allocation mode dispatched)."""
    t_shirt = ent.EntityType("t_shirt")
    storage_type = ent.EntityType("storage")
    warehouse_type = ent.EntityType("warehouse")
    station_type = ent.EntityType("station")
    agv_type = ent.EntityType("agv")
    box_type = ent.EntityType("box")
    warehouse_storage = ent.Storage(
        "warehouse_storage", storage_type, capacity=3, allowed_entity_type=t_shirt
    )
    warehouse = ent.Warehouse(
        "warehouse",
        warehouse_type,
        storage_places={t_shirt: [warehouse_storage]},
        capacity=3,
    )
    workstation = ent.WorkStation("printer", station_type, buffer_stations={})
    workstation.position = (10, 0)
    box_storage = ent.Storage(
        "box_storage", storage_type, capacity=1, allowed_entity_type=t_shirt
    )
    box = ent.PassiveMovingResource(
        "box", box_type, storage_places={t_shirt: [box_storage]}
    )
    box.position = (0, 0)  # waits at the warehouse
    agv = ent.ActiveMovingResource("agv", agv_type, storage_places={})
    shirts = [ent.Part(f"shirt_{i}", t_shirt) for i in range(2)]
    for shirt in shirts:
        warehouse.add_entity(shirt)
    stations = [warehouse, workstation]
    processes = {
        "loading_box_p": _process_with_group(
            "loading_box_p",
            10,
            _carried_nodes(t_shirt, box_type),
            [warehouse],
            [box],
            (box_type,),
        ),
        "move_box_p": _process_with_group(
            "move_box_p",
            30,
            _carried_nodes(t_shirt, box_type),
            stations,
            stations,
            (box_type, agv_type),
        ),
        "print_in_box_p": _process_with_group(
            "print_in_box_p",
            60,
            _carried_nodes(t_shirt, box_type),
            [workstation],
            [workstation],
            (station_type, box_type),
        ),
        "unloading_box_p": _process_with_group(
            "unloading_box_p",
            10,
            _carried_nodes(t_shirt, box_type),
            [box],
            [warehouse],
            (box_type,),
        ),
    }
    state_model = StateModel(
        entity_types=[
            t_shirt,
            storage_type,
            warehouse_type,
            station_type,
            agv_type,
            box_type,
        ],
        plant=None,
        parts={t_shirt: shirts},
        obstacles=[],
        stationary_resources={
            warehouse_type: [warehouse],
            station_type: [workstation],
            storage_type: [warehouse_storage],
        },
        passive_moving_resources={box_type: [box]},
        active_moving_resources={agv_type: [agv]},
        entity_transformation_nodes=[],
        processes={pr.ValueAddedProcess: [], pr.Process: list(processes.values())},
        process_executions=[],
        order_pool=[],
        customer_base=[],
        features=[],
        feature_clusters={},
    )
    factory = CarrierFactory(
        state_model, t_shirt, warehouse, workstation, agv, shirts, processes
    )
    factory.box = box
    return factory
