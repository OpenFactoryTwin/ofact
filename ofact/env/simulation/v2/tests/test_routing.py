# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the route planner of the v2 simulation execution (T-0338).

A 5 x 5 cell map with the real resources of ``mini_factory``: the warehouse exit
lies left (row 2), the printer entry right; for the crossing route the printer
exit lies at the bottom and the warehouse entry at the top (column 2).

Example:
    pytest -q ofact/env/simulation/v2/tests/test_routing.py
"""

import ofact.twin.state_model.entities as ent
from ofact.env.simulation.v2.routing import (
    RoutePlanner,
    _as_spot_lists,
    outermost_site,
    point_edge_spot,
)
from ofact.twin.path_planning.classes import (
    AGV,
    ShopFloorMap,
    SimulationParameters,
    State,
    TrajectoryPoint,
    Zone,
)


def _planner(f, obstacles=(), exits=None, entries=None, horizon=50):
    second = ent.ActiveMovingResource("agv_2", f.agv.entity_type, storage_places={})
    vehicles = {
        f.agv: AGV("a", 1.0, 0, position=TrajectoryPoint(0.5, 0.5, 0)),
        second: AGV("b", 1.0, 0, position=TrajectoryPoint(4.5, 4.5, 0)),
    }
    shop_floor_map = ShopFloorMap(
        zones=[Zone("floor", (0, 4, 0, 4))],
        vehicles=list(vehicles.values()),
        obstacles=list(obstacles),
        map_size=(4, 4),
        sim_parameter=SimulationParameters(load_time=0, unload_time=0),
    )
    exits = exits or {f.warehouse: [(0.5, 2.5)], f.workstation: [(2.5, 0.5)]}
    entries = entries or {f.workstation: [(4.5, 2.5)], f.warehouse: [(2.5, 4.5)]}
    planner = RoutePlanner(shop_floor_map, vehicles, exits, entries, horizon=horizon)
    return planner, shop_floor_map, second


def test_route_leads_from_the_origin_exit_to_the_destination_entry(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f)

    route = planner.plan(f.agv, f.warehouse, f.workstation, start_tick=10)

    assert route.points == tuple((i, 2, 10 + i) for i in range(5))
    assert (route.start_tick, route.arrival_tick, route.duration) == (10, 14, 4)
    assert planner.cell_of(f.agv) == (4, 2)


def test_route_is_reserved_for_its_resource(mini_factory):
    f = mini_factory
    planner, shop_floor_map, _ = _planner(f)

    route = planner.plan(f.agv, f.warehouse, f.workstation, start_tick=10)

    for i, j, tick in route.points:
        reservation = shop_floor_map.get_reservation(TrajectoryPoint(i, j, tick))
        assert (reservation.agv_id, reservation.kind) == ("a", State.TRANSPORT)


def test_release_removes_the_reservations_and_restores_the_cell(mini_factory):
    f = mini_factory
    planner, shop_floor_map, _ = _planner(f)
    route = planner.plan(f.agv, f.warehouse, f.workstation, start_tick=10)

    planner.release(route)

    assert not any(c.reservation for c in shop_floor_map.cell_lookup.values())
    assert planner.cell_of(f.agv) == (0, 0)


def test_released_route_can_be_planned_again_by_another_resource(mini_factory):
    f = mini_factory
    planner, _, second = _planner(f)
    planner.release(planner.plan(f.agv, f.warehouse, f.workstation, 10))

    route = planner.plan(second, f.warehouse, f.workstation, start_tick=10)

    assert route.points == tuple((i, 2, 10 + i) for i in range(5))


def test_crossing_route_waits_for_the_route_reserved_first(mini_factory):
    f = mini_factory
    planner, _, second = _planner(f)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=10)

    route = planner.plan(second, f.workstation, f.warehouse, start_tick=10)

    assert route.points == (
        (2, 0, 10),
        (2, 1, 11),
        (2, 1, 12),
        (2, 2, 13),
        (2, 3, 14),
        (2, 4, 15),
    )
    assert route.duration == 5


def test_occupied_exit_at_the_start_gives_no_route(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second = _planner(f)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=10)

    assert planner.plan(second, f.warehouse, f.workstation, start_tick=10) is None
    assert planner.cell_of(second) == (4, 4)


def test_walled_in_destination_gives_no_route_and_reserves_nothing(mini_factory):
    f = mini_factory
    wall = Zone("wall", (3, 3, 0, 4))
    planner, shop_floor_map, _ = _planner(f, obstacles=[wall])

    assert planner.plan(f.agv, f.warehouse, f.workstation, start_tick=10) is None
    assert not any(c.reservation for c in shop_floor_map.cell_lookup.values())
    assert planner.cell_of(f.agv) == (0, 0)


def test_entry_spots_outside_the_grid_or_in_an_obstacle_are_dropped(mini_factory):
    f = mini_factory
    entries = {f.workstation: [(9.5, 2.5)], f.warehouse: [(2.5, 2.5)]}
    planner, _, _ = _planner(f, obstacles=[Zone("box", (2, 2, 2, 2))], entries=entries)

    assert planner.plan(f.agv, f.warehouse, f.workstation, start_tick=10) is None
    assert planner.plan(f.agv, f.workstation, f.warehouse, start_tick=10) is None


def test_origin_without_exit_starts_at_the_cell_of_the_resource(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f, exits={f.warehouse: []})

    route = planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)

    assert route.points[0] == (0, 0, 0)
    assert route.points[-1][:2] == (4, 2)


def test_planner_knows_only_its_active_moving_resources(mini_factory):
    f = mini_factory
    planner, _, second = _planner(f)

    assert planner.knows(f.agv)
    assert planner.knows(second)
    assert not planner.knows(f.workstation)


def test_spot_caches_are_normalized_to_lists_of_positions():
    spots = {"loading": (3.0, 4.0), "station": [(1.0, 2.0), (1.0, 3.0)]}

    assert _as_spot_lists(spots) == {
        "loading": [(3.0, 4.0)],
        "station": [(1.0, 2.0), (1.0, 3.0)],
    }


def test_spot_in_the_upper_station_bound_moves_one_cell_outward(mini_factory):
    f = mini_factory
    vehicles = {f.agv: AGV("a", 1.0, 0, position=TrajectoryPoint(0.5, 0.5, 0))}
    shop_floor_map = ShopFloorMap(
        zones=[Zone("floor", (0, 6, 0, 4))],
        vehicles=list(vehicles.values()),
        obstacles=[Zone("printer", (2, 4, 1, 3))],
        map_size=(6, 4),
        sim_parameter=SimulationParameters(load_time=0, unload_time=0),
    )
    planner = RoutePlanner(
        shop_floor_map,
        vehicles,
        exit_spots={f.workstation: [(4.5, 2.5)]},
        entry_spots={f.warehouse: [(0.5, 3.5)]},
        centers={f.workstation: (3.0, 2.0)},
    )

    route = planner.plan(f.agv, f.workstation, f.warehouse, start_tick=0)

    assert route.points[0] == (5, 2, 0)


def test_next_route_starts_at_the_exit_of_the_station_reached_before(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f)
    first = planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)

    second = planner.plan(f.agv, f.workstation, f.warehouse, start_tick=20)

    assert first.points[-1][:2] == (4, 2)
    assert second.points[0] == (2, 0, 20)


def test_transport_on_an_open_shop_floor_is_routable(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f)

    assert planner.routable(f.agv, f.warehouse, f.workstation)
    assert planner.warnings == []


def test_walled_in_destination_is_not_routable_and_warns_once(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f, obstacles=[Zone("wall", (3, 3, 0, 4))])

    assert not planner.routable(f.agv, f.warehouse, f.workstation)
    assert not planner.routable(f.agv, f.warehouse, f.workstation)
    assert len(planner.warnings) == 1
    assert "no connection on the shop floor" in planner.warnings[0]


def test_destination_without_entry_is_not_routable(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f, entries={f.warehouse: [(2.5, 4.5)]})

    assert not planner.routable(f.agv, f.warehouse, f.workstation)
    assert "no entry of the destination" in planner.warnings[0]


def test_spot_deep_in_the_station_moves_outward_to_the_first_free_cell(mini_factory):
    f = mini_factory
    vehicles = {f.agv: AGV("a", 1.0, 0, position=TrajectoryPoint(0.5, 0.5, 0))}
    shop_floor_map = ShopFloorMap(
        zones=[Zone("floor", (0, 6, 0, 4))],
        vehicles=list(vehicles.values()),
        obstacles=[Zone("printer", (1, 4, 1, 3))],
        map_size=(6, 4),
        sim_parameter=SimulationParameters(load_time=0, unload_time=0),
    )
    planner = RoutePlanner(
        shop_floor_map,
        vehicles,
        exit_spots={f.workstation: [(2.5, 2.5)]},
        entry_spots={f.warehouse: [(0.5, 3.5)]},
        centers={f.workstation: (2.0, 2.0)},
    )

    route = planner.plan(f.agv, f.workstation, f.warehouse, start_tick=0)

    assert route.points[0] == (5, 2, 0)


def test_route_longer_than_the_horizon_is_not_routable(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f, horizon=3)

    assert not planner.routable(f.agv, f.warehouse, f.workstation)
    assert "longer than the horizon (3 ticks)" in planner.warnings[0]


def test_route_within_the_horizon_is_routable(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f, horizon=4)

    assert planner.routable(f.agv, f.warehouse, f.workstation)


def test_point_edge_gives_the_spot_half_a_cell_in_front_of_the_point():
    assert point_edge_spot((60, 8), center=(65, 5)) == (59.5, 8.0)
    assert point_edge_spot((62, 10), center=(65, 5)) == (62.0, 10.5)


def _storage(f, name, situated_in):
    storage = ent.Storage(
        name, ent.EntityType("storage"), capacity=1, allowed_entity_type=None
    )
    storage.situated_in = situated_in
    return storage


def test_storage_in_a_storage_in_the_warehouse_is_reached_through_the_warehouse(
    mini_factory,
):
    f = mini_factory
    shelf = _storage(f, "shelf", f.warehouse)

    assert outermost_site(_storage(f, "box", shelf)) is f.warehouse


def test_storage_on_an_active_moving_resource_is_its_own_site(mini_factory):
    f = mini_factory
    storage = _storage(f, "slot", f.agv)

    assert outermost_site(storage) is storage
