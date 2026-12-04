# Modul `planner`

## Modul-Funktionen

| Funktion | Beschreibung |
|---|---|
| `append_wait()` | Extend the AGV’s trajectory with waiting steps until a given timestamp.
:param shop_floor: ShopFloorMap instance.
:param agv: AGV object whose trajectory is extended.
:param until_t: End timestamp for waiting. |
| `plan_and_commit_leg()` | Plan and reserve a single route leg for an AGV.
Performs planning, conflict checks, reservation, and trajectory assignment.
:param shop_floor: ShopFloorMap instance.
:param agv: AGV object to plan for.
:param sim_params: Simulation parameters.
:param goal_i: Goal cell i index.
:param goal_j: Goal cell j index.
:param earliest_t: Earliest starting time for planning.
:return: True if planning and reservation succeeded, False otherwise. |
| `plan_route()` | Plan a route for a given transport order without committing it to the map.
:param agv: AGV instance for which the route is planned.
:param order: TransportOrder defining the task.
:param shop_floor: ShopFloorMap containing the floor representation.
:param sim_params: SimulationParameters defining constraints.
:return: Tuple (trajectory, duration). Empty list if planning failed. |
| `rollback_and_return_false()` | Roll back all reserved trajectory points and return False.
Used as a clean rollback mechanism during reservation failure.
:param shop_floor: ShopFloorMap instance.
:param reserved: List of reserved trajectory points.
:return: False (always). |
