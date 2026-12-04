# Modul `scheduler`

## Modul-Funktionen

| Funktion | Beschreibung |
|---|---|
| `clean_duplicate_trajectory()` | Remove duplicate entries from a trajectory list based on (x, y, t).
:param traj: List of TrajectoryPoint objects.
:return: Deduplicated trajectory preserving original order. |
| `schedule_orders()` | Main sequential scheduler.
Plans and commits routes for all transport orders using the ShopFloorMap API.
The process includes:
  - Repositioning from current AGV position to order source.
  - Waiting (if AGV arrives early).
  - Main transport route planning from source to destination.

Each step uses reservation and occupation tables to ensure conflict-free movement.
:param orders: List of TransportOrder objects to be executed.
:param agv_list: List of AGV instances operating on the shop floor.
:param shop_floor: ShopFloorMap representing the environment.
:param sim_parameter: SimulationParameters defining simulation and timing constraints.
:return: List of successfully scheduled TransportOrder objects. |
| `try_schedule_single_order()` | Single-order scheduling core.
Plans and commits a route for a single transport order using the ShopFloorMap API.
The process includes:
  - Repositioning from current AGV position to order source.
  - Waiting (if the AGV arrives early at the source).
  - Main transport route planning from source to destination.

This function does not perform any retry or requeue logic. It represents the
single-shot semantics of the main scheduler for exactly one order.

Each step uses reservation and occupation tables to ensure conflict-free movement.
:param order: TransportOrder object to be executed.
:param agv_list: List of AGV instances operating on the shop floor.
:param shop_floor: ShopFloorMap representing the environment.
:param sim_parameter: SimulationParameters defining simulation and timing constraints.
:return: True if the order was successfully scheduled and committed, False otherwise. |
