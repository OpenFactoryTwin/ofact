# Modul `rt_interface`

## Klassen

### `DigitalTwinAdapter`

**Basisklassen:** Protocol

Protocol describing the information the routing core expects from the digital twin.
The concrete implementation is provided by the DT team.

#### Methoden

| Methode | Beschreibung |
|---|---|
| `get_layout()` | Returns layout information required to build the ShopFloorMap.
The exact structure is DT-specific (zones, obstacles, map size, cell size, etc.). |
| `get_simulation_parameters()` | Returns routing-related simulation parameters (e.g. cell_size, headway_k, max_time).
The mapping to SimulationParameters is project-specific. |
| `get_vehicles()` | Returns a list of vehicle descriptions (id, position, speed, etc.).
The mapping from this representation to AGV instances is project-specific. |

### `RoutingService`

**Basisklassen:** object

High-level interface for integrating the routing core into a digital twin.

This class encapsulates:
  - The ShopFloorMap (environment and reservations/occupations).
  - The list of AGVs and their current state.
  - The single-order scheduling core.

The digital twin interacts with this class instead of calling low-level
planner/scheduler functions directly.

#### Methoden

| Methode | Beschreibung |
|---|---|
| `create_and_schedule_order()` | Convenience API for the digital twin: create a TransportOrder from simple
parameters and immediately try to schedule it.

The actual construction of the TransportOrder object depends on the
project-specific constructor and must be adapted accordingly. This method
is therefore a structural placeholder.

Typical usage pattern in a DT integration:
  - Map (source_xy, target_xy, earliest_start, priority) to a TransportOrder
    instance according to the project's data model.
  - Call `schedule_order(order)` to run the routing.

:param source_xy: World coordinates of the source location (x, y).
:param target_xy: World coordinates of the target location (x, y).
:param earliest_start: Earliest start time for the order.
:param priority: Optional order priority.
:return: TransportOrder instance with its `success` flag set according to the scheduling result. |
| `estimate_order_eta()` | Estimates the ETA and duration for a hypothetical order without
changing the global state of the routing core.

The method performs a dry-run scheduling on deep copies of the
ShopFloorMap and AGV list. The original objects and internal state
remain untouched.

:param order: Hypothetical TransportOrder to evaluate.
:return: Dictionary with fields:
         - 'feasible': bool, whether a route could be planned.
         - 'eta': int | None, estimated finish time if feasible.
         - 'duration': int | None, planned duration if feasible. |
| `from_digital_twin()` | Factory method that demonstrates how the routing core would obtain its
input data from a digital twin via an adapter.

The concrete adapter implementation and the mapping from the adapter's
data structures to ShopFloorMap, AGVs and SimulationParameters must be
provided by the digital-twin team.

:param adapter: Adapter instance that exposes DT data through the DigitalTwinAdapter protocol.
:return: Initialized RoutingService instance. |
| `get_agv_state()` | Returns a lightweight snapshot of the current state of a single AGV.

:param agv_id: Identifier of the AGV.
:return: Dictionary with id, position, available_at and current_order,
         or None if the AGV does not exist. |
| `get_order_status()` | Returns a lightweight status view of a previously scheduled order.

:param order_id: Identifier of the order.
:return: Dictionary with status information (id, success, start_time,
         finished_at, delay, planned_duration) or None if the order
         is unknown to this service. |
| `schedule_order()` | Schedules and commits a single transport order using the underlying
single-order scheduling core.

The order is passed through `try_schedule_single_order`. On success,
the order is stored internally and its metadata (trajectory, finished_at,
delay, etc.) are updated.

This function performs no retries or rescheduling on failure. It is the
"online" counterpart to the batch-oriented `schedule_orders`.

:param order: TransportOrder instance to be scheduled.
:return: True if the order was successfully scheduled, False otherwise. |
| `update_current_time()` | Updates the internal notion of the current simulation time.

The digital twin should call this whenever its global time advances.
The routing core itself does not advance time autonomously.

:param t: Current simulation time step. |
