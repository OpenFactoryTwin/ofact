# Modul `classes`

## Klassen

### `AGV`

**Basisklassen:** object

Represents a single autonomous guided vehicle.

### `Cell`

**Basisklassen:** object

Represents a single cell in the cell grid. The Cell grid can vary from the zone grid,
e.g., to use dynamic cell decomposition methods.

#### Methoden

| Methode | Beschreibung |
|---|---|
| `set_idle()` | Set a new idle time value, with timestamp and agv_id. |

### `Reservation`

**Basisklassen:** object

Represents a reservation, that is mainly defined by the applicant (agv_id).
Reservations are used to temporarily block certain trajectories on the shop floor.

### `ShopFloorMap`

**Basisklassen:** object

#### Methoden

| Methode | Beschreibung |
|---|---|
| `attempt_debounce()` | Debounce an AGV that is reserved for this slot by moving it back and forth.
Cannot be used on AGVs doing REPOSITION or TRANSPORT orders.
:param current_position: A TrajectoryPoint giving the agv's current position.
:return: Boolean value indicating if the debouncing was successful. |
| `attempt_debounce_idle()` | Try to move an idle AGV aside when another AGV needs its cell.
:param idle_cell: A TrajectoryPoint giving the agv's idle cell.
:param current_t: An integer giving the timestep at which the debouncing should be performed.
:return: Boolean value indicating if the debouncing was successful. |
| `confirm_path()` |  |
| `confirm_reservation()` | Promote a reservation to authoritative occupation entries (commit).
:param traj: A TrajectoryPoint object defining a point in time on the shop floor.
:param agv_id: ID of the agv that is going to be booked on the slot.
:return: Boolean value indicating if the reservation was created. |
| `find_neighbors_to_debounce()` | Search for a cell which is free in the reservation- and in
the occupation-table and is a dirct neighbor to the source trajectory.
:param traj: A TrajectoryPoint object defining the source of the debouncing.
:param d8: Boolean value indicating if AGV can move diagonal (On all eight neighbors).
:return: List of Tuples representing the indices of free reservation_table if existing, None otherwise. |
| `get_cell()` | Get the Cell object at (x, y).
If the parameters are integer, they will be treated as the index of the cell.
If the parameters are float, they will be treated as coordinates in an unknown cell.
:param param_1: Either x coordinate or i-index of the Cell object.
:param param_2: Either y coordinate or j-index of the Cell object.
:return: Cell object at the coordinates (x, y)/index (i,j). |
| `get_cell_center()` | Get the center coordinates of the cell at index (i,j).
:param i: Index of the cell.
:param j: Index of the cell.
:return: A tuple with the center coordinates of the cell as floats. |
| `get_cell_index()` | Get the reservation_table index, a given coordinate (x,y) corresponds to.
:param x: X Coordinate of the point.
:param y: Y Coordinate of the point.
:return: Cell index, the point corresponds to. |
| `get_cell_utilization()` | Calculate the utilization of the floor map's utilization_table
:return: A list of utilization_table sorted by their utilization. |
| `get_idle()` |  |
| `get_occupation()` | Determine the owner of a cell at a certain timestamp.
:param traj: TrajectoryPoint of a Position on the shop floor.t.
:return: ID of the occupying AGV or None. |
| `get_reservation()` | Return the reservation object for the slot defined by traj if existing, else return None.
:param traj: A TrajectoryPoint object defining a point in time on the shop floor.
:return: Reservation class if exists, None otherwise. |
| `is_idle()` |  |
| `is_occupied()` | Determine if a cell is occupied.
:param traj: TrajectoryPoint of a Position on the shop floor.t.
:return: Boolean value indicating whether the cell is occupied. |
| `is_reserved()` | Determine if a cell is reserved.
:param traj: A TrajectoryPoint object defining a point in time on the shop floor.
:return: Boolean value indicating whether the cell is reserved. |
| `register_idle()` |  |
| `register_occupation()` | Register the occupation of a cell at a time step t.
:param agv_id: The occupying AGVs ID.
:param traj: A TrajectoryPoint object.
:return: Boolean value indicating if the cell occupation was registered. |
| `register_reservation()` | Tries to create a reservation for (i,j,t). If there is an existing one, returns False and otherwise True.
(Check if the slot is already occupied or reserved by another AGV).
:param traj: A TrajectoryPoint object defining a point in time on the shop floor.
:param agv_id: ID of the agv to reserve.
:param kind: Kind of the reservation.
:return: Boolean value indicating if the reservation was created. |
| `reserve_path()` |  |
| `unregister_idle()` |  |
| `unregister_occupation()` | Unregister the occupation of a cell at a time step t.
:param traj: A TrajectoryPoint object.
:return: Boolean value indicating if the cell occupation was successfully unregistered. |
| `unregister_reservation()` | Remove reservation (rollback).
:param traj: A TrajectoryPoint object defining a point in time on the shop floor.
:return: Boolean value indication if the reservation was removed. |

### `SimulationParameters`

**Basisklassen:** object

Contains the static parameter of the simulation, that are relevant for the routing.

### `State`

**Basisklassen:** Enum

Represents the state of vehicle on the shop floor.
The TRANSPORT mode means the vehicle is carrying an order to its goal destination.

### `TrajectoryPoint`

**Basisklassen:** object

Represents a trajectory point consisting of (x, y) coordinates and a time step variable t.
The coordinates can be floats (representing x and y, so real coordinates) or
integers (representing i and j, the indices of a cell). The timestamp is
an optional parameter and is always an integer.

#### Methoden

| Methode | Beschreibung |
|---|---|
| `copy()` |  |
| `tuple()` |  |

### `TransportOrder`

**Basisklassen:** object

A routing-specific transport order object, that can either represent the transportation
of goods from one station to another, or the repositioning of a vehicle.
A transport order has to be scheduled and planned to be executed.

### `Zone`

**Basisklassen:** object

Represents a zone, defined by the DT Model. Zones are special areas on the shop floor map.
