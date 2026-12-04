# Modul `validation`

## Klassen

### `ScenarioBuild`

**Basisklassen:** object

### `ScenarioS1`

**Basisklassen:** object

Open layout, low density. Baseline.

#### Methoden

| Methode | Beschreibung |
|---|---|
| `build()` |  |

### `ScenarioS2`

**Basisklassen:** object

Corridor with bottleneck (1-cell gap). Forces competing routes (left-right axis).

#### Methoden

| Methode | Beschreibung |
|---|---|
| `build()` |  |

### `ScenarioS3`

**Basisklassen:** object

Debounce cases: Blocking AGV near station, many approaches to the same station.

#### Methoden

| Methode | Beschreibung |
|---|---|
| `build()` |  |
| `from_station()` |  |
| `to_station()` |  |

## Modul-Funktionen

| Funktion | Beschreibung |
|---|---|
| `generate_random_orders()` | Generates n random TransportOrders.
:param n: Number of orders to generate
:param map_size: (width, height) of the grid
:param max_start_time: Maximum availability time
:param cells: Set of (x,y) tuples that are blocked
:return: A list of TransportOrder objects |
| `main()` | Main function |
| `make_orders_competition()` | Creates orders with high cross-traffic probability through the bottleneck:
- Source left (i ≤ gap_col-1) → Destination right (i &gt;= gap_col+1) with p=bias
- or vice versa. The rest is random. |
