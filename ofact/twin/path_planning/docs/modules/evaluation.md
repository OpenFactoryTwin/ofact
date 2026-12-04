# Modul `evaluation`

## Modul-Funktionen

| Funktion | Beschreibung |
|---|---|
| `agv_utilization()` | Output active periods per AGV.

:param agv_list: List of AGVs. |
| `check_segment_obstacle_intersections()` | Check whether trajectory segments intersect obstacle rectangles.

Input uses zone bounds (x_min, x_max, y_min, y_max) and segment rectangle test.

:param obstacles: List of obstacle zones.
:param agv_list: List of AGVs.
:return: Number of intersections found. |
| `check_trajectory_consistency()` | Check trajectory consistency per AGV.

Rules:
  - Time consistency: Δt == 1 between consecutive points.
  - Step size: max(|Δx|, |Δy|) ≤ 1 (one grid step per tick; 0 allowed for waiting).

:param agv_list: List of AGVs.
:return: Number of violations found. |
| `check_trajectory_reservations_consistency()` | Verify that all trajectory points of the AGVs are recorded as reservations.

Reports missing entries with (AGV_ID, x, y, t).

:param shop_floor: ShopFloorMap with reservation tables.
:return: True if consistent, otherwise False. |
| `compute_heatmaps()` | Calculate heat maps from AGV trajectories.

Returns:
    occ[i,j] → Occupancy frequency
    wait[i,j] → Waiting frequency (stationary steps)
    swap[i,j] → Edge swap count (A→B and B→A in the same tick)

:param shop_floor: ShopFloorMap with cell layout.
:param agv_list: List of AGVs.
:param max_time: Time limit for the evaluation.
:return: Tuple (occ, wait, swap) as int32 arrays. |
| `order_completion_stats()` | Statistical evaluation of order run times.

:param orders: List of planned transport orders. |
| `plot_agv_trajectories()` | Draw 3D trajectories (x, y, t) of several AGVs including obstacles.

- AGV paths: lines (colour according to AGV ID)
- Waiting points: black markers
- Obstacles: semi-transparent 3D blocks

:param agv_list: List of AGVs with trajectories.
:param obstacles: Optional obstacle list.
:param figure_size: Size of the figure.
:param resolution: DPI of the figure. |
| `plot_topdown_paths()` | 2D top-down plot of the AGV trajectories.

:param agv_list: List of AGVs.
:param scenario_name: Scenario name for title and file name.
:param obstacles: Optional list of obstacles.
:param figure_size: Size of the figure.
:param resolution: DPI. |
| `print_hot_cells()` | Shows the most frequently used cells in the grid.

:param shop_floor: ShopFloorMap instance.
:param top_n: Number of top cells to be output. |
| `save_heatmaps()` | Save heatmaps as CSV and PNG.

:param occ: Occupancy heatmap.
:param wait: Wait heatmap.
:param swap: Edge swap heatmap.
:param out_dir: Target directory.
:param scenario: Scenario identifier (file name suffix). |
| `summarize_skipped_orders()` | Summarise skipped or failed orders.

:param orders: Order list. |
| `validate_agv_metrics()` | Calculate and output additional AGV metrics.

Key figures:
    - Total route length per AGV
    - Waiting percentage
    - Global grid utilisation
    - Edge swap rate (if heatmap available)
    - Number of conflicts (if log is transferred)

:param agv_list: List of AGVs.
:param shop_floor: ShopFloorMap instance.
:param heatmaps: Dictionary of heatmaps.
:param conflict_log: Logged conflicts as a list of strings. |
