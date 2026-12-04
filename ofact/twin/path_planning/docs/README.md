# Projekt‑Dokumentation

*Erzeugt am 2025-12-26 13:12:42 aus* `C:\Users\Hydra\PycharmProjects\v2`


Diese Dokumentation wurde automatisch aus Docstrings generiert und enthält eine API‑Referenz aller Python‑Module sowie Diagramme.


## Übersicht

- [classes](modules/classes.md)
- [demo_online_planning](modules/demo_online_planning.md)
- [evaluation](modules/evaluation.md)
- [planner](modules/planner.md)
- [rt_interface](modules/rt_interface.md)
- [scheduler](modules/scheduler.md)
- [validation](modules/validation.md)

---

## Klassendiagramm (Mermaid)

```mermaid
classDiagram
    class Reservation
    class ShopFloorMap
    class SimulationParameters
    class TrajectoryPoint
    class ScenarioS1
    class ScenarioS2
    class ScenarioS3
    ShopFloorMap *-- Reservation
    ShopFloorMap *-- TrajectoryPoint
    ScenarioS1 *-- ShopFloorMap
    ScenarioS1 *-- SimulationParameters
    ScenarioS2 *-- ShopFloorMap
    ScenarioS2 *-- SimulationParameters
    ScenarioS3 *-- ShopFloorMap
    ScenarioS3 *-- SimulationParameters
```


## Call‑Graph (Mermaid, Top‑Knoten)

```mermaid
flowchart LR
    n0[main]
    n1[get_cell]
    n2[try_schedule_single_order]
    n3[register_reservation]
    n4[get_occupation]
    n5[get_reservation]
    n6[schedule_orders]
    n7[plan_and_commit_leg]
    n8[get_cell_index]
    n9[find_neighbors_to_debounce]
    n10[register_occupation]
    n11[unregister_reservation]
    n12[build]
    n13[append_wait]
    n14[confirm_reservation]
    n15[attempt_debounce]
    n16[demo_online_planning]
    n17[is_reserved]
    n18[confirm_path]
    n19[from_digital_twin]
    n20[build]
    n21[build]
    n22[plan_route]
    n23[attempt_debounce_idle]
    n24[reserve_path]
    n25[is_occupied]
    n26[check_trajectory_reservations_consistency]
    n27[clean_duplicate_trajectory]
    n28[schedule_order]
    n29[print_hot_cells]
    n30[unregister_occupation]
    n31[get_idle]
    n32[register_idle]
    n33[rollback_and_return_false]
    n34[compute_heatmaps]
    n35[estimate_order_eta]
    n36[get_simulation_parameters]
    n37[validate_agv_metrics]
    n38[to_station]
    n39[plot_agv_trajectories]
    n40[check_segment_obstacle_intersections]
    n41[get_vehicles]
    n42[make_orders_competition]
    n43[get_layout]
    n44[is_idle]
    n45[set_idle]
    n46[save_heatmaps]
    n47[generate_random_orders]
    n48[agv_utilization]
    n49[summarize_skipped_orders]
    n19 --> n36
    n3 --> n1
    n0 --> n37
    n20 --> n4
    n25 --> n4
    n9 --> n4
    n0 --> n26
    n15 --> n5
    n12 --> n38
    n6 --> n27
    n0 --> n39
    n0 --> n40
    n16 --> n28
    n6 --> n7
    n21 --> n4
    n6 --> n3
    n19 --> n41
    n6 --> n22
    n23 --> n9
    n13 --> n3
    n20 --> n42
    n0 --> n29
    n30 --> n1
    n10 --> n1
    n9 --> n1
    n2 --> n27
    n7 --> n17
    n12 --> n4
    n19 --> n43
    n2 --> n7
    n14 --> n10
    n15 --> n9
    n14 --> n5
    n24 --> n11
    n7 --> n5
    n2 --> n3
    n1 --> n8
    n2 --> n22
    n44 --> n31
    n9 --> n25
    n7 --> n8
    n32 --> n45
    n0 --> n46
    n21 --> n47
    n0 --> n6
    n15 --> n11
    n11 --> n1
    n24 --> n3
    n9 --> n17
    n6 --> n8
    n6 --> n13
    n33 --> n11
    n34 --> n8
    n24 --> n4
    n15 --> n3
    n9 --> n8
    n0 --> n48
    n5 --> n1
    n0 --> n49
    n14 --> n4
    n18 --> n30
    n7 --> n4
    n6 --> n10
    n6 --> n5
    n22 --> n8
    n23 --> n3
    n17 --> n5
    n32 --> n1
    n14 --> n11
    n13 --> n5
    n7 --> n11
    n20 --> n10
    n26 --> n5
    n18 --> n14
    n12 --> n8
    n18 --> n11
    n21 --> n10
    n7 --> n3
    n2 --> n10
    n4 --> n1
    n2 --> n5
    n31 --> n1
    n0 --> n34
    n16 --> n35
    n28 --> n2
    n2 --> n8
    n13 --> n17
    n18 --> n3
    n2 --> n13
    n29 --> n8
    n7 --> n33
    n12 --> n10
    n35 --> n2
```

