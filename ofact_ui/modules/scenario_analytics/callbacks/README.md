<!-- This file was developed with AI assistance. -->

# scenario_analytics/callbacks — Shims after the ADR 0007 split

Per **ADR 0007** the former `scenario_analytics` callbacks were split by
responsibility boundary into `scenario_management` (SM) and `analytics`
(AN). What remains here are the package entry point and three re-export
shims that keep old import spellings working:

```
ofact_ui/modules/scenario_analytics/callbacks/
├── __init__.py    # re-exports CallbackFactory
├── factory.py     # shim → ofact_ui/modules/shared/callback_factory.py
├── context.py     # shim → ofact_ui/modules/shared/context.py
└── helpers.py     # shim → ofact_ui/modules/shared/helpers.py
```

## Where the callbacks moved

| Former file       | New home                                            | Responsibility                          |
|-------------------|-----------------------------------------------------|-----------------------------------------|
| `project.py`       | `scenario_management/callbacks/project.py`          | URL/project/scenario selection + settings modal |
| `scenarios.py`     | `scenario_management/callbacks/scenarios.py`        | lifecycle, slots, pills, mode layout     |
| `files.py`         | `scenario_management/callbacks/files.py`             | file dropdowns + schedule upload        |
| `runtime.py`       | `analytics/callbacks/runtime.py`                   | server-side simulation state            |
| `simulation.py`    | `analytics/callbacks/simulation.py`                 | button, run thread, poll loop           |
| `physical_model.py`| `analytics/callbacks/physical_model.py`             | 3D/2D factory view per scenario         |
| `charts.py`        | `analytics/callbacks/charts.py`                     | KPIs + charts + resize                  |
| `comparison.py`    | `analytics/callbacks/comparison.py`                 | Compare All modal                       |
| `order_pool.py`    | `analytics/callbacks/order_pool.py`                 | avisierungen upload + viewer modal      |
| `data_viewer.py`   | `analytics/callbacks/data_viewer.py`               | schedule table viewer                   |
| —                  | `analytics/callbacks/state_model_bridge.py`        | replay registry bridge (new since the split) |

`factory.py`, `context.py` and `helpers.py` moved to
`modules/shared/` (`CallbackFactory`, `Ctx`, shared helpers).
