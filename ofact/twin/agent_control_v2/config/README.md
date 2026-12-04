# config

Release configuration for the Order-Pool-Agent (OPA). Holds the frozen, serializable
config schema (per-pipeline, validated) that drives the event-driven WIP-regulating
release FSM (ADR 0011). The schema is defined in ADR 0010.

| Module             | Scope              | Main entry point | Used by                                                                   |
|--------------------|--------------------|------------------|---------------------------------------------------------------------------|
| `release_config.py` | OPA release config | `ReleaseConfig`  | Order-Pool-Agent, `states/release.py`, `behaviours/order_pool.py`, `simulate`, `main_v2` |

## release_config.py

`ReleaseConfig` (frozen dataclass) is the container with six sections:

- `TriggerConfig` — release-cycle trigger (periodic-tick interval; R8 fallback).
- `PriorityConfig` — priority-sequence rebuild (urgency / due-date / FIFO).
- `InitConfig` — Step 0 initialisation (seed + reconstruct).
- `CriterionConfig` (ABC) — release gates; four registered subclasses:
  `ImmediateConfig`, `PlannedStartDateConfig`, `ConWipConfig`, `CompositeConfig`.
- `ExecutionConfig` — execution-flow limits.
- `TerminationConfig` — simulation-termination bounds.

Supporting types:

- `WipMeasure` (enum, 3 measures) — selects the WIP-counting strategy (default
  `RELEASED_ORDERS_IN_PROGRESS` = ConWIP). The runtime counter `WipState` lives in
  `utils/release_strategies.py` (stateless helper).
- `CombinationMode` (enum, 5 modes) — how multiple criteria combine.
- `UrgencyConfig` — urgency threshold for `Order.urgent`.
- `ReleaseDecision` (frozen dataclass) — gate result (`quota`, `is_eligible`,
  `next_review_time`, `reason`, `release_allowed` property).

Registry + adapters:

- `@register_criterion` / `get_criterion_config(type_str)` — criterion dispatch.
- `ReleaseConfig.from_dict` / `to_dict` — dict adapter (via `dataclasses.fields`).
- `ReleaseConfig.from_yaml` / `to_yaml` — optional YAML (pyyaml conditional, no new dep).
- `ReleaseConfig.validated(strict_warnings)` — per-section `validate(path)` →
  warning collection; strict mode raises.
