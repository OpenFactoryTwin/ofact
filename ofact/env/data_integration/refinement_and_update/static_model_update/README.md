<!-- This file was developed with AI assistance. -->
# Static Model Update

Data-driven update of the static process model within the `refinement_and_update` pipeline.
Input: completed or planned `ProcessExecution` objects from the `StateModel`.

---

## File Structure

| File                               | Class                             | Responsibility                                                                  |
|------------------------------------|-----------------------------------|---------------------------------------------------------------------------------|
| `single_model_update.py`           | `StaticModelUpdate`               | Abstract base class for all sub-model updates                                   |
| `model_update.py`                  | `StaticModelsUpdate`              | Orchestrates all sub-model updates                                              |
| `process_model.py`                 | `ProcessModelUpdate`              | Detects predecessor/successor relationships between processes                   |
| `process_time_model.py`            | `ProcessTimeModelUpdate`          | Selects and fits statistical process time models                                |
| `process_time_model_review.py`     | — (helpers)                       | Process time model review artifact persistence (ADR 0048)                        |
| `resource_model.py`                | `ResourceModelUpdate`             | Derives resource groups from execution data                                     |
| `transition_model.py`              | `TransitionModelUpdate`           | Determines possible origins and destinations of a process                       |
| `transformation_model.py`          | `TransformationModelUpdate`       | Placeholder for transformation model updates                                    |
| `quality_model.py`                 | `QualityModelUpdate`              | Placeholder for quality model updates                                           |
| `sales_model.py`                   | `SalesModelUpdate`                | Derives Features and FeatureClusters from order data                            |
| `availability/resource_availability_model.py`   | `ResourceAvailabilityModelUpdate` | Derives shift-like availability blocks per resource from execution data         |
| `availability/mode.py`             | `AvailabilityModeDecision`        | Deterministic Week/Single/skipped decision per resource + proposal upsert        |
| `availability/characteristics.py`  | `characterize_availability`       | Pure block characterization + review artifact helpers                           |
| `availability/schedule_export.py`  | `export_schedule_file`            | Derived schedule file in the `schedule_s1` layout (ADR 0045)                     |
| `resource_failure_model_update.py` | `ResourceFailureModelUpdate`      | Derives MTTF and MTTR distributions from idle-gap patterns in execution history |

---

## Architecture

All sub-classes inherit from `StaticModelUpdate` and implement `create_model()` and/or `update_model()`.
`StaticModelsUpdate` orchestrates all updates in a fixed sequence:
StaticModelsUpdate ├── ProcessModelUpdate → Predecessor/successor detection (process graph) ├── SalesModelUpdate →
Feature & FeatureCluster assignment ├── ProcessTimeModelUpdate → Process time model (SingleValue / Normal / Advanced)
├── QualityModelUpdate → (not yet implemented) ├── ResourceModelUpdate → Resource group derivation ├──
TransitionModelUpdate → Possible origins/destinations ├── TransformationModelUpdate → (not yet implemented) ├──
ResourceAvailabilityModelUpdate → Shift-like availability blocks per resource └── ResourceFailureModelUpdate → MTTF /
MTTR distributions per resource



---

## Usage

```python
from ofact.env.data_integration.refinement_and_update.static_model_update.model_update import (
    StaticModelsUpdate,
)

updater = StaticModelsUpdate(
    state_model_object_handling=...,
    object_cache=...,
    project_path="path/to/project",
    process_time_model_parameters={
        "process_time_distribution_type": "NormalDistribution",  # optional
        "process_time_outlier_handling": True,  # optional
    },
)

updater.update(state_model=state_model)
```

## Process Time Model (ProcessTimeModelUpdate)

Model selection is automatic unless a fixed model_type is provided:

| Condition                                  | 	Selected Model                       |
|--------------------------------------------|---------------------------------------|
| n < 10 or coefficient of variation < 0.05	 | SingleValue                           |
| Jarque-Bera test p > 0.05	                 | NormalDistribution                    |
| Otherwise	                                 | AdvancedModel (fallback: SingleValue) |

Outliers are removed by default using the IQR method (Tukey fences). Strong outliers are additionally reported via
Modified Z-Score (MAD-based).

### Parameters

| Parameter Type           | Default Description                              |
|--------------------------|--------------------------------------------------|
| model_type "str or None" | None Fixed model type or None for auto-selection |
| outlier_handling bool    | True Enable IQR-based outlier removal            |

## Process Model (ProcessModelUpdate)

Automatically detects predecessor/successor relationships from event history:

Build a transition matrix across all cases (orders)
Remove artifact transitions in cyclic patterns — direction with lower frequency is dropped; tie-broken by case-start
frequency
Assign predecessors / successors to ValueAddedProcess objects

## Resource Availability Model (ResourceAvailabilityModelUpdate)

Derives shift-like availability blocks per resource by merging consecutive execution intervals.

### Block-Merging Logic

sort by start
gap = next_start − prev_end

gap ≤ max_gap_minutes → same block (extend)
gap > max_gap_minutes → new block starts
Schedulability Heuristic
Resources are only assigned an availability plan when they work in coherent blocks (many operations back-to-back).
Passive resources (e.g. storage places) produce mainly singleton blocks and are silently skipped — no type checks, no
external filter.

### Check Condition
Minimum executions total_operations ≥ min_process_executions
Block density avg_operations_per_block ≥ min_operations_per_block
Parameters

### Parameter Type Default Description
max_gap_minutes int 5 Max idle gap (min) before opening a new block
min_process_executions int 5 Min valid executions to infer shifts at all
min_operations_per_block float 2.0 Min avg ops/block to treat resource as schedulable

## Resource Failure Model (ResourceFailureModelUpdate)

Derives MTTF (Mean Time to Failure) and MTTR (Mean Time to Repair) probability distributions per resource by scanning
idle gaps in execution history.
Gap Classification

### Gap duration Interpretation

< failure_gap_minutes Normal process buffer — ignored
failure_gap_minutes ≤ gap < shift_gap_minutes Failure event → MTTF / MTTR sample
≥ shift_gap_minutes Shift / day boundary — ignored

### Derived Samples

MTTF sample = operating time from end of last repair (or data start)
to the end of the current execution               [seconds]

MTTR sample = gap duration — the repair window itself           [seconds]
Both samples are fitted via _fit_distribution() and stored in a ResourceFailureController attached to the resource.
Parameters

| Parameter           | Type  | Default | Description                                                   |
|---------------------|-------|---------|---------------------------------------------------------------|
| failure_gap_minutes | int   | 30      | Min gap (min) inside a working block to count as a failure    |
| shift_gap_minutes   | int   | 120     | Gaps ≥ this threshold are treated as shift boundaries         |
| min_failures        | int   | 3       | Min failure events required; fewer → resource is skipped      |
| cv_threshold        | float | 0.05    | CV threshold for SingleValue vs. NormalDistribution selection |

### Production Example — CNC Milling Machine

Scenario: A CNC milling machine (CNC_Mill_03) in an automotive supplier runs two 8-hour shifts (06:00–14:00 and 14:
00–22:00). Over one week the following gaps are recorded inside shift blocks:

| Date       | Gap start   | Gap end | Duration         | Gap class |
|------------|-------------|---------|------------------|-----------|
| 2026-07-21 | 10:12 11:05 | 53 min  | ✅ Failure event  |
| 2026-07-22 | 09:30 09:34 | 4 min   | ⏭ Process buffer |
| 2026-07-23 | 08:45 10:25 | 100 min | ✅ Failure event  |
| 2026-07-24 | 14:00 22:00 | 480 min | ⏭ Shift boundary |
| 2026-07-25 | 11:00 11:55 | 55 min  | ✅ Failure event  |

With failure_gap_minutes=30 and shift_gap_minutes=120, three failure events are detected. The algorithm accumulates the
following samples:

| Event | MTTF sample (operating time before failure)  | MTTR sample (repair duration) |
|-------|----------------------------------------------|-------------------------------|
| 1     | 06:00 → 10:12 = 4 h 12 min = 15 120 s        | 53 min = 3 180 s              |
| 2     | 11:05 → 08:45+1d ≈ 21 h 40 min = 78 000 s    | 100 min = 6 000 s             |
| 3     | 10:25+1d → 11:00+2d ≈ 24 h 35 min = 88 500 s | 55 min = 3 300 s              |

> MTTF: μ ≈ 5.0 h  (captures how long the machine runs before the next breakdown)
> MTTR: μ ≈ 69 min (captures how long repairs typically take)

The fitted ResourceFailureController is then used by the digital-twin simulation to inject realistic machine breakdowns
into future production runs.

```
from ofact.env.data_integration.refinement_and_update.static_model_update.resource_failure_model_update import (
ResourceFailureModelUpdate,
)

updater = ResourceFailureModelUpdate(
failure_gap_minutes=30, # gaps < 30 min → process buffer, ignored
shift_gap_minutes=120, # gaps ≥ 120 min → shift boundary, ignored
min_failures=3, # need at least 3 events to fit a model
)

updater.create_model(cnc_mill_03, process_executions, state_model)
# → cnc_mill_03.failure_controller now carries fitted MTTF & MTTR distributions
```

Override hook: _fit_distribution() can be overridden to plug in any ProbabilityDistribution subclass from
ofact.twin.state_model.probabilities without touching create_model().

## Sales Model (SalesModelUpdate)

Automatically derives from process executions per order:

Features — process groups that are mutually exclusive
FeatureClusters — a customer can choose from the feature cluster one item (product configurator) or more (shopping
basket)
Assigns features_requested to orders
