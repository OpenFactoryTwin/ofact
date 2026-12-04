<!-- This file was developed with AI assistance. -->

# Factory Planner → ofact_ui Migration Plan

Migrate the tkinter/pygame desktop GUI in
`ofact_modelling/factory_planner/application/` into the `..`
Dash + React operator dashboard. Each editor screen becomes a
`model_adaption/` editor or a `factory_visualization/` React feature,
reusing the existing ADR 0003 plugin interface and ADR 0006 control/state
base.

## Scope

| Source (desktop)                                                    | Target (ofact_ui)                                         |
|---------------------------------------------------------------------|--------------------------------------------------------|
| `editors/dt_objects.py` (DTObjectEditor CRUD pattern)                | `model_adaption/components/` (Dash table + form)       |
| `editors/entities/` (Resources, Parts, EntityTypes)                 | `model_adaption/editors/entities/`                     |
| `editors/sales/` (Customer, Feature, FeatureCluster, OrderPool)     | `model_adaption/editors/sales/`                        |
| `editors/process/` (Process, Time/Quality/Resource/Transition/Tf)   | `model_adaption/editors/process/`                      |
| `layout/coordinate_system.py` (pygame floor plan)                   | `factory_visualization/react/` (React editor)         |
| `simulation/process_execution_simulator.py`                         | `factory_visualization/` (simulation playback)         |

## Out of scope

- Deleting or freezing `ofact_modelling/factory_planner/application/`
  (legacy desktop stays untouched until a separate sign-off).
- Changing the ADR 0003 plugin interface or the ADR 0006 control/state
  contract.
- Changing `ofact/` domain logic (State Model, processes, controllers).

## Conventions

- **State Model query**: every `CrudTable` accepts a `query` parameter of
  type `Callable[[StateModel], list[DigitalTwinObject]]`. The callable
  receives the State Model from `control_adaption.get_state_model()` and
  returns the list of objects to display. Existing State Model methods
  (`get_all_processes`, `get_customer_base`, `get_parts`, …) are used
  directly as query callables (e.g. `query=StateModel.get_all_processes`).
- **`control_adaption`** (not `con`): all State Model access goes through
  `control_adaption.get_state_model()`. There is no `con` controller
  instance in the ofact_ui.
- **Duplicate naming**: when duplicating an object, the new name is
  `"{original_name}_copy"`; if that name already exists, append a
  numeric suffix (`_copy_2`, `_copy_3`, …).
- **Validation**: every `ParameterForm` field validates input before
  write — non-empty required fields, numeric ranges from
  `editor_settings`, and referential integrity for links (PartType,
  Process, Resource references must exist in the State Model).
- **Refresh**: every editor view exposes a Refresh button that
  re-queries the State Model and re-renders the `CrudTable`. This is
  needed after external changes (e.g. React canvas drag updates
  positions, or another editor adds a referenced object).

---

## Epic 1 — Entity CRUD Editors

Bring the `DTObjectEditor` table CRUD pattern from
`dt_objects.py` into `..` as reusable Dash
components, then build the entity-type editors that use it.

### US 1.1 — Generic CRUD table for Digital Twin Objects

**As a** model editor,
**I want** a reusable Dash table component that lists all instances of a
given Digital Twin Object class and lets me add, edit, duplicate, and delete
rows,
**so that** I do not need a bespoke list view for every entity type.

**Acceptance criteria**

1. A `CrudTable(EditorComponent)` class in
   `model_adaption/components/crud_table.py` renders a `dash.DataTable`
   populated from a `query` callable (`Callable[[StateModel],
   list[DigitalTwinObject]]`) that receives the State Model from
   `control_adaption.get_state_model()`.
2. The table exposes Add / Edit / Duplicate / Delete buttons (mirroring the
   v1 `edit_btns` concept) that open a `ParameterForm` modal for the
   selected object. The `ParameterForm` serves as the web equivalent of
   the v1 `SingleObjectEditor` (one object's fields in a modal dialog).
3. The component accepts a `mapper_map` (dict of class name → settings)
   so subclasses can declare which classes are editable in one table.
4. **Master-detail**: a row click can optionally open a sub-table (another
   `CrudTable` or a `TableDataEntry` component) for the selected object's
   children. The child query and child `mapper_map` are provided via a
   `children_spec` parameter (or `None` for flat tables without nesting).
5. Add writes a new instance to the State Model via `control_adaption`;
   Delete removes it; Duplicate clones it with a unique name following the
   `_copy` / `_copy_N` convention.
6. Edits are persisted through `control_adaption.set_params()` and
   `control_adaption.store_results()` (serialize to
   `generated_model.pkl`).
7. Field validation runs before write: required fields non-empty, numeric
   ranges from `editor_settings`, referential integrity for link fields.
8. A Refresh button re-queries the State Model and re-renders the table.
9. Tests in `model_adaption/tests/test_crud_table.py` cover add, edit,
   duplicate, delete, master-detail, validation failure, refresh, and
   the no-State-Model placeholder.

### US 1.2 — Stationary Resources editor

**As a** model editor,
**I want** to add, adjust, duplicate, and delete Stationary Resources
(WorkStation, Warehouse, Storage, ConveyorBelt) in a table view,
**so that** I can define the fixed factory layout.

**Acceptance criteria**

1. A `StationaryResourcesView` in
   `model_adaption/editors/entities/stationary_resources.py` renders a
   `CrudTable` whose `mapper_map` covers StationaryResource, WorkStation,
   Warehouse, Storage, and ConveyorBelt.
2. The `ParameterForm` for each class is driven by
   `editor_settings.get_editor_settings()` entries for that class
   (position, length, width, allowed entity types, etc.).
3. Position fields (x, y) are editable as numeric fields in the
   `ParameterForm`. When the `factory_visualization` React editor is
   available (Epic 4), position changes propagate to the React view via
   the existing `state:update` postMessage; until then, position is a
   plain numeric field with no visual coupling.
4. **Master-detail**: selecting a Warehouse row opens a sub-table of its
   child Storages (each Storage belongs to exactly one Warehouse).
   Selecting a WorkStation opens a sub-table of its buffer-station
   storages.
5. Tests verify the `mapper_map` keys, parameter rendering, and the
   Warehouse→Storage master-detail.

### US 1.3 — Non-Stationary Resources editor

**As a** model editor,
**I want** to add, adjust, duplicate, and delete Non-Stationary Resources
(AGVs, workers, tools, pallets) in a table view,
**so that** I can define the moving resources of the factory.

**Acceptance criteria**

1. A `NonStationaryResourcesView` renders a `CrudTable` whose `mapper_map`
   covers NonStationaryResource, ActiveMovingResource, and
   PassiveMovingResource.
2. The `ParameterForm` exposes speed, energy capacity/level/consumption,
   orientation, and entity-type constraints.
3. Tests verify the `mapper_map` keys and parameter rendering.

### US 1.4 — Parts editor

**As a** model editor,
**I want** to add, adjust, duplicate, and delete Parts with their
parent/child hierarchy,
**so that** I can define the part catalog.

**Acceptance criteria**

1. A `PartsView` renders a `CrudTable` for `Part` using
   `query=StateModel.get_parts`.
2. The `ParameterForm` exposes the PartType link, quality, and
   parent/child part relationships.
3. **Master-detail**: selecting a Part row opens a sub-table of its
   child Parts (a Part can contain removable and non-removable sub-parts).
   Adding a child Part from the sub-table sets the parent reference
   automatically.
4. Tests verify parameter rendering, the State Model query
   (`get_parts`), and the parent/child master-detail.

### US 1.5 — Entity Types editor

**As a** model editor,
**I want** to add, adjust, duplicate, and delete Entity Types and PartTypes,
**so that** I can define the type catalog used by Resources and Parts.

**Acceptance criteria**

1. An `EntityTypesView` renders a `CrudTable` whose `mapper_map` covers
   `EntityType` and `PartType`.
2. Attributes listed in `attributes_to_ignore` are not shown in the form.
3. Tests verify the filtered attribute set for both classes.

---

## Epic 2 — Sales Editors

Migrate the `editors/sales/` package: Customer, Feature, FeatureCluster,
and the OrderPool (single-object editor with derive/generate actions).

### US 2.1 — Customer editor

**As a** model editor,
**I want** to add, adjust, duplicate, and delete Customers,
**so that** I can maintain the customer base.

**Acceptance criteria**

1. A `CustomersView` renders a `CrudTable` for `Customer` using
   `query=StateModel.get_customer_base`.
2. The `ParameterForm` exposes all customer attributes from
   `get_editor_settings()`.
3. Tests verify the parameter fields and State Model query.

### US 2.2 — Feature editor

**As a** model editor,
**I want** to add, adjust, duplicate, and delete Features,
**so that** I can define the product configuration options.

**Acceptance criteria**

1. A `FeaturesView` renders a `CrudTable` for `Feature` using
   `query=StateModel.get_features`.
2. Tests verify the parameter fields and State Model query.

### US 2.3 — Feature Cluster editor

**As a** model editor,
**I want** to add, adjust, duplicate, and delete Feature Clusters,
**so that** I can group features for product configuration.

**Acceptance criteria**

1. A `FeatureClustersView` renders a `CrudTable` for `FeatureCluster`
   using `query=StateModel.get_feature_clusters`.
2. Tests verify the parameter fields and State Model query.

### US 2.4 — Order Pool editor

**As a** model editor,
**I want** to view and edit the Order Pool, and trigger derive/generate
actions that build the Work Order and Feature Pool from the configured
Order,
**so that** I can populate the sales side of the State Model.

**Acceptance criteria**

1. An `OrderPoolView` renders a single-object form using the existing
   `ParameterForm` component (the web equivalent of the v1
   `SingleObjectEditor`) showing the configured Order's editor settings.
2. "Derive" and "Generate" buttons call methods on `control_adaption`
   (e.g. `control_adaption.derive_order_pool()`,
   `control_adaption.generate_order_pool()`) that encapsulate the same
   logic as the v1 `OrderPoolEditor` derive/generate buttons (build Work
   Order, Feature Pool).
3. The result of derive/generate is persisted via
   `control_adaption.store_results()`.
4. The Order Pool form re-queries the State Model on Refresh to show
   the updated Work Order and Feature Pool after derive/generate.
5. Tests verify both actions, the resulting State Model content, and the
   form refresh.

---

## Epic 3 — Process Model Editors

Migrate the `editors/process/` package. This is the most heterogeneous
epic: simple table editors (`Process`, `TimeModel`, `QualityModel`),
complex table editors (`ResourceModel`, `TransitionModel` with
`TableDataEntry`), and graph-based editors (`TransformationModel`
node DAG, `AssemblyPriorityModel`).

### US 3.1 — Process editor

**As a** model editor,
**I want** to add, adjust, duplicate, and delete Processes and ValueAdded
Processes,
**so that** I can define the process catalog.

**Acceptance criteria**

1. A `ProcessesView` renders a `CrudTable` whose `mapper_map` covers
   `ValueAddedProcess` and `Process` using
   `query=StateModel.get_all_processes`.
2. The `ParameterForm` exposes predecessor/successor links for
   ValueAddedProcess (rendered as `ObjectSelector` dropdowns of other
   Processes).
3. Tests verify the `mapper_map` keys and parameter rendering.

### US 3.2 — Time Model editor

**As a** model editor,
**I want** to add, adjust, duplicate, and delete Process Time Models
across multiple subclasses,
**so that** I can define how long each process takes.

**Acceptance criteria**

1. A `TimeModelsView` renders a `CrudTable` for existing Time Model
   instances using `query=StateModel.get_time_models`. The table shows
   all subclasses in one list (class name column distinguishes them).
2. **Polymorphic add**: clicking Add opens a subclass-selection dropdown
   listing all `ProcessTimeModel` subclasses (obtained from
   `editor_settings`). After the subclass is selected, a
   `ParameterForm` renders the subclass-specific fields.
3. **Polymorphic edit**: clicking Edit on a row renders the
   `ParameterForm` for that row's concrete subclass (not a generic form).
4. The `mapper_map` is built dynamically by iterating the available
   `ProcessTimeModel` subclasses and their editor settings.
5. Tests verify the dynamic `mapper_map` construction, subclass
   selection on Add, and subclass-specific form rendering on Edit.

### US 3.3 — Quality Model editor

**As a** model editor,
**I want** to add, adjust, duplicate, and delete Quality Models
across multiple subclasses,
**so that** I can define quality behavior during Process Executions.

**Acceptance criteria**

1. A `QualityModelsView` renders a `CrudTable` for existing Quality
   Model instances using `query=StateModel.get_quality_models`.
2. **Polymorphic add**: clicking Add opens a subclass-selection dropdown
   listing all `QualityModel` subclasses. After selection, a
   `ParameterForm` renders the subclass-specific fields.
3. **Polymorphic edit**: clicking Edit renders the `ParameterForm` for
   the row's concrete subclass.
4. The `mapper_map` is built dynamically by iterating the available
   `QualityModel` subclasses.
5. Tests verify the dynamic `mapper_map` construction and polymorphic
   form rendering.

### US 3.4 — Resource Model editor

**As a** model editor,
**I want** to add, adjust, duplicate, and delete Resource Models and
their Resource Groups,
**so that** I can define which resource combinations can execute a
process.

**Acceptance criteria**

1. A `ResourceModelsView` renders a `CrudTable` for `ResourceModel`
   using `query=StateModel.get_resource_models`.
2. **Master-detail**: selecting a Resource Model row opens a
   `TableDataEntry` sub-view where each row is a Resource Group with a
   multi-select dropdown of resources (mirrors v1
   `DropdownMultiSelector`).
3. The `TableDataEntry` is a reusable component in
   `model_adaption/components/table_data_entry.py`, introduced here as
   its first consumer. It renders a structured table where each row has
   typed fields (text, dropdown, multi-select) defined by a column spec.
4. Tests verify the Resource Group add/remove and resource assignment
   via the `TableDataEntry` component.

### US 3.5 — Transition Model editor

**As a** model editor,
**I want** to add, adjust, duplicate, and delete Transition Models with
their origins and destinations across multiple subtypes
(Transport Transition, Resource Assignment Transition),
**so that** I can define spatial movements and resource assignments.

**Acceptance criteria**

1. A `TransitionModelsView` renders a `CrudTable` for existing
   `TransitionModel` instances using
   `query=StateModel.get_transition_models`.
2. **Polymorphic add**: clicking Add opens a subclass-selection dropdown
   listing Transition Model subtypes (Transport Transition, Resource
   Assignment Transition). After selection, a `ParameterForm` renders
   the subtype-specific fields.
3. **Polymorphic edit**: clicking Edit renders the `ParameterForm` for
   the row's concrete subtype.
4. **Master-detail**: selecting a Transition Model row opens a
   `TableDataEntry` sub-view with origins/destinations rows (mirrors v1
   `transition_model_editor`). Each row has an origin dropdown and a
   destination dropdown of StationaryResources.
5. Tests verify the origins/destinations editing and the polymorphic
   form rendering.

### US 3.6 — Transformation Models editor

**As a** model editor,
**I want** to add, adjust, duplicate, and delete Transformation Models and
edit their Entity Transformation Node DAGs in a table + graph view,
**so that** I can define how entities are transformed within a process.

**Acceptance criteria**

1. A `TransformationModelsView` renders a `CrudTable` for
   `TransformationModel` using
   `query=StateModel.get_transformation_models`.
2. **Master-detail**: selecting a Transformation Model row opens a
   node-editing side panel (a `CrudTable` for `EntityTransformationNode`)
   showing each node's entity type, required amount, transformation
   type, input-output behaviour, and parent/children relations.
3. **Read-only graph view**: alongside the node table, a plotly
   `dcc.Graph` renders the Entity Transformation Node DAG with edges
   representing parent/children relations. The graph re-renders
   automatically when nodes are added/edited/deleted in the table.
   The graph layout reuses the existing `_sugiyama_layout` from
   `model_adaption/visualizers.py`.
4. **Root nodes**: only root nodes (no parent) are stored in the
   `TransformationModel`; child nodes are reached via the parent's
   `children` list. The node table shows all nodes reachable from the
   root nodes (flattened DFS). Adding a node requires selecting a parent
   from a dropdown of existing nodes (or marking it as a new root).
5. **Edge representation**: edges in the graph correspond to
   parent→children links. Editing a node's parent/children in the table
   updates the graph edges. There is no direct edge-drawing interaction
   in the graph — all structure is edited via the node table.
6. Tests verify the DAG rendering (nodes + edges), node CRUD via the
   table, root-node flattening, and graph re-render on table change.

### US 3.7 — Assembly Priority Model editor

**As a** model editor,
**I want** to view and edit Assembly Priority Models in a table + graph
view with node/edge interaction,
**so that** I can define the prioritized sequence of value-added
processes.

**Acceptance criteria**

1. An `AssemblyPriorityModelsView` renders a `CrudTable` for
   `AssemblyPriorityModel` instances.
2. **Master-detail**: selecting a model row opens a node-editing side
   panel (a `CrudTable` for priority nodes) showing each node's process
   reference and sequence position.
3. **Read-only graph view**: alongside the node table, a plotly
   `dcc.Graph` renders the priority graph with edges representing the
   predecessor/successor sequence. The graph re-renders on node table
   changes. The graph layout reuses `_sugiyama_layout`.
4. Node editing in the table opens a `ParameterForm` dialog (mirrors v1
   `PlaceholderEditWindow`) with process reference, placeholder label,
   and predecessor/successor links.
5. **Edge representation**: edges in the graph correspond to
   predecessor→successor links. Editing a node's predecessor/successor
   in the table updates the graph edges. No direct edge-drawing in the
   graph — all structure is edited via the node table.
6. Tests verify the graph rendering, node CRUD via the table, and edge
   re-render on table change.

---

## Epic 4 — Factory Layout Editor

Migrate the `layout/coordinate_system.py` pygame floor plan into the
`factory_visualization/react/` microfrontend, turning the read-only
visualization into a drag-to-position editor.

### US 4.1 — Floor plan canvas with resource placement

**As a** model editor,
**I want** to see the factory floor plan with all stationary resources
rendered as rectangles at their positions,
**so that** I have a visual overview of the layout.

**Acceptance criteria**

1. The React app in `factory_visualization/react/src/App.tsx` renders all
   StationaryResources from the State Model as `ResourceRect` at their
   `(position, length, width)`. Subtypes: WorkStation, Warehouse, Storage,
   ConveyorBelt (v1 omitted Storage; the web version includes it via the
   existing `TYPE_COLORS` mapping which already has a Storage entry).
2. Resource rectangles are colored by type using the existing
   `TYPE_COLORS` mapping.
3. The factory boundary polygon (v1 `self._factory`) is rendered as a
   outline on the canvas, establishing the visual frame for resource
   placement.
4. The canvas supports pan and zoom, with optional grid lines and
   coordinate axes for orientation (nice-to-have, not blocking).
5. Tests verify rendering of all stationary resource subtypes and the
   factory boundary.

### US 4.2 — Drag-to-position resource editing

**As a** model editor,
**I want** to drag a stationary resource on the floor plan to reposition
it,
**so that** I can adjust the layout visually.

**Acceptance criteria**

1. Dragging a `ResourceRect` updates its position in the React state and
   sends a new `position:update` postMessage (React→Dash) with
   `{objectId, x, y}` to Dash. This message type must be added to the
   `FvMessageType` union in `types.ts`.
2. Dash persists the new position via `control_adaption.set_params()` and
   `store_results()`. Moving a resource updates its `position`,
   `entry_edge`, and `exit_edge` (mirroring v1 `con.change_resource()`
   which updates all three).
3. The dragged position is constrained to stay inside the factory boundary
   polygon (validation before write).
4. The position update is reflected in the corresponding entity table
   (Epic 1) bidirectionally — the entity table's Refresh button picks up
   positions changed via the React canvas.
5. Tests verify the postMessage payload, the State Model update
   (position + entry/exit edges), and the boundary constraint.

### US 4.3 — Route / path visualization for moving resources

**As a** model editor,
**I want** to see the routes/paths that moving resources can take between
stationary resources,
**so that** I can verify the layout supports the required transports.

**Acceptance criteria**

1. The React app renders routes between stationary resources as lines
   (reuses the existing route rendering from `App.tsx`).
2. The route source/destination is derived from the TransitionModel
   origins/destinations.
3. Tests verify the route rendering for a sample TransitionModel.

---

## Epic 5 — Simulation Visualization

Migrate the `simulation/process_execution_simulator.py` and
`simulation/event_queue.py` into the `factory_visualization/` module,
providing a play/pause/stop/reset simulation player that animates
Process Executions on the factory floor plan.

### US 5.1 — Simulation playback controls

**As a** model editor,
**I want** to play, pause, stop, and reset a simulation of the planned
Process Executions,
**so that** I can visually verify the production plan.

**Acceptance criteria**

1. The `factory_visualization/layout.py` controls (`fv-btn-play`,
   `fv-btn-stop`, `fv-btn-reset`) are wired to a
   `ProcessExecutionSimulator` instance populated from
   `control_adaption.get_state_model().get_process_executions()` (sorted
   by `executed_start_time`).
2. The simulation state machine has states `idle`, `playing`, `paused`,
   `stopped` with transitions: play → `playing`, pause → `paused`,
   resume → `playing`, stop → `stopped`, reset → `idle`.
3. The simulation advances at a configurable step (`SIM_STEP`) and a
   configurable playback speed (`scale_factor`, mirroring v1's
   `set_speed_multiplier()`) that controls the ratio of simulation time
   to real time.
4. The current simulation time is displayed.
5. The simulation auto-stops when `simulation_end_time` is reached.
6. Tests verify all state transitions, the speed control, and auto-stop.

### US 5.2 — Moving resource animation

**As a** model editor,
**I want** to see moving resources (AGVs, workers) animate along their
routes during the simulation,
**so that** I can visually follow the transport operations.

**Acceptance criteria**

1. During simulation, the React app receives `simulation:frame`
   postMessages with per-frame moving-resource positions at the current
   step. Each frame's `moving` entry is positional-only (`{id, x, y}`,
   NOT a full `MovingResource` object — see Cross-cutting §5); React merges
   the position into the `MovingResource` metadata it holds from
   `state:init` / `state:update`. Positions are interpolated linearly
   between origin and destination (mirroring v1's straight-line
   interpolation).
2. Moving resources are rendered as animated markers colored **per order**
   using the 11-color RGB palette cycle from v1 `event_queue.py`
   (`available_colors`), assigned by `execution.order.identification`.
   All resources working on the same order share a color, making order
   progress visually traceable.
3. Stationary resources display a progress circle (mirroring v1
   `__draw_progress_circle`) indicating the completion fraction of the
   process currently executing on them.
4. Tests verify the postMessage payload, React rendering, color assignment
   by order, and progress circles.

### US 5.3 — Event queue visualization

**As a** model editor,
**I want** to see the upcoming Process Executions in a queue with color
coding,
**so that** I can anticipate the next operations.

**Acceptance criteria**

1. A `SimulationEventQueue` (mirrors v1 `event_queue.py`) dispatches
   Process Executions in FIFO time order (sorted by
   `executed_start_time`). Each Process Execution is assigned a color
   from the v1 `available_colors` palette (11 RGB tuples, cycled by
   `execution.order.identification`) so that all Process Executions for
   the same Order share a color. This color is consistent with US 5.2's
   moving-resource coloring.
2. The queue is displayed as a list next to the floor plan with the
   next event highlighted.
3. Tests verify the queue ordering and color assignment by order.

---

## Cross-cutting

| Concern                  | Approach                                                            |
|--------------------------|--------------------------------------------------------------------|
| State Model access       | `control_adaption.get_state_model()` (ADR 0006)                    |
| State Model query        | `Callable[[StateModel], list[DigitalTwinObject]]` passed to `CrudTable` |
| Persistence              | `control_adaption.store_results()` → `generated_model.pkl`         |
| Parameter forms          | Reuse `model_adaption/components/form.py` `ParameterForm` (web `SingleObjectEditor` equivalent) |
| Editor settings          | Reuse `model_adaption/editor_settings.py` `get_editor_settings()` |
| Polymorphic forms       | Subclass-selection dropdown → subclass-specific `ParameterForm` (US 3.2, 3.3, 3.5) |
| Nested CRUD              | Master-detail: row click opens sub-table/modal for children (US 1.2, 1.4, 3.4, 3.5, 3.6, 3.7) |
| Graph editors            | Table + graph view: nodes/edges edited in `CrudTable`, plotly graph is read-only (US 3.6, 3.7) |
| Graph layout             | Reuse `_sugiyama_layout` from `model_adaption/visualizers.py`      |
| TableDataEntry           | Reusable component in `components/table_data_entry.py`, first used in US 3.4 |
| Validation               | Required fields, numeric ranges, referential integrity — before write |
| Refresh                  | Re-query State Model and re-render table; needed after external changes |
| Duplicate naming         | `"{name}_copy"`, then `"{name}_copy_2"`, `"{name}_copy_3"`, …      |
| Factory visualization    | Reuse `factory_visualization/react/` microfrontend + postMessage; new `position:update` type (React→Dash) added in US 4.2 |
| Page composition         | ADR 0003 plugin interface; `Manually` page composes `manual_model_generation` |
| Tests                    | Mandatory for all new `model_adaption/` and `factory_visualization/` code |

### React `types.ts` interface changes

The `..` postMessage
contract is extended by Epics 4 and 5. All changes are additive (new optional
fields or new message types); the existing Dash→React messages
(`state:init`, `state:update`, `simulation:frame`) keep their current shape.
Each change lists the user story that introduces it.

1. **`FactorySnapshot` — add `boundary` (US 4.1).**
   ```ts
   // before (line 40)
   interface FactorySnapshot { stationary: ResourceRect[]; moving: MovingResource[] }
   // after
   interface FactorySnapshot {
     stationary: ResourceRect[];
     moving: MovingResource[];
     boundary?: Array<{ x: number; y: number }>;  // optional factory floor polygon
   }
   ```
   The optional `boundary` polygon renders the factory floor outline (v1
   `CoordinateSystem._factory`). Optional so existing `state:init` payloads
   without a boundary stay valid.

2. **`ResourceRect` — add `entry_edge` / `exit_edge` (US 4.2).**
   ```ts
   // before (lines 23-31)
   interface ResourceRect { id: string; label: string; type: string; x: number; y: number; w: number; h: number }
   // after
   interface ResourceRect {
     id: string; label: string; type: string; x: number; y: number; w: number; h: number;
     entry_edge?: { x: number; y: number };  // optional, for display/edit
     exit_edge?:  { x: number; y: number };  // optional, for display/edit
   }
   ```
   Optional so existing payloads remain valid. Mirrors v1
   `StationaryResource.entry_edge` / `exit_edge` used by transport routing.

3. **`FvMessageType` — add `"position:update"` (US 4.2).**
   ```ts
   // before (lines 15-21)
   type FvMessageType =
     | "state:init" | "state:update" | "simulation:frame"
     | "selection:change" | "navigation:request" | "resize";
   // after
   type FvMessageType =
     | "state:init" | "state:update" | "simulation:frame"
     | "selection:change" | "navigation:request" | "resize"
     | "position:update";
   ```
   New React→Dash message: the user drags a resource on the SVG canvas; React
   posts the new `{x, y}` to Dash, which validates against the factory
   boundary and writes the position back to the State Model via
   `control_adaption`. Replaces the `navigation:request`-based approach
   originally drafted for US 4.2 — `position:update` is purpose-specific.

4. **New `PositionUpdateMessage` (US 4.2).**
   ```ts
   interface PositionUpdateMessage {
     type: "position:update";
     payload: { objectId: string; x: number; y: number };
   }
   ```
   Added to the `FvMessage` union. The Dash-side validator
   (`factory_visualization/callbacks.py` `validate_fv_message`) gains a
   `position:update` branch that routes the payload to
   `control_adaption.set_params` (or a dedicated position-write callback).

5. **`SimulationFrameMessage.moving` shape clarification (US 5.2).**
   ```ts
   // lines 61-68 (UNCHANGED — this documents the existing shape)
   interface SimulationFrameMessage {
     type: "simulation:frame";
     payload: {
       t: string;
       moving: Array<{ id: string; x: number; y: number }>;  // positional only
     };
   }
   ```
   Per-frame `moving` entries are positional-only (`{id, x, y}`), NOT full
   `MovingResource` objects. React keeps the full `MovingResource` metadata
   (label, type, `routeOffset`) from the most recent `state:init` /
   `state:update` and merges the per-frame positions into it. This split is
   already the implemented contract; it is restated here so Epic 5
   implementation does not accidentally send full `MovingResource` objects
   per frame.

Implementation note: because all changes are additive and fields are optional,
no Dash-side `state:init` / `state:update` / `simulation:frame` sender needs
to change before Epic 4. The `position:update` handler is the only new
Dash-side code (US 4.2); it is a new branch in the existing
`validate_fv_message` validator, not a new callback.

## Dependencies between epics

| Epic | Depends on                              |
|------|-----------------------------------------|
| 1    | US 1.1 (CRUD table) unblocks 1.2–1.5    |
| 2    | Epic 1 (CRUD table)                     |
| 3    | Epic 1 (CRUD table + master-detail); US 3.6/3.7 self-contained (table + graph, no Epic 4 dependency) |
| 4    | Epic 1 (entity positions in State Model)|
| 5    | Epic 4 (floor plan rendering)           |
