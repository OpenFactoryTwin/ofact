<!-- This file was developed with AI assistance. -->
# Proposal: YAML agent config for `agent_control_v2` (demo sketch)

Status: **proposal sketch**. No framework code, no ADR, no tests. This note
accompanies `t_shirt_factory_agents.yaml`, a faithful YAML mirror of
`t_shirt_factory_agents.xlsx`. Purpose: validate the shape before any
framework work.

## 1. What this is

A YAML-based **agent instantiation schema + loader** for
`ofact/twin/agent_control_v2/`. The t_shirt YAML is the first concrete example.
Today the only way to declare the agent population is the xlsx consumed via
`MappingAgents` + `AgentsObjects` (`agents_importer.py`). This proposal adds a
parallel, human-editable, review-friendly YAML source for the same data.

## 2. What this is NOT (separate concerns — do not merge)

- **`ReleaseConfig`** (`config/release_config.py`, ADR 0010/0011) is the OPA
  *release policy* (when/how many `OrderAgent`s are released). It is frozen and
  orthogonal. The YAML here describes the *agent population* (which agents
  exist and how they are wired), not release policy.
- **E-008** (`docs/tasks/active/E-008-opa-configurability/`) is the active epic
  on OPA configurability. This proposal is independent of E-008 and must not
  touch its (read-only) task files.
- v1 `agent_control/` is frozen; this targets v2 only.

## 3. Relationship to the xlsx and the current loader

The xlsx sheet "Agents" has a two-row header (row 1: section labels; row 2:
column names) and two blocks:

- **Agent block** (rows 3-11): one row per agent *instance*. The type column
  (A) is filled only on the first row of a type; following rows with a blank A
  are further instances of the same type (`WorkStationAgent` x2,
  `TransportAgent` x2).
- **Preference block** (rows 12-28): one row per `Preference`, with
  `reference_objects` and `accepted_time_horizont`.

Consumption path:
`simulate.py:SimulationStarter.simulate(... agents_file_name=...)`
→ `AgentsObjects(path, ...)` → `MappingAgents` (project subclass of `Mapping`).
`MappingAgents.object_columns` maps each **column name** to a converter
(`convert_str_to_dict` for `address_book`/`processes`/`entity_provider`,
`convert_str_to_list` for `resources`/`preferences`/`reference_objects`/
`entity_type_to_store`, `MapperMethods.*` for derived columns). The v2
BicycleWorld `MappingAgents` collapses `WorkStation`/`Warehouse`/`Transport`
→ `ResourceAgent` and skips order types + coordinator/information/preference
(R7 interim).

The YAML mirror keeps the **same field names** as the xlsx columns so a
future loader can reuse those converters verbatim. The two blocks become two
top-level lists: `agents:` and `preferences:`.

## 4. Suggested schema (for the follow-up loader)

The sketch keeps sentinels as literal strings for round-trip fidelity. A
loader should normalize them:

| xlsx literal                    | normalized form                 | meaning                          |
|---------------------------------|---------------------------------|----------------------------------|
| `to_be_defined(True)`           | drop the field; loader resolves | resolved by `to_be_defined_object_columns` (e.g. `state_model`, `organization`, `change_handler`) |
| `to_be_defined()`               | drop; loader derives            | e.g. `order_pool` → `digital_twin.get_orders()` |
| `to_be_defined_by(screen_printer_ws)` | `{derive_from: screen_printer_ws}` | `possible_processes` derived from the named resource |

Other shape notes for the loader:

- `version:` top-level field, starts at `0`; bumped on schema changes.
- `agents[].type` carries the v1 type name; the v2 `MappingAgents` already
  maps v1 type names → v2 classes, so the YAML does not need a separate v2
  type field. Order types and the skipped v1 types can stay in the YAML
  (faithful) and be filtered by the loader exactly as `_SkippedExcelRow` is
  today.
- `agents[].instance` is the xlsx column B stem (new in YAML; in xlsx it is
  column B with no header). Needed because `name` (column D) is the JID and
  several instances can share a `name` pattern (e.g. the 6 AGVs).
- Capability toggles (xlsx columns `robot`/`connect`/`initialize_robot`/
  `process_step_provider`/`entity_types_to_store`) are empty for all t_shirt
  rows; omitted in the YAML. The loader should treat them as optional.
- `accepted_time_horizont` is an int (1200); kept as int, not string.

## 5. Loader hook (sketch — NOT implemented)

The entry point is `agents_file_name` in
`ofact/twin/agent_control_v2/simulate.py:SimulationStarter.simulate`. Today it
routes to the xlsx path. The minimal addition would be:

- detect the file extension (`.yaml`/`.yml` vs `.xlsx`);
- for YAML, parse + normalize into the same dict-of-rows shape that
  `MappingAgents` already consumes, then reuse the existing
  `object_columns` converters unchanged.

No new base class, no edit to `MappingAgents` is strictly required for a
first cut — a YAML→rows adapter feeding the existing mapping keeps the
change surface small and lets v1 type names keep flowing through the v2
collapse rules.

## 6. What is deliberately NOT done here

- No framework code (`ofact/` unchanged).
- No ADR (follow-up: `docs/architecture/adr/0014-...` once the shape is
  approved).
- No tests (tests become mandatory when the loader lands in
  `agent_control_v2/`).
- No change to `ReleaseConfig`, E-008 files, or v1.

## 7. Open questions for validation

1. Is the `agents:` / `preferences:` two-list shape the right top level, or
   should preferences be nested under their owning agent
   (`agents[].preferences` already lists preference *names*)?
2. Should the v2 loader keep the v1 type names and apply the collapse rules,
   or should the YAML already declare v2 types (`ResourceAgent`)?
3. Should derived columns (`state_model`, `organization`, `change_handler`,
   `order_pool`, `value_added_processes`, `process_provider`,
   `entity_provider`, `transport_provider`) be dropped from the YAML
   entirely (loader always derives them), or kept as explicit opt-outs?
