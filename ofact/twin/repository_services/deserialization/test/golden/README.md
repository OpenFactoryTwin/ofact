<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Golden master: references of the t_shirt StateModel

`t_shirt_factory_references.json` is the expected result of
`../test_object_lookup.py::test_references_match_the_golden_master`.

## What it holds

The test loads `projects/t_shirt/models/state/t_shirt_factory.xlsx` and writes, for
every `DigitalTwinObject`, its attributes with the labels of the objects they refer to
(one row per object, 311 rows). The file is that list, stored once.

## Why we need it

The Excel loader resolves references between rows by label (object lookup). When that
lookup was rebuilt (T-0224, finding F16), there were no tests for it. The golden master
was written **before** the rebuild and pins the whole object graph: a refactoring of the
loader must give exactly the same objects and references. A silent wrong reference
(e.g. a process pointing to the wrong resource) shows up here, long before a simulation
gives odd results.

## Is it generated automatically?

No. A normal test run only **compares** with the file. It is written only when
`OFACT_WRITE_GOLDEN=1` is set: the test then overwrites the file with the current result
(and passes). That is deliberate: a changed result must stay red until someone has
checked the diff and decided it is intended.

## When it may be rewritten

Only when a change to the loaded data is **intended** and reviewed, never to make a
red test green. Check first that the diff contains only the intended attributes.

```bash
OFACT_WRITE_GOLDEN=1 pytest -q ofact/twin/repository_services/deserialization/test/test_object_lookup.py
git diff ofact/twin/repository_services/deserialization/test/golden/
```

| Date       | Task   | Change                                                                                    |
|------------|--------|-------------------------------------------------------------------------------------------|
| —          | T-0224 | Written before the object lookup was rebuilt                                              |
| 2026-12-15 | T-0343 | `entry_edge` / `exit_edge` of 9 objects moved onto the rim of their body (user approved) |
| 2026-12-15 | T-0346 | Storages situated in another resource keep their edges again; only Main Warehouse and the DTG printer exit differ from T-0224 (user approved) |

## Other golden masters

Their expected values live in the test code itself:

- `ofact/twin/agent_control_v2/tests/test_working_time_golden.py` — v2 run without
  working times (T-0292)
- `ofact/planning_services/scenario_analytics/test/test_scenario_kpis.py` — t_shirt
  KPI values (T-0180)
- `ofact/env/data_integration/tests/test_availability_characteristics.py` — merging and
  schedulability of availability blocks (T-0244)
