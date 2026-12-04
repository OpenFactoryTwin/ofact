# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0028. Declare polars as dependency of the scenario analytics

- Status: accepted
- Date: 2026-11-05
- Affects (T-0140):
    - `pyproject.toml` — extra `ofact_ui-analytics` gets `polars==1.44.2`
- Related:
    - ADR 0026 — frontend twin workflow (KPIs of baseline and variant)

## Context

`ofact/planning_services/scenario_analytics/business_logic/schedule.py` uses
polars at class level, but polars was not declared in any extra. Its import is
guarded (`pl = None`), so without polars the project KPI functions
(`show_case_code.py`) fail to load and Scenario Analytics silently shows 0
finished Orders and 0 % delivery reliability (found in the E-018 end-to-end
test).

## Decision

1. `polars==1.44.2` (latest 1.x; the code predates polars 2) is added to the
   extra `ofact_ui-analytics`, the extra of `scenario_analytics`.
2. No code change; the import guard stays.

## Consequences

- `uv pip install -e ".[ofact_ui-analytics]"` installs what the analytics KPIs
  need; the end-to-end test checks the KPIs on that path.
- A move to polars 2 is a separate change.
