---
status: as-is
verified: 2026-12-16
---

<!-- This file was developed with AI assistance. -->

# 11. Risks and technical debt

This chapter lists known risks and technical debt, all verifiable in the
codebase. Agents touching legacy or frozen code must read this chapter first
(see root `AGENTS.md` read-order).

## 11.1 Tooling gaps

Table 1 lists the risks of this section.

| ID | Risk / debt | Evidence | Impact |
|----|-------------|----------|--------|
| R-1 | No CI for tests and lint | `.github/workflows/deploy.yml` only builds and deploys the MkDocs site (push to `main`); no workflow runs `pytest` or `ruff` | Regressions go undetected |
| R-2 | No type checking | `mypy` not installed, no config file (`mypy.ini`, `setup.cfg`, `.mypy.ini` absent) | Type errors not caught; type hints required by style guide but not enforced |
| R-3 | No import boundary enforcement | `.importlinter` absent; ADR-0002 documents the goal but tool not configured | Module boundaries (State Model purity, etc.) not automatically enforced |
| R-4 | No coverage measurement | No coverage config or report | Test gaps invisible; cannot track improvement |
| R-5 | No security audit | `pip-audit` not configured | Known vulnerabilities in dependencies not detected |

<p class="ofact-caption">Table 1: Tooling gaps.</p>

Sources: `.github/workflows/deploy.yml`, `AGENTS.md` Commands
section, `docs/AGENTS.md` Dev environment section.

## 11.2 Test coverage debt

Table 2 lists the risks of this section.

| ID | Risk / debt | Evidence | Impact |
|----|-------------|----------|--------|
| R-7 | Uneven test coverage | 194 test files for 649 Python files under `ofact/` (2026-12-16); without coverage measurement (R-4) the covered share is unknown | Legacy code outside `agent_control_v2` and `env/simulation/v2` is mostly untested |
| R-8 | Few tests for Agent Control v1 | One test file under `twin/agent_control/` (`tests/test_basic.py`); `twin/agent_control_v2/` has its own suite | Behaviour of the v1 agents is hardly validated |
| R-9 | Simulation tests only for v2 | 15 test files under `env/simulation/`, all for `v2/` | The v1 simulation is not validated |
| R-10 | Partial tests for Planning Services | 15 test files under `planning_services/` (`assistant`, `scenario_analytics`, `scenario_generation`) | Other planning services are not validated |

<p class="ofact-caption">Table 2: Test coverage debt.</p>

Sources: `find ofact -name "test_*.py" -o -name "*_test.py"`, `find ofact -name "*.py"` (2026-12-16).

## 11.3 Code quality debt

Table 3 lists the risks of this section.

| ID | Risk / debt | Evidence | Impact |
|----|-------------|----------|--------|
| R-11 | TODO/FIXME comments | `grep -rn "ToDo\|TODO\|FIXME" ofact/ --include="*.py"` | Incomplete work scattered across codebase |
| R-12 | Filename typo: `seralized_model.py` | `twin/state_model/seralized_model.py` (should be `serialized_model.py`) | Confusing; import paths carry the typo |
| R-13 | Old file loader still in use | `twin/repository_services/deserialization/old_basic_file_loader.py`, imported by `deserialization/agents_importer.py` and `projects/bicycle_world/twin/agent_control_v2/simulate.py` | Two loaders to maintain; not dead code, so it cannot simply be removed |
| R-14 | Deprecated directories | `env/data_integration/deprecated/`, `env/data_integration/interim/` (`env/auto_model_generation/archive/` removed, ADR 0047) | Dead code; unclear what is still used |
| R-20 | `WorkCalender` is an empty stub | `twin/state_model/time.py`: class without behaviour, timeboard imports commented out; its test `test_get_possible_production_time` removed (E-019 T-0163, 2026-11-09) | Shift / work calendars cannot be modelled; `AvailabilityPlan.work_calendar` is never evaluated (`_check_clash` ignores it) |
| R-21 | `AvailabilityPlan.get_next_possible_period` disabled | `twin/state_model/time.py`: raises `NotImplementedError("Clashig Problems")` before its body; its test removed (E-019 T-0163, 2026-11-09) | Dead code after the raise; the delegating methods `Resource.get_next_possible_period` (`twin/state_model/entities.py`) and `get_next_possible_period` in `twin/state_model/processes.py` raise as well; free periods only via `get_free_periods_calendar_extract` |
| R-35 | Domain logic in the `ResourceAgent` class | `twin/agent_control_v2/agents/resource.py`: `submit_plan_process_executions` builds the planned ProcessExecutions with services (`build_plan_process_executions`, `single_process_locations`) and decides the end of a carrier binding; its only caller is `ResourceProposalReaction` (`behaviours/resource.py`). `stock_count` (service `location_of`) is passed as a function into the availability check. Found in the docs review, 2026-12-17 | Contradicts the layering of *Agent Architecture* (agents are assembled from blocks; services are called by behaviours, by the agent only in its setup); the logic cannot be reused or tested without an agent. Fix planned: T-0357 |

<p class="ofact-caption">Table 3: Code quality debt.</p>

Sources: `grep`, `find` commands as noted.

## 11.4 SPADE version fragility

Table 4 lists the risks of this section.

| ID | Risk / debt | Evidence | Impact |
|----|-------------|----------|--------|
| R-15 | Runtime SPADE version checks needed | `simulate.py` detects SPADE version (`_SPADE_VER`), feature flags (`_SPADE_RUN_HAS_EMBEDDED`); `basic.py` has `_compat_get_metadata` for 4.0.x vs 4.1.x | Code must handle multiple SPADE API versions; fragile across upgrades |

<p class="ofact-caption">Table 4: SPADE version fragility.</p>

Sources: `twin/agent_control/simulate.py`, `twin/agent_control/basic.py`.

## 11.5 Deployment risks

Table 5 lists the risks of this section.

| ID | Risk / debt | Evidence | Impact |
|----|-------------|----------|--------|
| R-16 | ~~Insecure Jupyter config~~ resolved | `docker-compose.yml` runs only pyjabber and the ofact dashboard; no Jupyter service (checked 2026-12-16) | — |
| R-17 | ~~Legacy Docker compose with Openfire~~ resolved | `docs/dev/docker/docker-compose.yml` no longer exists; PyJabber is the only XMPP server (checked 2026-12-16) | — |
| R-18 | Legacy ADRs in German | `docs/dev/ArchitectureDecisionRecords/ADRs/` are MADR-style, in German | Inconsistent with English-only rule (AGENTS.md Language section) |

<p class="ofact-caption">Table 5: Deployment risks.</p>

Sources: `docker-compose.yml`, `docs/dev/docker/`,
`docs/dev/ArchitectureDecisionRecords/ADRs/`.

## 11.6 Empty ADRs

Table 6 lists the risks of this section.

| ID | Risk / debt | Evidence | Impact |
|----|-------------|----------|--------|
| R-19 | ADR-0001 and ADR-0002 missing | The empty files were removed; the index in chapter 09 still lists both as accepted (checked 2026-12-16) | The decisions (ADR log, import-linter) are not documented and cannot be cited |

<p class="ofact-caption">Table 6: Empty ADRs.</p>

Sources: `docs/architecture/adr/` directory.

## 11.7 AvailabilityPlan (`twin/state_model/time.py`)

Review of E-019 T-0163 (2026-11-09). Fixed under tests in T-0163: utilization clipping and
overlap counting, sorting after actual times, INTERIM rows on actual times, free periods with
nested blocks, the Excel logging block (I/O in the state model core) and the lint errors. Open:

Table 7 lists the risks of this section.

| ID | Risk / debt | Evidence | Impact |
|----|-------------|----------|--------|
| R-22 | `update_period` broken | Writes the new times into a copy (change lost, returns `True`); re-ordering indexes a bool array by field name (crash); `.seconds` passed as ns (clash check off for whole-day durations); always sets `PLAN` | Planned times cannot be moved; callers believe they were |
| R-23 | `block_period` edge cases | `issue_id=None` (default) crashes on the int32 field; when the process execution is already blocked it returns `(False, str, int)` instead of lists; `block_before` needs `row_index > 1` (off by one, no INTERIM row at index 1); conveyor belts detected by the name `"Fließband"` | Crashes or wrong clash info for callers; missing waiting-time blocks |
| R-24 | Zero-duration entries never clash | `_get_clashing_process_executions`: the `time_slot_duration == 0` branch selects nothing | Transfer processes may be planned inside a blocked period (intended? to be clarified) |
| R-25 | Working-time blocks only correct from midnight | `set_available_times` with a start inside a day blocks available time; `get_schedule` end period ends at the day start of the last block (by reading) | Wrong available times for shift models |
| R-26 | Copies share the time schedule | `copy()` / `get_copy()` keep the same array; in-place updates (`update_period_by_actual`) are visible in copies (reproduced) | Planning on a copy can change the original and vice versa |
| R-27 | Smaller defects | `unblock_period` ignores `unblocker_name`; `get_free_time_from` ignores `issue_id`; `update_period_by_actual` keeps the planned `Duration`; `dict_serialize` restores the schedule without try/finally; `get_planned_time` returns the free time (unused) | Misleading results / state after errors |
| R-28 | `get_utilization` counts blocked time in non-working time | Entries overlapping `Planner` rows count in the numerator, the Planner time is removed from the denominator; zero available time divides by ~1e-9 (reproduced: 1.0 without any entry in the available time) | Utilization > 1 or meaningless for windows outside the working time |
| R-29 | `get_last_time_stamp` uses the last row | Returns the End of the last row by Start, not the latest End (nested entries) | Too early "last" time stamp |
| R-30 | Python `datetime` arguments crash | Comparisons of the `datetime64[ns]` fields with `datetime` raise `TypeError` (`_check_clash`, reproduced); callers must pass `np.datetime64` | Undocumented calling convention |
| R-31 | `AvailabilityPlanConveyorBelt.get_next_possible_start_time` crashes | `.empty` on an ndarray; `Start[1:] - Start[:-2]` shapes differ (by reading) | Method unusable |
| R-32 | Dead code | `time_now` never set; see R-21 (the no-op `print` in `get_free_periods_calendar_extract` was removed 2026-12-16) | Noise when reading |

<p class="ofact-caption">Table 7: Debt in the AvailabilityPlan.</p>

Sources: `ofact/twin/state_model/test/test_time.py` (characterisation), scratch reproductions
of E-019 T-0163.

## 11.8 Resource failure model (`twin/state_model/resource_models.py`)

Found in E-019 T-0151 (2026-11-09). The v2 simulation uses only `ResourceFailureModel`
(ADR 0036); the controller's own lifecycle is unused.

Table 8 lists the risks of this section.

| ID | Risk / debt | Evidence | Impact |
|----|-------------|----------|--------|
| R-33 | `Resource.get_failure_downtime` with a controller unsupported | `twin/state_model/entities.py`: returns 0 without a controller; with one it raises `NotImplementedError` (2026-12-16, before: `AttributeError` on the missing `register_operating_time`); no caller | Failure downtime only via `ResourceFailureModel` (ADR 0036) |
| R-34 | Controller state machine in calendar time | `ResourceFailureController.get_next_available_time` / `get_repair_downtime_during_window` age a resource also while idle; the model docstring and ADR 0036 define MTTF as operating time; draws from the global random state | Contradicting second failure logic; must not be used for the v2 simulation |

<p class="ofact-caption">Table 8: Debt in the resource failure model.</p>

Sources: code reading, `ofact/env/simulation/v2/failures.py` (ADR 0036 implementation).

