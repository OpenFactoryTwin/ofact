---
status: as-is
verified: 2026-09-03
---

<!-- This file was developed with AI assistance. -->

# 10. Quality requirements

This chapter expands the four quality goals from chapter 1.2 into concrete,
verifiable quality requirements. Each is traceable to a source in the
codebase or configuration.

## 10.1 Quality tree overview

Figure 1 shows the quality tree.

```mermaid
graph TD
    Q1["1. Understandability"]
    Q2["2. Performance"]
    Q3["3. Dependency discipline"]
    Q4["4. Testability and validation"]

    Q1 --> Q1a["Code style enforced by Ruff"]
    Q1 --> Q1b["Docstrings on public API"]
    Q1 --> Q1c["Glossary as single vocabulary"]
    Q1 --> Q1d["arc42 + ADRs document decisions"]

    Q2 --> Q2a["Efficient event queue (NumPy datetime64)"]
    Q2 --> Q2b["Discrete-event simulation"]
    Q2 --> Q2c["Agent rounds with round management"]

    Q3 --> Q3a["Core has no optional deps"]
    Q3 --> Q3b["Extras are opt-in"]
    Q3 --> Q3c["All deps Apache-2.0 compatible"]

    Q4 --> Q4a["pytest as runner"]
    Q4 --> Q4b["Tests mandatory for twin/ and env/"]
    Q4 --> Q4c["Characterisation tests for legacy"]
```

<p class="ofact-caption">Figure 1: Quality tree.</p>

## 10.2 Understandability

Table 1 lists the requirements for understandability.

| ID | Requirement | Verification |
|----|-------------|--------------|
| U-1 | Code style enforced by Ruff (line length 88, `select = ["E", "F"]`, double quotes, isort with `known-first-party = ["ofact"]`) | `ruff check .` and `ruff format .` |
| U-2 | Type hints on every new or changed public function | Code review |
| U-3 | Google-style docstrings on every public module, class and function | Code review |
| U-4 | Module docstring: first line "This file is <what it is.>", then one usage example | Code review |
| U-5 | Domain terms from `12-glossary.md` only; no synonyms | `12-glossary.md` cross-check | 
| U-6 | Architecture decisions recorded as ADRs in `docs/architecture/adr/` | ADR directory exists |
| U-7 | arc42 chapters 01–12 document the architecture | `docs/architecture/` directory |

<p class="ofact-caption">Table 1: Understandability requirements.</p>

## 10.3 Performance

Table 2 lists the requirements for performance.

| ID | Requirement | Verification |
|----|-------------|--------------|
| P-1 | Event queue uses `np.datetime64[ns]` for efficient time-ordered insertion | `PlannedEventsQueue._event_time_stamps` is NumPy array |
| P-2 | Discrete-event simulation processes events in time order | PLAN PEs added at end of second, ACTUAL at beginning |
| P-3 | Entity queues ensure resource availability before execution | `EntitiesEventsQueue`, `ConveyorBeltsQueue` |
| P-4 | Agent rounds coordinated to avoid unbounded negotiation | `RoundManagement` with `max_round_cycles` |
| P-5 | Simulation must run fast enough to evaluate many scenarios | No benchmark yet — open requirement |

<p class="ofact-caption">Table 2: Performance requirements.</p>

## 10.4 Dependency discipline

Table 3 lists the requirements for dependency discipline.

| ID | Requirement | Verification |
|----|-------------|--------------|
| D-1 | Core installs with no optional dependencies | `requirements.txt` has 8 core deps: dill, openpyxl, tqdm, cerberus, python-dotenv, numpy, pandas, scipy |
| D-2 | Agent Control deps are opt-in via `[agents]` extra | spade, slixmpp, pyjabber |
| D-3 | Frontend deps are opt-in via `[frontend]` extra | dash, dash-bootstrap-components, dash-vtk, plotly, pydantic, pyyaml |
| D-4 | Analytics API deps are opt-in via `[frontend-analytics]` extra | flask, flask-cors, flask-restful, plotly |
| D-5 | ML deps are opt-in via `[learning]` extra | torch, torchmetrics, perforers, scikit-learn, category-encoders, pygwalker, optuna |
| D-6 | Tutorial deps are opt-in via `[tutorial]` extra | ipydatagrid, ipywidgets, matplotlib, seaborn |
| D-7 | Dev deps are opt-in via `[dev]` extra | pytest, ruff |
| D-8 | All deps must be license-compatible with Apache 2.0 (no copyleft / GPL) | License check on each new dependency |
| D-9 | License is Apache 2.0 | `pyproject.toml` classifier |

<p class="ofact-caption">Table 3: Dependency discipline requirements.</p>

## 10.5 Testability and validation

Table 4 lists the requirements for testability and validation.

| ID | Requirement | Verification |
|----|-------------|--------------|
| T-1 | `pytest` as the test runner | `pytest -q` documented |
| T-2 | Tests mandatory for new and changed code in `twin/` and `env/` | Test files exist in `twin/state_model/test/`, `env/data_integration/tests/` | 
| T-3 | Reuse existing fixtures from nearest `tests/` directory | Fixture reuse rule |
| T-4 | One behaviour per test; do not mock our own domain code | Code review |
| T-5 | Characterisation tests (snapshot / golden master) before changing legacy behaviour | Test-first rule for legacy | 
| T-6 | State Model validation via pydantic, opt-in via `VALIDATE` env var | `validate_system()` function |
| T-7 | Existing test files cover State Model basics | 6 test files: `test_basic_elements.py`, `test_entities.py`, `test_model.py`, `test_processes.py`, `test_time.py`, `test_work_order.py` |

<p class="ofact-caption">Table 4: Testability and validation requirements.</p>
