<!-- This file was developed with AI assistance. -->

# Demo storyline — t_shirt twin workflow

Status: **rehearsed** (E-023 / T-0197, 2026-11-23). All six steps ran in one session on a
copy of the project through the functions the UI callbacks call (no workaround, ~50 s).
The click paths below follow the pages; button labels are to be confirmed in an in-app
click test before the demo.

Project: `projects/t_shirt/`. Start the app as described in `ofact_ui/README.md`.

## Story in one line

Data → twin → "the KPIs are poor" → second DTG printer → Simulation shows the improvement →
new Event Log whose Orders carry other Features → the KPIs are worse again.

## Steps and click paths

| # | Step | Click path | Input | Outcome (rehearsal) |
|---|------|------------|-------|---------------------|
| 1 | Data integration | Model Generation → Data-Driven → config `baseline/pipeline_spec.yaml` → Run All → approve the subtype review (first run only) → save as `baseline` (static + dynamic) | `data/ocel/baseline/` | current StateModel "baseline (pipeline)", 70 Orders, 630 ProcessExecutions |
| 2 | Derive Agent Model | Scenario Analytics → agent-control panel (or Model Generation → Control tab) → derive from the current model → save | current StateModel | `models/scenarios/baseline.yaml`, `models/agents/baseline_agents_v2.yaml`, one ResourceAgent per Entity Type |
| 3 | Replay | Scenario Analytics → new scenario column → Scenario Type Replay → State Model `baseline` → run | `data/baseline.pkl` | delivery reliability **0.57** — poor |
| 3.1 | Insight | narration | — | DTG printer 90 % busy: the bottleneck |
| 4 | Add a new Resource | Scenario Analytics column → Resource area → card "New Resource": template `dtg_printer_ws_sr`, new name `dtg_printer2_ws_sr` → Add Resource → Save scenario (variant `dtg2`). Alternative: Factotum chat "Füge einen zweiten DTG-Drucker hinzu" → Übernehmen (adapts the current StateModel) | `baseline` | `baseline_dtg2.xlsx` / `.yaml` / `_agents_v2.yaml`; the copy is bound like its template (also into the transports) and joins the DTG ResourceAgent pool |
| 5 | Simulation | two Simulation columns: `baseline` and `baseline_dtg2`, order source = Orders of the State Model, run | integrated Orders | reliability **0.80 → 1.00** with the second printer |
| 5.1 | Insight | narration | — | the variant removes all delays |
| 5.2 | Discuss alternatives | oral, no run | — | e.g. more ConWIP, other Process binding; also: the twin's default release (IMMEDIATE) differs from the shop floor (ConWIP 3) — Simulation baseline 0.80 vs Replay 0.57 |
| 6 | New input data | Model Generation → Data-Driven → config `changed_features/pipeline_spec.yaml` → Run All → approve the subtype review → save as `changed_features` → Scenario Analytics → Replay `changed_features` | `data/ocel/changed_features/` | current StateModel "changed_features (pipeline)" with both DTG printers; reliability **0.40** — worse again |
| 7 (optional) | Factotum assistant (E-024) — instead of / after 3.1–5 | after steps 3 and 5 (Replay column R1, Simulation column S1): Factotum chat → "What is a Process Execution?" → "What should I change in R1?" → card *Vorschlag – A new resource …* → (Übernehmen = step 4) → "Can you verify it on S1?" → card *Prüfung per Simulation* → Simulieren → status line every 5 s | LLM configured (`.env`, GLM 5.3 with tool calls) | answer with sources (glossary); recommendation from the facts (DTG 90 %, 9.9 h waiting) → proposal second DTG printer; verification **0.80 → 1.00**, 14 → 0 late (~2 min) |

## Narration per step

1. **Data integration** — "We take the shop-floor data as they are and let the pipeline
   build the twin: 70 Orders, 630 ProcessExecutions."
2. **Agent Model** — "The control model is derived automatically; no hand-written YAML."
3. **Replay** — "This is what really happened. Only 57 % of the Orders were delivered on
   time."
   - 3.1 "The data point to the DTG printer — busy 90 % of the time."
4. **New Resource** — "We add a second DTG printer and let it take over the DTG printing,
   the white T-shirt step and the transports to and from it."
5. **Simulation** — "The twin predicts the delivery reliability from 80 % to 100 %."
   - 5.2 "Alternatively we could … — what would you expect?" (discussion only)
6. **New data** — "A month later the customers order mostly basic prints (47 of 70) and
   more of them. With the second DTG printer in place the factory reaches only 40 % — the
   screen printer is now the bottleneck (82 %); the investment does not fit the new demand."
7. **Factotum assistant (optional)** — "Instead of reading the charts ourselves we ask the
   twin. It explains its terms with sources, finds the bottleneck in the facts — the DTG
   printer, 90 % busy and 10 hours of waiting — and proposes a second printer. Nothing
   changes until we confirm; and before we do, it checks the proposal by Simulation: 80 %
   to 100 % on time." The recommendation comes from the LLM reasoning on generic facts —
   there is no rule for this factory in the software (ADR 0044).

## Demo Event Logs

Generated by `python -m projects.t_shirt.demo_event_log <name>` (v2 Simulation of
`t_shirt_factory_depth_of_value_creation.xlsx`, seed 42, ConWIP 3, all Orders known at 07:00)
and written as OCEL with the function behind "Export OCEL" (ADR 0042). Both have the
structure of `projects/t_shirt/data/executions.xlsx`. One pipeline spec per data set.

| Event Log | Orders | Feature distribution | Due dates | Real factory | Files | Spec | Task |
|-----------|--------|----------------------|-----------|--------------|-------|------|------|
| Today (run-through) | 20 | 14 detailed / 6 basic | — | — | `data/orders.xlsx`, `data/executions.xlsx` | `pipeline_spec.yaml` | T-0190 |
| `baseline` | 70 | 51 detailed / 19 basic | 07:00 + 80 min + i × 8 min | one DTG printer | `data/ocel/baseline/` | `baseline/pipeline_spec.yaml` | T-0191 |
| `changed_features` | 70 | 23 detailed / 47 basic | 07:00 + 80 min + i × 6 min | two DTG printers | `data/ocel/changed_features/` | `changed_features/pipeline_spec.yaml` | T-0192 |

## KPI log (rehearsal T-0197, 2026-11-23)

| Step | Delivery reliability | Late | Mean lead time | Makespan | Utilization | Comment |
|------|---------------------|------|----------------|----------|-------------|---------|
| 3 Replay `baseline` | 0.57 | 30 / 70 | 29 min | 678 min | DTG 90 %, label 52 %, screen 28 % | Replay on PLAN ProcessExecutions (E-023 F1) |
| 5 Simulation `baseline` | 0.80 | 14 / 70 | 332 min | 646 min | DTG 95 %, label 54 %, screen 29 % | default release IMMEDIATE: all Orders start at 07:00 |
| 5 Simulation `baseline_dtg2` | 1.00 | 0 / 70 | 262 min | 512 min | label 68 %, DTG 66 % / 54 %, screen 37 % | |
| 6 Replay `changed_features` | 0.40 | 42 / 70 | 24 min | 575 min | screen 82 %, label 61 %, DTG 39 % / 9 % | |

| 7 Factotum check (stub LLM, T-0223) | Replay R1 0.57 → verification S1 0.80 → 1.00 | 14 → 0 / 70 | 332 → 262 min | — | facts R1: DTG 90.3 %, waiting DTG 9.9 h; S1 variant: DTG 100 → 74 %, new printer 61 % | tools real, LLM decisions scripted; manual run with GLM 5.3 pending |

Lead time = release → delivery of an Order; utilization = busy time of the main resource
over the makespan.
