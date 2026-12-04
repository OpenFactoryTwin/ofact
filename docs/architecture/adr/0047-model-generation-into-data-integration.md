<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0047. The automatic model generation is part of the data integration

- Status: accepted
- Date: 2026-11-27
- Affects:
    - `ofact/env/auto_model_generation/` — removed
    - `ofact/env/data_integration/generation_and_integration/generation/` — new
      (`state_model_creation.py`, `sm_object_generation.py`)
    - `ofact/env/data_integration/pipeline/environment.py` — `AutoModelGenerationPipeline`
    - YAML configs naming the modules (`pipeline_building_blocks.yaml` of the data
      integration and of bicycle scenarios), `projects/t_shirt/model_generation_pipeline.py`
    - `docs/architecture/05-building-blocks.md`, `11-risks-technical-debt.md` (R-14)

## Context

`ofact/env/auto_model_generation/` (≈ 820 lines) is the *generation* half of the data
integration, kept in a separate building block:

| | Integration (in `data_integration`) | Generation (in `auto_model_generation`) |
|---|---|---|
| StateModel creation / update | `generation_and_integration/integration/sm_update.py` `StateModelUpdate(StateModelCreationAndUpdate)` | `generation/state_model_creation.py` `StateModelCreation(StateModelCreationAndUpdate)` |
| Object handling | `integration/sm_object_provision.py` `StateModelObjectProvision(StateModelObjectHandling)` | `generation/sm_object_generation.py` `StateModelObjectGeneration(StateModelObjectHandling)` |
| Pipeline | `pipeline/environment.py` `DataIntegrationPipeline` | `pipeline.py` `AutoModelGenerationPipeline` |

Every generation class derives from a data integration class, and the data integration
pipeline imports the generation modules — two building blocks for one concern.
`auto_model_generation/archive/` is empty (risk R-14).

## Decision

1. The generation modules move to `data_integration/generation_and_integration/
   generation/`, next to `integration/`.
2. `AutoModelGenerationPipeline` moves to `data_integration/pipeline/environment.py`, next
   to `DataIntegrationPipeline`, and is exported by `data_integration.pipeline`.
3. `ofact/env/auto_model_generation/` is removed (incl. the empty `archive/`); its README
   content goes to the README of `generation_and_integration`.
4. Hard switch, test-driven (as ADR 0046): import test of the new paths first, then the
   move; Python imports and the module strings in YAML configs are switched in one step.

## Consequences

- One building block for data in, whether it creates or updates the StateModel.
- Module paths change: Python imports and YAML configs (`pipeline_building_blocks.yaml`)
  of projects must use the new paths; older configs outside the repository need the same
  change.
- Risk R-14 loses the `auto_model_generation/archive/` entry.

## Note (2026-12-02, T-0298): the move is completed

The move had been left half done: `ofact/env/auto_model_generation/` still existed and
`object_collection.py`, `pipeline_.py`, `pipeline_building_blocks.yaml` and two tests still
imported from it (its `state_model_creation.py` differed only in a variable name). They now
use `generation_and_integration/generation/`; the old README content is in the README of
`generation_and_integration`; the old folder was moved out of the package (kept in
`.local/backups/removed-T-0298/`).
