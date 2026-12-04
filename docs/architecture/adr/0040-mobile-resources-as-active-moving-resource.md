<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0040. Mobile resources are created as ActiveMovingResource (mobility from the event log)

- Status: accepted
- Path changed by ADR 0047 (2026-11-27): `env/auto_model_generation/generation/` →
  `env/data_integration/generation_and_integration/generation/`.
- Date: 2026-11-20
- Affects:
    - `ofact/env/data_integration/preprocessing/classification/subtype_classification.py` —
      `classify_resource_subtypes` (bipartite mobility approach, see notebook
      `Scenario3_ProcessDiscovery_Clean_v2`, section 4)
    - `ofact/env/data_integration/generation_and_integration/table_preparation.py` —
      `ctx._resource_class_by_name`
    - `ofact/env/data_integration/generation_and_integration/object_collection.py` —
      `_handle_resource` class routing, `_get_entities_used`, `_get_origin_destination_resource`,
      `_resolve_resource_state_model_class`, collection of the `active_moving_resources` slot
    - `ofact/env/auto_model_generation/generation/sm_object_generation.py` —
      `get_active_moving_resource`
    - `ofact/env/data_integration/generation_and_integration/integration/sm_object_provision.py` —
      `get_active_moving_resource`
    - `projects/t_shirt/models/generation/pipeline_spec.yaml` —
      `CLASSIFY_SUBTYPE` on the participating resource columns ("Resource 0", "Resource 1")
- Related:
    - ADR 0033 — origin / destination / main resource columns are no participating resources
    - ADR 0023 — ResourceAgent resource pools (Entity Type level)

## Context

All resources from the event log were created as `StationaryResource` — also movers such as
AGVs, which have strongly varying event durations and interact with many stations. The
subtype classification had only a placeholder for resources. The paper / notebook
`Scenario3_ProcessDiscovery_Clean_v2` (section 4) classifies resources into mobile and
stationary with a bipartite approach: `duration_cv` per resource, an unweighted
co-occurrence interaction graph, `partner_duration_cv`, a spectral split via the normalized
signless Laplacian, and a cluster naming via the duration profiles (mobile = higher median
`duration_cv` AND lower median `partner_duration_cv`). Projects worked around the missing
distinction afterwards (e.g. `projects/fhdo` promotes AGVs to `ActiveMovingResource`
post-generation).

## Decision

1. A participating resource column (ADR 0033) with `CLASSIFY_SUBTYPE` switches the bipartite
   mobility classification on: `table_preparation` stores
   `ctx._resource_class_by_name` = {resource name: `NonStationaryResource'` /
   `StationaryResource'`}; the mapped default stays when the log is not classifiable
   (missing time columns, no duration variation, no spectral separation) or the cluster
   profiles disagree (warning, no exception — unlike the notebook).
2. The implementation uses only numpy/pandas: adjacency built directly,
   `np.linalg.eigh` for the smallest eigenvector and an exact, deterministic 1D 2-means
   split instead of `KMeans` (same objective; no random seed). networkx / scikit-learn
   stay out of the core dependencies.
3. Resources classified mobile are created as `ActiveMovingResource`, everything else as
   before as `StationaryResource` (`_handle_resource`, `get_active_moving_resource` in
   generation and provision). Lookups (`resources_used`, origin / destination / mapped
   main resource) resolve the class per id; `CollectionPhase` fills the
   `active_moving_resources` result slot.
4. Each data source has its OWN context, so only the source with participating resource
   columns carries the mobility classes. Ids without a classification follow the class
   they were already created with in the shared object cache — the class of an id follows
   the first creation. Hence sources carrying participating resource columns (`executions`)
   must precede sources that merely reference or lay out resources (`resource_layout`) in
   the pipeline spec.
5. `PassiveMovingResource` is not assigned by the pipeline; the log carries no signal for
   "moved without own drive" — a passive carrier appears as a Part instead. Resources
   that never take part in logged events (e.g. t_shirt's `individual_part_agvN_nsr`,
   listed only in `resource_layout`) have no mobility signal and keep
   `StationaryResource`.

## Consequences

- t_shirt: the AGV(s) become `ActiveMovingResource` (with EntityType, position and
  `situated_in` carried over); stations stay `StationaryResource`.
- Downstream consumers of `state_model.get_stationary_resources()` no longer see the
  movers; the v2 resource pools of their Entity Types switch to
  `state_model.active_moving_resources`.
- Deployed stochastic models (pkl) keep their old StationaryResources until regenerated.

## Amendment: excel round-trip of the speed column (2026-11-21)

`ActiveMovingResource.speed` is `float | ProbabilityDistribution` and the created movers
carry the class default `SingleValueDistribution(1.0)`. The static excel mapping typed the
speed column as `float`, so storing a mover wrote the distribution dict into the cell and
loading crashed on the numeric cast — stored models became unreadable. Fixes:

1. The speed column of the `ActiveMovingResource` sheet is `column_kind: complex` with
   format `distribution`; the serializer formats distributions like efficiencies
   (`SingleValueDistribution(1.0)`) and passes numeric speeds through.
2. The distribution column converter tolerates plain numeric cells (legacy sheets) and
   rebuilds distribution objects from the dict form older writers produced — files
   written between the original wiring and this amendment load without regeneration.
3. The dynamic (pkl) deserialization rebuilds the speed distribution when instantiating
   an `ActiveMovingResource` (mirroring the resource-failure-model hook).
4. The generation keeps the class default for `speed` (the distribution-typed dummy
   would otherwise pass `None` explicitly).

## Addendum (2026-12-02): the generic Resource is always classified

User: "Resource … soll allgemein nicht im State Model vorkommen — hier müsste in
StationaryResource/NonStationaryResource unterschieden werden … wenn Resource gewählt —
Resource SubType Classification grundsätzlich setzen". A `DataEntryMapping` with the class
`Resource'` becomes the resource family default `StationaryResource'` with
`CLASSIFY_SUBTYPE` added when missing, so the mobility classification decides between
`StationaryResource'` and `NonStationaryResource'`; undecidable resources keep the
default `StationaryResource'` (the existing fallback of the object collection). Model
Generation shows the token as soon as a row is set to RESOURCE.
