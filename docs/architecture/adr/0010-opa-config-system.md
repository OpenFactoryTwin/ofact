# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0010. OPA release-config system

- Status: accepted
- Date: 2026-09-30
- Revisions:
    - 2026-09-30 — Open point 2 reframed: reuse the existing `Order.urgent`
      attribute (added in T-0045 characterization) instead of adding a new
      `Order.priority` attribute. Investigation during T-0045 found `Order`
      already carries `urgent: Optional[int] = None` (`ofact/twin/state_model/
      sales.py`, set by `planning_services/.../sales_generator.py`), documented
      as an urgency flag. Adding `priority` would duplicate it; reusing
      `urgent` avoids a second urgency attribute and a serialization change.
      ADR 0010 and T-0045/T-0051 were updated to reference `Order.urgent`.
      Affects this ADR's Context (Challenge 2) and Decision 2a wording only;
      the config dataclass design is unchanged (`UrgencyConfig` now reads
      `Order.urgent`).
    - 2026-09-30 (rev 2, via T-0053 / ADR 0011) — Two changes so `ReleaseConfig`
      matches the release FSM (ADR 0011) it configures:
      (a) `SequencingConfig` is renamed to `PriorityConfig` — it drives the
      `PRIORITISE` state of the release FSM (ADR 0011 Decision 1), and
      "priority" names what it does; the field `sequencing: SequencingConfig`
      on `ReleaseConfig` becomes `priority: PriorityConfig`.
      (b) A new `InitConfig` section is added — a frozen dataclass with fields
      for Step 0 Initialise (initial pool seed / initial WIP state), driving
      the `OrderPoolInitBehaviour` one-shot (ADR 0011 Decision 2). The field
      `init: InitConfig` is added to `ReleaseConfig`.
      The foundation reference in this ADR's `Related` block is also repointed
      from ADR 0008 to ADR 0011 as the now-current OPA architecture (ADR 0008
      remains the history of the negotiation behaviours, `OrderPoolContext`
      and strategy split that survive under ADR 0011).
      Affects Decision 1 (the `ReleaseConfig` field list), the Decision 5 file
      layout (one more section type in `release_config.py`), and the
      `Related` block. Status stays `accepted`; this is an in-place revision,
      not a supersession.
    - 2026-10-01 (rev 3, via T-0050) — `WipState` moves out of
      `release_config.py` to `release_strategies.py`. During T-0050 design the
      config-vs-runtime split was clarified (config = statically configurable
      value objects; WIP counting = a working/progress element that reads the
      state model + context each cycle): `WipState` is runtime, not config, so
      it belongs next to `ConWIPCapacityControl`, and a `WipState` instance is
      held per-agent on the `OrderPoolContext` (T-0054 WIP-accounting field).
      `WipMeasure` (the static enum) stays in `release_config.py` so
      `ConWipConfig.wip_measure` (T-0051) references it locally and the
      dependency direction stays `release_strategies` → `release_config`.
      Affects Decision 5 (file layout) only. Status stays `accepted`; this is
      an in-place revision, not a supersession.
    - 2026-10-01 (rev 4, via T-0051) — `UrgencyConfig` field shape recorded.
      Decision 2a left `UrgencyConfig`'s fields unspecified ("fed by
      `Order.urgent`"); T-0051 fixes it to a single field
      `threshold: int = 1`. `Order.urgent` is an `Optional[int]` (None=neutral,
      0=not urgent, 1=urgent, >1=more urgent, treated as a boolean-like flag);
      an order counts as urgent when `Order.urgent` is not `None` and
      `>= threshold` (default 1 matches "1: urgent"). Delivery-date urgency and
      other ordering factors live in `PriorityConfig` / the PRIORITISE state
      (ADR 0011), not in `UrgencyConfig` — confirmed with the maintainer.
      Affects Decision 2a (`UrgencyConfig` field) only. Status stays
      `accepted`; this is an in-place revision, not a supersession.
- Affects:
    - `ofact/twin/agent_control_v2/utils/release_config.py` (new, T-0047/T-0050/T-0051)
    - `ofact/twin/agent_control_v2/agents/order_pool.py` (extended in T-0049/T-0052 to consume a validated `ReleaseConfig`)
    - `ofact/twin/agent_control_v2/docs/order_pool_release.md` (shared diagram)
- Related:
    - ADR 0011 (OPA event-driven release FSM + on-demand Order-Agent creation — the
      now-current OPA architecture this config system configures; supersedes ADR 0008
      in part. The `ReleaseConfig` sections inject at the FSM states named in ADR 0011
      Decision 6.)
    - ADR 0008 (order pool agent v2 architecture — history of the negotiation
      behaviours, `OrderPoolContext` and stateless/stateful strategy split that survive
      under ADR 0011; the prior OPA foundation)
    - `ofact/twin/agent_control_v2/docs/order_pool_agent_restructuring.md` (T-0040 review — challenge source: 4 valid enhancement challenges + 2 open points)
    - `ofact/twin/agent_control_v2/AGENTS.md` (layer split: `utils/` = stateless helpers + per-agent state dataclasses)
    - `ofact/twin/agent_control_v2/docs/system_overview.md` (v2 layer architecture diagrams, updated in T-0044 to reflect the config system: utils/services layers + ReleaseConfig → OrderPool Agent)
    - root `AGENTS.md` (new abstraction layer / public API requires an ADR first)

## Context

The v2 `OrderPoolAgent` (ADR 0008, E-006) hardcodes its release behaviour in
`utils/release_strategies.py` (sequencing, capacity control, `Release` /
`UrgencyBasedRelease`) and wires the chosen strategies as loose fields on the
`OrderPoolContext` dataclass in `setup()`. There is **no configuration object**:
every release decision (`IMMEDIATE` vs `CON_WIP` vs `DUE_DATE` urgency
combination), every capacity target (`target_con_wip`), every termination
bound (`orders_limit`) and every WIP-counting rule is implicit in the code path
selected at setup time. Switching a running OPA from one release policy to
another means editing Python, not editing a config.

The T-0040 review of `agent_control_v2/docs/order_pool_agent_restructuring.md`
listed **four valid enhancement challenges** the v2 OPA must address, plus
**two open points** that block two of them:

- Challenge 2 (open point 2): urgency detection uses the existing
  `Order.urgent` attribute (OQ-1, resolved in T-0045) so `UrgencyBasedRelease` /
  a `CompositeConfig` can rank orders by urgency rather than only by due date.
  T-0045 characterizes `Order.urgent` (no new `Order` attribute is added).
- Challenge 3 (open point 3): `ACTIVE_ORDER_AGENTS` is a valid `WipMeasure`
  but needs `get_active_order_agents()` (OQ-2, resolved in T-0046) to count the
  orders currently negotiating, not just those already released.
- Challenge 4: the release criterion (`IMMEDIATE`, `CON_WIP`, planned start
  date, or a composite of stock + urgency) must be selectable per pipeline
  without code changes.
- Challenge 9: termination and execution bounds (`orders_limit`, a wall-clock
  stop, a max number of release cycles) must be declarable and enforced.

These cannot be met by adding more branches to `release_strategies.py`. They
require a single, validated, declarative configuration object that the OPA
reads once at `setup()` and that fully describes the release policy — trigger,
criterion, sequencing, execution and termination — for one pipeline. The
config must be constructible from a plain dict (and optionally YAML) so a
scenario can ship a config file next to its `main` script without touching
framework code.

Two open questions were left for this ADR:

- **OQ-3**: YAML or JSON-only? — see Decision 4.
- **OQ-4**: file layout — a single `release_config.py` in `utils/` or a
  dedicated `release/` subpackage? — see Decision 5.

## Decision

### 1. Frozen `ReleaseConfig` dataclass — single source of truth

A single **frozen** `@dataclass(frozen=True)` `ReleaseConfig` is the one source
of truth for one OPA pipeline's release policy. It is composed of six
sections (rev 2 adds `InitConfig` and renames `SequencingConfig` to
`PriorityConfig`), each a frozen dataclass:

```python
@dataclass(frozen=True)
class ReleaseConfig:
    trigger: TriggerConfig
    criterion: CriterionConfig  # ABC, see Decision 2
    priority: PriorityConfig  # renamed from SequencingConfig (rev 2); drives PRIORITISE
    execution: ExecutionConfig  # T-0048
    termination: TerminationConfig  # T-0048
    init: InitConfig  # rev 2; drives Step 0 Initialise

    def validated(self, strict_warnings: bool = False) -> "ReleaseConfig": ...
```

The sections map to the release pipeline stages from ADR 0011 (trigger →
criterion → priority → execution → termination → init). `validated()`
runs all section validators, collects warnings, and returns a config ready to
hand to `setup()`. It is called **exactly once** before `setup()` (see
Decision 3); the OPA never re-validates at runtime.

`TriggerConfig` and `PriorityConfig` are simple frozen dataclasses (review
interval / order-polling cadence; priority strategy choice). `InitConfig` (rev
2) is a frozen dataclass carrying Step 0 Initialise fields (initial pool seed /
initial WIP state) consumed by `OrderPoolInitBehaviour` (ADR 0011 Decision 2).
`ExecutionConfig` and `TerminationConfig` are detailed in T-0048 (this ADR
records their slots and bounds; T-0048 landed their field list —
`ExecutionConfig(max_simultaneously_released: int = 1)` capping releases per
cycle, `TerminationConfig(max_simulation_time: float | None = None,
max_released_orders: int | None = None)` bounding the OPA stop).

### 2. `CriterionConfig` ABC + registry + `ReleaseDecision`

`CriterionConfig` is an **abstract base class**. Each subclass is one release
criterion:

```python
class CriterionConfig(ABC):
    type: CriterionType

    @abstractmethod
    def validate(self, path: str) -> list[str]: ...  # returns warnings
```

Subclasses (T-0051):

- `ImmediateConfig` — release as soon as an order enters the pool.
- `PlannedStartDateConfig` — release when the order's planned start date is
  reached.
- `ConWipConfig(target_con_wip: int, wip_measure: WipMeasure)` — ConWIP gate
  using one of the `WipMeasure` counts (Decision 2b).
- `CompositeConfig(mode: CombinationMode, criteria: list[CriterionConfig],
  max_overload: int, urgency: UrgencyConfig)` — combines stock and urgency
  criteria per `CombinationMode` (Decision 2a).

A `@register_criterion` decorator registers each subclass keyed by its
`CriterionType` string, so `from_dict` can look up the right subclass from a
`criterion.type` field without an `if/elif` ladder. New criteria are added by
subclassing + decorating, not by editing the adapter.

`ReleaseDecision` is a **frozen dataclass** that decouples criterion evaluation
from the trigger clock:

```python
@dataclass(frozen=True)
class ReleaseDecision:
    quota: int
    is_eligible: bool
    next_review_time: float | None
    reason: str

    @property
    def release_allowed(self) -> bool:
        return self.is_eligible and self.quota > 0
```

`next_review_time` lets a criterion say "do not ask me again until *t*" — e.g. a
`PlannedStartDateConfig` whose next order is not due for an hour — without the
trigger having to know why. The trigger reads `next_review_time` to schedule the
next cycle; the criterion stays pure.

### 2a. `CombinationMode` enum

```python
class CombinationMode(Enum):
    DUE_DATE_ONLY
    STOCK_ONLY
    AND_STRICT
    PRIORITY_OVERRIDES_STOCK
    STOCK_OVERRIDES_PRIORITY
```

`CompositeConfig.mode` selects how the stock (ConWIP) and urgency
(`UrgencyConfig`, fed by `Order.urgent` from T-0045) criteria combine into a
single release decision.

`UrgencyConfig` (rev 4) is a frozen dataclass with a single field:

```python
@dataclass(frozen=True)
class UrgencyConfig:
    threshold: int = 1  # order is urgent when Order.urgent is not None and >= threshold
```

`Order.urgent` is an `Optional[int]` (None=neutral, 0=not urgent, 1=urgent,
>1=more urgent), treated as a boolean-like flag. The default `threshold = 1`
matches "1: urgent". Delivery-date urgency and other ordering factors are
configured in `PriorityConfig` / handled by the PRIORITISE state (ADR 0011),
not in `UrgencyConfig`.

### 2b. `WipMeasure` enum + `WipState` abstraction

```python
class WipMeasure(Enum):
    RELEASED_ORDERS_IN_PROGRESS
    ACTIVE_ORDER_AGENTS  # needs get_active_order_agents(), T-0046
    OPEN_OPERATIONS
```

A `WipState` abstraction (T-0050) wraps the state model so `ConWipConfig` can
count WIP by the configured measure without the criterion knowing where the
count comes from. `ACTIVE_ORDER_AGENTS` resolves OQ-2 (T-0046).

### 3. Validation contract — once, before `setup()`

`ReleaseConfig.validated(strict_warnings: bool = False) -> ReleaseConfig` runs
every section's `validate(path)` and is called **once**, before the OPA's
`setup()` consumes the config.

- **Unknown top-level dict keys raise an error.** A typo like
  `criterion:` vs `criteron:` must fail loudly at load time, not silently
  fall back to a default.
- **Known-but-ignored params emit a warning** unless `strict_warnings=True`,
  in which case they raise. Example: `ConWipConfig.target_con_wip` set on a
  config whose `criterion.type` is `IMMEDIATE` is ignored by that criterion —
  the warning tells the author their config is partially dead. Warnings are
  collected from all sections and reported together.

### 4. Dict adapter, optional YAML (OQ-3 resolution: JSON/dict first, optional YAML)

`ReleaseConfig` provides a **thin dict adapter** built on stdlib
`dataclasses.fields` introspection — no reflection hacks, no new dependency:

- `ReleaseConfig.from_dict(cls, data: dict) -> ReleaseConfig` — walks the
  dataclass fields, dispatches `criterion` to the registered subclass via
  `CriterionType`, and constructs the frozen config.
- `ReleaseConfig.to_dict() -> dict` — the inverse, for serialising a config
  (e.g. logging the effective config at startup).

YAML support is **optional and conditional**: `from_yaml` / `to_yaml` wrap the
dict adapter with `yaml.safe_load` / `yaml.dump` **only if `pyyaml` is already
installed in the venv** (`try: import yaml`). It is never added as a new
dependency (root `AGENTS.md` guardrail). A scenario that wants YAML installs
`pyyaml` itself; a scenario that does not gets JSON/dict only. This resolves
OQ-3.

### 5. File layout (OQ-4 resolution: single `release_config.py` in `utils/`)

All config types — `ReleaseConfig`, the six section dataclasses (rev 2:
`TriggerConfig`, `CriterionConfig`, `PriorityConfig`, `ExecutionConfig`,
`TerminationConfig`, `InitConfig`), `CriterionConfig` ABC + subclasses,
`@register_criterion`, `CombinationMode`, `WipMeasure`, `ReleaseDecision`,
the dict/YAML adapter, and `validated()` — live in a **single module
`ofact/twin/agent_control_v2/utils/release_config.py`**.

`WipState` is the **exception**: it is a *runtime* WIP-counting strategy (a
working/progress element that reads the state model and the per-agent context
each release cycle), not a static config value object. It therefore lives in
`release_strategies.py`, next to its consumer `ConWIPCapacityControl` (v2
`AGENTS.md`: stateful control classes live as classes whose instances are held
in the agent-context dataclass); a `WipState` instance is held per-agent on the
`OrderPoolContext` as the WIP-accounting field (added in T-0054). The static
`WipMeasure` enum (the config value that *selects* the measure, read by
`ConWipConfig.wip_measure` in T-0051) stays in `release_config.py` so the config
references it locally. This keeps the dependency direction one-way —
`release_strategies` → `release_config` (strategies depend on config, never the
reverse), which a config→strategies import would invert.

Rationale:

- The v2 `AGENTS.md` layer split puts "stateless helpers + per-agent state
  dataclasses" in `utils/`. A frozen config dataclass with pure
  `from_dict`/`to_dict`/`validated` methods is a value object with pure
  methods — a natural `utils/` fit, and it sits next to
  `release_strategies.py` which it configures.
- A dedicated `release/` subpackage would be a **new abstraction layer**,
  which the v2 `AGENTS.md` says requires a proposal + ADR first. One cohesive
  module is the smaller blast radius and matches the v2 guidance to "keep
  things simple (no overhead)" and "make small changes".
- The module is cohesive: everything is about the *shape* of a release
  config. If it grows past a comfortable single file, splitting it is a
  follow-up that can ride on this ADR's rationale, not a new architectural
  decision.

This resolves OQ-4.

### 6. Per-pipeline config

Each OPA instance gets **one `ReleaseConfig`**. Different pipelines in the same
simulation (if a scenario ever runs more than one OPA) carry different configs.
The config is per-agent state held on the agent, not a global — consistent with
the ADR 0008 invariant that per-agent state lives on the agent / in
`OrderPoolContext`, not in behaviours or globals.

## Consequences

### Positive
- One declarative object fully describes a release policy; switching policies
  is a config edit, not a code change (meets challenges 4 and 9 directly).
- Validation once, up front, means the OPA's `setup()` can trust its config —
  no defensive re-checks in the release cycle.
- `@register_criterion` + `CriterionConfig` ABC make new criteria additive:
  subclass + decorate, no edits to the adapter or the OPA.
- `ReleaseDecision.next_review_time` keeps criteria pure and lets the trigger
  schedule itself, decoupling "what to release" from "when to ask again".
- `WipMeasure` + `WipState` make WIP counting pluggable; `ACTIVE_ORDER_AGENTS`
  unblocks once T-0046 lands.
- Optional YAML (no new dependency) gives scenarios a human-editable format
  without forcing `pyyaml` on the framework.

### Negative
- One more dataclass layer between the OPA and its policy; the release cycle
  now reads `config.criterion` etc. instead of direct `OrderPoolContext`
  fields. Indirection is the price of configurability.
- `ConWipConfig.target_con_wip` ignored on a non-ConWIP criterion is a
  *warning*, not an error, by default — a lenient author could miss it.
  `strict_warnings=True` is the escape hatch for CI / strict scenarios.
- The single `release_config.py` will grow as criteria and measures are added
  (T-0050/T-0051); if it exceeds a comfortable size it must be split (follow-up).

### Follow-up
- T-0047 implements `ReleaseConfig` + `TriggerConfig` + `PriorityConfig`
  (rev 2 rename of `SequencingConfig`) + `InitConfig` (rev 2) + the
  `validated()` framework (unknown-key error, ignored-param warning).
- T-0050 implements `WipMeasure` + `WipState` (depends on T-0046 for
  `ACTIVE_ORDER_AGENTS`).
- T-0051 implements `CriterionConfig` ABC + subclasses + `@register_criterion`
  + `CombinationMode` + `ReleaseDecision`.
- T-0048 implements `TerminationConfig` + `ExecutionConfig` (bounds + limits).
- T-0049 implements the dict/YAML adapter + serialisation + integration tests.
- T-0052 wires a validated `ReleaseConfig` into the v2 `SimulationStarter` +
  `main_v2.py` for the t_shirt scenario (creates ADR 0012 for the
  SimulationStarter architecture; ADR 0011 is the release FSM, not the
  starter).
- If `release_config.py` outgrows one file, split into a `release/` subpackage
  — a follow-up that can cite this ADR's rationale, not a new decision.

## Alternatives considered

| Alternative | Description | Rejected because |
|-------------|-------------|------------------|
| Mutable `ReleaseConfig` (non-frozen dataclass) | Allow in-place mutation of the config at runtime (e.g. hot-swap the criterion). | A mutable config breaks the "validate once, trust forever" contract: a mutated field could be invalid and never re-checked. The OPA would need defensive re-validation every cycle, which is exactly the cost this ADR removes. Frozen + `validated()` is simpler and safer. |
| Single config class with all fields flat | One `ReleaseConfig` dataclass with `criterion_type`, `target_con_wip`, `mode`, `urgency_...`, `orders_limit`, ... all as top-level fields. | A flat bag of fields has no place to put criterion-specific params (`target_con_wip` only makes sense for ConWIP). Every criterion pollutes the top level, ignored-param warnings become meaningless, and `@register_criterion` has nothing to dispatch on. The section composition (`criterion: CriterionConfig` ABC) is what makes per-criterion params and the registry possible. |
| External config library (`pydantic` / `dataclasses-json` / `attrs`) | Use a validation/serialisation library for `from_dict`/`validate`. | Adds a new framework dependency for a config object that is well within stdlib `dataclasses` + a thin adapter. Root `AGENTS.md` forbids installing dependencies unprompted; `pydantic` is already an *opt-in* extra for state-model validation, not a core dep. The dict adapter on `dataclasses.fields` is ~30 lines and fully testable. |
| YAML as a hard dependency | Make `pyyaml` a required extra and always parse YAML. | Forces every scenario / consumer of the framework to pull in `pyyaml` even if they only use a Python dict or JSON. The optional-conditional approach gives YAML ergonomics to those who want it at zero cost to those who don't. |
| `release/` subpackage (new layer) | A dedicated subpackage `utils/release/` with one module per concern (`config.py`, `criterion.py`, `wip.py`, `adapter.py`). | v2 `AGENTS.md` requires a proposal + ADR for a new abstraction layer. One cohesive module is the smaller blast radius and matches "keep things simple". Splitting later is a follow-up on this ADR's rationale, not a new decision. |
| Config as a dict / untyped mapping passed straight to `setup()` | Skip the dataclass; pass the raw dict and let the OPA read keys. | Loses type safety, frozen-immutability, `validated()`, and the `CriterionConfig` dispatch. Typos surface only at runtime in the release cycle. The dataclass is what makes "validate once before setup" enforceable. |
| `ReleaseDecision` without `next_review_time` | Return just `quota` + `is_eligible`; let the trigger compute when to next ask. | Couples the trigger to criterion internals (a `PlannedStartDateConfig` knows its next due date; the trigger shouldn't). `next_review_time` is the criterion's opaque answer to "when should I ask again", keeping the trigger generic. |
