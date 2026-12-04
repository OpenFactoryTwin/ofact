# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the frozen OPA release-config value object and its validation framework.

It holds the ``ReleaseConfig`` container (ADR 0010) and the section dataclasses
owned by T-0047: ``TriggerConfig``, ``PriorityConfig`` (the rev-2 rename of
``SequencingConfig``) and ``InitConfig`` (rev 2). ``CriterionConfig`` is the
abstract base for the release criterion (T-0051 fills the ``CriterionType``
enum, the four subclasses ``ImmediateConfig`` / ``PlannedStartDateConfig`` /
``ConWipConfig`` / ``CompositeConfig``, the ``@register_criterion`` registry,
``CombinationMode``, ``UrgencyConfig`` and ``ReleaseDecision``);
``ExecutionConfig`` caps orders released per cycle
(``max_simultaneously_released``); ``TerminationConfig`` sets the OPA stop
bounds (``max_simulation_time`` as a ``timedelta`` of elapsed simulation time,
``max_released_orders``). Each section carries
a ``validate(path) -> list[str]`` returning warning strings for ignored or
inconsistent params; ``ReleaseConfig.validated()`` collects them and, in
strict mode, turns them into errors. Unknown top-level dict keys are rejected
by ``from_dict`` (T-0049, ADR 0010 Decision 4), not by ``validated()``. Per
ADR 0010 Decision 5 all config types live in this single module; only the
runtime ``WipState`` lives in ``release_strategies.py``.

Usage example:
    config = ReleaseConfig(
        trigger=TriggerConfig(),
        criterion=MyCriterion(),        # a CriterionConfig subclass (T-0051)
        priority=PriorityConfig(),
        execution=ExecutionConfig(),
        termination=TerminationConfig(),
        init=InitConfig(),
    ).validated()
"""

import logging
import types
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, is_dataclass
from datetime import timedelta
from enum import Enum
from typing import ClassVar, get_args, get_origin

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Optional YAML support (ADR 0010 Decision 4). pyyaml is never a hard
# dependency; from_yaml / to_yaml are defined on ReleaseConfig only when it is
# importable, so a scenario that does not need YAML gets dict/JSON only.
try:
    import yaml

    _HAS_YAML = True
except ImportError:  # pragma: no cover - exercised only when pyyaml is absent
    _HAS_YAML = False

# Default for TriggerConfig.interval; validate() references it to detect an
# explicitly-set interval that 'event' mode would silently ignore.
_TRIGGER_DEFAULT_INTERVAL = 1.0


class WipMeasure(Enum):
    """Selectable WIP-counting strategy (ADR 0010 Decision 5; static config).

    Read by ``ConWipConfig.wip_measure`` (T-0051). The runtime dispatch is done
    by ``WipState`` in ``release_strategies.py`` -- this enum is the static
    config value, ``WipState`` is the runtime element. ``WipState`` imports this
    enum so the dependency direction stays ``release_strategies -> release_config``.

    Members:
        RELEASED_ORDERS_IN_PROGRESS: orders released but not yet completed
            (the default; preserves existing ``ConWIPCapacityControl`` semantics).
        ACTIVE_ORDER_AGENTS: order agents in an active state, resolved via
            ``OrderPoolContext.get_active_order_agents()`` (T-0046).
        OPEN_OPERATIONS: remaining value-added process executions (still
            ``PLAN``) across all released orders.
    """

    RELEASED_ORDERS_IN_PROGRESS = "RELEASED_ORDERS_IN_PROGRESS"
    ACTIVE_ORDER_AGENTS = "ACTIVE_ORDER_AGENTS"
    OPEN_OPERATIONS = "OPEN_OPERATIONS"


class CriterionType(Enum):
    """Registry key for each ``CriterionConfig`` subclass (ADR 0010 Decision 2).

    The ``@register_criterion`` decorator keys the registry by this enum's
    string ``value``, so ``ReleaseConfig.from_dict`` (T-0049) can dispatch a
    ``criterion.type`` field to the right subclass without an if/elif ladder.
    """

    IMMEDIATE = "IMMEDIATE"
    PLANNED_START_DATE = "PLANNED_START_DATE"
    CONWIP = "CONWIP"
    COMPOSITE = "COMPOSITE"


class CriterionConfig(ABC):
    """Abstract base for a release-criterion config section (ADR 0010 Decision 2).

    Concrete subclasses (``ImmediateConfig``, ``PlannedStartDateConfig``,
    ``ConWipConfig``, ``CompositeConfig``) are registered via
    ``@register_criterion`` keyed by their ``CriterionType`` string value.
    ``type`` is a class-level attribute (``ClassVar``), not an instance field,
    so it is set once per subclass and never varies per instance.
    """

    type: ClassVar[CriterionType]

    @abstractmethod
    def validate(self, path: str) -> list[str]:
        """Return warning strings for ignored/inconsistent params (empty if clean)."""
        ...


@dataclass(frozen=True)
class TriggerConfig:
    """Release-trigger timing (ADR 0011 WAIT state).

    ``mode`` selects the trigger source -- ``"event"`` (no polling: WAIT is woken
    by completion reports, new orders, proposals and the next planned start) or
    ``"periodic"`` (review every ``interval`` ticks while orders wait). ADR 0011
    makes the WAIT state the single swap point. ``"event"`` is the default
    (ADR 0051): periodic with interval 1 wakes the OPA every tick.
    """

    interval: float = _TRIGGER_DEFAULT_INTERVAL
    mode: str = "event"

    def validate(self, path: str) -> list[str]:
        warnings: list[str] = []
        # In 'event' mode the trigger fires on events, so a non-default interval
        # is dead config the author should be told about.
        if self.mode == "event" and self.interval != _TRIGGER_DEFAULT_INTERVAL:
            warnings.append(f"{path}: interval is ignored in 'event' trigger mode")
        return warnings


@dataclass(frozen=True)
class PriorityConfig:
    """Order prioritisation for the PRIORITISE state (ADR 0011).

    Renamed from ``SequencingConfig`` in ADR 0010 revision 2. ``strategy`` names
    the prioritisation strategy (e.g. ``"urgency"`` reading ``Order.urgent``,
    ``"due_date"``, ``"fifo"``); ``descending`` sets the sort direction and is
    ignored by strategies that do not sort (e.g. ``"fifo"``).
    """

    strategy: str = "urgency"
    descending: bool = True

    def validate(self, path: str) -> list[str]:
        warnings: list[str] = []
        if self.strategy == "fifo" and self.descending:
            warnings.append(
                f"{path}: 'descending' is ignored for the 'fifo' priority strategy"
            )
        return warnings


@dataclass(frozen=True)
class InitConfig:
    """Step 0 Initialise fields consumed by ``OrderPoolInitBehaviour`` (ADR 0011).

    ``seed_orders`` seeds the order pool with the currently-known orders;
    ``reconstruct_wip`` reconstructs the WIP count from the state model. Both off
    means Step 0 does nothing, which is almost certainly a misconfiguration.
    """

    seed_orders: bool = True
    reconstruct_wip: bool = True

    def validate(self, path: str) -> list[str]:
        warnings: list[str] = []
        if not self.seed_orders and not self.reconstruct_wip:
            warnings.append(
                f"{path}: no init action (seed_orders and reconstruct_wip both False)"
            )
        return warnings


@dataclass(frozen=True)
class ExecutionConfig:
    """Per-cycle execution limit (ADR 0010; ADR 0011 drain loop).

    ``max_simultaneously_released`` caps how many orders the OPA releases per
    cycle (the bound on ``RELEASE_OR_DEFER`` → ``NEXT_CANDIDATE`` in ADR 0011).
    Default 1 preserves the as-is one-release-per-cycle behaviour; a higher
    value lets one trigger impulse release several orders until the WIP cap is
    reached (funnel principle, input follows output).

    ``max_await_ticks`` bounds how many ticks ``AWAIT_PROPOSAL`` waits for the
    Order Agent's answer after DISPATCH before the order is deferred (the
    negotiation answers asynchronously, so the release FSM must give the
    cyclic evaluator time to resolve the proposal).
    """

    max_simultaneously_released: int = 1
    max_await_ticks: int = 3

    def validate(self, path: str) -> list[str]:
        warnings: list[str] = []
        if self.max_simultaneously_released <= 0:
            warnings.append(
                f"{path}: max_simultaneously_released must be positive "
                f"(got {self.max_simultaneously_released})"
            )
        if self.max_await_ticks < 0:
            warnings.append(
                f"{path}: max_await_ticks must not be negative "
                f"(got {self.max_await_ticks})"
            )
        return warnings


@dataclass(frozen=True)
class TerminationConfig:
    """Termination bounds — when the OPA stops releasing orders entirely (ADR 0010).

    Consumed by the release FSM's terminal transition (ADR 0011 ``WAIT`` →
    ``FINAL`` when a bound is hit). ``max_simulation_time`` is the ceiling on
    elapsed simulation time as a ``timedelta`` since ``simulation_start``
    (serialised as whole seconds in dicts/YAML); ``max_released_orders`` is the
    total released-order count ceiling. ``None`` means no limit on that axis.
    Both bounds are checked after each release cycle, inclusively (``>=``);
    hitting either ends the release loop.
    """

    max_simulation_time: timedelta | None = None
    max_released_orders: int | None = None

    def validate(self, path: str) -> list[str]:
        warnings: list[str] = []
        if (
            self.max_simulation_time is not None
            and self.max_simulation_time <= timedelta(0)
        ):
            warnings.append(
                f"{path}: max_simulation_time must be positive "
                f"(got {self.max_simulation_time})"
            )
        if self.max_released_orders is not None and self.max_released_orders <= 0:
            warnings.append(
                f"{path}: max_released_orders must be positive "
                f"(got {self.max_released_orders})"
            )
        return warnings


@dataclass(frozen=True)
class ReleaseConfig:
    """Frozen single source of truth for one OPA pipeline's release policy (ADR 0010).

    Composed of six frozen section dataclasses (rev 2 adds ``InitConfig`` and
    renames ``SequencingConfig`` to ``PriorityConfig``). Call ``validated()``
    exactly once before ``OrderPoolAgent.setup()`` consumes the config; it runs
    every section's ``validate(path)``, collects warnings, logs them (non-strict)
    or raises (strict). Unknown top-level dict keys are rejected by ``from_dict``
    (T-0049), not here -- ``validated()`` does per-section semantic validation.
    """

    trigger: TriggerConfig
    criterion: CriterionConfig
    priority: PriorityConfig
    execution: ExecutionConfig
    termination: TerminationConfig
    init: InitConfig

    def validated(self, strict_warnings: bool = False) -> "ReleaseConfig":
        """Run per-section validation; return this config or raise in strict mode.

        Args:
            strict_warnings: If True, any collected warning raises ``ValueError``
                instead of being logged.

        Returns:
            This ``ReleaseConfig`` (now validated).

        Raises:
            ValueError: In strict mode, when one or more sections emit warnings.
        """
        sections = (
            ("trigger", self.trigger),
            ("criterion", self.criterion),
            ("priority", self.priority),
            ("execution", self.execution),
            ("termination", self.termination),
            ("init", self.init),
        )
        warnings: list[str] = []
        for name, section in sections:
            warnings.extend(section.validate(f"ReleaseConfig.{name}"))
        if warnings:
            message = "\n".join(warnings)
            if strict_warnings:
                raise ValueError(
                    f"ReleaseConfig validation failed (strict):\n{message}"
                )
            logger.warning("ReleaseConfig validation warnings:\n%s", message)
        return self

    @classmethod
    def from_dict(cls, data: dict, strict_warnings: bool = False) -> "ReleaseConfig":
        """Build a ``ReleaseConfig`` from a plain dict (ADR 0010 Decision 4).

        Walks the dataclass fields via ``dataclasses.fields``: each top-level
        key names a section; missing non-criterion sections fall back to the
        section's defaults. The ``criterion`` section is polymorphic -- its
        ``type`` key dispatches to the registered ``CriterionConfig`` subclass
        via ``get_criterion_config`` (T-0051 registry), not an if/elif ladder.
        Adding a field to a section needs no adapter change (AC #7).

        Args:
            data: Plain dict with the six section keys (only ``criterion`` is
                required; the rest default).
            strict_warnings: When True, known-but-ignored params raise instead
                of being logged (AC #4).

        Returns:
            A constructed ``ReleaseConfig`` (not yet ``validated()``).

        Raises:
            ValueError: On an unknown top-level key (AC #3), a missing
                ``criterion`` section, an unknown criterion-type string, an
                unknown key inside a section, or -- in strict mode -- any
                known-but-ignored param.
        """
        if not isinstance(data, dict):
            raise ValueError(
                f"ReleaseConfig.from_dict: expected dict, got {type(data).__name__}"
            )
        field_map = {f.name: f for f in fields(cls)}
        for key in data:
            if key not in field_map:
                raise ValueError(f"ReleaseConfig: unknown top-level key {key!r}")
        kwargs: dict = {}
        warnings: list[str] = []
        for fname, finfo in field_map.items():
            if fname not in data:
                if fname == "criterion":
                    raise ValueError("ReleaseConfig: 'criterion' section is required")
                kwargs[fname] = finfo.type()
            elif fname == "criterion":
                kwargs[fname] = _build_criterion(
                    data[fname], f"ReleaseConfig.{fname}", strict_warnings, warnings
                )
            else:
                kwargs[fname] = _build_section(
                    finfo.type,
                    data[fname],
                    f"ReleaseConfig.{fname}",
                    strict_warnings,
                    warnings,
                )
        if warnings:
            message = "\n".join(warnings)
            if strict_warnings:
                raise ValueError(
                    f"ReleaseConfig.from_dict warnings (strict):\n{message}"
                )
            logger.warning("ReleaseConfig.from_dict warnings:\n%s", message)
        return cls(**kwargs)

    def to_dict(self) -> dict:
        """Serialise this ``ReleaseConfig`` to a plain dict (ADR 0010 Decision 4).

        The inverse of ``from_dict``: each section becomes a dict via
        ``dataclasses.fields``; enums serialise to their ``.value``; the
        ``criterion`` section carries its ``type`` so ``from_dict`` can
        dispatch it back. ``from_dict(config.to_dict()) == config`` (AC #6).
        """
        result: dict = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, CriterionConfig):
                result[f.name] = _criterion_to_dict(value)
            else:
                result[f.name] = _section_to_dict(value)
        return result

    if _HAS_YAML:

        @classmethod
        def from_yaml(
            cls, yaml_str: str, strict_warnings: bool = False
        ) -> "ReleaseConfig":
            """Parse a YAML string into a ``ReleaseConfig`` (thin ``from_dict`` wrapper).

            Defined only when ``pyyaml`` is importable (ADR 0010 Decision 4);
            never adds ``pyyaml`` as a dependency.
            """
            return cls.from_dict(
                yaml.safe_load(yaml_str), strict_warnings=strict_warnings
            )

        def to_yaml(self) -> str:
            """Serialise this ``ReleaseConfig`` to a YAML string (thin ``to_dict`` wrapper).

            Defined only when ``pyyaml`` is importable (ADR 0010 Decision 4);
            ``sort_keys=False`` keeps the section field order for readability.
            """
            return yaml.safe_dump(self.to_dict(), sort_keys=False)


class CombinationMode(Enum):
    """How stock (ConWIP) and urgency criteria combine in a ``CompositeConfig``.

    ADR 0010 Decision 2a. ``DUE_DATE_ONLY`` / ``STOCK_ONLY`` ignore the other
    side; ``AND_STRICT`` requires both; ``PRIORITY_OVERRIDES_STOCK`` /
    ``STOCK_OVERRIDES_PRIORITY`` let one side bypass the other.
    """

    DUE_DATE_ONLY = "DUE_DATE_ONLY"
    STOCK_ONLY = "STOCK_ONLY"
    AND_STRICT = "AND_STRICT"
    PRIORITY_OVERRIDES_STOCK = "PRIORITY_OVERRIDES_STOCK"
    STOCK_OVERRIDES_PRIORITY = "STOCK_OVERRIDES_PRIORITY"


@dataclass(frozen=True)
class UrgencyConfig:
    """Urgency-based selection config reading ``Order.urgent`` (T-0045, ADR 0010 rev 4).

    ``Order.urgent`` is an ``Optional[int]`` (None=neutral, 0=not urgent, 1=urgent,
    >1=more urgent), treated as a boolean-like flag. ``threshold`` defines the
    cutoff: an order counts as urgent when ``Order.urgent`` is not ``None`` and
    ``>= threshold`` (default 1 matches "1: urgent"). Delivery-date urgency and
    other ordering factors live in ``PriorityConfig`` / the PRIORITISE state
    (ADR 0011), not here.
    """

    threshold: int = 1


# Registry keyed by CriterionType string value (ADR 0010 Decision 2). Populated by
# @register_criterion; read by ReleaseConfig.from_dict (T-0049) to dispatch a
# criterion.type field to the right subclass without an if/elif ladder.
_CRITERION_REGISTRY: dict[str, type[CriterionConfig]] = {}


def register_criterion(cls: type[CriterionConfig]) -> type[CriterionConfig]:
    """Register a ``CriterionConfig`` subclass keyed by its ``CriterionType`` value.

    Applied as a decorator on each subclass (after ``@dataclass``). The class's
    ``type`` ClassVar must be set; the registry key is ``cls.type.value``.
    """

    _CRITERION_REGISTRY[cls.type.value] = cls
    return cls


def get_criterion_config(type_str: str) -> type[CriterionConfig]:
    """Look up a registered ``CriterionConfig`` subclass by type string.

    Raises:
        KeyError: When ``type_str`` is not a registered criterion type.
    """

    try:
        return _CRITERION_REGISTRY[type_str]
    except KeyError:
        registered = ", ".join(sorted(_CRITERION_REGISTRY)) or "(none)"
        raise KeyError(
            f"Unknown criterion type {type_str!r}; registered: {registered}"
        ) from None


@register_criterion
@dataclass(frozen=True)
class ImmediateConfig(CriterionConfig):
    """Release as soon as an order enters the pool (ADR 0010 Decision 2).

    The criterion is always eligible; no extra fields. ``next_review_time`` is
    ``None`` (always re-check).
    """

    type: ClassVar[CriterionType] = CriterionType.IMMEDIATE

    def validate(self, path: str) -> list[str]:
        return []


@register_criterion
@dataclass(frozen=True)
class PlannedStartDateConfig(CriterionConfig):
    """Release when the order's planned start date is reached (ADR 0010 Decision 2).

    The planned start date is read from the order at evaluation time (T-0055);
    this config carries no extra fields. ``next_review_time`` is ``None`` (always
    re-check).
    """

    type: ClassVar[CriterionType] = CriterionType.PLANNED_START_DATE

    def validate(self, path: str) -> list[str]:
        return []


@register_criterion
@dataclass(frozen=True)
class ConWipConfig(CriterionConfig):
    """ConWIP gate: release when current WIP is below ``target_con_wip`` (ADR 0010).

    ``wip_measure`` selects how WIP is counted (``WipMeasure`` enum, T-0050); the
    runtime ``WipState`` (``release_strategies.py``) does the actual counting.
    When at capacity (current WIP >= ``target_con_wip``) the release is deferred
    and ``next_review_time`` is set to a future timestamp (challenge 2), evaluated
    in T-0055's GATE_WIP state.
    """

    type: ClassVar[CriterionType] = CriterionType.CONWIP

    target_con_wip: int
    wip_measure: WipMeasure = WipMeasure.RELEASED_ORDERS_IN_PROGRESS

    def validate(self, path: str) -> list[str]:
        warnings: list[str] = []
        if self.target_con_wip < 0:
            warnings.append(f"{path}: target_con_wip is negative")
        if self.target_con_wip == 0:
            warnings.append(f"{path}: target_con_wip is 0; no releases will be allowed")
        return warnings


@register_criterion
@dataclass(frozen=True)
class CompositeConfig(CriterionConfig):
    """Combine stock (ConWIP) and urgency criteria per ``CombinationMode`` (ADR 0010).

    ``criteria`` holds the sub-criteria (e.g. a ``ConWipConfig`` for stock and a
    ``PlannedStartDateConfig`` for due date); ``mode`` selects how they combine;
    ``max_overload`` allows releasing orders beyond the stock gate in
    priority-override modes; ``urgency`` configures urgency-based selection
    (``Order.urgent``, T-0045) and is ``None`` when urgency is not part of the
    composite.
    """

    type: ClassVar[CriterionType] = CriterionType.COMPOSITE

    mode: CombinationMode
    criteria: list[CriterionConfig]
    max_overload: int = 0
    urgency: UrgencyConfig | None = None

    def validate(self, path: str) -> list[str]:
        warnings: list[str] = []
        if not self.criteria:
            warnings.append(f"{path}: no sub-criteria")
        for i, sub in enumerate(self.criteria):
            warnings.extend(sub.validate(f"{path}.criteria[{i}]"))
        if self.max_overload < 0:
            warnings.append(f"{path}: max_overload is negative")
        if self.urgency is not None and self.mode in (
            CombinationMode.DUE_DATE_ONLY,
            CombinationMode.STOCK_ONLY,
        ):
            warnings.append(
                f"{path}: urgency is ignored in {self.mode.name} combination mode"
            )
        return warnings


@dataclass(frozen=True)
class ReleaseDecision:
    """Outcome of evaluating a release criterion (ADR 0010 Decision 2).

    Decouples "what to release" (criterion) from "when to ask again" (trigger).
    ``next_review_time`` lets a criterion say "do not ask me again until *t*"
    without the trigger knowing why (challenge 2). It is ``None`` for criteria
    that always re-check (``ImmediateConfig``, ``PlannedStartDateConfig``) and a
    future timestamp for ``ConWipConfig`` at capacity. The trigger reads it to
    schedule the next cycle; the criterion stays pure.
    """

    quota: int
    is_eligible: bool
    next_review_time: float | None
    reason: str

    @property
    def release_allowed(self) -> bool:
        return self.is_eligible and self.quota > 0


# --- Dict adapter helpers (T-0049, ADR 0010 Decision 4) ---------------------
# Module-level (not methods) so they can reference get_criterion_config and the
# criterion subclasses, which are defined above. from_dict / to_dict on
# ReleaseConfig resolve these names at call time, so the forward reference in
# the class body is safe.


def _known_criterion_keys() -> set[str]:
    """Union of every registered criterion subclass's field names, plus ``type``.

    Used by ``_build_criterion`` to tell a known-but-ignored param (a field of
    some other registered subclass, e.g. ``target_con_wip`` under an
    ``ImmediateConfig``) from a genuinely unknown key (a typo).
    """
    keys: set[str] = {"type"}
    for cls in _CRITERION_REGISTRY.values():
        keys.update(f.name for f in fields(cls))
    return keys


def _coerce(field_type, value, path: str, strict: bool, warnings: list[str]):
    """Convert a raw dict value to the type declared on a dataclass field.

    Handles the three non-primitive shapes that appear in the config
    dataclasses: enum fields (``WipMeasure``, ``CombinationMode``), optional
    dataclass fields (``UrgencyConfig | None``), and the polymorphic
    ``list[CriterionConfig]`` on ``CompositeConfig``. Primitive fields pass
    through unchanged. Dispatch is driven by the declared ``field_type`` via
    ``typing.get_origin`` / ``get_args``, so adding a field of a known shape
    needs no change here (AC #7).
    """
    origin = get_origin(field_type)
    # Plain enum field (e.g. WipMeasure, CombinationMode).
    if isinstance(field_type, type) and issubclass(field_type, Enum):
        return field_type(value)
    # Optional / union field (e.g. UrgencyConfig | None, float | None).
    if origin is types.UnionType:
        if value is None:
            return None
        non_none = [a for a in get_args(field_type) if a is not type(None)]
        if len(non_none) == 1:
            inner = non_none[0]
            if isinstance(inner, type) and issubclass(inner, Enum):
                return inner(value)
            if isinstance(inner, type) and is_dataclass(inner):
                return _build_section(inner, value, path, strict, warnings)
            if inner is timedelta:
                # Serialised as whole seconds (ADR 0010 Decision 4; user
                # decision 2026-10-24): 100 -> timedelta(seconds=100).
                return (
                    value if isinstance(value, timedelta) else timedelta(seconds=value)
                )
        return value
    # list[CriterionConfig] -- recurse into each element via the registry.
    if origin is list:
        elem_type = get_args(field_type)[0]
        if isinstance(elem_type, type) and issubclass(elem_type, CriterionConfig):
            return [
                _build_criterion(v, f"{path}[{i}]", strict, warnings)
                for i, v in enumerate(value)
            ]
    return value


def _build_section(section_cls, data, path: str, strict: bool, warnings: list[str]):
    """Build a non-polymorphic section dataclass (or ``UrgencyConfig``) from a dict.

    Unknown keys raise (a typo); missing keys use the section's defaults.
    """
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected dict, got {type(data).__name__}")
    field_names = {f.name for f in fields(section_cls)}
    for key in data:
        if key not in field_names:
            raise ValueError(f"{path}: unknown key {key!r}")
    kwargs: dict = {}
    for f in fields(section_cls):
        if f.name in data:
            kwargs[f.name] = _coerce(
                f.type, data[f.name], f"{path}.{f.name}", strict, warnings
            )
    return section_cls(**kwargs)


def _build_criterion(
    data: dict, path: str, strict: bool, warnings: list[str]
) -> CriterionConfig:
    """Build a ``CriterionConfig`` subclass from a dict via the registry.

    Reads the ``type`` key, dispatches to the registered subclass with
    ``get_criterion_config``, and builds it from the matching field keys. A
    key that belongs to another registered subclass (known-but-ignored) appends
    a warning (or raises in strict mode via ``from_dict``); a genuinely unknown
    key raises.
    """
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected dict, got {type(data).__name__}")
    if "type" not in data:
        raise ValueError(f"{path}: missing 'type' key")
    try:
        cls = get_criterion_config(data["type"])
    except KeyError as exc:
        raise ValueError(f"{path}: {exc}") from None
    field_names = {f.name for f in fields(cls)}
    known = _known_criterion_keys()
    for key in data:
        if key == "type":
            continue
        if key not in field_names:
            if key in known:
                warnings.append(
                    f"{path}: key {key!r} is ignored (not a field of {cls.__name__})"
                )
            else:
                raise ValueError(f"{path}: unknown key {key!r}")
    kwargs: dict = {}
    for f in fields(cls):
        if f.name in data:
            kwargs[f.name] = _coerce(
                f.type, data[f.name], f"{path}.{f.name}", strict, warnings
            )
    return cls(**kwargs)


def _to_serializable(value):
    """Convert a config value to a JSON/YAML-safe primitive or dict."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, timedelta):
        # Inverse of the ``timedelta`` coercion: whole seconds as a number.
        return value.total_seconds()
    if isinstance(value, CriterionConfig):
        return _criterion_to_dict(value)
    if is_dataclass(value):
        return _section_to_dict(value)
    if isinstance(value, list):
        return [_to_serializable(v) for v in value]
    return value


def _section_to_dict(instance) -> dict:
    """Serialise a non-polymorphic section dataclass to a dict via ``fields``."""
    return {
        f.name: _to_serializable(getattr(instance, f.name)) for f in fields(instance)
    }


def _criterion_to_dict(criterion: CriterionConfig) -> dict:
    """Serialise a criterion to a dict, prepending its ``type`` for round-trip dispatch."""
    result: dict = {"type": criterion.type.value}
    result.update(_section_to_dict(criterion))
    return result
