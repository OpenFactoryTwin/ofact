# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the v2 scenario configuration read from one YAML file (ADR 0021).

``ScenarioConfig`` reuses the existing configs as sections (``ReleaseConfig``,
``AgentSystemConfig``, ``OrderAgentConfig``, ``ResourceAgentConfig``,
``ExecutionPolicy``) and adds the scenario frame, the runtime and the agent
model. ``from_dict`` checks everything that needs no StateModel;
``resolve(state_model)`` checks the resource and process references.

Example:
    config = ScenarioConfig.from_file("t_shirt_v2.yaml")
    resolved = config.resolve(state_model)
    for agent in resolved.resource_agents:
        print(agent.name, [r.name for r in agent.resources])
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

import dataclasses
import re
import typing
from dataclasses import dataclass, field, fields, is_dataclass, replace
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Optional

# Imports Part 2: PIP Imports
try:  # optional like in ReleaseConfig (ADR 0010): only the YAML helpers need it
    import yaml
except ImportError:  # pragma: no cover - depends on the environment
    yaml = None

# Imports Part 3: Project Imports
from ofact.env.simulation.v2.policy import ExecutionPolicy, FailurePolicy
from ofact.twin.agent_control_v2.config.agent_config import (
    AgentSystemConfig,
    OrderAgentConfig,
    ResourceAgentConfig,
    fast_profile,
    market_profile,
)
from ofact.twin.agent_control_v2.config.release_config import ReleaseConfig

SCHEMA_VERSION = 1
PROFILES = {"fast": fast_profile, "market": market_profile}
_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ms|s|min|h)\s*$")
_UNITS = {"ms": 0.001, "s": 1.0, "min": 60.0, "h": 3600.0}
_AGENT_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


class ScenarioConfigError(ValueError):
    """Invalid scenario configuration; the message names the YAML path."""


# ---------- value formats (ADR 0021 section 4) ----------


def parse_duration(value: Any, path: str = "duration") -> timedelta:
    """Parse a duration: a number of seconds or ``<number><unit>`` (ms, s, min, h).

    Raises:
        ScenarioConfigError: unknown format or negative value.
    """
    if isinstance(value, timedelta):
        seconds = value.total_seconds()
    elif isinstance(value, bool):
        raise ScenarioConfigError(f"{path}: expected a duration, got {value!r}")
    elif isinstance(value, (int, float)):
        seconds = float(value)
    elif isinstance(value, str) and (match := _DURATION.match(value)):
        seconds = float(match.group(1)) * _UNITS[match.group(2)]
    else:
        raise ScenarioConfigError(
            f"{path}: expected a duration like 30s, 5min, 1.5h, got {value!r}"
        )
    if seconds < 0:
        raise ScenarioConfigError(f"{path}: duration must be >= 0, got {value!r}")
    return timedelta(seconds=seconds)


def format_duration(value: timedelta) -> str:
    """Write a duration in the largest unit that keeps it a whole number."""
    seconds = value.total_seconds()
    for unit in ("h", "min", "s"):
        amount = seconds / _UNITS[unit]
        if amount == int(amount) and amount != 0:
            return f"{int(amount)}{unit}"
    return f"{round(seconds * 1000)}ms" if seconds else "0s"


def _coerce(field_type: Any, value: Any, path: str) -> Any:
    """Convert a plain YAML value to ``field_type`` (enums, durations, nested dataclasses)."""
    origin = typing.get_origin(field_type)
    args = typing.get_args(field_type)
    if origin is typing.Union:  # Optional[X]
        if value is None and type(None) in args:
            return None
        inner = [a for a in args if a is not type(None)]
        return _coerce(inner[0], value, path)
    if field_type is timedelta:
        return parse_duration(value, path)
    if field_type is datetime:
        if isinstance(value, datetime):
            return value
        try:
            return datetime.fromisoformat(str(value))
        except ValueError as error:
            raise ScenarioConfigError(f"{path}: {error}") from None
    if isinstance(field_type, type) and issubclass(field_type, Enum):
        try:
            return field_type(value)
        except ValueError:
            allowed = ", ".join(str(m.value) for m in field_type)
            raise ScenarioConfigError(
                f"{path}: {value!r} is not one of {allowed}"
            ) from None
    if isinstance(field_type, type) and is_dataclass(field_type):
        return _build(field_type, value, path)
    if origin in (tuple, list):
        if not isinstance(value, (list, tuple)):
            raise ScenarioConfigError(f"{path}: expected a list, got {value!r}")
        item_type = args[0] if args else Any
        items = [_coerce(item_type, v, f"{path}[{i}]") for i, v in enumerate(value)]
        return tuple(items) if origin is tuple else items
    if origin in (dict, typing.Mapping) or field_type in (dict,):
        if not isinstance(value, dict):
            raise ScenarioConfigError(f"{path}: expected a mapping, got {value!r}")
        key_type, value_type = args if args else (Any, Any)
        return {
            _coerce(key_type, k, f"{path}.{k}"): _coerce(value_type, v, f"{path}.{k}")
            for k, v in value.items()
        }
    if field_type is Any:
        return value
    if field_type is bool and not isinstance(value, bool):
        raise ScenarioConfigError(f"{path}: expected true/false, got {value!r}")
    if field_type in (int, float, str):
        if (
            field_type is float
            and isinstance(value, int)
            and not isinstance(value, bool)
        ):
            return float(value)
        if (
            not isinstance(value, field_type)
            or isinstance(value, bool)
            and (field_type is not bool)
        ):
            raise ScenarioConfigError(
                f"{path}: expected {field_type.__name__}, got {value!r}"
            )
    return value


def _hints(cls: type) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def _build(cls: type, data: Any, path: str, base: Any = None) -> Any:
    """Build dataclass ``cls`` from ``data``; fields missing in ``data`` keep ``base`` / defaults.

    Raises:
        ScenarioConfigError: not a mapping, unknown key, wrong value, or the
            dataclass rejects the values.
    """
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ScenarioConfigError(f"{path}: expected a mapping, got {data!r}")
    hints = _hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ScenarioConfigError(f"{path}: unknown key(s) {unknown}")
    values = {}
    for name, value in data.items():
        field_type = hints[name]
        nested_base = getattr(base, name, None) if base is not None else None
        if (
            isinstance(field_type, type)
            and is_dataclass(field_type)
            and nested_base is not None
        ):
            values[name] = _build(field_type, value, f"{path}.{name}", nested_base)
        else:
            values[name] = _coerce(field_type, value, f"{path}.{name}")
    try:
        return replace(base, **values) if base is not None else cls(**values)
    except (TypeError, ValueError) as error:
        raise ScenarioConfigError(f"{path}: {error}") from None


def _to_plain(value: Any) -> Any:
    """Inverse of the coercion: dataclasses, enums, durations and times to YAML values."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, timedelta):
        return format_duration(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    if isinstance(value, dict):
        return {_to_plain(k): _to_plain(v) for k, v in value.items()}
    return value


# ---------- new sections ----------


@dataclass(frozen=True, slots=True)
class ScenarioEnd:
    """When the simulation ends: after a time limit, once the clock has nothing left,
    or — both set — whichever comes first (ADR 0054)."""

    time_limit: Optional[timedelta] = None
    all_orders_finished: bool = False

    def __post_init__(self) -> None:
        if self.time_limit is None and not self.all_orders_finished:
            raise ValueError("set time_limit, all_orders_finished or both")


@dataclass(frozen=True, slots=True)
class ScenarioFrame:
    """Name, base model files (relative to the YAML), start, end and tick resolution.

    ADR 0035: ``state_model`` and ``agent_model`` reference the two base
    models. ``agent_model`` is optional so version-1 monoliths (inline
    ``agents:`` section) keep loading (they simply carry the agent model
    inside); when set, the file resolves relative to the scenario YAML,
    exactly like ``state_model``.

    ``start`` is optional: a YAML without ``start`` anchors the run at
    ``datetime.now()`` — a StateModel whose Orders carry no date (neither
    ``order_date`` nor ``release_date_planned``) has no natural anchor, and
    agent control treats undated Orders as releasable immediately.
    """

    name: str
    state_model: str
    start: datetime = field(default_factory=datetime.now)
    agent_model: Optional[str] = None
    # Availability Plan file, relative to the YAML like state_model (ADR 0053)
    availability_plan: Optional[str] = None
    end: ScenarioEnd = field(
        default_factory=lambda: ScenarioEnd(all_orders_finished=True)
    )
    tick: timedelta = timedelta(seconds=1)

    def __post_init__(self) -> None:
        if self.tick <= timedelta(0):
            raise ValueError(f"tick must be positive, got {self.tick}")


class TimeProviderKind(str, Enum):
    """Time master of the run (ADR 0019)."""

    IN_PROCESS = "in_process"
    REST = "rest"


class TransportKind(str, Enum):
    """Message transport of the run (ADR 0019)."""

    IN_PROCESS = "in_process"
    XMPP = "xmpp"


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Time provider and message transport."""

    time_provider: TimeProviderKind = TimeProviderKind.IN_PROCESS
    transport: TransportKind = TransportKind.IN_PROCESS


@dataclass(frozen=True, slots=True)
class FailureSettings:
    """Resource failures in the v2 simulation (``engine.failures``, ADR 0036)."""

    enabled: bool = False
    seed: int = 0


@dataclass(frozen=True, slots=True)
class RoutePlanningSettings:
    """Routes of active moving resources (``engine.route_planning``, ADR 0062).

    Off by default: the search costs runtime. ``horizon`` is the longest route in
    seconds, waiting included. ``station_capacity`` is the number of counted active
    moving resources inside a stationary resource at the same time; the others wait
    in front of it (ADR 0063); ``queue_depth`` is the number of slot rows of the
    waiting area in front of an entry.
    """

    enabled: bool = False
    horizon: int = 600
    station_capacity: int = 1
    queue_depth: int = 2


@dataclass(frozen=True, slots=True)
class OrderPoolSpec:
    """The order pool agent (exactly one per scenario)."""

    name: str = "order_pool_agent"


@dataclass(frozen=True, slots=True)
class ResourceAgentSpec:
    """One ResourceAgent: its resources (static model names), optional process filter and overrides."""

    name: str
    resources: tuple[str, ...]
    processes: Optional[tuple[str, ...]] = None
    config: Optional[ResourceAgentConfig] = None


@dataclass(frozen=True, slots=True)
class AgentModel:
    """Agents of the scenario; OrderAgents are created by the order pool agent."""

    order_pool: OrderPoolSpec = field(default_factory=OrderPoolSpec)
    resource_agents: tuple[ResourceAgentSpec, ...] = ()


# ---------- resolved model (after the StateModel is loaded) ----------


@dataclass(frozen=True)
class ResolvedResourceAgent:
    """A ResourceAgent with its StateModel resources and processes."""

    name: str
    resources: list
    processes: list
    config: ResourceAgentConfig


@dataclass(frozen=True)
class ResolvedScenario:
    """Everything the starter needs, references resolved against the StateModel."""

    resource_agents: list[ResolvedResourceAgent]
    engine: ExecutionPolicy
    warnings: list[str]


# ---------- scenario ----------


@dataclass(frozen=True)
class ScenarioConfig:
    """A v2 simulation scenario (ADR 0021)."""

    scenario: ScenarioFrame
    release: ReleaseConfig
    version: int = SCHEMA_VERSION
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    profile: str = "fast"
    system: AgentSystemConfig = field(default_factory=AgentSystemConfig)
    order_agent: OrderAgentConfig = field(default_factory=OrderAgentConfig)
    resource_agent: ResourceAgentConfig = field(default_factory=ResourceAgentConfig)
    engine: ExecutionPolicy = field(default_factory=ExecutionPolicy)
    agents: AgentModel = field(default_factory=AgentModel)
    base_path: Optional[Path] = None  # directory of the YAML file (not serialised)
    # written as engine.failures in the YAML (the engine reads the failures)
    failures: FailureSettings = field(default_factory=FailureSettings)
    # written as engine.route_planning in the YAML (ADR 0062)
    route_planning: RoutePlanningSettings = field(default_factory=RoutePlanningSettings)
    # True when "agents" came from an inline section (monolith or explicit
    # replacement); False when they were loaded from the referenced agent
    # model file (ADR 0035) — to_dict keeps the file the single source then.
    agents_inline: bool = True

    # ---------- reading ----------

    @classmethod
    def from_dict(
        cls, data: dict, base_path: Optional[Path] = None
    ) -> "ScenarioConfig":
        """Build and check a scenario from plain data (ADR 0021 rules 1-3).

        Args:
            data: the parsed YAML.
            base_path: directory relative paths refer to.

        Raises:
            ScenarioConfigError: the data violates the schema.
        """
        if not isinstance(data, dict):
            raise ScenarioConfigError(f"scenario: expected a mapping, got {data!r}")
        allowed = {f.name for f in fields(cls)} - {
            "base_path",
            "failures",
            "route_planning",
        }
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ScenarioConfigError(f"unknown top-level key(s) {unknown}")
        version = data.get("version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            raise ScenarioConfigError(
                f"version: {version!r} is not supported (expected {SCHEMA_VERSION})"
            )
        for required in ("scenario", "release"):
            if required not in data:
                raise ScenarioConfigError(f"{required}: section is required")
        profile = data.get("profile", "fast")
        if profile not in PROFILES:
            raise ScenarioConfigError(
                f"profile: {profile!r} is not one of {sorted(PROFILES)}"
            )
        system, order_agent, resource_agent = PROFILES[profile]()
        resource_agent = _build(
            ResourceAgentConfig,
            data.get("resource_agent"),
            "resource_agent",
            resource_agent,
        )
        config = cls(
            version=version,
            scenario=_build(ScenarioFrame, data["scenario"], "scenario"),
            runtime=_build(RuntimeConfig, data.get("runtime"), "runtime"),
            profile=profile,
            system=_build(AgentSystemConfig, data.get("system"), "system", system),
            release=_release(data["release"]),
            order_agent=_build(
                OrderAgentConfig, data.get("order_agent"), "order_agent", order_agent
            ),
            resource_agent=resource_agent,
            engine=_engine(data.get("engine")),
            agents=_agents(data.get("agents"), resource_agent),
            base_path=base_path,
            failures=_failures(data.get("engine")),
            route_planning=_route_planning(data.get("engine")),
        )
        if config.scenario.agent_model is not None and data.get("agents") is None:
            # ADR 0035 reference form: the agent model comes from the (already
            # validated) referenced file; an inline "agents:" section (also
            # given) replaces it entirely — explicit, no silent partial merge.
            config = config.with_agent_model_from_file()
        return config

    @classmethod
    def from_yaml(cls, text: str, base_path: Optional[Path] = None) -> "ScenarioConfig":
        """Parse YAML text (see ``from_dict``)."""
        _require_yaml()
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise ScenarioConfigError(f"invalid YAML: {error}") from None
        return cls.from_dict(data, base_path=base_path)

    @classmethod
    def from_file(cls, path: str | Path) -> "ScenarioConfig":
        """Read a scenario YAML file; relative paths refer to its directory."""
        path = Path(path)
        return cls.from_yaml(path.read_text(encoding="utf-8"), base_path=path.parent)

    # ---------- writing ----------

    def to_dict(self) -> dict:
        """Plain data that ``from_dict`` reads back to an equal config.

        ADR 0035: when the scenario references an agent model
        (``scenario.agent_model`` set) and the agents came from that file,
        the inline ``agents`` section is omitted — the reference stays the
        single source. When the agents were inline (monolith or explicit
        replacement), they are written as today.
        """
        result = {
            "version": self.version,
            "scenario": _to_plain(self.scenario),
            "runtime": _to_plain(self.runtime),
            "profile": self.profile,
            "system": _to_plain(self.system),
            "release": self.release.to_dict(),
            "order_agent": _to_plain(self.order_agent),
            "resource_agent": _to_plain(self.resource_agent),
            "engine": _to_plain(self.engine),
        }
        if self.failures != FailureSettings():
            result["engine"]["failures"] = _to_plain(self.failures)
        # always written: the frontend shows its switch for every scenario (T-0342)
        result["engine"]["route_planning"] = _to_plain(self.route_planning)
        if self.scenario.availability_plan is None:
            # scenarios without a plan keep their former form (ADR 0053)
            result["scenario"].pop("availability_plan")
        if self.agents_inline or self.scenario.agent_model is None:
            result["agents"] = _agents_to_plain(self.agents, self.resource_agent)
        return result

    def to_yaml(self) -> str:
        """YAML text of ``to_dict`` (section order kept)."""
        _require_yaml()
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    # ---------- StateModel references (ADR 0021 rules 4-5; ADR 0035) ----------

    def state_model_path(self) -> Path:
        """Path of the StateModel file (relative to the YAML file)."""
        path = Path(self.scenario.state_model)
        if not path.is_absolute() and self.base_path is not None:
            path = self.base_path / path
        return path

    def availability_plan_path(self) -> Optional[Path]:
        """Path of the Availability Plan file, or None without a plan (ADR 0053).

        Relative paths resolve against the YAML file's directory, exactly
        like ``state_model``.
        """
        if self.scenario.availability_plan is None:
            return None
        path = Path(self.scenario.availability_plan)
        if not path.is_absolute() and self.base_path is not None:
            path = self.base_path / path
        return path

    def agent_model_path(self) -> Optional[Path]:
        """Path of the agent model file, or None when the agents are inline.

        Relative paths resolve against the YAML file's directory, exactly
        like ``state_model`` (ADR 0035 §1).
        """
        if self.scenario.agent_model is None:
            return None
        path = Path(self.scenario.agent_model)
        if not path.is_absolute() and self.base_path is not None:
            path = self.base_path / path
        return path

    def with_agent_model_from_file(self) -> "ScenarioConfig":
        """Load the referenced agent model (ADR 0035 reference form).

        Returns:
            A copy whose ``agents`` come from the file that
            ``scenario.agent_model`` points to.

        Raises:
            ScenarioConfigError: the referenced file is missing (the message
                names the file, like a missing StateModel).
        """
        path = self.agent_model_path()
        if path is None or not path.is_file():
            raise ScenarioConfigError(
                f"scenario.agent_model: file not found: "
                f"{self.scenario.agent_model!r} (looked at {path})"
            )
        agents = read_agent_model(path)
        return dataclasses.replace(self, agents=agents, agents_inline=False)

    def resolve(self, state_model: Any) -> ResolvedScenario:
        """Resolve resource and process names against the StateModel.

        Raises:
            ScenarioConfigError: unknown resource or process, a resource with
                two ResourceAgents, or a process none of the agent's resources
                can perform.
        """
        resources = _index(state_model.get_all_resources(), "resource")
        processes = _index(state_model.get_all_processes(), "process")
        owner: dict[str, str] = {}
        resolved = []
        for index, spec in enumerate(self.agents.resource_agents):
            path = f"agents.resource_agents[{index}]"
            agent_resources = []
            for name in spec.resources:
                if name not in resources:
                    raise ScenarioConfigError(
                        f"{path}.resources: unknown resource {name!r}"
                    )
                if name in owner:
                    raise ScenarioConfigError(
                        f"{path}.resources: {name!r} already belongs to {owner[name]!r}"
                    )
                owner[name] = spec.name
                agent_resources.append(resources[name])
            agent_processes = list(processes.values())
            if spec.processes is not None:
                agent_processes = []
                for name in spec.processes:
                    process = processes.get(name)
                    if process is None:
                        raise ScenarioConfigError(
                            f"{path}.processes: unknown process {name!r}"
                        )
                    if not _performable(process, agent_resources):
                        raise ScenarioConfigError(
                            f"{path}.processes: {name!r} cannot be performed by "
                            f"{list(spec.resources)}"
                        )
                    agent_processes.append(process)
            resolved.append(
                ResolvedResourceAgent(
                    name=spec.name,
                    resources=agent_resources,
                    processes=agent_processes,
                    config=spec.config or self.resource_agent,
                )
            )
        overrides = {}
        for name, policy in self.engine.failure_policy_overrides.items():
            if name not in resources:
                raise ScenarioConfigError(
                    f"engine.failure_policy_overrides: unknown resource {name!r}"
                )
            overrides[resources[name]] = policy
        engine = dataclasses.replace(self.engine, failure_policy_overrides=overrides)
        warnings = _uncovered_value_added_processes(state_model, resolved)
        return ResolvedScenario(resolved, engine, warnings)


# ---------- section helpers ----------


def _require_yaml() -> None:
    if yaml is None:
        raise ImportError("reading / writing scenario YAML needs the 'pyyaml' package")


def _release(data: Any) -> ReleaseConfig:
    try:
        return ReleaseConfig.from_dict(data).validated()
    except ValueError as error:
        raise ScenarioConfigError(f"release: {error}") from None


def _engine(data: Any) -> ExecutionPolicy:
    """Engine policy; failure policy overrides stay keyed by resource name until ``resolve``."""
    data = dict(data or {})
    data.pop("failures", None)  # read by _failures
    data.pop("route_planning", None)  # read by _route_planning
    overrides = data.pop("failure_policy_overrides", {}) or {}
    policy = _build(ExecutionPolicy, data, "engine")
    if not isinstance(overrides, dict):
        raise ScenarioConfigError(
            f"engine.failure_policy_overrides: expected a mapping, got {overrides!r}"
        )
    return dataclasses.replace(
        policy,
        failure_policy_overrides={
            str(name): _coerce(
                FailurePolicy, value, f"engine.failure_policy_overrides.{name}"
            )
            for name, value in overrides.items()
        },
    )


def _failures(engine_data: Any) -> FailureSettings:
    """Resource failure settings from ``engine.failures`` (ADR 0036); default off."""
    if not isinstance(engine_data, dict):
        return FailureSettings()
    return _build(FailureSettings, engine_data.get("failures"), "engine.failures")


def _route_planning(engine_data: Any) -> RoutePlanningSettings:
    """Route planning settings from ``engine.route_planning`` (ADR 0062); default off."""
    if not isinstance(engine_data, dict):
        return RoutePlanningSettings()
    return _build(
        RoutePlanningSettings,
        engine_data.get("route_planning"),
        "engine.route_planning",
    )


def _agents(data: Any, resource_agent: ResourceAgentConfig) -> AgentModel:
    data = dict(data or {})
    unknown = sorted(set(data) - {"order_pool", "resource_agents"})
    if unknown:
        raise ScenarioConfigError(f"agents: unknown key(s) {unknown}")
    order_pool = _build(OrderPoolSpec, data.get("order_pool"), "agents.order_pool")
    specs = []
    raw_agents = data.get("resource_agents") or []
    if not isinstance(raw_agents, list):
        raise ScenarioConfigError("agents.resource_agents: expected a list")
    for index, raw in enumerate(raw_agents):
        path = f"agents.resource_agents[{index}]"
        raw = dict(raw or {})
        overrides = raw.pop("config", None)
        spec = _build(ResourceAgentSpec, raw, path)
        if not spec.resources:
            raise ScenarioConfigError(f"{path}.resources: at least one resource")
        if overrides is not None:
            spec = replace(
                spec,
                config=_build(
                    ResourceAgentConfig, overrides, f"{path}.config", resource_agent
                ),
            )
        specs.append(spec)
    names = [order_pool.name] + [spec.name for spec in specs]
    for name in names:
        if not _AGENT_NAME.match(name):
            raise ScenarioConfigError(f"agents: {name!r} is not a valid agent name")
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ScenarioConfigError(f"agents: duplicate agent name(s) {duplicates}")
    return AgentModel(order_pool=order_pool, resource_agents=tuple(specs))


def _agents_to_plain(agents: AgentModel, resource_agent: ResourceAgentConfig) -> dict:
    resource_agents = []
    for spec in agents.resource_agents:
        entry = {"name": spec.name, "resources": list(spec.resources)}
        if spec.processes is not None:
            entry["processes"] = list(spec.processes)
        if spec.config is not None:
            base, own = _to_plain(resource_agent), _to_plain(spec.config)
            entry["config"] = {k: v for k, v in own.items() if base.get(k) != v}
        resource_agents.append(entry)
    return {
        "order_pool": _to_plain(agents.order_pool),
        "resource_agents": resource_agents,
    }


def _static_model_name(obj: Any) -> Optional[str]:
    names = (getattr(obj, "external_identifications", None) or {}).get("static_model")
    return str(names[0]) if names else None


def _index(objects: Any, kind: str) -> dict[str, Any]:
    """Static model name -> object (objects without one are skipped)."""
    index = {}
    for obj in objects:
        name = _static_model_name(obj)
        if name is not None:
            index[name] = obj
            index.setdefault(name.lstrip("_"), obj)  # "_screen_printer_ws" -> both
    return index


def _performable(process: Any, resources: list) -> bool:
    return any(
        process.check_ability_to_perform_process_as_main_resource(resource)
        for resource in resources
    )


def _uncovered_value_added_processes(
    state_model: Any, agents: list[ResolvedResourceAgent]
) -> list[str]:
    """Warning texts for value added processes no ResourceAgent can perform."""
    warnings = []
    for process in state_model.get_value_added_processes():
        if not any(
            process in agent.processes and _performable(process, agent.resources)
            for agent in agents
        ):
            warnings.append(
                f"value added process {process.name!r} cannot be performed by any "
                "ResourceAgent; orders needing it will fail"
            )
    return warnings


# ---------- agent model file I/O (ADR 0035 §1) ----------


def read_agent_model(path: str | Path) -> AgentModel:
    """Read an agent model file (the former inline ``agents:`` section).

    The file holds exactly the mapping the ``agents`` section of a version-1
    monolith holds (``order_pool`` + ``resource_agents``); validation (ADR
    0021 §5.3) stays active. A version-1 monolith works too: the loader
    reads its inline ``agents:`` section (ADR 0035 §4 — the old
    ``models/agents/*_v2.yaml`` files are agent models OR monoliths, and a
    scenario may reference either).

    Args:
        path: Path of the agent model YAML.

    Returns:
        The parsed :class:`AgentModel`.

    Raises:
        ScenarioConfigError: the file is missing, invalid YAML, holds no
            agent model (neither ``order_pool`` / ``resource_agents`` nor
            an inline ``agents:`` section), or fails the agent model
            validation.
    """
    path = Path(path)
    if not path.is_file():
        raise ScenarioConfigError(f"agent model: file not found: {path}")
    _require_yaml()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ScenarioConfigError(f"agent model: invalid YAML: {error}") from None
    if not isinstance(data, dict):
        raise ScenarioConfigError(f"agent model: expected a mapping, got {data!r}")
    if not ({"order_pool", "resource_agents"} & set(data)):
        # version-1 monolith referenced as the agent model (ADR 0035 §4)
        if not isinstance(data.get("agents"), dict):
            raise ScenarioConfigError(
                "agent model: expected order_pool + resource_agents or a "
                "version-1 scenario with an inline agents: section, "
                f"got the keys {sorted(data)}"
            )
        data = data["agents"]
    resource_agent = ResourceAgentConfig()
    return _agents(data, resource_agent)


def write_agent_model(agents: AgentModel, path: str | Path) -> Path:
    """Write an agent model file (read back by :func:`read_agent_model`).

    Args:
        agents: The agent model.
        path: Target YAML file.

    Returns:
        The written path.
    """
    _require_yaml()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _agents_to_plain(agents, ResourceAgentConfig())
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path
