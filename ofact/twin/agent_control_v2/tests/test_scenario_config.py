# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the v2 scenario configuration (ADR 0021, T-0110).

Reading, defaults from the profile, overrides, validation errors with their
YAML path, round trip, and the StateModel references on the ``mini_factory``.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_scenario_config.py
"""

from datetime import datetime, timedelta

import pytest

from ofact.env.simulation.v2.policy import FailurePolicy
from ofact.twin.agent_control_v2.config.agent_config import (
    Anchor,
    OAMode,
    ResponseMode,
)
from ofact.twin.agent_control_v2.config.scenario_config import (
    FailureSettings,
    RoutePlanningSettings,
    ScenarioConfig,
    ScenarioConfigError,
    TimeProviderKind,
    parse_duration,
)

MINIMAL = """
version: 1
scenario:
  name: mini
  state_model: ../state/mini.xlsx
  start: 2025-07-04T07:00:00
  end: {time_limit: 10h}
release:
  criterion: {type: IMMEDIATE}
agents:
  resource_agents:
    - name: printer_agent
      resources: [printer]
"""


def _data(**sections):
    import yaml

    data = yaml.safe_load(MINIMAL)
    data.update(sections)
    return data


def _error(data) -> str:
    with pytest.raises(ScenarioConfigError) as error:
        ScenarioConfig.from_dict(data)
    return str(error.value)


# ---------- reading and defaults ----------


def test_minimal_scenario_is_read():
    config = ScenarioConfig.from_yaml(MINIMAL)
    assert (
        config.scenario.start,
        config.scenario.end.time_limit,
        config.agents.resource_agents[0].resources,
    ) == (datetime(2025, 7, 4, 7), timedelta(hours=10), ("printer",))


def test_scenario_without_start_gets_the_now_default():
    data = _data()
    del data["scenario"]["start"]
    config = ScenarioConfig.from_dict(data)
    assert isinstance(config.scenario.start, datetime)
    assert config.to_dict()["scenario"]["start"] == config.scenario.start.isoformat()


def test_missing_sections_take_the_fast_profile_defaults():
    config = ScenarioConfig.from_yaml(MINIMAL)
    assert (
        config.runtime.time_provider,
        config.system.oa_mode,
        config.order_agent.negotiation.response_mode,
        config.agents.order_pool.name,
    ) == (
        TimeProviderKind.IN_PROCESS,
        OAMode.PER_ORDER,
        ResponseMode.CONFIRMATION,
        "order_pool_agent",
    )


def test_nested_override_keeps_the_other_fields():
    config = ScenarioConfig.from_dict(
        _data(order_agent={"request_timing": {"anchor": "commit"}, "retry_budget": 3})
    )
    timing = config.order_agent.request_timing
    assert (timing.anchor, timing.depth_n, config.order_agent.retry_budget) == (
        Anchor.COMMIT,
        1,
        3,
    )


def test_resource_agent_override_starts_from_the_scenario_defaults():
    data = _data(resource_agent={"reservation_hold_time": "10min"})
    data["agents"]["resource_agents"][0]["config"] = {"proposals_per_request": 2}
    config = ScenarioConfig.from_dict(data)
    own = config.agents.resource_agents[0].config
    assert (own.proposals_per_request, own.reservation_hold_time) == (
        2,
        timedelta(minutes=10),
    )


def test_failure_policy_overrides_are_kept_by_resource_name():
    config = ScenarioConfig.from_dict(
        _data(
            engine={
                "max_delay": "5min",
                "failure_policy_overrides": {"printer": "hold"},
            }
        )
    )
    assert (config.engine.max_delay, config.engine.failure_policy_overrides) == (
        timedelta(minutes=5),
        {"printer": FailurePolicy.HOLD},
    )


@pytest.mark.parametrize(
    "value, seconds",
    [(30, 30), ("250ms", 0.25), ("5min", 300), ("1.5h", 5400), ("2s", 2)],
)
def test_durations(value, seconds):
    assert parse_duration(value) == timedelta(seconds=seconds)


def test_round_trip_gives_an_equal_config():
    data = _data(order_agent={"retry_shift": "30s"}, engine={"max_delay": "2min"})
    data["agents"]["resource_agents"][0]["config"] = {"proposals_per_request": 2}
    config = ScenarioConfig.from_dict(data)
    assert ScenarioConfig.from_yaml(config.to_yaml()) == config


# ---------- validation ----------


def test_unknown_top_level_key_is_rejected():
    assert "unknown top-level key(s) ['agent']" in _error(_data(agent={}))


def test_unknown_key_names_its_path():
    assert "order_agent.request_timing: unknown key(s) ['depth']" in _error(
        _data(order_agent={"request_timing": {"depth": 2}})
    )


def test_wrong_enum_value_lists_the_allowed_values():
    assert "runtime.time_provider: 'tcp' is not one of in_process, rest" in _error(
        _data(runtime={"time_provider": "tcp"})
    )


def test_unsupported_version_is_rejected():
    assert "version: 2 is not supported" in _error(_data(version=2))


def test_wrong_duration_names_its_path():
    assert "scenario.tick" in _error(
        _data(
            scenario={
                "name": "mini",
                "state_model": "x.xlsx",
                "start": "2025-07-04T07:00:00",
                "tick": "fast",
            }
        )
    )


def test_end_needs_a_criterion():
    scenario = _data()["scenario"] | {"end": {"all_orders_finished": False}}
    assert "set time_limit, all_orders_finished or both" in _error(
        _data(scenario=scenario)
    )


def test_end_with_both_criteria_ends_whichever_comes_first():
    scenario = _data()["scenario"] | {
        "end": {"time_limit": "1h", "all_orders_finished": True}
    }
    end = ScenarioConfig.from_dict(_data(scenario=scenario)).scenario.end
    assert end.time_limit == timedelta(hours=1) and end.all_orders_finished


def test_duplicate_agent_names_are_rejected():
    agents = {
        "resource_agents": [
            {"name": "printer_agent", "resources": ["printer"]},
            {"name": "printer_agent", "resources": ["agv"]},
        ]
    }
    assert "duplicate agent name(s) ['printer_agent']" in _error(_data(agents=agents))


def test_rule_of_an_existing_config_is_reported_with_its_section():
    assert "order_agent: retry_budget must be >= 0" in _error(
        _data(order_agent={"retry_budget": -1})
    )


def test_invalid_release_config_is_reported():
    assert _error(_data(release={"criterion": {"type": "NOPE"}})).startswith("release:")


def test_invalid_yaml_text_is_reported():
    with pytest.raises(ScenarioConfigError, match="invalid YAML"):
        ScenarioConfig.from_yaml("scenario: [unclosed")


# ---------- StateModel references ----------


def _named(f):
    for resource in (f.workstation, f.warehouse, f.agv):
        resource.external_identifications = {"static_model": [f"_{resource.name}"]}
    return f


def _config(resource_agents, engine=None):
    return ScenarioConfig.from_dict(
        _data(agents={"resource_agents": resource_agents}, engine=engine or {})
    )


def test_resources_are_resolved_by_static_model_name(mini_factory):
    f = _named(mini_factory)
    config = _config([{"name": "printer_agent", "resources": ["printer"]}])
    resolved = config.resolve(f.state_model)
    assert resolved.resource_agents[0].resources == [f.workstation]


def test_unknown_resource_is_rejected(mini_factory):
    config = _config([{"name": "printer_agent", "resources": ["laser"]}])
    with pytest.raises(ScenarioConfigError, match="unknown resource 'laser'"):
        config.resolve(_named(mini_factory).state_model)


def test_resource_with_two_agents_is_rejected(mini_factory):
    config = _config(
        [
            {"name": "printer_agent", "resources": ["printer"]},
            {"name": "printer_agent_2", "resources": ["printer"]},
        ]
    )
    with pytest.raises(ScenarioConfigError, match="already belongs to"):
        config.resolve(_named(mini_factory).state_model)


def test_process_filter_must_fit_the_resources(mini_factory):
    config = _config(
        [
            {
                "name": "printer_agent",
                "resources": ["printer"],
                "processes": ["transport_p"],
            }
        ]
    )
    with pytest.raises(ScenarioConfigError, match="cannot be performed"):
        config.resolve(_named(mini_factory).state_model)


def test_failure_policy_override_is_resolved_to_the_resource(mini_factory):
    f = _named(mini_factory)
    config = _config(
        [{"name": "printer_agent", "resources": ["printer"]}],
        engine={"failure_policy_overrides": {"printer": "hold"}},
    )
    resolved = config.resolve(f.state_model)
    assert resolved.engine.failure_policy_overrides == {
        f.workstation: FailurePolicy.HOLD
    }


# ---------- scenario starter ----------


def _simulation(f, **sections):
    from ofact.twin.agent_control_v2.simulate import ScenarioSimulation

    data = _data(
        agents={
            "resource_agents": [
                {"name": "printer_agent_t0110", "resources": ["printer"]},
                {"name": "agv_agent_t0110", "resources": ["agv"]},
            ]
        },
        **sections,
    )
    return ScenarioSimulation(ScenarioConfig.from_dict(data), _named(f).state_model)


def test_resource_agents_get_capabilities_from_the_state_model(mini_factory):
    simulation = _simulation(mini_factory).build()
    try:
        capabilities = {
            agent.name: sorted(agent.process_capabilities)
            for agent in simulation.resource_agents
        }
    finally:
        simulation._tear_down()
    assert capabilities == {
        "printer_agent_t0110": ["print_p"],
        "agv_agent_t0110": [
            "drop_off_at_printer_p",
            "pick_up_at_warehouse_p",
            "transport_p",
        ],
    }


def test_engine_policy_and_order_agent_config_reach_the_parts(mini_factory):
    simulation = _simulation(
        mini_factory,
        engine={"max_delay": "2min"},
        order_agent={"retry_budget": 4},
    ).build()
    try:
        policy = simulation.change_handler.engine._policy
        oa_config = simulation.order_agent_factory._config
    finally:
        simulation._tear_down()
    assert (policy.max_delay, oa_config.retry_budget) == (timedelta(minutes=2), 4)


def test_run_stops_at_the_time_limit(mini_factory):
    scenario = _data()["scenario"] | {"end": {"time_limit": "1min"}}
    run = _simulation(mini_factory, scenario=scenario).run()
    assert run.end_tick in (60, -1)  # -1: nothing left to simulate before the limit


def test_v2_starter_path_imports_no_v1_agent_control():
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import ofact.twin.agent_control_v2.simulate\n"
        "import ofact.twin.agent_control_v2.config.scenario_config\n"
        "import ofact.twin.agent_control_v2.agents.order_pool\n"
        "import ofact.twin.agent_control_v2.agents.resource\n"
        "import ofact.twin.change_handler.change_handler_v2\n"
        "v1 = [m for m in sys.modules if m == 'ofact.twin.agent_control'"
        " or m.startswith('ofact.twin.agent_control.')]\n"
        "print(v1)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip().splitlines()[-1] == "[]"


def test_t_shirt_scenario_file_is_valid():
    from pathlib import Path

    path = Path(__file__).parents[4] / (
        "projects/t_shirt/models/agents/t_shirt_v2.yaml"
    )
    if not path.exists():
        pytest.skip("t_shirt project not present")
    config = ScenarioConfig.from_file(path)
    assert (config.scenario.name, len(config.agents.resource_agents)) == ("t_shirt", 15)


def test_agent_with_several_resources_gets_no_warning(mini_factory):
    f = _named(mini_factory)
    config = _config([{"name": "pool_agent", "resources": ["printer", "agv"]}])
    warnings = config.resolve(f.state_model).warnings
    assert not any("resources" in w for w in warnings)  # resource pool (T-0123)


# ---------- agent model reference (ADR 0035, T-0145) ----------


def _mini_split(tmp_path):
    """A split pair: scenario YAML in ``scenarios/`` referencing ``../agents/``."""
    import yaml as _yaml

    base = tmp_path / "models" / "scenarios"  # where the scenario YAML lives
    base.mkdir(parents=True, exist_ok=True)
    agents = {
        "order_pool": {"name": "order_pool_agent"},
        "resource_agents": [{"name": "printer_agent", "resources": ["printer"]}],
    }
    agents_path = tmp_path / "models" / "agents" / "mini_agents_v2.yaml"
    agents_path.parent.mkdir(parents=True, exist_ok=True)
    agents_path.write_text(_yaml.safe_dump(agents, sort_keys=False), encoding="utf-8")
    data = _data()
    # reference form: the agents come from the file — an inline "agents:"
    # section would replace the reference (ADR 0035 §2, explicit)
    del data["agents"]
    data["scenario"]["agent_model"] = "../agents/mini_agents_v2.yaml"
    return data, agents_path, agents, base


def test_reference_form_loads_the_agent_model_file(tmp_path):
    data, agents_path, agents, base = _mini_split(tmp_path)
    config = ScenarioConfig.from_dict(data, base_path=base)
    assert config.agents.resource_agents[0].name == "printer_agent"
    assert config.agent_model_path() is not None
    # Path keep the "../" segments (like state_model_path); resolve for compare
    assert config.agent_model_path().resolve() == agents_path.resolve()
    assert not config.agents_inline


def test_reference_form_equals_the_inline_monolith(tmp_path):
    data, _, agents, base = _mini_split(tmp_path)
    referenced = ScenarioConfig.from_dict(data, base_path=base)
    inline = ScenarioConfig.from_dict(_data(agents=agents))
    assert referenced.agents == inline.agents


def test_reference_form_round_trip_keeps_the_reference(tmp_path):
    import yaml as _yaml

    data, _, _, base = _mini_split(tmp_path)
    config = ScenarioConfig.from_dict(data, base_path=base)
    written = _yaml.safe_load(config.to_yaml())
    assert written["scenario"]["agent_model"] == "../agents/mini_agents_v2.yaml"
    assert "agents" not in written
    assert ScenarioConfig.from_yaml(config.to_yaml(), base_path=base) == config


def test_inline_monolith_round_trip_stays_inline(tmp_path):
    import yaml as _yaml

    # Reference and inline section given: the section wins (explicit replace)
    data, _, _, base = _mini_split(tmp_path)
    data["agents"] = {
        "order_pool": {"name": "order_pool_agent"},
        "resource_agents": [{"name": "printer_agent", "resources": ["printer"]}],
    }
    config = ScenarioConfig.from_dict(data, base_path=base)
    written = _yaml.safe_load(config.to_yaml())
    assert "agents" in written
    assert config.agents_inline


def test_inline_section_replaces_the_reference(tmp_path):
    data, _, _, base = _mini_split(tmp_path)
    data["agents"] = {
        "order_pool": {"name": "order_pool_agent"},
        "resource_agents": [{"name": "other_agent", "resources": ["other"]}],
    }
    config = ScenarioConfig.from_dict(data, base_path=base)
    assert config.agents.resource_agents[0].name == "other_agent"
    assert config.agents_inline


def test_missing_agent_model_file_names_the_file(tmp_path):
    data, _, _, base = _mini_split(tmp_path)
    data["scenario"]["agent_model"] = "../agents/missing_agents_v2.yaml"
    with pytest.raises(ScenarioConfigError) as error:
        ScenarioConfig.from_dict(data, base_path=base)
    assert "agent_model" in str(error.value)
    assert "missing_agents_v2.yaml" in str(error.value)


def test_agent_model_file_round_trip(tmp_path):
    from ofact.twin.agent_control_v2.config.scenario_config import (
        read_agent_model,
        write_agent_model,
    )

    import yaml as _yaml

    source = _data()["agents"]
    data = _yaml.safe_load(_yaml.safe_dump(source, sort_keys=False))
    config = ScenarioConfig.from_dict(_data(agents=data))
    path = write_agent_model(config.agents, tmp_path / "agents" / "mini_agents_v2.yaml")
    reloaded = read_agent_model(path)
    assert reloaded == config.agents


def test_agent_model_reference_may_be_a_version_1_monolith(tmp_path):
    """A scenario may reference a monolith (ADR 0035 §4).

    The loader reads the monolith's inline ``agents:`` section — the same
    agents an inline read would build.
    """
    import yaml as _yaml

    base = tmp_path / "models" / "scenarios"  # where the scenario YAML lives
    base.mkdir(parents=True, exist_ok=True)
    agents_dir = tmp_path / "models" / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    monolith = _data()  # version-1 scenario with its agents inline
    monolith_path = agents_dir / "mini_v2.yaml"
    monolith_path.write_text(
        _yaml.safe_dump(monolith, sort_keys=False), encoding="utf-8"
    )
    data = _data()
    del data["agents"]  # reference form: the agents come from the monolith
    data["scenario"]["agent_model"] = "../agents/mini_v2.yaml"
    config = ScenarioConfig.from_dict(data, base_path=base)
    assert config.agents == ScenarioConfig.from_dict(_data()).agents
    assert not config.agents_inline


def test_agent_model_file_without_an_agent_model_is_refused(tmp_path):
    import yaml as _yaml

    base = tmp_path / "models" / "scenarios"  # where the scenario YAML lives
    base.mkdir(parents=True, exist_ok=True)
    agents_dir = tmp_path / "models" / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    split_scenario = _data()
    del split_scenario["agents"]  # a scenario without any agent model content
    agents_dir.joinpath("mini_v2.yaml").write_text(
        _yaml.safe_dump(split_scenario, sort_keys=False), encoding="utf-8"
    )
    data = _data()
    del data["agents"]
    data["scenario"]["agent_model"] = "../agents/mini_v2.yaml"
    with pytest.raises(ScenarioConfigError) as error:
        ScenarioConfig.from_dict(data, base_path=base)
    assert "inline agents: section" in str(error.value)


def test_from_file_resolves_relative_to_the_scenario_yml(tmp_path):
    """A scenario file in models/scenarios/ reaches ../agents/ (ADR 0035 §1)."""
    import yaml as _yaml

    (tmp_path / "models" / "scenarios").mkdir(parents=True)
    (tmp_path / "models" / "agents").mkdir(parents=True)
    agents = {"resource_agents": [{"name": "printer_agent", "resources": ["printer"]}]}
    (tmp_path / "models" / "agents" / "mini_agents_v2.yaml").write_text(
        _yaml.safe_dump(agents, sort_keys=False), encoding="utf-8"
    )
    data = _data()
    del data["agents"]  # reference form: the agents come from the file
    data["scenario"]["agent_model"] = "../agents/mini_agents_v2.yaml"
    scenario_path = tmp_path / "models" / "scenarios" / "mini.yaml"
    scenario_path.write_text(_yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    config = ScenarioConfig.from_file(scenario_path)
    assert config.agents.resource_agents[0].name == "printer_agent"
    assert not config.agents_inline


# ---------- resource failures (engine.failures, ADR 0036) ----------


def test_failures_are_off_by_default():
    assert ScenarioConfig.from_dict(_data()).failures == FailureSettings()


def test_engine_failures_are_read():
    config = ScenarioConfig.from_dict(
        _data(engine={"max_delay": "5min", "failures": {"enabled": True, "seed": 7}})
    )

    assert config.failures == FailureSettings(enabled=True, seed=7)
    assert config.engine.max_delay == timedelta(minutes=5)


def test_invalid_engine_failures_name_their_yaml_path():
    message = _error(_data(engine={"failures": {"enabled": "yes"}}))

    assert "engine.failures.enabled" in message


def test_unknown_key_in_engine_failures_is_rejected():
    assert "engine.failures" in _error(_data(engine={"failures": {"mtbf": 3}}))


def test_failures_are_not_a_top_level_section():
    assert "failures" in _error(_data(failures={"enabled": True}))


def test_engine_failures_round_trip():
    config = ScenarioConfig.from_dict(
        _data(engine={"failures": {"enabled": True, "seed": 7}})
    )

    assert ScenarioConfig.from_dict(config.to_dict()).failures == config.failures


def test_default_failures_are_not_written():
    assert "failures" not in ScenarioConfig.from_dict(_data()).to_dict()["engine"]


# ---------- VAP selection rule (order_agent, ADR 0037) ----------


def test_vap_selection_defaults_to_the_id_rule_and_one_hour():
    config = ScenarioConfig.from_dict(_data())

    assert config.order_agent.vap_selection_rule.value == "id"
    assert config.order_agent.utilization_horizon == timedelta(hours=1)


def test_vap_selection_rule_and_horizon_are_read():
    config = ScenarioConfig.from_dict(
        _data(
            order_agent={
                "vap_selection_rule": "least_utilized",
                "utilization_horizon": "30min",
            }
        )
    )

    assert config.order_agent.vap_selection_rule.value == "least_utilized"
    assert config.order_agent.utilization_horizon == timedelta(minutes=30)


def test_unknown_vap_selection_rule_names_its_yaml_path():
    message = _error(_data(order_agent={"vap_selection_rule": "fastest"}))

    assert "order_agent.vap_selection_rule" in message


def test_non_positive_utilization_horizon_is_rejected():
    assert "utilization_horizon" in _error(
        _data(order_agent={"utilization_horizon": "0s"})
    )


# ---------- route planning (engine.route_planning, ADR 0062) ----------


def test_route_planning_is_off_by_default():
    assert ScenarioConfig.from_dict(_data()).route_planning == RoutePlanningSettings()


def test_engine_route_planning_is_read():
    config = ScenarioConfig.from_dict(
        _data(engine={"route_planning": {"enabled": True, "horizon": 300}})
    )

    assert config.route_planning == RoutePlanningSettings(enabled=True, horizon=300)


def test_unknown_key_in_engine_route_planning_is_rejected():
    message = _error(_data(engine={"route_planning": {"grid": 2}}))

    assert "engine.route_planning" in message


def test_engine_route_planning_round_trip():
    config = ScenarioConfig.from_dict(
        _data(engine={"route_planning": {"enabled": True}})
    )

    assert ScenarioConfig.from_dict(config.to_dict()).route_planning == (
        config.route_planning
    )


def test_default_route_planning_is_written_switched_off():
    engine = ScenarioConfig.from_dict(_data()).to_dict()["engine"]

    assert engine["route_planning"] == {
        "enabled": False,
        "horizon": 600,
        "station_capacity": 1,
        "queue_depth": 2,
    }


def test_engine_route_planning_station_capacity_is_read():
    config = ScenarioConfig.from_dict(
        _data(engine={"route_planning": {"enabled": True, "station_capacity": 2}})
    )

    assert config.route_planning.station_capacity == 2


def test_engine_route_planning_queue_depth_is_read():
    config = ScenarioConfig.from_dict(
        _data(engine={"route_planning": {"enabled": True, "queue_depth": 3}})
    )

    assert config.route_planning.queue_depth == 3


def test_route_retry_is_read_into_the_engine_policy():
    config = ScenarioConfig.from_dict(_data(engine={"route_retry": "10s"}))

    assert config.engine.route_retry == timedelta(seconds=10)
