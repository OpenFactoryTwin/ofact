# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the pytest module for the ReleaseConfig dict/YAML adapter (T-0049).

Covers the adapter contract of ADR 0010 Decision 4: ``from_dict`` / ``to_dict``
built on ``dataclasses.fields`` introspection, criterion dispatch via the
T-0051 registry, unknown-key rejection, known-but-ignored warnings (non-strict
and strict), and optional ``from_yaml`` / ``to_yaml`` when ``pyyaml`` is
importable.

Usage example:
    # .venv-wsl/bin/python -m pytest
    #     ofact/twin/agent_control_v2/tests/test_release_config_yaml.py -q
"""

import pytest
from datetime import timedelta

from ofact.twin.agent_control_v2.config.release_config import (
    CombinationMode,
    CompositeConfig,
    ConWipConfig,
    ExecutionConfig,
    ImmediateConfig,
    InitConfig,
    PlannedStartDateConfig,
    PriorityConfig,
    ReleaseConfig,
    TerminationConfig,
    TriggerConfig,
    UrgencyConfig,
    WipMeasure,
    _HAS_YAML,
)

# A full, realistic config dict exercising every section and the composite
# criterion with a nested ConWIP + PlannedStartDate sub-criteria and urgency.
_FULL_DATA: dict = {
    "trigger": {"interval": 2.0, "mode": "periodic"},
    "criterion": {
        "type": "COMPOSITE",
        "mode": "AND_STRICT",
        "criteria": [
            {
                "type": "CONWIP",
                "target_con_wip": 5,
                "wip_measure": "ACTIVE_ORDER_AGENTS",
            },
            {"type": "PLANNED_START_DATE"},
        ],
        "max_overload": 3,
        "urgency": {"threshold": 2},
    },
    "priority": {"strategy": "due_date", "descending": False},
    "execution": {"max_simultaneously_released": 4},
    "termination": {"max_simulation_time": 100.0, "max_released_orders": 50},
    "init": {"seed_orders": False, "reconstruct_wip": True},
}


def _full_config() -> ReleaseConfig:
    """The ReleaseConfig equivalent of ``_FULL_DATA`` for round-trip checks."""
    return ReleaseConfig(
        trigger=TriggerConfig(interval=2.0, mode="periodic"),
        criterion=CompositeConfig(
            mode=CombinationMode.AND_STRICT,
            criteria=[
                ConWipConfig(
                    target_con_wip=5, wip_measure=WipMeasure.ACTIVE_ORDER_AGENTS
                ),
                PlannedStartDateConfig(),
            ],
            max_overload=3,
            urgency=UrgencyConfig(threshold=2),
        ),
        priority=PriorityConfig(strategy="due_date", descending=False),
        execution=ExecutionConfig(max_simultaneously_released=4),
        termination=TerminationConfig(
            max_simulation_time=timedelta(seconds=100), max_released_orders=50
        ),
        init=InitConfig(seed_orders=False, reconstruct_wip=True),
    )


# --- Round-trip dict serialization (AC #1, #2, #6) --------------------------


def test_to_dict_returns_all_six_sections():
    d = _full_config().to_dict()
    assert set(d) == {
        "trigger",
        "criterion",
        "priority",
        "execution",
        "termination",
        "init",
    }


def test_round_trip_full_config_is_equal():
    config = _full_config()
    assert ReleaseConfig.from_dict(config.to_dict()) == config


def test_round_trip_preserves_criterion_type_string():
    d = _full_config().to_dict()
    assert d["criterion"]["type"] == "COMPOSITE"


def test_round_trip_preserves_enum_values():
    d = _full_config().to_dict()
    assert d["criterion"]["mode"] == "AND_STRICT"
    assert d["criterion"]["criteria"][0]["wip_measure"] == "ACTIVE_ORDER_AGENTS"


def test_from_dict_coerces_enum_strings_back_to_enums():
    config = ReleaseConfig.from_dict(_FULL_DATA)
    assert config.criterion.mode is CombinationMode.AND_STRICT
    assert config.criterion.criteria[0].wip_measure is WipMeasure.ACTIVE_ORDER_AGENTS


def test_to_dict_round_trips_optional_none_field():
    config = ReleaseConfig.from_dict({"criterion": {"type": "IMMEDIATE"}})
    assert config.termination.max_simulation_time is None
    d = config.to_dict()
    assert d["termination"]["max_simulation_time"] is None
    assert ReleaseConfig.from_dict(d) == config


def test_to_dict_round_trips_optional_urgency_none():
    config = ReleaseConfig.from_dict(
        {
            "criterion": {
                "type": "COMPOSITE",
                "mode": "STOCK_ONLY",
                "criteria": [{"type": "IMMEDIATE"}],
            }
        }
    )
    assert config.criterion.urgency is None
    assert ReleaseConfig.from_dict(config.to_dict()) == config


# --- from_dict defaults and required sections (AC #1) ----------------------


def test_from_dict_defaults_missing_non_criterion_sections():
    config = ReleaseConfig.from_dict({"criterion": {"type": "IMMEDIATE"}})
    assert config.trigger == TriggerConfig()
    assert config.priority == PriorityConfig()
    assert config.execution == ExecutionConfig()
    assert config.termination == TerminationConfig()
    assert config.init == InitConfig()
    assert isinstance(config.criterion, ImmediateConfig)


def test_from_dict_requires_criterion_section():
    with pytest.raises(ValueError, match="criterion.*required"):
        ReleaseConfig.from_dict({})


def test_from_dict_rejects_non_dict_input():
    with pytest.raises(ValueError, match="expected dict"):
        ReleaseConfig.from_dict([{"criterion": {"type": "IMMEDIATE"}}])


# --- Unknown-key errors (AC #3) --------------------------------------------


def test_from_dict_rejects_unknown_top_level_key():
    with pytest.raises(ValueError, match="unknown top-level key"):
        ReleaseConfig.from_dict({"criterion": {"type": "IMMEDIATE"}, "bogus": 1})


def test_from_dict_rejects_unknown_key_inside_simple_section():
    with pytest.raises(ValueError, match="unknown key"):
        ReleaseConfig.from_dict(
            {"criterion": {"type": "IMMEDIATE"}, "trigger": {"inteval": 1.0}}
        )


def test_from_dict_rejects_unknown_key_inside_criterion():
    with pytest.raises(ValueError, match="unknown key 'zzz'"):
        ReleaseConfig.from_dict({"criterion": {"type": "IMMEDIATE", "zzz": 1}})


def test_from_dict_rejects_unknown_criterion_type():
    with pytest.raises(ValueError, match="Unknown criterion type"):
        ReleaseConfig.from_dict({"criterion": {"type": "NOPE"}})


def test_from_dict_rejects_criterion_missing_type_key():
    with pytest.raises(ValueError, match="missing 'type'"):
        ReleaseConfig.from_dict({"criterion": {}})


# --- Known-but-ignored params (AC #4) --------------------------------------


def test_from_dict_warns_on_known_but_ignored_param_non_strict(caplog):
    with caplog.at_level(
        "WARNING", logger="ofact.twin.agent_control_v2.config.release_config"
    ):
        config = ReleaseConfig.from_dict(
            {"criterion": {"type": "IMMEDIATE", "target_con_wip": 5}}
        )
    assert isinstance(config.criterion, ImmediateConfig)
    assert any(
        "target_con_wip" in r.message and "ignored" in r.message for r in caplog.records
    )


def test_from_dict_raises_on_known_but_ignored_param_strict():
    with pytest.raises(ValueError, match="target_con_wip"):
        ReleaseConfig.from_dict(
            {"criterion": {"type": "IMMEDIATE", "target_con_wip": 5}},
            strict_warnings=True,
        )


def test_from_dict_strict_collects_all_ignored_params():
    data = {
        "criterion": {
            "type": "IMMEDIATE",
            "target_con_wip": 5,
            "wip_measure": "OPEN_OPERATIONS",
            "mode": "STOCK_ONLY",
        }
    }
    with pytest.raises(ValueError) as exc_info:
        ReleaseConfig.from_dict(data, strict_warnings=True)
    message = str(exc_info.value)
    assert "target_con_wip" in message
    assert "wip_measure" in message
    assert "mode" in message


# --- Criterion dispatch via the registry (AC #1, T-0051) -------------------


def test_from_dict_dispatches_immediate_type():
    config = ReleaseConfig.from_dict({"criterion": {"type": "IMMEDIATE"}})
    assert isinstance(config.criterion, ImmediateConfig)
    assert config.criterion.type.value == "IMMEDIATE"


def test_from_dict_dispatches_conwip_type():
    config = ReleaseConfig.from_dict(
        {"criterion": {"type": "CONWIP", "target_con_wip": 7}}
    )
    assert isinstance(config.criterion, ConWipConfig)
    assert config.criterion.target_con_wip == 7


def test_from_dict_dispatches_planned_start_date_type():
    config = ReleaseConfig.from_dict({"criterion": {"type": "PLANNED_START_DATE"}})
    assert isinstance(config.criterion, PlannedStartDateConfig)


def test_from_dict_dispatches_composite_type():
    config = ReleaseConfig.from_dict(
        {
            "criterion": {
                "type": "COMPOSITE",
                "mode": "AND_STRICT",
                "criteria": [{"type": "IMMEDIATE"}],
            }
        }
    )
    assert isinstance(config.criterion, CompositeConfig)


def test_from_dict_builds_nested_composite_criteria():
    config = ReleaseConfig.from_dict(_FULL_DATA)
    subs = config.criterion.criteria
    assert len(subs) == 2
    assert isinstance(subs[0], ConWipConfig)
    assert subs[0].wip_measure is WipMeasure.ACTIVE_ORDER_AGENTS
    assert isinstance(subs[1], PlannedStartDateConfig)


def test_from_dict_builds_nested_urgency_config():
    config = ReleaseConfig.from_dict(_FULL_DATA)
    assert config.criterion.urgency == UrgencyConfig(threshold=2)


# --- Introspection: adding a field needs no adapter change (AC #7) ---------


def test_every_section_field_round_trips():
    """If the adapter uses fields(), every current field survives round-trip."""
    config = _full_config()
    rebuilt = ReleaseConfig.from_dict(config.to_dict())
    for section_name in ("trigger", "priority", "execution", "termination", "init"):
        section = getattr(config, section_name)
        rebuilt_section = getattr(rebuilt, section_name)
        assert section == rebuilt_section, section_name


# --- Realistic config scenarios (AC #8) ------------------------------------


def test_scenario_immediate_criterion():
    config = ReleaseConfig.from_dict(
        {
            "criterion": {"type": "IMMEDIATE"},
            "execution": {"max_simultaneously_released": 1},
        }
    )
    assert config.criterion.validate("c") == []
    assert config.execution.max_simultaneously_released == 1


def test_scenario_conwip_criterion():
    config = ReleaseConfig.from_dict(
        {
            "criterion": {
                "type": "CONWIP",
                "target_con_wip": 10,
                "wip_measure": "RELEASED_ORDERS_IN_PROGRESS",
            }
        }
    )
    assert config.criterion.target_con_wip == 10
    assert config.criterion.wip_measure is WipMeasure.RELEASED_ORDERS_IN_PROGRESS


def test_scenario_composite_criterion_with_urgency():
    config = ReleaseConfig.from_dict(_FULL_DATA).validated()
    assert config.criterion.mode is CombinationMode.AND_STRICT
    assert config.criterion.max_overload == 3
    assert config.criterion.urgency.threshold == 2


# --- Optional YAML support (AC #5, AC #10) --------------------------------


def test_yaml_methods_defined_iff_pyyaml_present():
    assert hasattr(ReleaseConfig, "from_yaml") == _HAS_YAML
    assert hasattr(ReleaseConfig, "to_yaml") == _HAS_YAML


def test_from_yaml_wraps_from_dict():
    pytest.importorskip("yaml")
    config = ReleaseConfig.from_yaml(
        "criterion:\n  type: IMMEDIATE\nexecution:\n  max_simultaneously_released: 2\n"
    )
    assert isinstance(config.criterion, ImmediateConfig)
    assert config.execution.max_simultaneously_released == 2


def test_to_yaml_wraps_to_dict_and_round_trips():
    pytest.importorskip("yaml")
    config = _full_config()
    yaml_str = config.to_yaml()
    assert ReleaseConfig.from_yaml(yaml_str) == config


def test_from_yaml_propagates_strict_warnings():
    pytest.importorskip("yaml")
    yaml_str = "criterion:\n  type: IMMEDIATE\n  target_con_wip: 5\n"
    with pytest.raises(ValueError, match="target_con_wip"):
        ReleaseConfig.from_yaml(yaml_str, strict_warnings=True)
