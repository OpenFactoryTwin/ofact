# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the pytest module for the CriterionConfig registry (T-0051).

Usage example:
    # .venv-wsl/bin/python -m pytest
    #     ofact/twin/agent_control_v2/tests/test_release_criterion.py -q
"""

import datetime as _dt
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from ofact.twin.agent_control_v2.config.release_config import (
    CombinationMode,
    CompositeConfig,
    ConWipConfig,
    CriterionConfig,
    CriterionType,
    ExecutionConfig,
    ImmediateConfig,
    InitConfig,
    PlannedStartDateConfig,
    PriorityConfig,
    ReleaseConfig,
    ReleaseDecision,
    TerminationConfig,
    TriggerConfig,
    UrgencyConfig,
    WipMeasure,
    get_criterion_config,
)
from ofact.twin.agent_control_v2.states.release import (
    due_date_ok,
    next_planned_start_tick,
    ticks_of,
)


def test_criterion_type_enum_has_four_values():
    assert {c.name for c in CriterionType} == {
        "IMMEDIATE",
        "PLANNED_START_DATE",
        "CONWIP",
        "COMPOSITE",
    }


def test_immediate_config_construction_and_defaults():
    cfg = ImmediateConfig()
    assert isinstance(cfg, CriterionConfig)
    assert cfg.type is CriterionType.IMMEDIATE
    assert cfg.validate("ReleaseConfig.criterion") == []


def test_planned_start_date_config_construction_and_clean_validate():
    cfg = PlannedStartDateConfig()
    assert cfg.type is CriterionType.PLANNED_START_DATE
    assert cfg.validate("ReleaseConfig.criterion") == []


def test_conwip_config_construction_and_default_measure():
    cfg = ConWipConfig(target_con_wip=5)
    assert cfg.target_con_wip == 5
    assert cfg.wip_measure is WipMeasure.RELEASED_ORDERS_IN_PROGRESS
    assert cfg.type is CriterionType.CONWIP


def test_conwip_config_accepts_custom_wip_measure():
    cfg = ConWipConfig(target_con_wip=3, wip_measure=WipMeasure.ACTIVE_ORDER_AGENTS)
    assert cfg.wip_measure is WipMeasure.ACTIVE_ORDER_AGENTS


def test_conwip_config_validate_negative_target_warns():
    warnings = ConWipConfig(target_con_wip=-1).validate("ReleaseConfig.criterion")
    assert any("negative" in w for w in warnings)


def test_conwip_config_validate_zero_target_warns():
    warnings = ConWipConfig(target_con_wip=0).validate("ReleaseConfig.criterion")
    assert any("0; no releases" in w for w in warnings)


def test_conwip_config_validate_positive_target_is_clean():
    assert ConWipConfig(target_con_wip=5).validate("ReleaseConfig.criterion") == []


def test_combination_mode_enum_has_five_values():
    assert {m.name for m in CombinationMode} == {
        "DUE_DATE_ONLY",
        "STOCK_ONLY",
        "AND_STRICT",
        "PRIORITY_OVERRIDES_STOCK",
        "STOCK_OVERRIDES_PRIORITY",
    }


def test_urgency_config_default_threshold():
    assert UrgencyConfig().threshold == 1


def test_composite_config_constructible_with_each_mode():
    stock = ConWipConfig(target_con_wip=4)
    for mode in CombinationMode:
        cfg = CompositeConfig(mode=mode, criteria=[stock])
        assert cfg.mode is mode
        assert cfg.criteria == [stock]
        assert cfg.max_overload == 0
        assert cfg.urgency is None


def test_composite_config_custom_overload_and_urgency():
    cfg = CompositeConfig(
        mode=CombinationMode.AND_STRICT,
        criteria=[ConWipConfig(target_con_wip=4)],
        max_overload=2,
        urgency=UrgencyConfig(threshold=2),
    )
    assert cfg.max_overload == 2
    assert cfg.urgency is not None
    assert cfg.urgency.threshold == 2


def test_composite_config_validate_delegates_to_sub_criteria():
    cfg = CompositeConfig(
        mode=CombinationMode.AND_STRICT,
        criteria=[ConWipConfig(target_con_wip=-1)],
    )
    warnings = cfg.validate("ReleaseConfig.criterion")
    assert any("criteria[0]" in w and "negative" in w for w in warnings)


def test_composite_config_validate_warns_on_empty_criteria():
    cfg = CompositeConfig(mode=CombinationMode.AND_STRICT, criteria=[])
    warnings = cfg.validate("ReleaseConfig.criterion")
    assert any("no sub-criteria" in w for w in warnings)


def test_composite_config_validate_warns_negative_max_overload():
    cfg = CompositeConfig(
        mode=CombinationMode.AND_STRICT,
        criteria=[ConWipConfig(target_con_wip=4)],
        max_overload=-1,
    )
    warnings = cfg.validate("ReleaseConfig.criterion")
    assert any("max_overload is negative" in w for w in warnings)


def test_composite_config_validate_warns_urgency_ignored_in_due_date_only():
    cfg = CompositeConfig(
        mode=CombinationMode.DUE_DATE_ONLY,
        criteria=[ConWipConfig(target_con_wip=4)],
        urgency=UrgencyConfig(),
    )
    warnings = cfg.validate("ReleaseConfig.criterion")
    assert any("urgency is ignored" in w and "DUE_DATE_ONLY" in w for w in warnings)


def test_composite_config_validate_clean_when_urgency_used_in_and_strict():
    cfg = CompositeConfig(
        mode=CombinationMode.AND_STRICT,
        criteria=[ConWipConfig(target_con_wip=4)],
        urgency=UrgencyConfig(),
    )
    assert cfg.validate("ReleaseConfig.criterion") == []


def test_release_decision_allowed_when_eligible_and_quota_positive():
    decision = ReleaseDecision(
        quota=1, is_eligible=True, next_review_time=None, reason="below capacity"
    )
    assert decision.release_allowed is True


def test_release_decision_blocked_when_quota_zero():
    decision = ReleaseDecision(
        quota=0, is_eligible=True, next_review_time=None, reason="no quota"
    )
    assert decision.release_allowed is False


def test_release_decision_blocked_when_not_eligible():
    decision = ReleaseDecision(
        quota=1, is_eligible=False, next_review_time=None, reason="not eligible"
    )
    assert decision.release_allowed is False


def test_release_decision_immediate_scenario_carries_none_next_review_time():
    # ImmediateConfig / PlannedStartDateConfig always re-check (AC #10).
    decision = ReleaseDecision(
        quota=1, is_eligible=True, next_review_time=None, reason="immediate"
    )
    assert decision.next_review_time is None


def test_release_decision_conwip_at_capacity_defers_review():
    # ConWipConfig at capacity defers re-check: the FSM (T-0055 GATE_WIP) sets
    # next_review_time to a future timestamp (AC #10).
    decision = ReleaseDecision(
        quota=0, is_eligible=False, next_review_time=1000.0, reason="at capacity"
    )
    assert decision.next_review_time is not None
    assert decision.release_allowed is False


def test_register_criterion_registers_all_four_subclasses():
    assert get_criterion_config("IMMEDIATE") is ImmediateConfig
    assert get_criterion_config("PLANNED_START_DATE") is PlannedStartDateConfig
    assert get_criterion_config("CONWIP") is ConWipConfig
    assert get_criterion_config("COMPOSITE") is CompositeConfig


def test_get_criterion_config_raises_key_error_for_unknown_type():
    with pytest.raises(KeyError) as exc_info:
        get_criterion_config("NOPE")
    assert "NOPE" in str(exc_info.value)


def test_criterion_subclass_is_frozen():
    cfg = ConWipConfig(target_con_wip=5)
    with pytest.raises(FrozenInstanceError):
        cfg.target_con_wip = 10  # type: ignore[misc]


def test_release_decision_is_frozen():
    decision = ReleaseDecision(
        quota=1, is_eligible=True, next_review_time=None, reason="ok"
    )
    with pytest.raises(FrozenInstanceError):
        decision.quota = 0  # type: ignore[misc]


def test_full_release_config_uses_registered_criterion():
    config = ReleaseConfig(
        trigger=TriggerConfig(),
        criterion=ConWipConfig(target_con_wip=5),
        priority=PriorityConfig(),
        execution=ExecutionConfig(),
        termination=TerminationConfig(),
        init=InitConfig(),
    ).validated()
    assert config.criterion.target_con_wip == 5


# ---------- E-023 F12 (T-0206): the planned start of a real StateModel is a date ----------

_START = _dt.datetime(2025, 7, 4, 7)
_PROVIDER = SimpleNamespace(
    simulation_start=_START, tick_duration=_dt.timedelta(seconds=1)
)


def _planned(minutes: int) -> SimpleNamespace:
    return SimpleNamespace(
        release_date_planned=_START + _dt.timedelta(minutes=minutes),
        release_date_actual=None,
    )


def test_planned_start_as_date_is_compared_in_ticks():
    to_tick = ticks_of(_PROVIDER)
    order = _planned(10)
    assert not due_date_ok(PlannedStartDateConfig(), order, 599, to_tick=to_tick)
    assert due_date_ok(PlannedStartDateConfig(), order, 600, to_tick=to_tick)


def test_wake_up_tick_of_a_planned_start_date():
    context = SimpleNamespace(order_queue=[_planned(10), _planned(5)])
    wake = next_planned_start_tick(
        PlannedStartDateConfig(), context, 0, to_tick=ticks_of(_PROVIDER)
    )
    assert wake == 300


def test_v2_run_with_planned_start_dates_releases_on_time():
    """A real StateModel run with PLANNED_START_DATE ends and releases no Order early."""
    import dataclasses
    import random
    import threading
    from pathlib import Path

    from ofact.planning_services.model_generation.persistence import (
        deserialize_state_model,
    )
    from ofact.twin.agent_control_v2.config.default_scenario import (
        derive_scenario_config,
    )
    from ofact.twin.agent_control_v2.config.scenario_config import ScenarioEnd
    from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
    from ofact.twin.repository_services.deserialization.order_types import OrderType

    factory = (
        Path(__file__).resolve().parents[4]
        / "projects/t_shirt/models/state/t_shirt_factory_depth_of_value_creation.xlsx"
    )
    random.seed(42)
    state_model = deserialize_state_model(
        factory,
        persistence_format="xlsx",
        state_model_generation_settings={
            "customer_generation_from_excel": True,
            "customer_amount": 5,
            "order_amount": 3,
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
        deserialization_required=True,
    )
    orders = sorted(state_model.get_orders(), key=lambda o: o.identification)
    for index, order in enumerate(orders):
        order.order_date = _START
        order.release_date_planned = _START + _dt.timedelta(minutes=20 * index)
        order.delivery_date_planned = _START + _dt.timedelta(hours=2)
    config = derive_scenario_config(state_model, "planned", "factory.xlsx")
    config = dataclasses.replace(
        config,
        scenario=dataclasses.replace(
            config.scenario,
            start=_START,
            end=ScenarioEnd(time_limit=_dt.timedelta(hours=2)),
        ),
        release=dataclasses.replace(config.release, criterion=PlannedStartDateConfig()),
    )
    run = threading.Thread(
        target=ScenarioSimulation(config, state_model).run, daemon=True
    )
    run.start()
    run.join(timeout=120)
    assert not run.is_alive(), "the run hangs"
    assert all(
        order.release_date_actual is not None
        and order.release_date_actual >= order.release_date_planned
        for order in orders
    )
