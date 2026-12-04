# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the pytest module for ReleaseConfig validation (T-0047).

Usage example:
    # .venv-wsl/bin/python -m pytest
    #     ofact/twin/agent_control_v2/tests/test_release_config.py -q
"""

from dataclasses import FrozenInstanceError
from datetime import timedelta

import pytest

from ofact.twin.agent_control_v2.config.release_config import (
    CriterionConfig,
    ExecutionConfig,
    InitConfig,
    PriorityConfig,
    ReleaseConfig,
    TerminationConfig,
    TriggerConfig,
)


class _StubCriterion(CriterionConfig):
    def validate(self, path: str) -> list[str]:
        return []


def _config(**overrides) -> ReleaseConfig:
    """Build a ReleaseConfig with clean defaults; ``overrides`` replaces a section."""
    defaults: dict = dict(
        trigger=TriggerConfig(),
        criterion=_StubCriterion(),
        priority=PriorityConfig(),
        execution=ExecutionConfig(),
        termination=TerminationConfig(),
        init=InitConfig(),
    )
    defaults.update(overrides)
    return ReleaseConfig(**defaults)


def test_construction_with_all_sections():
    config = _config()
    assert isinstance(config, ReleaseConfig)
    assert isinstance(config.trigger, TriggerConfig)
    assert isinstance(config.criterion, CriterionConfig)
    assert isinstance(config.priority, PriorityConfig)
    assert isinstance(config.execution, ExecutionConfig)
    assert isinstance(config.termination, TerminationConfig)
    assert isinstance(config.init, InitConfig)


def test_validated_clean_config_returns_config():
    config = _config()
    result = config.validated()
    assert result is config


def test_validated_with_warnings_non_strict_returns():
    config = _config(priority=PriorityConfig(strategy="fifo", descending=True))
    result = config.validated(strict_warnings=False)
    assert isinstance(result, ReleaseConfig)


def test_validated_with_warnings_strict_raises():
    config = _config(priority=PriorityConfig(strategy="fifo", descending=True))
    with pytest.raises(ValueError):
        config.validated(strict_warnings=True)


def test_frozen_immutability_raises_frozen_instance_error():
    config = _config()
    with pytest.raises(FrozenInstanceError):
        config.priority = PriorityConfig()


def test_per_section_validate_returns_warnings():
    warnings = PriorityConfig(strategy="fifo", descending=True).validate(
        "ReleaseConfig.priority"
    )
    assert len(warnings) == 1
    assert "ReleaseConfig.priority" in warnings[0]
    assert "ignored" in warnings[0]


def test_default_values():
    trigger = TriggerConfig()
    assert trigger.interval == 1.0
    assert trigger.mode == "event"
    priority = PriorityConfig()
    assert priority.strategy == "urgency"
    assert priority.descending is True
    init = InitConfig()
    assert init.seed_orders is True
    assert init.reconstruct_wip is True
    assert isinstance(ExecutionConfig(), ExecutionConfig)
    assert isinstance(TerminationConfig(), TerminationConfig)


# --- T-0048: TerminationConfig + ExecutionConfig fields + validation ---


def test_termination_config_defaults_no_limits():
    term = TerminationConfig()
    assert term.max_simulation_time is None
    assert term.max_released_orders is None


def test_execution_config_default_one():
    exec_cfg = ExecutionConfig()
    assert exec_cfg.max_simultaneously_released == 1


def test_termination_config_validate_clean_returns_empty():
    assert TerminationConfig().validate("ReleaseConfig.termination") == []
    assert (
        TerminationConfig(
            max_simulation_time=timedelta(seconds=100), max_released_orders=50
        ).validate("ReleaseConfig.termination")
        == []
    )


def test_termination_config_validate_warns_on_zero_simulation_time():
    warnings = TerminationConfig(max_simulation_time=timedelta(0)).validate(
        "ReleaseConfig.termination"
    )
    assert len(warnings) == 1
    assert "max_simulation_time" in warnings[0]
    assert "ReleaseConfig.termination" in warnings[0]


def test_termination_config_validate_warns_on_negative_simulation_time():
    warnings = TerminationConfig(max_simulation_time=timedelta(seconds=-1)).validate(
        "ReleaseConfig.termination"
    )
    assert len(warnings) == 1
    assert "max_simulation_time" in warnings[0]


def test_termination_config_validate_warns_on_zero_released_orders():
    warnings = TerminationConfig(max_released_orders=0).validate(
        "ReleaseConfig.termination"
    )
    assert len(warnings) == 1
    assert "max_released_orders" in warnings[0]
    assert "ReleaseConfig.termination" in warnings[0]


def test_termination_config_validate_warns_on_negative_released_orders():
    warnings = TerminationConfig(max_released_orders=-5).validate(
        "ReleaseConfig.termination"
    )
    assert len(warnings) == 1
    assert "max_released_orders" in warnings[0]


def test_termination_config_validate_warns_on_both_invalid():
    warnings = TerminationConfig(
        max_simulation_time=timedelta(0), max_released_orders=0
    ).validate("ReleaseConfig.termination")
    assert len(warnings) == 2
    assert any("max_simulation_time" in w for w in warnings)
    assert any("max_released_orders" in w for w in warnings)


def test_execution_config_validate_clean_returns_empty():
    assert ExecutionConfig().validate("ReleaseConfig.execution") == []
    assert (
        ExecutionConfig(max_simultaneously_released=5).validate(
            "ReleaseConfig.execution"
        )
        == []
    )


def test_execution_config_validate_warns_on_zero():
    warnings = ExecutionConfig(max_simultaneously_released=0).validate(
        "ReleaseConfig.execution"
    )
    assert len(warnings) == 1
    assert "max_simultaneously_released" in warnings[0]
    assert "ReleaseConfig.execution" in warnings[0]


def test_execution_config_validate_warns_on_negative():
    warnings = ExecutionConfig(max_simultaneously_released=-3).validate(
        "ReleaseConfig.execution"
    )
    assert len(warnings) == 1
    assert "max_simultaneously_released" in warnings[0]


def test_termination_config_frozen_immutability():
    term = TerminationConfig()
    with pytest.raises(FrozenInstanceError):
        term.max_simulation_time = timedelta(seconds=10)


def test_execution_config_frozen_immutability():
    exec_cfg = ExecutionConfig()
    with pytest.raises(FrozenInstanceError):
        exec_cfg.max_simultaneously_released = 5


def test_validated_strict_raises_on_termination_warning():
    config = _config(termination=TerminationConfig(max_released_orders=0))
    with pytest.raises(ValueError):
        config.validated(strict_warnings=True)


def test_validated_strict_raises_on_execution_warning():
    config = _config(execution=ExecutionConfig(max_simultaneously_released=0))
    with pytest.raises(ValueError):
        config.validated(strict_warnings=True)


def test_validated_non_strict_returns_with_termination_warning():
    config = _config(termination=TerminationConfig(max_released_orders=0))
    result = config.validated(strict_warnings=False)
    assert isinstance(result, ReleaseConfig)
