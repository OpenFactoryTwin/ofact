# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the ResourceAgent's Availability Check in its configurations.

Time preference (asap / alap / none), commitment (fix / estimate, supported or
not) and allocation mode (pre-planned / dispatched) on the printer of the real
``mini_factory`` (``print_p``: 60 s, main part t-shirt, one ink).

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_availability_check.py
"""

from datetime import timedelta

import pytest

from ofact.twin.agent_control_v2.agent_context.resource import (
    LocalSchedule,
    TimeWindow,
)
from ofact.twin.agent_control_v2.config.agent_config import (
    AllocationMode,
    Commitment,
    EntityGroup,
    NegotiationSettings,
    ResourceAgentConfig,
    TimePreference,
)
from ofact.twin.agent_control_v2.services.availability_check import (
    SupplyNeed,
    check_availability,
)
from ofact.twin.agent_control_v2.services.process_organisation import (
    RefuseReason,
    derive_process_capabilities,
)


def _config(
    preference=TimePreference.ASAP,
    commitments=(Commitment.FIX,),
    standard_parts=AllocationMode.DISPATCHED,
):
    allocation = dict(ResourceAgentConfig().allocation_mode)
    allocation[EntityGroup.STANDARD_PARTS] = standard_parts
    return ResourceAgentConfig(
        negotiation=NegotiationSettings(time_preference=preference),
        supported_commitments=commitments,
        allocation_mode=allocation,
    )


@pytest.fixture
def printing(mini_factory):
    f = mini_factory
    return derive_process_capabilities(
        [f.workstation],
        [f.print_process],
        timedelta(seconds=1),
        _config(standard_parts=AllocationMode.PRE_PLANNED).allocation_mode,
    )["print_p"]


def _check(capability, config, window=(0, 500), schedule=None, stock=None, **request):
    return check_availability(
        capability,
        window,
        schedule or LocalSchedule("printer_agent"),
        config,
        now=0,
        own_resources=[capability.resource],
        stock=stock,
        **request,
    )


def _booked(start, end):
    schedule = LocalSchedule("printer_agent")
    schedule.book_time_window("other", TimeWindow(start=start, end=end))
    return schedule


# ---------- time preference ----------


def test_asap_takes_the_earliest_window(printing):
    assert _check(printing, _config()).window.start == 0


def test_none_takes_the_earliest_window(printing):
    assert _check(printing, _config(TimePreference.NONE)).window.start == 0


def test_alap_takes_the_latest_window_inside_the_request(printing):
    assert _check(printing, _config(TimePreference.ALAP)).window.end == 500


def test_alap_ends_before_a_booking_at_the_end(printing):
    result = _check(printing, _config(TimePreference.ALAP), schedule=_booked(400, 500))
    assert result.window.end == 400  # half-open: ends where the booking starts


def test_request_preference_overrides_the_agent_default(printing):
    result = _check(printing, _config(TimePreference.ALAP), time_preference="asap")
    assert result.window.start == 0


# ---------- commitment ----------


def test_fix_without_window_inside_the_request_is_refused(printing):
    result = _check(printing, _config(), window=(0, 100), schedule=_booked(0, 100))
    assert result.refuse_reason is RefuseReason.NO_SLOT


def test_estimate_offers_the_earliest_window_after_the_request(printing):
    config = _config(commitments=(Commitment.FIX, Commitment.ESTIMATE))
    result = _check(
        printing,
        config,
        window=(0, 100),
        schedule=_booked(0, 100),
        commitment="estimate",
    )
    assert (result.window.start, result.window.duration) == (
        100,
        60,
    )  # booking [0, 100)


def test_unsupported_estimate_is_handled_as_fix(printing):
    result = _check(
        printing,
        _config(),
        window=(0, 100),
        schedule=_booked(0, 100),
        commitment="estimate",
    )
    assert result.refuse_reason is RefuseReason.NO_SLOT


# ---------- allocation mode ----------


def test_dispatched_ink_is_not_checked(mini_factory, printing):
    dispatched = derive_process_capabilities(
        [mini_factory.workstation],
        [mini_factory.print_process],
        timedelta(seconds=1),
        _config().allocation_mode,
    )["print_p"]
    assert _check(dispatched, _config(), stock=lambda et, r: 0).supply_needs == ()


def test_pre_planned_ink_in_stock_needs_no_supply(printing):
    config = _config(standard_parts=AllocationMode.PRE_PLANNED)
    assert _check(printing, config, stock=lambda et, r: 2).supply_needs == ()


def test_pre_planned_ink_out_of_stock_needs_supply(mini_factory, printing):
    config = _config(standard_parts=AllocationMode.PRE_PLANNED)
    result = _check(printing, config, stock=lambda et, r: 0)
    assert result.supply_needs == (
        SupplyNeed(mini_factory.ink, mini_factory.workstation),
    )
