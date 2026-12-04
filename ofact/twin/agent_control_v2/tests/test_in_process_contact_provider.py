# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the InProcessContactProvider and its directory (T-0092).

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_in_process_contact_provider.py
"""

from types import SimpleNamespace

import pytest

from ofact.twin.agent_control_v2.utils.contact_provider import (
    Capability,
    CapabilitySearch,
    ContactProvider,
    InProcessContactProvider,
    InProcessDirectory,
)


def _capability(agent_id, name="print_p", kind="PROCESS_EXECUTION", **details):
    return Capability(
        agent_id=agent_id,
        capability_type=kind,
        capability_name=name,
        capability_details=details,
    )


def _provider(directory, agent_id, *capabilities):
    agent = SimpleNamespace(jid=agent_id, capabilities=list(capabilities))
    provider = InProcessContactProvider(agent, directory=directory)
    provider.setup()
    return provider


@pytest.fixture(autouse=True)
def _no_active_directory():
    yield
    InProcessDirectory.deactivate()


def test_registered_capability_is_found_by_name():
    directory = InProcessDirectory()
    provider = _provider(directory, "ra@h", _capability("ra@h"))
    found = provider.find_candidates(CapabilitySearch(capability_name="print_p"))
    assert [c.agent_id for c in found] == ["ra@h"]


def test_search_filters_by_capability_type():
    directory = InProcessDirectory()
    _provider(directory, "ra@h", _capability("ra@h"))
    provider = _provider(directory, "oa@h", _capability("oa@h", kind="ENTITY_SUPPLY"))
    search = CapabilitySearch(
        capability_name="print_p", capability_type="ENTITY_SUPPLY"
    )
    assert [c.agent_id for c in provider.find_candidates(search)] == ["oa@h"]


def test_search_filters_by_details():
    directory = InProcessDirectory()
    _provider(directory, "ra1@h", _capability("ra1@h", station="dtg"))
    provider = _provider(directory, "ra2@h", _capability("ra2@h", station="screen"))
    search = CapabilitySearch(
        capability_name="print_p", detail_filter={"station": "screen"}
    )
    assert [c.agent_id for c in provider.find_candidates(search)] == ["ra2@h"]


def test_search_sorts_by_detail_and_limits():
    directory = InProcessDirectory()
    _provider(directory, "slow@h", _capability("slow@h", duration=9))
    _provider(directory, "mid@h", _capability("mid@h", duration=5))
    provider = _provider(directory, "fast@h", _capability("fast@h", duration=1))
    search = CapabilitySearch(
        capability_name="print_p", sort_by_detail="duration", limit=2
    )
    assert [c.agent_id for c in provider.find_candidates(search)] == ["fast@h", "mid@h"]


def test_withdrawn_capabilities_are_no_longer_found():
    directory = InProcessDirectory()
    provider = _provider(directory, "ra@h", _capability("ra@h"))
    provider.withdraw_all_offerings()
    assert provider.find_candidates(CapabilitySearch(capability_name="print_p")) == []


def test_update_replaces_capabilities():
    directory = InProcessDirectory()
    provider = _provider(directory, "ra@h", _capability("ra@h"))
    provider.update_capabilities([_capability("ra@h", name="transport_p")])
    names = [
        c.capability_name
        for name in ("print_p", "transport_p")
        for c in provider.find_candidates(CapabilitySearch(capability_name=name))
    ]
    assert names == ["transport_p"]


def test_directories_of_different_runs_are_isolated():
    _provider(InProcessDirectory(), "ra@h", _capability("ra@h"))
    other = _provider(InProcessDirectory(), "oa@h")
    assert other.find_candidates(CapabilitySearch(capability_name="print_p")) == []


def test_factory_uses_active_directory():
    directory = InProcessDirectory()
    directory.activate()
    agent = SimpleNamespace(jid="ra@h", capabilities=[])
    provider = ContactProvider.create_contact_provider("in-process", agent)
    assert provider.directory is directory
