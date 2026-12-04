# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the regression test for v2 agents passing the AgentsObjects
classification (B5).

The ``AgentsObjects`` Excel importer keeps only v1 ``DigitalTwinAgent``
subclasses and classifies them into v1 class buckets; every other constructed
object is dropped. v2 agents consequently never reached the agents model in
any previous M2 attempt (the DF stub never saw a capability registration).
These tests pin the additive pass-through: spade agents that are not v1
``DigitalTwinAgent`` instances must survive the classification and land in the
flat agents dict, grouped by their own class in the agents model.

Usage example::

    pytest ofact/twin/agent_control_v2/tests/test_agents_pass_through_agents_objects.py -q
"""

import spade

from ofact.twin.agent_control.organization import Agents
from ofact.twin.agent_control.resource import WorkStationAgent
from ofact.twin.repository_services.deserialization.agents_importer import (
    AgentsObjects,
    extract_unclassified_agent_objects,
)


class _FakeV1Agent(WorkStationAgent):
    """Minimal concrete v1 WorkStationAgent shape (no heavy constructor).

    Extends the v1 ``WorkStationAgent`` so ``isinstance`` classification lands
    it in the work-station bucket exactly like a real v1 Excel row; the spade
    ``Agent`` base is initialized offline without connecting.
    """

    def __init__(self, name: str) -> None:
        spade.agent.Agent.__init__(self, name + "_ws@localhost", "pw")
        self._name = name
        self.ip_address_xmpp_server = "localhost"
        if not hasattr(self, "address_book"):
            self.address_book = {}

    def copy(self):
        return self


class _FakeSentinelRow:
    """Shape of the deserializer's filtered-out sentinel (no spade Agent)."""

    def __init__(self, name: str = "") -> None:
        self.name = name


def _v1_agent(label: str) -> _FakeV1Agent:
    return _FakeV1Agent(label)


def _bare_agents_objects() -> AgentsObjects:
    """An AgentsObjects without the heavy Excel/state-model __init__.

    Only the attributes ``classify_agents`` reads are set; the classification
    runs for real on the injected objects (real spade / v1 instances).
    """
    ao = AgentsObjects.__new__(AgentsObjects)
    ao.corrected_agents_dict = None
    return ao


def _run_classify(agent_objects: dict) -> AgentsObjects:
    ao = _bare_agents_objects()
    ao.agent_objects = agent_objects
    ao.classify_agents()
    return ao


class TestExtractUnclassifiedAgentObjects:
    def test_returns_non_v1_spade_agents_only(self):
        v2_agent = spade.agent.Agent("ra_1@localhost", "pw")
        v1_agent = _v1_agent("v1_agent")
        sentinel = _FakeSentinelRow("s")

        result = extract_unclassified_agent_objects(
            {
                ("ResourceAgent", "ra_1"): v2_agent,
                ("WorkStationAgent", "ws_1"): v1_agent,
                ("Preference", "p_1"): sentinel,
            }
        )

        assert result == {("ResourceAgent", "ra_1"): v2_agent}

    def test_empty_for_v1_only_objects(self):
        v1_agent = _v1_agent("v1_agent")
        sentinel = _FakeSentinelRow("s")

        result = extract_unclassified_agent_objects(
            {("WorkStationAgent", "ws_1"): v1_agent, ("Preference", "p_1"): sentinel}
        )

        assert result == {}


class TestClassifyAgentsPassThrough:
    def test_v2_agent_survives_classification(self):
        v2_agent = spade.agent.Agent("ra_1@localhost", "pw")

        ao = _run_classify({("ResourceAgent", "ra_1"): v2_agent})

        assert ao.unclassified_agent_objects == {("ResourceAgent", "ra_1"): v2_agent}
        assert ao.order_pool_agents == {}
        assert ao.resource_agents == {}

    def test_v1_only_classification_is_unchanged(self):
        v1_agent = _v1_agent("ws_1")
        sentinel = _FakeSentinelRow("p_1")

        ao = _run_classify(
            {("WorkStationAgent", "ws_1"): v1_agent, ("Preference", "p_1"): sentinel}
        )

        assert ao.work_station_agents == {("WorkStationAgent", "ws_1"): v1_agent}
        assert ao.unclassified_agent_objects == {}
        assert ("Preference", "p_1") not in ao.agent_objects

    def test_v2_agent_reaches_agents_model_grouped_by_own_class(self):
        v2_agent = spade.agent.Agent("ra_1@localhost", "pw")

        ao = _run_classify({("ResourceAgent", "ra_1"): v2_agent})
        ao.agents = ao.unclassified_agent_objects
        ao.agents_model = Agents()
        ao.create_agents_model()

        grouped = ao.agents_model.agents
        assert grouped == {type(v2_agent): [v2_agent]}
