# tests for the DigitalTwinAgent XMPP server address resolution
# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the test module for the XMPP server address resolution.

Inside a Docker container the ``XMPP_SERVER_IP_ADDRESS`` environment variable
overrides the passed address so agents reach the XMPP server service; outside
a container the passed address always wins. The resolution applies to the
helper as well as to every assignment to
``DigitalTwinAgent.ip_address_xmpp_server`` (constructor and late updates,
e.g. from the Excel deserialization).

Usage example::

    .venv-wsl/bin/python -m pytest \\
        ofact/twin/agent_control/tests/test_basic.py -q
"""

from ofact.twin.agent_control.basic import (
    DigitalTwinAgent,
    _resolve_xmpp_server_ip_address,
)


def _agent_class(docker_marker_path: str, environment: dict) -> type[DigitalTwinAgent]:
    """Concrete DigitalTwinAgent subclass with injected resolution knobs."""

    class _Agent(DigitalTwinAgent):
        docker_environment_marker = docker_marker_path
        environment_variables = environment

        def copy(self):
            raise NotImplementedError

    return _Agent


def _make_agent(
    agent_class: type[DigitalTwinAgent], ip_address_xmpp_server: str
) -> DigitalTwinAgent:
    return agent_class(
        name="order_agent",
        organization=None,
        change_handler=None,
        password_xmpp_server="test_password",
        ip_address_xmpp_server=ip_address_xmpp_server,
    )


def test_docker_with_override_returns_environment_value(tmp_path):
    marker = tmp_path / ".dockerenv"
    marker.touch()

    resolved = _resolve_xmpp_server_ip_address(
        "127.0.0.1",
        docker_environment_marker=str(marker),
        environment_variables={"XMPP_SERVER_IP_ADDRESS": "pyjabber"},
    )

    assert resolved == "pyjabber"


def test_docker_without_override_returns_passed_address(tmp_path):
    marker = tmp_path / ".dockerenv"
    marker.touch()

    resolved = _resolve_xmpp_server_ip_address(
        "192.168.0.10",
        docker_environment_marker=str(marker),
        environment_variables={},
    )

    assert resolved == "192.168.0.10"


def test_no_docker_marker_returns_passed_address(tmp_path):
    marker = tmp_path / ".dockerenv"

    resolved = _resolve_xmpp_server_ip_address(
        "127.0.0.1",
        docker_environment_marker=str(marker),
        environment_variables={"XMPP_SERVER_IP_ADDRESS": "pyjabber"},
    )

    assert resolved == "127.0.0.1"


def test_agent_construction_resolves_docker_override(tmp_path):
    marker = tmp_path / ".dockerenv"
    marker.touch()
    agent_class = _agent_class(str(marker), {"XMPP_SERVER_IP_ADDRESS": "pyjabber"})

    agent = _make_agent(agent_class, "127.0.0.1")

    assert agent.ip_address_xmpp_server == "pyjabber"
    assert str(agent.jid) == "order_agent@pyjabber"


def test_late_address_update_resolves_docker_override(tmp_path):
    marker = tmp_path / ".dockerenv"
    marker.touch()
    agent_class = _agent_class(str(marker), {"XMPP_SERVER_IP_ADDRESS": "pyjabber"})
    agent = _make_agent(agent_class, "127.0.0.1")

    agent.ip_address_xmpp_server = "127.0.0.1"

    assert agent.ip_address_xmpp_server == "pyjabber"


def test_agent_construction_without_marker_returns_passed_address(tmp_path):
    agent_class = _agent_class(str(tmp_path / ".dockerenv"), {})

    agent = _make_agent(agent_class, "192.168.0.10")

    assert agent.ip_address_xmpp_server == "192.168.0.10"


def test_late_address_update_without_marker_returns_passed_address(tmp_path):
    agent_class = _agent_class(str(tmp_path / ".dockerenv"), {})
    agent = _make_agent(agent_class, "127.0.0.1")

    agent.ip_address_xmpp_server = "192.168.0.10"

    assert agent.ip_address_xmpp_server == "192.168.0.10"
