# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the base agent module.

``DigitalTwinAgent`` provides the infrastructure every agent needs and holds no
domain logic (agents.md §2): change handler, time provider, contact provider,
negotiation context, config and capabilities. All agents inherit from it.
See https://spade-mas.readthedocs.io/en/latest/agents.html for the agent library.

Lifecycle (same order for all agents):

1. ``__init__``: store config and references, create context objects.
2. ``setup()``: register capabilities, then add behaviours (subclasses).
3. ``stop()``: withdraw capabilities, end the time provider.

In-process mode (time provider kind ``in-process``, ADR 0019) the agent starts
without an XMPP connection; messages to agents of the same process are delivered
by the SPADE container, and a dispatched message wakes the agent in the current
tick.

Example:
    agent = ResourceAgent(name="dtg_printer_agent", ...)  # TIME_PROVIDER_KIND=in-process
    await agent.start()  # no XMPP server needed
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

import logging as std_logging
from abc import ABCMeta, abstractmethod
from copy import copy
from typing import TYPE_CHECKING, Any, Optional

# Imports Part 2: PIP Imports
from spade.agent import Agent

# Imports Part 3: Project Imports
from ofact.helpers import setup_dual_logger
from ofact.twin.agent_control_v2.agent_context.shared import NegotiationProgress
from ofact.twin.agent_control_v2.settings import (
    CONTACT_PROVIDER_KIND,
    TIME_PROVIDER_KIND,
    XMPP_ALL_AGENTS_PASSWORD,
    XMPP_SERVER_IP_ADDRESS,
)
from ofact.twin.agent_control_v2.utils.contact_provider import (
    Capability,
    ContactProvider,
    ContactProviderFeature,
)
from ofact.twin.agent_control_v2.utils.time_provider import TimeProvider

if TYPE_CHECKING:
    from ofact.twin.change_handler.change_handler import ChangeHandler

# setup
logging = setup_dual_logger()  # get (or setup) logger

IN_PROCESS = "in-process"


# the logger of spade.agent.Agent.dispatch (same messages, same level)
_SPADE_AGENT_LOGGER = std_logging.getLogger("spade.Agent")


class _InProcessClient:
    """Stand-in for the XMPP client in in-process mode: no connection, XMPP sends fail fast."""

    def __init__(self, jid) -> None:
        self.jid = jid

    def add_event_handler(self, *args, **kwargs) -> None:
        """Accept event handlers; no XMPP events occur in-process."""

    def send_presence(self, *args, **kwargs) -> None:
        """Ignore presence updates; there is no XMPP server."""

    def Message(self):  # noqa: N802 (name defined by slixmpp)
        """Fail fast: the recipient is not an agent of this process."""
        raise RuntimeError(
            f"In-process mode: {self.jid} sent a message to an agent outside this "
            "process (no XMPP connection)"
        )

    async def disconnect(self) -> None:
        """Nothing to disconnect."""


class DigitalTwinAgent(Agent, metaclass=ABCMeta):
    """Base class of all agents: infrastructure, no domain logic.

    :param name: agent name (unique, also used for the JID).
    :param config: agent-specific frozen config, injected by the starter.
    :param change_handler: access to the digital twin (sim or real).
    :param password_xmpp_server: password for the XMPP server.
    :param ip_address_xmpp_server: address of the XMPP server.
    """

    def __init__(
        self,
        name: str,
        config: Optional[Any] = None,
        change_handler: Optional[ChangeHandler] = None,
        password_xmpp_server: str = XMPP_ALL_AGENTS_PASSWORD,
        ip_address_xmpp_server: str = XMPP_SERVER_IP_ADDRESS,
    ):
        self._name = (
            name  # Spade protects the name by default - overwritten via property
        )
        self.ip_address_xmpp_server = ip_address_xmpp_server
        self.jid = self.create_jid()

        # connect to agent framework
        super().__init__(self.jid, password_xmpp_server)

        # infrastructure
        self.config = config
        self.change_handler: Optional[ChangeHandler] = change_handler
        self.contact_provider: ContactProvider = (
            ContactProvider.create_contact_provider(
                kind=CONTACT_PROVIDER_KIND, agent=self
            )
        )
        self.time_provider: TimeProvider = TimeProvider.create_time_provider(
            kind=TIME_PROVIDER_KIND, agent=self
        )
        self.in_process: bool = self.time_provider.provider_type == IN_PROCESS

        # context shared by all agents
        self.negotiation_progress: NegotiationProgress = NegotiationProgress(
            owner_agent_id=self._name
        )

        # offered at the Directory Facilitator; filled by the subclass in setup()
        self.capabilities: list[Capability] = []

    # ---------- identity ----------

    @property
    def name(self):
        return (
            self._name
        )  # Spade protects the name by default - overwritten via property

    @name.setter
    def name(self, value):
        self._name = value

    def create_jid(
        self, ip_address_xmpp_server: Optional[str] = None, name: Optional[str] = None
    ) -> str:
        """Create a JID from the agent name and the XMPP server address.

        :param ip_address_xmpp_server: server address; defaults to the agent's server.
        :param name: agent name; defaults to the agent's name.
        :return: the JID (``name@server``).
        """
        name = name if name is not None else self.name
        server = (
            ip_address_xmpp_server
            if ip_address_xmpp_server is not None
            else self.ip_address_xmpp_server
        )
        return f"{name}@{server}"

    def adapt_duplicate(self, agent_number: int) -> None:
        """Make a duplicated agent's name unique by adding a number.

        :param agent_number: unique number of the agent within its class.
        """
        self.name = self.name.split("_agent")[0] + f"{agent_number}_agent"
        self.jid = self.create_jid()
        super().__init__(self.jid, self.password)

    def add_instance_suffix(self, suffix: str) -> None:
        """Add a suffix to the agent name to allow parallel simulation runs.

        :param suffix: suffix appended to the agent name.
        """
        self.name = self.name + suffix
        self.jid = self.create_jid()
        super().__init__(self.jid, self.password)

    def duplicate(self):
        """Duplicate the agent (used when loading several agents of a kind)."""
        return self.copy()

    @abstractmethod
    def copy(self):
        agent_copy = copy(self)
        agent_copy.capabilities = copy(self.capabilities)
        return agent_copy

    # ---------- capabilities ----------

    def derive_capabilities(self) -> list[Capability]:
        """Return the capabilities this agent offers at the DF.

        Overridden by agents that offer capabilities; the base offers none.
        """
        return []

    def _register_capabilities(self) -> None:
        """Register the derived capabilities at the Directory Facilitator."""
        self.capabilities = self.derive_capabilities()
        if not self.capabilities:
            return  # nothing to offer, e.g. the OPA or an OA in per_order mode
        self.contact_provider.setup()

    def _withdraw_capabilities(self) -> None:
        """Withdraw all capabilities from the Directory Facilitator."""
        if not self.capabilities or not self.contact_provider.supports(
            ContactProviderFeature.DELETE
        ):
            return
        withdraw = getattr(self.contact_provider, "withdraw_all_offerings", None)
        if withdraw is not None:
            withdraw()

    # ---------- lifecycle ----------

    async def _async_connect(self) -> None:
        """Connect to the XMPP server, or stay offline in in-process mode (ADR 0019)."""
        if not self.in_process:
            await super()._async_connect()
            return
        self.client = _InProcessClient(self.jid)

    def dispatch(self, msg):
        """Dispatch a message to the matching behaviours; in-process also wake the agent.

        In-process the behaviours, their order and the enqueue are SPADE's; the log
        strings and message traces (only read by SPADE's web UI) are built only when
        debug logging of ``spade.Agent`` is enabled (E-026 T-0244).

        Args:
            msg: the received SPADE message.

        Returns:
            The enqueue tasks of the matching behaviours.
        """
        if not self.in_process:
            return super().dispatch(msg)
        debug = _SPADE_AGENT_LOGGER.isEnabledFor(std_logging.DEBUG)
        if debug:
            _SPADE_AGENT_LOGGER.debug(f"Got message: {msg}")
        tasks = []
        for behaviour in self.behaviours:
            if not behaviour.match(msg):
                continue
            tasks.append(self.submit(behaviour.enqueue(msg)))
            if debug:
                _SPADE_AGENT_LOGGER.debug(f"Message enqueued to behaviour: {behaviour}")
                self.traces.append(msg, category=str(behaviour))
        if not tasks:
            _SPADE_AGENT_LOGGER.warning(f"No behaviour matched for message: {msg}")
            if debug:
                self.traces.append(msg)
        self.time_provider.wake_now()
        return tasks

    async def setup(self):
        """Register capabilities; subclasses add their behaviours afterwards."""
        self._register_capabilities()
        logging.info("Agent was instantiated", extra={"obj_id": str(self.jid)})

    async def stop(self):
        """Controlled shut down: withdraw capabilities, end the time provider."""
        self._withdraw_capabilities()
        await self.time_provider.on_end()
        await super().stop()
        logging.info("Agent was stopped", extra={"obj_id": str(self.jid)})
