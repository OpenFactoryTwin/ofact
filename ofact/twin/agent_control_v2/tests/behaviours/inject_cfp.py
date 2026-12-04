# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the inject-CFP test/trigger behaviour module.

It provides ``WaitUntilSimStartedThenTriggerSupplyCFP``: a thin test/trigger
shim (ADR 0012, Decision 3) imported by ``ResourceAgent`` so the agent module
can be imported without error. The behaviour waits for the simulation to have
started, then dispatches the held supply CFP once and terminates. It is a test
trigger, not production negotiation logic — recipient discovery, template
selection and deadline tick-registration remain the job of the initiator
machinery (``states/initiator.py:SendCFPs``).

Usage:

    cfp = EntityRequestCFP(...)
    agent.add_behaviour(WaitUntilSimStartedThenTriggerSupplyCFP(cfp))
    # later, from the starter: agent.simulation_started = True
"""

from spade.message import Message

from ofact.twin.agent_control_v2.behaviours.basic import DigitalTwinCyclicBehaviour
from ofact.twin.agent_control_v2.utils.messaging_models import CFP
from ofact.helpers import setup_dual_logger

logger = setup_dual_logger()  # get (or setup) logger


class WaitUntilSimStartedThenTriggerSupplyCFP(DigitalTwinCyclicBehaviour):
    """Wait for simulation start, then dispatch a held supply CFP once.

    Cyclic behaviour that blocks until ``self.agent.simulation_started`` is
    truthy, then sends the CFP as a SPADE message (loopback to the owning
    agent's JID, using the real ``cfp.model_dump_json()`` body from
    ``states/initiator.py:SendCFPs``) and kills itself. One-shot semantics are
    achieved via a cyclic behaviour that self-terminates, so no FSM/final-state
    scaffolding is pulled in.
    """

    def __init__(self, cfp: CFP):
        super().__init__()
        self._cfp = cfp
        self._triggered = False

    async def run(self) -> None:
        if self._triggered:
            return
        if not getattr(self.agent, "simulation_started", False):
            # wait until the simulation has started
            return
        self._triggered = True
        msg = Message(to=str(self.agent.jid))
        msg.body = self._cfp.model_dump_json()
        await self.send(msg)
        logger.debug(
            f"Triggered supply CFP {self._cfp.cfp_id}",
            extra={"obj_id": self.agent.name, "behav_id": self.__class__.__name__},
        )
        self.kill()
