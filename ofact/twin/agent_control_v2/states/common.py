# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""
Common reusable FSM states for both Participant and Initiator.

These states implement generic CfP workflow, lifecycle-management and interaction logic
that applies to both agent types. All states derive from Spade's FSM State and are intended
to be composed into FSMBehaviours within the agents.
"""

# Imports Part 1: Standard Imports
from typing import Type, Callable

# Imports Part 2: PIP Imports
from pydantic import BaseModel
import asyncio

# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.states.basic import (
    LinearState,
    BranchingState,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (
    BindingEstimate,
    Cancellation,
    Refusal,
)
from ofact.twin.agent_control_v2.utils.template_store import TemplateStore
from ofact.twin.agent_control_v2.utils.time_provider import TickRequest
from ofact.helpers import setup_dual_logger

# setup
logging = setup_dual_logger()  # get (or setup) logger
template_store = TemplateStore()


# =====================================================================================================================
# States used by both - Participant and Initiator
# =====================================================================================================================
class Idle(BranchingState):
    """
    Waits for an external trigger to start the next FSM cycle.

    This state blocks until a Future or condition is fulfilled.
    Agents enter this state when they are idle and waiting for new work.
    :param next_state: Next FSM state to transition into.
    :param get_next_tick_request_fn: Usually the restart_tick_request_collection of the basic DigitalTwinFSMBehaviour
    """

    def __init__(
        self,
        primary_state: str,
        secondary_state: str,
        get_next_tick_request_fn: Callable[[], TickRequest],
    ):
        super().__init__(primary_state=primary_state, secondary_state=secondary_state)
        self.get_next_tick_request_fn = get_next_tick_request_fn
        self._ongoing_fut = None
        self._was_recalled = 0

    async def run(self):
        self._was_recalled += 1
        if self._was_recalled > 1:
            # Strange asyncio/spade/aiohttp happenings:
            # if this message is seen basically the future "broke" and so the execution
            # normal reason: connection to server broke,
            # however (even with not timeout set) it happens after exactly 10 seconds also
            logging.warning(
                f"Idle-State was called {self._was_recalled} times. Probably a future broke (disconnect / >10sec)",
                extra={
                    "obj_id": self.agent.name,
                    "behav_id": self.behavior_id,
                    "state_id": self.__class__.__name__,
                },
            )

            await asyncio.sleep(
                5
            )  # this is necessary to prevent system overload in case of a cancelled future
            if self._ongoing_fut.cancelled():
                logging.error("> fut was cancelled")
            err = self._ongoing_fut.exception()
            if err is not None:
                logging.error(f"gott error: {err}")

        if self._ongoing_fut is None:
            tick_request = self.get_next_tick_request_fn()
            logging.debug(
                f"Agent goes to idle. Scheduled wake at tick {tick_request.wake_self_at_tick}.",
                extra={
                    "obj_id": self.agent.name,
                    "behav_id": self.behavior_id,
                    "state_id": self.__class__.__name__,
                },
            )
            self._ongoing_fut = self.agent.time_provider.await_tick(tick_request)

        tick = await self._ongoing_fut  # needs to resolve within 10 seconds otherwise magically the future is canceled as if there was a connection loss

        logging.debug(
            f"Agent woke at tick={tick}.",
            extra={
                "obj_id": self.agent.name,
                "behav_id": self.behavior_id,
                "state_id": self.__class__.__name__,
            },
        )

        self._ongoing_fut = None
        self._was_recalled = 0

        if tick < 0:
            self._goto_secondary()  # program was ended - need to stop behaviour/agent
        else:
            self._goto_primary()  # new time evolution happened - start behaviours


class ListenAndRegisterMessages(LinearState):
    """
    Generic listening state that consumes and registers messages based on their performative.

    The state inspects each message’s performative (e.g. "cfp", "propose", "accept-proposal") and dispatches
    to the corresponding method on the agent's negotiation_progress.

    :param expected_body_cls: Pydantic model to validate message body.
    :param next_state: State to transition to after processing.
    """

    def __init__(self, expected_body_cls: Type[BaseModel], next_state: str):
        super().__init__(next_state=next_state)
        self.expected_body_cls = expected_body_cls

    async def run(self):
        first = await self.receive(timeout=0)
        if first is None:
            logging.debug(
                "No messages in mailbox.",
                extra={
                    "obj_id": self.agent.name,
                    "behav_id": self.behavior_id,
                    "state_id": self.__class__.__name__,
                },
            )
            self._goto_next()
            return

        await self._register_message(first)
        # drain only what is queued; later messages wake the agent again (ADR 0019)
        while (msg := await self.receive(timeout=0)) is not None:
            await self._register_message(msg)

        self._goto_next()

    async def _register_message(self, msg):
        try:
            performative = msg.metadata.get(
                "performative", ""
            ).lower()  # Default string to never call None.lower()
            if (
                performative == "inform"
                and msg.metadata.get("ontology") == "PLAN"
                and hasattr(self.agent, "update_binding_estimate")
            ):
                # an order updates when it releases its carrier (ADR 0029)
                estimate = BindingEstimate.model_validate_json(msg.body)
                self.agent.update_binding_estimate(
                    estimate.order_id, estimate.carrier_id, estimate.release_tick
                )
                return
            if performative == "cancel":
                # the initiator withdrew a request it had awarded to us
                cancellation = Cancellation.model_validate_json(msg.body)
                self.agent.negotiation_progress.add_cancellation(cancellation.cfp_id)
                return
            if performative == "refuse":
                # a participant refused our CFP: counts as its answer
                refusal = Refusal.model_validate_json(msg.body)
                self.agent.negotiation_progress.add_refusal(
                    refusal.cfp_id,
                    refusal.sender_id,
                    refusal.reason,
                    refusal.retry_after_tick,
                )
                return
            body = self.expected_body_cls.model_validate_json(msg.body)
            match performative:
                case "cfp":
                    # received message is a cfp -> agent must be participant and new record needs to be created
                    self.agent.negotiation_progress.add_record(body, is_initiator=False)
                case "propose":
                    # received message is a proposal -> agent must be initiator and proposal needs to be stored for further evaluation
                    self.agent.negotiation_progress.add_proposal(body)
                case "accept-proposal":
                    # received message is a reaction -> agent must be participant -> mark record.proposal["my_id"] as accepted
                    self.agent.negotiation_progress.set_proposal_decision(
                        body.cfp_id, str(self.agent.jid)
                    )  # possible fellows need also accept and plan-PE needs creation
                case "reject-proposal":
                    # received message is a reaction -> agent must be participant -> mark record.proposal["my_id"] as rejected
                    self.agent.negotiation_progress.set_proposal_decision(
                        body.cfp_id, str(self.agent.jid), False
                    )
                    logging.debug(
                        f"Proposal rejected for negotiation {body.cfp_id}",
                        extra={
                            "obj_id": self.agent.name,
                            "behav_id": self.behavior_id,
                            "state_id": self.__class__.__name__,
                        },
                    )
                case _:
                    logging.warning(
                        f"Unhandled performative: {performative}",
                        extra={
                            "obj_id": self.agent.name,
                            "behav_id": self.behavior_id,
                            "state_id": self.__class__.__name__,
                        },
                    )
            logging.debug(
                f"Handled {performative.upper()} message",
                extra={
                    "obj_id": self.agent.name,
                    "behav_id": self.behavior_id,
                    "state_id": self.__class__.__name__,
                },
            )

        except Exception as e:
            logging.warning(
                f"Failed to parse or register incoming message: {e}",
                extra={
                    "obj_id": self.agent.name,
                    "behav_id": self.behavior_id,
                    "state_id": self.__class__.__name__,
                },
            )


# =====================================================================================================================
# Failure & Timeout Handling
# =====================================================================================================================

# class HandleNoCandidates(DigitalTwinFSMState):
#     """
#     Handles the case where no suitable candidates were found after a contact lookup.
#     This might happen when no agents support the required operation or respond within expected bounds.
#     """
#
#     async def run(self):
#         pass
#
# class HandleProposalTimeout(DigitalTwinFSMState):
#     """
#     Handles the case where proposals did not arrive within the expected timeout period.
#     This may trigger a retry, fallback or failure propagation to higher-level planners.
#     """
#     async def run(self):
#         pass
#
# class HandleExecutionFailure(DigitalTwinFSMState):
#     """
#     Handles failures that occur during or after execution of a confirmed plan step.
#     This may involve rescheduling, fallback planning or error reporting.
#     """
#     async def run(self):
#         pass
#
# class NotifyCompletion(DigitalTwinFSMState):
#     """
#     Notifies the initiator that the assigned task is completed.
#
#     Typically sends `inform done` or failure message.
#     """
#     async def run(self):
#         pass
