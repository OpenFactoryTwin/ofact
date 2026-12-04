"""
FSMBehaviour for agents acting as participants in FIPA contract-net negotiations.

This module defines an abstract FSM workflow for handling Call for Proposals (CFPs)
including reception, evaluation, proposal generation, and sending.

Subclasses must implement the evaluation and proposal-building logic according to
their domain-specific requirements (e.g., resource agents, order agents).
"""

# Imports Part 1: Standard Imports
from enum import Enum
from abc import ABC, abstractmethod
from typing import Optional, Type

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.behaviours.basic import DigitalTwinFSMBehaviour
from ofact.twin.agent_control_v2.states.basic import FinalState
from ofact.twin.agent_control_v2.states.common import Idle, ListenAndRegisterMessages
from ofact.twin.agent_control_v2.states.participant import (
    EvaluateCFPs,
    BuildProposals,
    SendProposals,
    ProcessProposalDecisions,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (
    CFP,
    Proposal,
    ProposalResponse,
)
from ofact.helpers import setup_dual_logger

# setup
logger = setup_dual_logger()  # get (or setup) logger


# =====================================================================================================================
# Participant handling incoming CFP
# =====================================================================================================================


class ParticipantCFPResponseStates(Enum):
    IDLE = "IDLE"
    LISTEN = "LISTEN"
    EVALUATE = "EVALUATE"
    BUILD = "BUILD"
    SEND = "SEND"
    FINAL = "FINAL"


class ParticipantCFPResponseBehaviour(DigitalTwinFSMBehaviour, ABC):
    """
    Abstract FSMBehaviour for participant agents in FIPA-based contract-net negotiations.

    Defines a full negotiation lifecycle:
        IDLE → LISTEN → EVALUATE → BUILD → SEND → IDLE

    Subclasses must implement:
        - build_proposal_fn: Creates a Proposal from a given CFP
        - eval_cfp_fn: Decides whether to accept, reject or defer a CFP

    :param cfp_type: Pydantic model used to validate incoming CFP messages.
    """

    def __init__(self, cfp_type):
        super().__init__()

        # State: IDLE → sends tick-request and awaits wake up by time the time provider
        self.add_state(
            ParticipantCFPResponseStates.IDLE.value,
            Idle(
                primary_state=ParticipantCFPResponseStates.LISTEN.value,
                secondary_state=ParticipantCFPResponseStates.FINAL.value,
                get_next_tick_request_fn=self.restart_tick_request_collection,  # Tick collector from superclass
            ),
            initial=True,
        )

        # State: LISTEN → read messages from inbox
        self.add_state(
            ParticipantCFPResponseStates.LISTEN.value,
            ListenAndRegisterMessages(
                expected_body_cls=cfp_type,
                next_state=ParticipantCFPResponseStates.EVALUATE.value,
            ),
        )

        # State: EVALUATE → decides whether each received CFP should be responded (now/later/never)
        self.add_state(
            ParticipantCFPResponseStates.EVALUATE.value,
            EvaluateCFPs(
                primary_state=ParticipantCFPResponseStates.BUILD.value,
                secondary_state=ParticipantCFPResponseStates.IDLE.value,
                add_tick_request_fn=self.add_tick_request,
                eval_fn=self.eval_cfp_fn,
            ),
        )

        # State: BUILD → generates Proposals for selected CFPs
        self.add_state(
            ParticipantCFPResponseStates.BUILD.value,
            BuildProposals(
                next_state=ParticipantCFPResponseStates.SEND.value,
                build_proposal_fn=self.build_proposal_fn,
            ),
        )

        # State: SEND → sends new Proposals
        self.add_state(
            ParticipantCFPResponseStates.SEND.value,
            SendProposals(
                next_state=ParticipantCFPResponseStates.IDLE.value,
            ),
        )

        # State: FINAL → kills the behaviour when simulation end condition occurred in Idle
        self.add_state(ParticipantCFPResponseStates.FINAL.value, FinalState())

        self.add_transition(
            ParticipantCFPResponseStates.IDLE.value,
            ParticipantCFPResponseStates.LISTEN.value,
        )
        self.add_transition(
            ParticipantCFPResponseStates.IDLE.value,
            ParticipantCFPResponseStates.FINAL.value,
        )
        self.add_transition(
            ParticipantCFPResponseStates.LISTEN.value,
            ParticipantCFPResponseStates.EVALUATE.value,
        )
        self.add_transition(
            ParticipantCFPResponseStates.EVALUATE.value,
            ParticipantCFPResponseStates.BUILD.value,
        )
        self.add_transition(
            ParticipantCFPResponseStates.EVALUATE.value,
            ParticipantCFPResponseStates.IDLE.value,
        )
        self.add_transition(
            ParticipantCFPResponseStates.BUILD.value,
            ParticipantCFPResponseStates.SEND.value,
        )
        self.add_transition(
            ParticipantCFPResponseStates.SEND.value,
            ParticipantCFPResponseStates.IDLE.value,
        )
        logger.info(
            f"initialized behaviour {self.__class__.__name__}: {self.to_graphviz()}"
        )

    @abstractmethod
    def build_proposal_fn(self, cfp: CFP) -> Proposal:
        """
        Create a Proposal in response to the given CFP.
        Must be implemented by subclasses to map a CFP to a domain-specific Proposal model.
        """
        pass

    @abstractmethod
    def eval_cfp_fn(self, cfp: CFP) -> bool | None:
        """
        Decide whether to accept, reject, or defer the given CFP.
        This is also the place where organization of dependencies should happen.


        e.g. cfp is for a RA of Handlebar_assembly4, it basically says
          "mount HandelebarXC until Tick 1224 onto Order1234" respond until tick 900

        Step 0: Am I already involved?
            -> does a planning state for Order123 already exist? -> no
        Step 1: Am I Able to?
            -> validate Time window: Now is Tick 820. Mounting a Handlebar takes usually up to 120 Ticks -> could fit.
            -> analyze schedule: There is exactly one fitting time Window (1000, 1200)
            -> check material: screws: OK, MainPart_Order1234: not ok, HandlebarXC: not OK
        Step 2: Am I willing to?
            -> MVP: I am if it fits my schedule. -> yes
        Step 3: resolve preconditions
            -> is three already an ongoing supply-cfp for those? -> No
            -> start cfp for "supply MainPart_Order1234 until Tick 1000 at Handlebar_assembly4" respond until tick 900
            -> start cfp for "supply HandelebarXC until Tick 1000 at Handlebar_assembly4" respond until tick 900
        send Result None. -> further work later

        ...later call:
        Step 0: Am I already involved?
            -> does a planning state for Order123 already exist? -> yes -> goo to Step 3!
        Step 3: resolve preconditions
        -> is three already an ongoing supply-cfp for those? -> Yes
        -> are all answers there or is the deadline reached? -> Yes
        send Result True. -> further work in next state

        # TODO: Very simple first version could just assume that all material is given at every point of time
        # TODO: Also this seems to be more than content of one function... but what of it should be splittet into multiple states?
        Return:
            - True: Accept and continue to proposal generation
            - False: Reject and drop the CFP
            - None: Defer evaluation (will be re-checked on the next trigger or at the latest by the CFPs deadline)
        """
        pass


# =====================================================================================================================
# Participant handling incoming responses on own proposals
# =====================================================================================================================


class ParticipantProposalResponseStates(Enum):
    IDLE = "IDLE"
    LISTEN = "LISTEN"
    REACT = "REACT"
    FINAL = "FINAL"


class ParticipantProposalResponseBehaviour(DigitalTwinFSMBehaviour, ABC):
    """
    FSMBehaviour for participant agents that react to incoming ProposalResponses
    (ACCEPT/REJECT messages from initiators) and may trigger downstream consequences.

    Subclasses must implement ``handle_accepted``; they may override
    ``handle_rejected`` (own proposal rejected) and ``handle_cancelled`` (an
    awarded request withdrawn). The optional hooks may return messages to send
    (e.g. cancellations of own sub-requests).

    :param msg_body_type: Pydantic model used to validate incoming ProposalResponse messages.
    """

    def __init__(self, msg_body_type: Type[ProposalResponse]):
        super().__init__()

        self.add_state(
            ParticipantProposalResponseStates.IDLE.value,
            Idle(
                primary_state=ParticipantProposalResponseStates.LISTEN.value,
                secondary_state=ParticipantProposalResponseStates.FINAL.value,
                get_next_tick_request_fn=self.restart_tick_request_collection,
            ),
            initial=True,
        )

        self.add_state(
            ParticipantProposalResponseStates.LISTEN.value,
            ListenAndRegisterMessages(
                expected_body_cls=msg_body_type,
                next_state=ParticipantProposalResponseStates.REACT.value,
            ),
        )

        self.add_state(
            ParticipantProposalResponseStates.REACT.value,
            ProcessProposalDecisions(
                on_accept_fn=self.handle_accepted,
                next_state=ParticipantProposalResponseStates.IDLE.value,
                on_reject_fn=self.handle_rejected,
                on_cancel_fn=self.handle_cancelled,
            ),
        )

        # State: FINAL → kills the behaviour when simulation end condition occurred in Idle
        self.add_state(ParticipantCFPResponseStates.FINAL.value, FinalState())

        self.add_transition(
            ParticipantProposalResponseStates.IDLE.value,
            ParticipantProposalResponseStates.LISTEN.value,
        )
        self.add_transition(
            ParticipantProposalResponseStates.IDLE.value,
            ParticipantProposalResponseStates.FINAL.value,
        )
        self.add_transition(
            ParticipantProposalResponseStates.LISTEN.value,
            ParticipantProposalResponseStates.REACT.value,
        )
        self.add_transition(
            ParticipantProposalResponseStates.REACT.value,
            ParticipantProposalResponseStates.IDLE.value,
        )
        logger.info(
            f"initialized behaviour {self.__class__.__name__}: {self.to_graphviz()}"
        )

    @abstractmethod
    def handle_accepted(self, cfp: CFP, proposal: Proposal):
        """
        Called when a proposal was accepted (this agent's offer was accepted by the initiator of a CFP).
        Use this to create Plan-PEs etc. (no need to inform Dependencies this is handled by the FSM automatically)
        """
        pass

    def handle_rejected(self, cfp: CFP, proposal: Proposal) -> Optional[list]:
        """Called when the initiator rejected this agent's proposal (default: nothing).

        :return: messages to send, e.g. cancellations of own sub-requests
        """
        return None

    def handle_cancelled(self, cfp_id) -> Optional[list]:
        """Called when the initiator withdrew a request it had awarded (default: nothing).

        :return: messages to send, e.g. cancellations of own sub-requests
        """
        return None
