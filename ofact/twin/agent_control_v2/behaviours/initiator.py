# Imports Part 1: Standard Imports
from enum import Enum
from abc import ABC, abstractmethod
from typing import Type

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.behaviours.basic import (
    DigitalTwinFSMBehaviour,
    OneShotDigitalTwinFSMBehaviour,
)
from ofact.twin.agent_control_v2.states.basic import FinalState
from ofact.twin.agent_control_v2.states.common import Idle, ListenAndRegisterMessages
from ofact.twin.agent_control_v2.states.initiator import (
    StoreCFP,
    LookUpCandidates,
    SendCFPs,
    CollectProposals,
    EvaluateProposals,
    SendProposalResponses,
)
from ofact.twin.agent_control_v2.utils.messaging_models import CFP, Proposal
from ofact.twin.agent_control_v2.agent_context.shared import ProposalStatus
from ofact.helpers import setup_dual_logger

# setup
logger = setup_dual_logger()  # get (or setup) logger


# =====================================================================================================================
# Initiator Creating CFP
# =====================================================================================================================
class InitiatorSendCFPStates(Enum):
    STORE = "STORE"
    LOOKUP = "LOOKUP"
    SEND = "SEND"
    FINAL = OneShotDigitalTwinFSMBehaviour.FINAL_STATE_NAME


class InitiatorSendCFPBehaviour(OneShotDigitalTwinFSMBehaviour, ABC):
    """
    Abstract one-shot FSMBehaviour that sends a Call for Proposal (CFP) to one or more recipients.

    This behaviour handles the dispatch lifecycle of a pre-constructed CFP:
        STORE → LOOKUP → SEND → FINAL

    Intended usage: A CFP is externally created (including ID, deadline, and metadata) and
    passed to this behaviour via constructor. This design ensures a clear separation between
    CFP creation (based on business logic) and dispatch (distribution and tick management).

    Subclasses do not need to implement any logic – all functionality is handled by the composed states.

    Execution flow:
        - STORE: Persist the CFP in NegotiationProgress (creates a new negotiation record).
        - LOOKUP: Determine suitable recipient(s) for this CFP (can be zero or more).
        - SEND: Send the CFP to all resolved recipients and register a tick wakeup for its deadline.
    """

    def __init__(self, cfp: CFP):
        """
        Initialize the behaviour with a fully constructed CFP object.

        :param cfp: The Call for Proposal to be sent, including ID, deadline, and all domain-relevant fields.
        """
        super().__init__()
        self._cfp = cfp

        # State: STORE → persist CFP in negotiation tracking (negotiation_progress)
        self.add_state(
            InitiatorSendCFPStates.STORE.value,
            StoreCFP(
                next_state=InitiatorSendCFPStates.LOOKUP.value,
                cfp=self._cfp,
            ),
            initial=True,
        )

        # State: LOOKUP → resolve recipients for the CFP
        self.add_state(
            InitiatorSendCFPStates.LOOKUP.value,
            LookUpCandidates(
                next_state=InitiatorSendCFPStates.SEND.value,
            ),
        )

        # State: SEND → send CFP to all recipients and schedule deadline tick
        self.add_state(
            InitiatorSendCFPStates.SEND.value,
            SendCFPs(
                next_state=self.FINAL_STATE_NAME,
                add_tick_request_fn=self.add_tick_request,
            ),
        )

        # Final state → no transitions beyond this point
        self.add_final_state()

        # Transitions (strictly linear – no loops allowed)
        self.add_transition(
            InitiatorSendCFPStates.STORE.value, InitiatorSendCFPStates.LOOKUP.value
        )
        self.add_transition(
            InitiatorSendCFPStates.LOOKUP.value, InitiatorSendCFPStates.SEND.value
        )
        self.add_transition_to_final(InitiatorSendCFPStates.SEND.value)

        logger.info(
            f"initialized behaviour {self.__class__.__name__}: {self.to_graphviz()}"
        )


# =====================================================================================================================
# Initiator evaluating incoming Proposals
# =====================================================================================================================


class InitiatorEvaluateProposalsStates(Enum):
    IDLE = "IDLE"
    LISTEN = "LISTEN"
    COLLECT = "COLLECT"
    EVALUATE = "EVALUATE"
    SEND = "SEND"
    FINAL = "FINAL"


class InitiatorEvaluateProposalsBehaviour(DigitalTwinFSMBehaviour, ABC):
    """
    Abstract FSMBehaviour for initiator agents evaluating incoming Proposals after a CFP round.

    Defines the evaluation lifecycle:
        IDLE → LISTEN → COLLECT → EVALUATE → SEND → IDLE

    Subclasses must implement:
        - evaluate_proposals_fn: add a rating per proposal

    :param body_cls: Pydantic model used to validate incoming Proposals.
    """

    def __init__(self, body_cls: Type[Proposal]):
        super().__init__()
        # State: IDLE → sends tick-request, waits for next decision point (e.g. CFP deadline)
        self.add_state(
            InitiatorEvaluateProposalsStates.IDLE.value,
            Idle(
                primary_state=InitiatorEvaluateProposalsStates.LISTEN.value,
                secondary_state=InitiatorEvaluateProposalsStates.FINAL.value,
                get_next_tick_request_fn=self.restart_tick_request_collection,
            ),
            initial=True,
        )

        # State: LISTEN → stores incoming Proposals
        self.add_state(
            InitiatorEvaluateProposalsStates.LISTEN.value,
            ListenAndRegisterMessages(
                expected_body_cls=body_cls,
                next_state=InitiatorEvaluateProposalsStates.COLLECT.value,
            ),
        )

        # State: COLLECT → checks for completeness and deadline
        self.add_state(
            InitiatorEvaluateProposalsStates.COLLECT.value,
            CollectProposals(
                add_tick_request_fn=self.add_tick_request,
                primary_state=InitiatorEvaluateProposalsStates.IDLE.value,
                secondary_state=InitiatorEvaluateProposalsStates.EVALUATE.value,
            ),
        )

        # State: EVALUATE → select best/wanted proposals from inbox
        self.add_state(
            InitiatorEvaluateProposalsStates.EVALUATE.value,
            EvaluateProposals(
                primary_state=InitiatorEvaluateProposalsStates.SEND.value,
                secondary_state=InitiatorEvaluateProposalsStates.IDLE.value,
                eval_fn=self.evaluate_proposals_fn,
            ),
        )

        # State: SEND → transmit all responses
        self.add_state(
            InitiatorEvaluateProposalsStates.SEND.value,
            SendProposalResponses(
                next_state=InitiatorEvaluateProposalsStates.IDLE.value,
            ),
        )

        # State: FINAL → kills the behaviour when simulation end condition occurred in Idle
        self.add_state(InitiatorEvaluateProposalsStates.FINAL.value, FinalState())

        # Transitions
        self.add_transition(
            InitiatorEvaluateProposalsStates.IDLE.value,
            InitiatorEvaluateProposalsStates.LISTEN.value,
        )
        self.add_transition(
            InitiatorEvaluateProposalsStates.IDLE.value,
            InitiatorEvaluateProposalsStates.FINAL.value,
        )
        self.add_transition(
            InitiatorEvaluateProposalsStates.LISTEN.value,
            InitiatorEvaluateProposalsStates.COLLECT.value,
        )
        self.add_transition(
            InitiatorEvaluateProposalsStates.COLLECT.value,
            InitiatorEvaluateProposalsStates.IDLE.value,
        )
        self.add_transition(
            InitiatorEvaluateProposalsStates.COLLECT.value,
            InitiatorEvaluateProposalsStates.EVALUATE.value,
        )
        self.add_transition(
            InitiatorEvaluateProposalsStates.EVALUATE.value,
            InitiatorEvaluateProposalsStates.SEND.value,
        )
        self.add_transition(
            InitiatorEvaluateProposalsStates.EVALUATE.value,
            InitiatorEvaluateProposalsStates.IDLE.value,
        )
        self.add_transition(
            InitiatorEvaluateProposalsStates.SEND.value,
            InitiatorEvaluateProposalsStates.IDLE.value,
        )

        logger.info(
            f"initialized behaviour {self.__class__.__name__}: {self.to_graphviz()}"
        )

    @abstractmethod
    def evaluate_proposals_fn(
        self, cfp: CFP, proposal_statuses: list[ProposalStatus]
    ) -> None:
        """
        Evaluates a list of proposals for a given Call for Proposal (CFP) and assigns a rating to each.

        This function is used by the initiator agent during the proposal evaluation phase of a FIPA ContractNet-based negotiation.
        It is called once per negotiation and must modify the given ProposalStatus.rating attributes in-place.

        The evaluation logic is context-specific and should assign a numeric `rating` to each proposal:
          - Proposals with a `rating` < 0 are considered unacceptable and will be excluded from further processing.
          - The proposal with the highest non-negative rating will later be accepted by the FSM logic.
        If all proposals are rated < 0 or left unrated, the negotiation is considered failed and dropped.

        :param cfp: The original call for proposals that triggered this negotiation. May contain constraints,
            preferences or meta-data used to evaluate proposals.
        :param proposal_statuses: Each Status contains a Status.proposal which needs evaluation.
            result of the evaluation must be written to Status.rating
        """
        pass
