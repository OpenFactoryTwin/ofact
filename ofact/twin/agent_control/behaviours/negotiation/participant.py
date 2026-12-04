"""
This file encapsulates the participant of the negotiation that respond to the planning of the initiator.
http://www.fipa.org/specs/fipa00037/SC00037J.html#_Toc26729693
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

import asyncio
from copy import deepcopy
import time
from typing import TYPE_CHECKING, Dict

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
from ofact.twin.agent_control.behaviours.basic import DigitalTwinCyclicBehaviour
from ofact.twin.agent_control.behaviours.env_release.process_executions_queue import (
    ProcessExecutionsOnHoldHandling,
)
from ofact.twin.agent_control.behaviours.negotiation.objects import (
    ResourceCallForProposal,
    Proposal,
    CallForProposal,
    PartCallForProposal,
    ProcessCallForProposal,
    ProcessGroupCallForProposal,
    ProcessExecutionsPathProposal,
)
from ofact.twin.agent_control.behaviours.planning.tree.process_executions_components import (
    ProcessExecutionsComponent,
)
from ofact.twin.agent_control.helpers.communication_objects import (
    CoordinationCO,
    ListCO,
    ObjectCO,
)
from ofact.twin.agent_control.helpers.debug_str import get_debug_str

from ofact.twin.utils import setup_dual_logger

logging = setup_dual_logger()
if TYPE_CHECKING:
    pass

# Module-Specific Constants
# logger = logging.getLogger("CNETParticipant")


def _get_proposals_to_schedule(requests):
    """Determines the proposals of the lowest level"""
    proposals_to_schedule = [
        proposal_to_schedule
        for cfp, proposals in requests.items()
        for proposal_to_schedule in _get_elements_to_schedule_sub(cfp, proposals)
        if proposal_to_schedule.status == Proposal.Status.OPEN
    ]

    proposals_to_reject = [
        proposal_to_schedule
        for cfp, proposals in requests.items()
        for proposal_to_schedule in _get_elements_to_schedule_sub(cfp, proposals)
        if proposal_to_schedule.status == Proposal.Status.REJECTED
    ]

    return proposals_to_schedule, proposals_to_reject


def _get_elements_to_schedule_sub(cfp, proposals):
    """Determines the proposals of the lowest level"""
    # PartProposals that did not have sub_proposals

    return [
        proposal
        for proposal in proposals
        if isinstance(cfp, ResourceCallForProposal) or not proposal.get_sub_proposals()
    ]


def _get_lowest_level_elements(elements_to_schedule):
    """
    Sort all process_executions_component towards frontier of the tree and aggregation of the frontier leaves
    :param elements_to_schedule: all process_executions_components (only the frontier is scheduled)
    :return: a separation in lowest_level_element and highest_level_elements
    """

    lowest_level_elements = []
    highest_level_elements = []
    for proposal_to_schedule in elements_to_schedule:
        if isinstance(proposal_to_schedule, ProcessExecutionsPathProposal):
            lower_level_elements, higher_level_elements = _determine_component_level(
                proposal_to_schedule
            )

            lowest_level_elements.extend(lower_level_elements)
            highest_level_elements.extend(higher_level_elements)

        else:
            highest_level_elements.append(proposal_to_schedule)

    return lowest_level_elements, highest_level_elements


def _determine_component_level(component_to_schedule):
    """
    Determines the component level for the component_to_schedule and for his lower leaves. (one level deeper)
    :param component_to_schedule: a process_executions_component
    :return: two lists (sorted in lower and higher level)
    """

    lower_level_elements = []
    higher_level_elements = []
    component_not_set = True
    if not component_to_schedule.process_executions_components:
        lower_level_elements.append(component_to_schedule)
        component_not_set = False

    for (
        process_executions_component
    ) in component_to_schedule.get_process_executions_components_lst():
        if process_executions_component.cfp_path != component_to_schedule.cfp_path:
            higher_level_elements.append(component_to_schedule)

        for (
            lower_process_executions_component
        ) in process_executions_component.get_process_executions_components_lst():
            if lower_process_executions_component.process_executions_components:
                continue
            if component_not_set:
                lower_level_elements.append(component_to_schedule)
                component_not_set = False
            lower_level_elements.append(lower_process_executions_component)

    return lower_level_elements, higher_level_elements


def _get_proposals_by_process_executions_components(
    proposals_to_schedule, alternatives
):
    proposals = list(set(alternatives).intersection(proposals_to_schedule))
    additional_components = list(set(alternatives).difference(proposals_to_schedule))
    return proposals, additional_components


class OpenRequests:
    def __init__(self):
        self.requests_met = {}
        self.requests_shelved = {}

    def add_request_met(self, negotiation_object, proposals):
        self.requests_met[negotiation_object] = proposals

    def add_request_shelved(self, negotiation_object, proposals):
        self.requests_shelved[negotiation_object] = proposals

    def get_requests_met(self):
        return self.requests_met

    def get_proposals_met_by_cfp(self, cfp):
        if cfp in self.requests_met:
            return self.requests_met[cfp]
        else:
            return None

    def get_proposals_shelved_by_cfp(self, cfp):
        if cfp in self.requests_shelved:
            return self.requests_shelved[cfp]
        else:
            return None

    def update_proposals_shelved(self, cfp, updated_proposals_list):
        self.requests_shelved[cfp] = updated_proposals_list

    def remove_proposals_request_met(self, proposals):
        """Remove the proposal from request met because of two possible reasons
        The proposals are passed to the refinement, or they are rejected"""

        requests_to_remove = []
        for cfp, request_proposals in self.requests_met.items():
            request_proposals = [
                proposal for proposal in request_proposals if proposal not in proposals
            ]
            self.requests_met[cfp] = request_proposals

            if not request_proposals:
                requests_to_remove.append(cfp)

        for cfp in requests_to_remove:
            del self.requests_met[cfp]

    def pop_requests_shelved_by_cfp(self, cfp):
        return self.requests_shelved.pop(cfp)

    def empty(self):
        return not (self.requests_met or self.requests_shelved)


class RoundFinishManagement:
    def __init__(self):
        self.finishing_opened = asyncio.Event()
        self.round_finished = None

    def set_round_finish_waiting(self):
        self.round_finished = asyncio.Event()

    def check_waiting_on_round_finish(self):
        if self.round_finished is not None:
            if not self.round_finished.is_set():
                return True
        return False

    def set_round_finished(self, before_waiting=False):
        if self.round_finished is not None:
            if not self.round_finished.is_set():
                if self.finishing_opened.is_set() or before_waiting:
                    self.round_finished.set()

    async def wait_until_finished(
        self, agent_name, proposals_to_accept, requests_shelved
    ):
        self.finishing_opened.set()
        # print(self.agent.name, "I")  # interim
        try:
            await asyncio.wait_for(self.round_finished.wait(), timeout=30)
        except TimeoutError:
            print("wait for timeout")

            print(
                agent_name,
                "TimeoutError",
                len(proposals_to_accept),
                len(requests_shelved),
            )
            print(list(proposals_to_accept.keys()))
            for i, pta in proposals_to_accept.items():
                print(
                    pta.call_for_proposal.client_object.process.name
                )  # VAP:brake disc rim brakes standard is True,
                print(pta.call_for_proposal.identification)
            # self.round_finished.set()
            # return
        self.finishing_opened.clear()
        # print(get_debug_str(self.agent.name, self.__class__.__name__) + f" Finished negotiation round")

    async def get_round_finished_status(self):
        try:
            await self.round_finished.wait()
        except TimeoutError:
            print("round_finished status request timed out")
        self.round_finished = None

        return True


class ParticipantBehaviour:
    request_cfp_template = {
        "metadata": {"performative": "cfp", "ontology": "CFP", "language": "OWL-S"}
    }
    rejected_proposal_template = {
        "metadata": {
            "performative": "reject-proposal",
            "ontology": "PLANNING_PROPOSAL",
            "language": "OWL-S",
        }
    }
    accepted_proposal_template = {
        "metadata": {
            "performative": "accept-proposal",
            "ontology": "PLANNING_PROPOSAL",
            "language": "OWL-S",
        }
    }
    coordination_inform_result_template = {
        "metadata": {
            "performative": "inform-result",
            "ontology": "COORDINATION",
            "language": "OWL-S",
        }
    }
    templates = [
        request_cfp_template,
        rejected_proposal_template,
        accepted_proposal_template,
        coordination_inform_result_template,
    ]

    metadata_conditions_lst = [
        {"performative": "cfp", "ontology": "CFP"},
        {"performative": "reject-proposal", "ontology": "PLANNING_PROPOSAL"},
        {"performative": "accept-proposal", "ontology": "PLANNING_PROPOSAL"},
        {"performative": "inform-result", "ontology": "COORDINATION"},
    ]

    @classmethod
    def get_templates(cls):
        return deepcopy(cls.templates)

    def __init__(self):
        open_requests = OpenRequests()

        self.round_finish_management = RoundFinishManagement()

        self._planning_phase = Planning(open_requests)
        self._scheduling_phase = Scheduling(open_requests)
        self._response_phase = Response()

        self.message_handling_func_mapper = {
            "cfp": self._planning_phase.collect_requests,
            "reject-proposal": self._scheduling_phase.react_on_rejected_proposal,
            "accept-proposal": self._scheduling_phase.react_on_accepted_proposal,
            "inform-result": self._scheduling_phase.react_on_coordination_response,
        }

    async def on_start(self, agent, connection_behaviour):
        self.process_executions_on_hold_handling = ProcessExecutionsOnHoldHandling(
            agent
        )

        # ✅ ÄNDERUNG: _background_tasks wird weitergegeben
        self._planning_phase.on_start(
            agent,
            connection_behaviour,
            self._scheduling_phase,
            connection_behaviour._background_tasks,
        )
        self._scheduling_phase.on_start(
            agent,
            self.process_executions_on_hold_handling,
            connection_behaviour,
            self._response_phase,
            self.round_finish_management,
            connection_behaviour._background_tasks,
        )
        self._response_phase.on_start(agent, self.round_finish_management)


class Planning:
    def __init__(self, open_requests):
        self.open_requests = open_requests

        self.requests_to_process: dict[int, dict] = {}
        self.request_method_mapper = {}
        self.agent = None
        self.connection_behaviour = None
        self._scheduling_phase = None
        self._round = None
        self._background_tasks = None

    def set_round(self, round):
        self._round = round

    def on_start(self, agent, connection_behaviour, scheduling_phase, background_tasks):
        self.agent = agent
        self.connection_behaviour = connection_behaviour
        self._scheduling_phase = scheduling_phase
        self._background_tasks = background_tasks

        if hasattr(self.agent, "ProcessRequest"):
            self.request_method_mapper[ProcessCallForProposal] = (
                self.agent.ProcessRequest.process_request
            )
        if hasattr(self.agent, "ResourceRequest"):
            self.request_method_mapper[ResourceCallForProposal] = (
                self.agent.ResourceRequest.process_request
            )
        if hasattr(self.agent, "PartRequest"):
            self.request_method_mapper[PartCallForProposal] = (
                self.agent.PartRequest.process_request
            )
        if hasattr(self.agent, "ProcessGroupRequest"):
            self.request_method_mapper[ProcessGroupCallForProposal] = (
                self.agent.ProcessGroupRequest.process_request
            )

    async def collect_requests(self, negotiation_objects, msg_sender):
        """
        Manage the request collection
        :param negotiation_objects: a list of negotiation objects - request
        that are necessary to perform the process
        :param msg_sender: Sender of the message (required by CNET)
        """
        for negotiation_object in negotiation_objects:
            same_objects = bool(
                [
                    request
                    for neg_obj_id, request in self.requests_to_process.items()
                    if neg_obj_id == negotiation_object.identification
                ]
            )
            if same_objects:
                continue

            request_information = {"negotiation_object": negotiation_object}
            self.requests_to_process[negotiation_object.identification] = (
                request_information
            )

            task = asyncio.create_task(
                self._process_planning_request(request_information)
            )

            if self._background_tasks is not None:
                self._background_tasks.add(task)
                task.add_done_callback(self._background_tasks.discard)

    async def _process_planning_request(self, request_dict):
        """Process the request for the current phase (after the end of the collection_phase)"""
        # print(f"[PLANNING {self.agent.name}] Processing CFP {request_dict['negotiation_object'].identification}")

        (
            successful,
            process_executions_components,
            proposals_to_reject,
        ) = await self.create_process_executions_paths_variants(
            request_dict["negotiation_object"]
        )

        if proposals_to_reject:
            await self._handle_rejected_proposals(list(set(proposals_to_reject)))

        request_dict = await self._process_request_results(
            successful, request_dict, process_executions_components
        )
        if request_dict["negotiation_object"].reference_cfp is None:
            first_order_cfp = True
        else:
            first_order_cfp = False

        del self.requests_to_process[request_dict["negotiation_object"].identification]

        if first_order_cfp:
            await self.agent.agents.set_planning_proposal_ended(
                self.agent.name, self._round
            )

            if not self.requests_to_process:
                self.agent.agents.set_planning_proposal_ended_eventually(self._round)

    # [Restliche Methoden bleiben gleich]
    async def create_process_executions_paths_variants(
        self, negotiation_object_request: CallForProposal
    ):
        if negotiation_object_request.__class__ not in self.request_method_mapper:
            raise NotImplementedError("Request type unknown")

        request_func = self.request_method_mapper[negotiation_object_request.__class__]
        (
            successful,
            process_executions_variants,
            proposals_to_reject,
        ) = await request_func(negotiation_object_request)

        return successful, process_executions_variants, proposals_to_reject

    async def _handle_rejected_proposals(self, proposals_to_reject):
        """Handle rejected proposals that come from the planning structure"""

        proposals_batch = proposals_to_reject.copy()
        for proposal in proposals_batch:
            if proposal.process_executions_components_parent:
                proposal.process_executions_components_parent.reject()  # ensure that the overall proposals are rejected

        proposals_batch_new = []
        all_proposals = []
        while proposals_batch:
            for proposal in proposals_batch:
                if (
                    proposal.overarching_proposal_rejected()
                    and not proposal.status == Proposal.Status.REJECTED
                ):
                    proposal.reject()
                    proposals_batch_new.extend(proposal.get_sub_proposals())
                    all_proposals.append(proposal)
                    # if not proposal.get_sub_proposals():
                    #     proposals_to_reject_lowest_level.append(proposal)
            proposals_batch = proposals_batch_new.copy()
            proposals_batch_new = []
        # all_proposals = list(set(all_proposals))
        # await self._scheduling_phase._send_refinement_updates(all_proposals, [])  # ToDo: not really decentral

        rejected_proposals_provider = {}
        proposals_to_reject_self = []

        proposals_to_completely_reject = (
            proposals_to_reject.copy()
        )  # if also the overarching proposal is to reject
        for proposal in proposals_to_reject:
            # if proposal.overarching_proposal_accepted():
            #     proposals_to_completely_reject.remove(proposal)
            #     continue

            # if proposal.provider == self.agent.name:
            #     proposals_to_reject_self.append(proposal)
            # else:
            rejected_proposals_provider.setdefault(proposal.provider, []).append(
                proposal
            )
        # print("Failed", len(proposals_to_completely_reject), len(proposals_to_reject))
        self.open_requests.remove_proposals_request_met(proposals_to_completely_reject)
        # if proposals_to_reject_self:
        #     await self._scheduling_phase.react_on_rejected_proposal(proposals_to_reject_self, self.agent.name)

        if rejected_proposals_provider:
            await self.connection_behaviour.reject_proposals_provider(
                rejected_proposals_provider
            )

    async def _process_request_results(
        self, successful, request_dict, process_executions_components_proposals
    ):
        """Process the results coming from planning  (tree)"""
        # print(self.agent.name, "Start")
        if not successful:
            # no proposal can be made because the administrated resources cannot perform the process or
            # did not want it
            await self._scheduling_phase._send_refuse(
                sender=request_dict["negotiation_object"].sender_name,
                negotiation_object=request_dict["negotiation_object"],
            )
            return request_dict

        # based on the ensured preconditions a proposal is created (if ensurance was successful)
        if request_dict["negotiation_object"].reference_cfp is None:
            self.open_requests.add_request_shelved(
                request_dict["negotiation_object"],
                process_executions_components_proposals,
            )

        else:
            # the proposal is sent to the requester
            await self._scheduling_phase._send_proposals(
                sender=request_dict["negotiation_object"].sender_name,
                proposals=process_executions_components_proposals,
            )

            self.open_requests.add_request_met(
                request_dict["negotiation_object"],
                process_executions_components_proposals,
            )
        # print(self.agent.name, "End")
        return request_dict


class Scheduling:
    def __init__(self, open_requests):
        self._coordination_result_object = None
        self._coordination_finished = asyncio.Event()

        self.requests_ready_for_proposal = {}
        self.requests_ready_for_refuse = {}

        self.open_requests = open_requests

        self.proposals_to_accept = {}

        self._ready_for_proposal_creation = asyncio.Event()
        self.proposals_evaluated: dict[CallForProposal, list[Proposal]] = {}

        self.agent = None
        self.connection_behaviour = None
        self.process_executions_on_hold_handling = None
        self.response_phase = None
        self._round_finish_management = None
        self._background_tasks = (
            None  # ✅ NEU: Falls Tasks in Scheduling erstellt werden
        )

    # ✅ ÄNDERUNG: background_tasks Parameter hinzugefügt
    def on_start(
        self,
        agent,
        process_executions_on_hold_handling,
        connection_behaviour,
        response_phase,
        round_finish_management,
        background_tasks,
    ):
        self.agent = agent
        self.connection_behaviour = connection_behaviour

        self.process_executions_on_hold_handling = process_executions_on_hold_handling
        self.response_phase = response_phase

        self._round_finish_management = round_finish_management
        self._background_tasks = background_tasks  # ✅ Speichern

    # [process_scheduling bleibt gleich]

    async def process_scheduling(self):

        proposals_to_refuse, proposals_to_update = await self._schedule()

        # print(get_debug_str(self.agent.name, self.__class__.__name__) + f" Scheduling finished")
        # print(get_debug_str(self.agent.name, self.__class__.__name__) +
        #       f" {proposals_to_refuse}, {proposals_to_update}, {proposals_unchanged}")
        # print("Partial schedules: ", self.agent.name, [proposal.cfp_path for proposal in proposals_to_update])
        await self._send_refinement_updates(proposals_to_refuse, proposals_to_update)

        # print(get_debug_str(self.agent.name, self.__class__.__name__) + f" Interim negotiation")

        self._ready_for_proposal_creation.clear()
        if not self.open_requests.empty():
            a = [
                (cfp.identification, [p.identification for p in proposals])
                for cfp, proposals in self.open_requests.requests_met.items()
            ]
            b = [
                (cfp.identification, [p.identification for p in proposals])
                for cfp, proposals in self.open_requests.requests_shelved.items()
            ]
            # print(self.agent.name, "Wait", a, b)
            await self.ready_for_proposal_creation()
            # print(get_debug_str(self.agent.name, self.__class__.__name__) + f" Ready for proposal creation")

        # print(get_debug_str(self.agent.name, self.__class__.__name__) + f" Interim I negotiation")
        if self.requests_ready_for_proposal or self.requests_ready_for_refuse:
            await self._process_shelved_proposals()
        # print(self.agent.name, "SF")

        return (
            self.proposals_to_accept,
            self.open_requests.requests_shelved,
        )  # only for debugging and waiting

    async def _schedule(self):
        """Trigger the scheduling process for processes be possible on the resources administrated
        Firstly it is checked if one or more processes be possible to schedule on the resource
        If only one process is scheduled on the resource it did not need to be scheduled from a coordinator
        (that take also other schedule shares from other agents)"""

        requests_met = self.open_requests.get_requests_met()
        proposals_to_schedule, proposals_to_reject = _get_proposals_to_schedule(
            requests_met
        )

        lowest_level_elements, higher_level_elements = _get_lowest_level_elements(
            proposals_to_schedule
        )

        # print(get_debug_str(self.agent.name, self.__class__.__name__), "Start scheduling")
        # print(self.agent.name, len(lowest_level_elements))
        (
            alternatives_to_refuse,
            alternatives_to_update,
            alternatives_new,
        ) = await self._coordinate_scheduling_elements(lowest_level_elements)
        # print(self.agent.name, len(alternatives_to_refuse), len(alternatives_to_update))

        proposals_new = self._create_proposals_coordination(alternatives_new)

        # translation to proposals
        proposals_to_schedule_set = set(proposals_to_schedule)
        proposals_to_refuse, additional_components_to_refuse = (
            _get_proposals_by_process_executions_components(
                proposals_to_schedule_set, alternatives=alternatives_to_refuse
            )
        )
        proposals_to_update, additional_components_to_update = (
            _get_proposals_by_process_executions_components(
                proposals_to_schedule_set, alternatives=alternatives_to_update
            )
        )
        # proposals_to_refuse += proposals_to_reject  # Maybe it is possible to do it before
        for proposal in proposals_to_refuse:
            proposal.reject()

        return proposals_to_refuse, proposals_to_update

    async def _coordinate_scheduling_elements(
        self, process_execution_elements_to_schedule
    ):
        """Send a coordination request to the scheduler if needed"""

        await self._send_coordination_request(process_execution_elements_to_schedule)

        (
            alternatives_to_refuse,
            alternatives_to_update,
            alternatives_new,
        ) = await self._wait_for_coordination_response()

        return alternatives_to_refuse, alternatives_to_update, alternatives_new

    async def _send_coordination_request(self, process_executions_components):
        """Send the process_executions_components to a central coordination institution"""

        if "coordinator_agent" not in self.agent.address_book:
            raise Exception("coordinator_agent not in address_book")

        coordinator_name = self.agent.address_book["coordinator_agent"]

        msg_content = CoordinationCO(
            process_executions_components=process_executions_components,
            resources_preferences=self.agent.preferences,
        )

        # object not json serializable
        await self.agent.send_msg(
            behaviour=self.connection_behaviour,
            receiver_list=[coordinator_name],
            msg_body=msg_content,
            message_metadata={
                "performative": "request",
                "ontology": "COORDINATION",
                "language": "OWL-S",
            },
        )

    def _create_proposals_coordination(self, alternatives_coordination_new):
        """Create new proposal based on process_executions_components coming from the coordinator_agent"""

        if alternatives_coordination_new:
            raise NotImplementedError

        proposals_coordination = []
        return proposals_coordination

    # ✅ ÄNDERUNG: msg_sender Parameter hinzugefügt
    async def react_on_coordination_response(
        self, process_executions_components_d: dict, msg_sender
    ):
        """Receive a message from the coordinator agent and pass them to another method
        (_wait_for_coordination_response) though set_result

        :param msg_sender: Sender of the message (required by CNET)
        """
        self._coordination_result_object = process_executions_components_d
        self._coordination_finished.set()

    async def _wait_for_coordination_response(self):
        """Wait for the coordination response"""
        self._coordination_finished.clear()
        await self._coordination_finished.wait()
        # print(self.agent.name, "ready")
        alternatives_to_refuse = self._coordination_result_object["REFUSED"]
        alternatives_to_update = self._coordination_result_object["UPDATED"]
        alternatives_new = self._coordination_result_object["NEW"]

        self._coordination_result_object = None

        return alternatives_to_refuse, alternatives_to_update, alternatives_new

    async def _send_refinement_updates(self, proposals_to_refuse, proposals_to_update):
        """Send the refinement updates to the initiator"""

        if proposals_to_refuse:
            await self._send_refinement_update(
                proposals=proposals_to_refuse,
                performative="refuse-proposal",
                ontology="PLANNING_PROPOSAL",
            )
        if proposals_to_update:
            await self._send_refinement_update(
                proposals=proposals_to_update,
                performative="update-proposal",
                ontology="PLANNING_PROPOSAL",
            )
            self.proposals_to_accept |= {
                proposal.identification: proposal for proposal in proposals_to_update
            }
            # print(self.agent.name, "accepted", len(self.proposals_to_accept))

        self.open_requests.remove_proposals_request_met(
            proposals_to_refuse + proposals_to_update
        )

    async def _send_refinement_update(self, proposals, performative, ontology):

        # summary per sender
        sender_name_proposals = {}
        for proposal in proposals:
            sender_name_proposals.setdefault(
                proposal.call_for_proposal.sender_name, []
            ).append(proposal)

        # send
        for receiver, proposals in sender_name_proposals.items():
            # print(get_debug_str(self.agent.name, self.__class__.__name__) +
            #       f" Proposal IDs ({performative}): ", [p.identification for p in proposals])

            proposals_communication_object = ListCO(proposals)
            # object not json serializable
            await self.agent.send_msg(
                behaviour=self.connection_behaviour,
                receiver_list=[receiver],
                msg_body=proposals_communication_object,
                message_metadata={
                    "performative": performative,
                    "ontology": ontology,
                    "language": "OWL-S",
                },
            )

    async def ready_for_proposal_creation(self):
        """ready_for_proposal_creation means that the planning phase is already finished and
        the proposals can be created (right?)"""
        self._ready_for_proposal_creation = asyncio.Event()
        await self._ready_for_proposal_creation.wait()

    async def update_response(self, cfp, proposals, type_):
        """
        method only for passing to the initiator behaviour
        Normally used from the scheduler (or even though from the planning phase) back to the first call for proposal
        """

        # print(get_debug_str(self.agent.name, self.__class__.__name__) + f" Proposal to {type_}: ",
        #       [proposal.identification for proposal in proposals])

        # if type_ == "REFUSE":
        #     await self._refuse_sub_proposals(proposals)

        # print("Start update", cfp.identification)

        if cfp is None:
            return

        negotiation_object_refinement_needed, shelved = (
            self._get_negotiation_object_refinement_needed(cfp)
        )

        if negotiation_object_refinement_needed is None:
            return

        new_proposals_evaluated = {proposal: type_ for proposal in proposals}
        self.proposals_evaluated.update(new_proposals_evaluated)

        # if all sub_proposals in proposals_evaluated merge them
        sub_proposals = set(
            sub_proposal
            for proposal in negotiation_object_refinement_needed
            for sub_proposal in proposal.get_sub_proposals()
        )
        proposals_available = set(self.proposals_evaluated.keys())
        # check if all sub_proposals are available
        all_proposals_available = sub_proposals.issubset(proposals_available)
        # print(self.agent.name, "update response", len(sub_proposals), all_proposals_available)
        if not all_proposals_available:
            return

        proposals_to_refuse, proposals_to_update = self._get_proposals_to_response(
            negotiation_object_refinement_needed, type_
        )

        if not shelved:
            await self._send_refinement_updates(
                proposals_to_refuse, proposals_to_update
            )

        # else:
        #     # remove the proposals from self.requests_shelved or self.requests_met
        #     for proposal_to_refuse in proposals_to_refuse:
        #         # print(f"Remove proposal with ID: {proposal_to_refuse.identification}")
        #         if proposal_to_refuse in negotiation_object_refinement_needed:
        #             negotiation_object_refinement_needed.remove(proposal_to_refuse)

        # print(self.agent.name, self.requests_met, self.requests_shelved)
        proposals_shelved = self.open_requests.get_proposals_shelved_by_cfp(cfp)
        if proposals_shelved is not None:  # from shelved to ready_for_proposal
            request_proposals_to_remove = proposals_shelved

            if request_proposals_to_remove:
                # ToDo: testing in bigger scenarios
                # workaround if the planning process failed
                proposals_to_reject = [
                    proposal
                    for proposal in request_proposals_to_remove
                    if not proposal.acceptable()
                ]

                if proposals_to_reject:
                    new_proposals_shelved = list(
                        set(request_proposals_to_remove).difference(
                            set(proposals_to_reject)
                        )
                    )
                    self.open_requests.update_proposals_shelved(
                        cfp, new_proposals_shelved
                    )

                    # print("Case - not possible")
                    # await self._refuse_sub_proposals(proposals_to_reject)
                    if request_proposals_to_remove:
                        self.requests_ready_for_refuse[cfp] = (
                            self.open_requests.pop_requests_shelved_by_cfp(cfp)
                        )

                    else:
                        self.requests_ready_for_proposal[cfp] = (
                            self.open_requests.pop_requests_shelved_by_cfp(cfp)
                        )

                else:
                    self.requests_ready_for_proposal[cfp] = (
                        self.open_requests.pop_requests_shelved_by_cfp(cfp)
                    )

            else:
                self.requests_ready_for_refuse[cfp] = (
                    self.open_requests.pop_requests_shelved_by_cfp(cfp)
                )
                if proposals_to_refuse:
                    await self._refuse_sub_proposals(proposals_to_refuse)

                # if len(request_shelved["proposals"]) == 1:
                #     requests_to_remove.append(request_shelved)
                #     self.requests_ready_for_proposal.append(request_shelved)

        if self.open_requests.empty():
            if not self._ready_for_proposal_creation.is_set():
                self._ready_for_proposal_creation.set()

    def _get_negotiation_object_refinement_needed(self, cfp):
        """Determine if the cfp and the respective proposals can be found in met or shelved"""

        proposals_met = self.open_requests.get_proposals_met_by_cfp(cfp)
        if proposals_met is not None:
            negotiation_object_refinement_needed = proposals_met
            shelved = False
            return negotiation_object_refinement_needed, shelved

        proposals_shelved = self.open_requests.get_proposals_shelved_by_cfp(cfp)
        if proposals_shelved is not None:
            negotiation_object_refinement_needed = proposals_shelved
            shelved = True

        else:
            print(self.agent.name, "Debug", cfp.identification)
            return None, True

        return negotiation_object_refinement_needed, shelved

    async def _refuse_sub_proposals(self, proposals):
        # the way down

        proposals_to_refuse_down = {}
        for proposal in proposals:
            proposal.reject()

            for sub_proposal in proposal.get_sub_proposals():
                if sub_proposal not in self.proposals_evaluated:
                    # check if all parents rejected
                    sub_proposal.reject()
                    proposals_to_refuse_down.setdefault(
                        sub_proposal.provider, []
                    ).append(sub_proposal)
                elif self.proposals_evaluated[sub_proposal] != "REFUSE":
                    sub_proposal.reject()
                    proposals_to_refuse_down.setdefault(
                        sub_proposal.provider, []
                    ).append(sub_proposal)

        if proposals_to_refuse_down:
            await self.connection_behaviour.reject_proposals_provider(
                proposals_to_refuse_down
            )

    def _get_proposals_to_response(self, proposals, type_):
        # update if necessary
        proposals_to_refuse = []
        proposals_to_update = []

        if type_ == "REFUSE":
            proposals_to_refuse = proposals
            for proposal in proposals:
                proposal.reject()

        elif type_ == "UPDATE":
            proposals_to_update = proposals

        return proposals_to_refuse, proposals_to_update

    async def _process_shelved_proposals(self):
        """The possible_proposals build the basis for the shelved_proposals"""

        for negotiation_object, proposals in self.requests_ready_for_proposal.items():
            # the proposal is sent to the requester
            # print("Proposals", negotiation_object.sender_name, len(proposals))
            # print("Accept:", negotiation_object.sender_name)
            await self._send_proposals(
                sender=negotiation_object.sender_name, proposals=proposals
            )

        for negotiation_object, proposals in self.requests_ready_for_refuse.items():
            # print("Reject:", negotiation_object.sender_name, len(proposals))
            if len(proposals) > 0:
                print("Exception")
                raise Exception
            # print("Refuse:", negotiation_object.sender_name)
            await self._send_refuse(
                sender=negotiation_object.sender_name,
                negotiation_object=negotiation_object,
            )

        self.requests_ready_for_proposal = {}
        self.requests_ready_for_refuse = {}

    async def _send_proposals(self, sender, proposals):
        # store the negotiation_object in the agent_model
        list_communication_object = ListCO(proposals)
        msg_content = list_communication_object

        # object not json serializable
        await self.agent.send_msg(
            behaviour=self.connection_behaviour,
            receiver_list=[sender],
            msg_body=msg_content,
            message_metadata={
                "performative": "propose",
                "ontology": "PLANNING_PROPOSAL",
                "language": "OWL-S",
            },
        )

    async def _send_refuse(self, sender, negotiation_object):
        """Refuse a call for proposal because no proposal can be built or is not wished to build"""
        communication_object = ObjectCO(negotiation_object)
        msg_content = communication_object

        # object not json serializable
        await self.agent.send_msg(
            behaviour=self.connection_behaviour,
            receiver_list=[sender],
            msg_body=msg_content,
            message_metadata={
                "performative": "refuse",
                "ontology": "PLANNING_PROPOSAL",
                "language": "OWL-S",
            },
        )

    # ✅ ÄNDERUNG: msg_sender Parameter hinzugefügt
    async def react_on_rejected_proposal(self, rejected_proposals, msg_sender):
        """React on a rejected proposal by contacting the participant agents

        :param msg_sender: Sender of the message (required by CNET)
        """
        # print(get_debug_str(self.agent.name, self.__class__.__name__) +
        #       f" React on reject: {[rejected_proposal.identification for rejected_proposal in rejected_proposals]}")

        rejected_proposals = list(set(rejected_proposals))
        await self.reject_sub_proposals(rejected_proposals)

        new_rejected_proposals = [
            (msg_sender, rejected_proposal)  # ✅ msg_sender verwenden
            for rejected_proposal in rejected_proposals
            if rejected_proposal.type == ProcessExecutionsComponent.Type.STANDARD
        ]
        self.response_phase.rejected_proposals += new_rejected_proposals

        # print(self.agent.name, "Rejection-", len(self.open_requests.requests_met),
        #       len(self.open_requests.requests_shelved))
        self.open_requests.remove_proposals_request_met(rejected_proposals)

        # print(self.agent.name, "Rejection", len(self.open_requests.requests_met),
        #       len(self.open_requests.requests_shelved))
        if self.open_requests.empty():
            if not self._ready_for_proposal_creation.is_set():
                self._ready_for_proposal_creation.set()

        if new_rejected_proposals:
            if self._round_finish_management.check_waiting_on_round_finish():
                await self.process_executions_on_hold_handling.request_process_executions_available()

        for proposal in rejected_proposals:
            if proposal.identification in self.proposals_to_accept:
                del self.proposals_to_accept[proposal.identification]

        if not self.proposals_to_accept:
            self._round_finish_management.set_round_finished()

        return rejected_proposals

    async def reject_sub_proposals(self, rejected_proposals):
        """Reject the sub proposals"""

        supporter_proposals = {}
        for rejected_proposal in rejected_proposals:
            for proposal in rejected_proposal.get_sub_proposals():
                if (
                    not proposal.overarching_proposal_rejected()
                    or proposal.overarching_proposal_accepted()
                ):
                    continue

                proposal.reject()

                supporter_proposals.setdefault(proposal.provider, []).append(proposal)

        # print(get_debug_str(self.agent.name, self.__class__.__name__) +
        #       f" Rejected sub proposals "
        #       f"{[proposal.identification for _, proposals in supporter_proposals.items() for proposal in proposals]}")

        await self.connection_behaviour.reject_proposals_provider(supporter_proposals)

    # ✅ ÄNDERUNG: msg_sender Parameter hinzugefügt
    async def react_on_accepted_proposal(self, accepted_proposals, msg_sender):
        """React on an accepted proposal

        :param msg_sender: Sender of the message (required by CNET)
        """
        proposals_process_executions_creation = [
            accepted_proposal
            for accepted_proposal in accepted_proposals
            if accepted_proposal.call_for_proposal.reference_cfp is None
        ]

        if proposals_process_executions_creation:
            await self._send_process_executions(proposals_process_executions_creation)

        await self.accept_sub_proposals(accepted_proposals)

        self.open_requests.remove_proposals_request_met(accepted_proposals)
        # print(self.agent.name, "Acceptance", len(self.open_requests.requests_met),
        #       len(self.open_requests.requests_shelved))
        if self.open_requests.empty():
            if not self._ready_for_proposal_creation.is_set():
                self._ready_for_proposal_creation.set()

        new_accepted_proposals = [
            (msg_sender, accepted_proposal)
            for accepted_proposal in accepted_proposals
            if accepted_proposal.type == ProcessExecutionsComponent.Type.STANDARD
        ]
        self.response_phase.accepted_proposals += new_accepted_proposals

        if new_accepted_proposals:
            if self._round_finish_management.check_waiting_on_round_finish():
                await self.process_executions_on_hold_handling.request_process_executions_available()

        for proposal in accepted_proposals:
            if proposal.identification in self.proposals_to_accept:
                del self.proposals_to_accept[proposal.identification]
        if not self.proposals_to_accept:
            self._round_finish_management.set_round_finished()

        return accepted_proposals

    async def _send_process_executions(self, proposals_process_executions_creation):
        """Send accepted_proposals to the requester"""

        receiver_process_executions = {}
        for proposal in proposals_process_executions_creation:
            # print("Accepted",
            #       proposal.goal_item.process.name,
            #       [resource.name for resource in proposal.goal_item.get_resources()])

            process_executions = proposal.get_process_executions(type_="ACCEPTED")
            receiver_process_executions.setdefault(
                proposal.call_for_proposal.sender_name, []
            ).extend(process_executions)

        for receiver, process_executions in receiver_process_executions.items():
            process_executions_co = ListCO(process_executions)
            msg_content = process_executions_co

            await self.agent.send_msg(
                behaviour=self.connection_behaviour,
                receiver_list=[receiver],
                msg_body=msg_content,
                message_metadata={
                    "performative": "inform",
                    "ontology": "PROPOSAL",
                    "language": "OWL-S",
                },
            )

    async def accept_sub_proposals(self, accepted_proposals):
        """Accept sub_proposals"""

        supporter_proposals = {}
        for accepted_proposal in accepted_proposals:
            for (
                proposal
            ) in accepted_proposal.get_sub_proposals():  # ToDo: only the open ones?
                if proposal.status == Proposal.Status.OPEN:
                    if proposal.acceptable():
                        proposal.accept()

                if (
                    proposal.status == Proposal.Status.ACCEPTED
                    and proposal.type.name != "CONNECTOR"
                ):
                    supporter_proposals.setdefault(proposal.provider, []).append(
                        proposal
                    )

        await self.connection_behaviour.accept_proposals_provider(supporter_proposals)


class Response:
    def __init__(self):
        self.accepted_proposals = []
        self.rejected_proposals = []

        self.agent = None
        self.round_finish_management = None

    def on_start(self, agent, round_finish_management):
        self.agent = agent

        self.round_finish_management = round_finish_management

    async def process_response(self, proposals_to_accept, requests_shelved):
        # print(get_debug_str(self.agent.name, self.__class__.__name__) + f" Interim II negotiation",
        #       len(self.proposals_to_accept))

        if not proposals_to_accept:
            # print(self.agent.name, "Set result nor")
            self.round_finish_management.set_round_finished(before_waiting=True)
            # print(self.agent.name, "Done")
            return

        await self.round_finish_management.wait_until_finished(
            agent_name=self.agent.name,
            proposals_to_accept=proposals_to_accept,
            requests_shelved=requests_shelved,
        )
        # print(self.agent.name, "Done")

    def get_results(self) -> tuple[Dict, Dict]:
        """
        A callback function that provides the results of the negotiation.
        :return accepted_proposals: a list of requester_agent_name: the name of the agent that planning
        the process_executions_components and process_executions_components: the specified process_executions_components
        from the accepted_proposal
        if a proposal is accepted - else negotiation failed
        """
        # take the elements from the list
        accepted_proposals_lst, self.accepted_proposals = (
            self.accepted_proposals.copy(),
            [],
        )
        rejected_proposals_lst, self.rejected_proposals = (
            self.rejected_proposals.copy(),
            [],
        )

        accepted_proposals = {}
        for requester_agent_jid, proposal in accepted_proposals_lst:
            if isinstance(
                proposal.call_for_proposal, ResourceCallForProposal
            ) or isinstance(proposal.call_for_proposal, PartCallForProposal):
                if isinstance(requester_agent_jid, str):
                    provider_agent_name = requester_agent_jid
                else:
                    provider_agent_name = requester_agent_jid.localpart
                accepted_process_executions = (
                    proposal.get_participating_process_executions(type_="ACCEPTED")
                )
                accepted_proposals.setdefault(provider_agent_name, []).extend(
                    accepted_process_executions
                )
        # print(self.agent.name, "Accepted",
        #       [(process_execution.identification, process_execution.process.name)
        #        for process_execution in accepted_process_executions])

        self._handle_reservations(accepted_proposals_lst)

        rejected_proposals = {}
        for requester_agent_jid, proposal in rejected_proposals_lst:
            if isinstance(
                proposal.call_for_proposal, ResourceCallForProposal
            ) or isinstance(proposal.call_for_proposal, PartCallForProposal):
                if isinstance(requester_agent_jid, str):
                    provider_agent_name = requester_agent_jid
                else:
                    provider_agent_name = requester_agent_jid.localpart

                rejected_process_executions = [
                    process_execution
                    for process_execution in proposal.get_participating_process_executions(
                        type_="REJECTED"
                    )
                ]
                rejected_proposals.setdefault(provider_agent_name, []).extend(
                    rejected_process_executions
                )

        if not (accepted_proposals or rejected_proposals):
            return accepted_proposals, rejected_proposals
        if self.agent.new_process_executions_available is not None:
            if not self.agent.new_process_executions_available.is_set():
                self.agent.new_process_executions_available.set()
        return accepted_proposals, rejected_proposals

    def _handle_reservations(self, proposals_to_schedule):
        resources_time_slots = self._get_resources_time_slots(proposals_to_schedule)
        parts_time_slots = [
            (
                accepted_proposal.goal_item,
                provider,
                accepted_proposal.call_for_proposal.issue_id,
                accepted_proposal.get_final_time_slot(),
            )
            for provider, accepted_proposal in proposals_to_schedule
            if isinstance(accepted_proposal.call_for_proposal, PartCallForProposal)
        ]
        self.agent.reserve_time_slots(resources_time_slots)
        self.agent.reserve_parts(parts_time_slots)

    def _get_resources_time_slots(self, new_accepted_proposals):
        """Create the input to schedule process in the availability_plans"""
        # directly creating a dataframe
        resources_time_slots = []
        for provider, accepted_proposal in new_accepted_proposals:
            if not isinstance(
                accepted_proposal.call_for_proposal, ResourceCallForProposal
            ):
                continue
            # print(accepted_proposal.goal.identification, accepted_proposal.process_execution_id)
            resource = accepted_proposal.goal_item
            resources_time_slots.append(
                (
                    resource,
                    provider,
                    accepted_proposal.process_execution_id,
                    accepted_proposal.call_for_proposal.order.identification,
                    accepted_proposal.call_for_proposal.issue_id,
                    accepted_proposal.get_final_time_slot(),
                )
            )

            # used for the transport access (find later a better solution)
            sub_components = accepted_proposal.get_process_executions_components_lst()
            if not sub_components:
                continue

            for sub_component in sub_components:
                process_execution_components = (
                    sub_component.get_process_executions_components_lst()
                )
                for process_executions_component in process_execution_components:
                    if (
                        process_executions_component.status == Proposal.Status.REJECTED
                    ):  #  ToDo: Why it is open?
                        continue
                    resource = process_executions_component.goal_item
                    resources_time_slots.append(
                        (
                            resource,
                            provider,
                            process_executions_component.process_execution_id,
                            accepted_proposal.call_for_proposal.order.identification,
                            accepted_proposal.call_for_proposal.issue_id,
                            process_executions_component.get_final_time_slot(),
                        )
                    )

        return resources_time_slots
