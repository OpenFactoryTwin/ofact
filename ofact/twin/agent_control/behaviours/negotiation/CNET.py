"""
This file encapsulates the negotiators. A negotiator is responsible to negotiate on behalf of an agent to fulfill his
interests.
http://www.fipa.org/specs/fipa00037/SC00037J.html#_Toc26729693
"""

# Imports Part 1: Standard Imports

from __future__ import annotations

import asyncio
from abc import ABCMeta
import time
from typing import TYPE_CHECKING

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports

from ofact.twin.agent_control.behaviours.basic import DigitalTwinCyclicBehaviour
from ofact.twin.agent_control.behaviours.negotiation.initiator import InitiatorBehaviour
from ofact.twin.agent_control.behaviours.negotiation.participant import (
    ParticipantBehaviour,
)

if TYPE_CHECKING:
    from ofact.twin.agent_control.behaviours.negotiation.objects import (
        CallForProposal,
        Proposal,
    )

# Module-Specific Constants

from ofact.twin.utils import setup_dual_logger

logging = setup_dual_logger()


class CNETNegotiationBehaviour(DigitalTwinCyclicBehaviour, metaclass=ABCMeta):
    """Interface/ manager between the initiator and the participant behaviour"""

    ALL_METADATA_CONDITIONS = InitiatorBehaviour.metadata_conditions_lst

    def __init__(
        self,
        negotiation_time_limit,
        collection_phase_period: float,
        collection_volume_limit: int,
    ):
        super(CNETNegotiationBehaviour, self).__init__()
        self.behaviours = {}

        self._round = None
        self._cfp_received = False

        self.behaviour_configs = [
            (
                InitiatorBehaviour,
                {
                    "connection_behaviour": self,
                    "negotiation_time_limit": negotiation_time_limit,
                },
            ),
            (ParticipantBehaviour, {}),  # Keine collection_phase_period mehr nötig
        ]

        self.InitiatorBehaviour = None
        self.ParticipantBehaviour = None

        self.response_subscriptions_providers = {}
        self.response_subscriptions_callback = {}
        self.proposals = {}

        self._listener_task = None
        self._running = False

        self._background_tasks = set()

    def get_all_templates(self) -> list[dict]:
        """Get all templates from CNET and sub-behaviours"""
        all_templates = []

        if self.InitiatorBehaviour:
            all_templates.extend(InitiatorBehaviour.get_templates())
        if self.ParticipantBehaviour:
            all_templates.extend(ParticipantBehaviour.get_templates())

        return all_templates

    async def on_start(self):
        """Start central listener and participant loop"""
        await super().on_start()

        if self.InitiatorBehaviour is None or self.ParticipantBehaviour is None:
            self.initialize_sub_behaviours()

        # ✅ ÄNDERUNG: _background_tasks wird weitergegeben
        await self.ParticipantBehaviour.on_start(
            agent=self.agent, connection_behaviour=self
        )

        self._running = True
        self._listener_task = asyncio.create_task(self._central_message_listener())

    def initialize_sub_behaviours(self):
        """Create sub-behaviours as components (not SPADE behaviours)"""
        for behaviour_class, input_param_dict in self.behaviour_configs:
            behaviour = behaviour_class(**input_param_dict)
            behaviour.agent = self.agent

            if InitiatorBehaviour.__name__ == behaviour.__class__.__name__:
                self.InitiatorBehaviour = behaviour
            elif ParticipantBehaviour.__name__ in behaviour.__class__.__name__:
                self.ParticipantBehaviour = behaviour

    async def on_end(self):
        """Stop central listener and participant loop"""
        self._running = False

        if self._listener_task:
            self._listener_task.cancel()
            try:
                await self._listener_task
            except asyncio.CancelledError:
                pass

        await super().on_end()

    async def _central_message_listener(self):
        """Central listener that routes messages to correct sub-behaviour"""
        all_metadata_conditions = type(self).ALL_METADATA_CONDITIONS

        print(
            f"[CNET ROUTER {self.agent.name}] Listening for: {all_metadata_conditions}"
        )

        while self._running:
            try:
                msg_result = await self.agent.receive_msg(
                    behaviour=self,
                    timeout=0.5,
                    metadata_conditions_lst=all_metadata_conditions,
                )

                if msg_result is not None and isinstance(msg_result, tuple):
                    msg_content, msg_sender, msg_ontology, msg_performative = msg_result

                    # try:
                    #     ids = [p.identification for p in msg_content] if hasattr(msg_content, '__iter__') else []
                    # except:
                    #     ids = None
                    # print(f"[CNET ROUTER {self.agent.name} {time.time()}] "
                    #       f"Received {msg_performative} from {msg_sender}: {ids}")

                    await self._route_message(
                        msg_content, msg_sender, msg_ontology, msg_performative
                    )

            except asyncio.CancelledError:
                print(f"[CNET ROUTER {self.agent.name}] Listener cancelled")
                break
            except Exception as e:
                print(f"[CNET ROUTER {self.agent.name}] Error: {e}")
                import traceback

                traceback.print_exc()
                await asyncio.sleep(0.1)

        print(f"[CNET ROUTER {self.agent.name}] Listener stopped")

    async def run(self):
        await asyncio.sleep(1)  # keep alive

    async def _route_message(
        self, msg_content, msg_sender, msg_ontology, msg_performative
    ):
        """Route message to correct behaviour(s)"""

        if msg_ontology == "PLANNING_PROPOSAL":
            if msg_performative in [
                "propose",
                "refuse",
                "refuse-proposal",
                "update-proposal",
            ]:
                handler = self.InitiatorBehaviour.message_handling_func_mapper.get(
                    msg_performative
                )
            elif msg_performative in ["reject-proposal", "accept-proposal"]:
                handler = self.ParticipantBehaviour.message_handling_func_mapper.get(
                    msg_performative
                )
            else:
                return

        else:
            return

        task = asyncio.create_task(handler(msg_content, msg_sender))
        # print(self.agent.name, msg_performative, msg_content)

        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def get_round_finished_status(self):
        return await self.ParticipantBehaviour.round_finish_management.get_round_finished_status()

    async def trigger_refinement_update(self, cfp, proposals, type_):
        """Done from the initiator on the way back to the order"""
        await self.ParticipantBehaviour._scheduling_phase.update_response(
            cfp, proposals, type_
        )

    def negotiation_round_finished_info(self):
        """Check if the negotiation round is finished"""
        if self.ParticipantBehaviour:
            return self.ParticipantBehaviour.round_finished.is_set()
        else:
            return False

    def get_results(self) -> tuple[dict, dict]:
        return self.ParticipantBehaviour._response_phase.get_results()

    def convert_providers(self, providers):
        """Find digital twin objects or strings in the address and return the respective agent jid"""
        if not providers:
            return []
        if isinstance(providers[0], str):
            return providers

        providers = list(set([self._get_providers(provider) for provider in providers]))
        return providers

    def _get_providers(self, provider):
        if provider in self.InitiatorBehaviour.agent.address_book:
            return self.InitiatorBehaviour.agent.address_book[provider]
        else:
            return self.InitiatorBehaviour.agent.address_book[provider.entity_type]

    def transport_call_for_proposal(self, cfp, providers):
        if not isinstance(providers[0], str):
            providers = self.convert_providers(providers)

        self.response_subscriptions_providers.setdefault(cfp.identification, []).extend(
            providers
        )
        if cfp.identification not in self.response_subscriptions_callback:
            self.response_subscriptions_callback[cfp.identification] = asyncio.Event()

    async def call_for_proposal(
        self, call_for_proposals: CallForProposal | list[CallForProposal], providers
    ):
        """Initiate call for proposal"""

        if not isinstance(call_for_proposals, list):
            call_for_proposals = [call_for_proposals]
        if not isinstance(providers[0], str):
            providers = self.convert_providers(providers)

        for call_for_proposal in call_for_proposals:
            self.response_subscriptions_providers.setdefault(
                call_for_proposal.identification, []
            ).extend(providers)
            if (
                call_for_proposal.identification
                not in self.response_subscriptions_callback
            ):
                self.response_subscriptions_callback[
                    call_for_proposal.identification
                ] = asyncio.Event()

        await self.InitiatorBehaviour.call_for_proposal(call_for_proposals, providers)

    async def await_callback(
        self, call_for_proposal_identifications, behaviour_name="No Name"
    ):
        """Wait for a response of a call for proposal or a proposal made"""

        if not call_for_proposal_identifications:
            return []

        callbacks_to_await = [
            self.response_subscriptions_callback[call_for_proposal_id].wait()
            for call_for_proposal_id in call_for_proposal_identifications
        ]

        try:
            await asyncio.wait_for(asyncio.gather(*callbacks_to_await), timeout=20.0)
        except asyncio.TimeoutError:
            print("CNET Timeout error")
        proposals = []

        for call_for_proposal_identification in call_for_proposal_identifications:
            if call_for_proposal_identification in self.proposals:
                proposals += self.proposals[call_for_proposal_identification]
                del self.proposals[call_for_proposal_identification]
            else:
                del self.response_subscriptions_providers[
                    call_for_proposal_identification
                ]
                del self.response_subscriptions_callback[
                    call_for_proposal_identification
                ]

        return proposals

    def store_proposal(self, proposals: list[Proposal], provider):
        """Store the proposal means also to record that the proposal is there for further processing"""

        if not proposals:
            return

        if type(provider) != str:
            provider = provider.localpart

        cfp_ids = []
        for proposal in proposals:
            call_for_proposal_id = proposal.call_for_proposal.identification
            self.proposals.setdefault(call_for_proposal_id, []).append(
                (proposal, provider)
            )
            cfp_ids.append(call_for_proposal_id)

        for cfp_id in set(cfp_ids):
            self._set_call_for_proposal_called(cfp_id, provider)

    def record_call_for_proposal_refuse(
        self, call_for_proposal: CallForProposal, provider
    ):
        """Record call for proposal as refused (provider will deliver no proposal)"""

        if type(provider) != str:
            provider = provider.localpart
        self._set_call_for_proposal_called(call_for_proposal.identification, provider)

    def _set_call_for_proposal_called(self, call_for_proposal_id: int, provider):
        """Set the call for proposal as called"""

        if call_for_proposal_id not in self.response_subscriptions_providers:
            return

        if provider in self.response_subscriptions_providers[call_for_proposal_id]:
            self.response_subscriptions_providers[call_for_proposal_id].remove(provider)

        if not self.response_subscriptions_providers[call_for_proposal_id]:
            try:
                self.response_subscriptions_callback[call_for_proposal_id].set()
            except asyncio.exceptions.InvalidStateError:
                print(f"InvalidStateError: {call_for_proposal_id}")

    async def accept_proposal(self, proposals):
        """Accept a proposal - Mark the proposal as accepted and send a notice"""

        accepted_proposals_provider = {}
        for proposal in proposals:
            accepted_proposals_provider.setdefault(proposal.provider, []).append(
                proposal
            )
            proposal.accept()

        await self.accept_proposals_provider(accepted_proposals_provider)

    async def reject_proposal(self, proposals):
        """Reject a proposal - Mark the proposal as reject and send a notice"""

        rejected_proposals_provider = {}
        for proposal in proposals:
            rejected_proposals_provider.setdefault(proposal.provider, []).append(
                proposal
            )
            proposal.reject()

        await self.reject_proposals_provider(rejected_proposals_provider)

    async def accept_proposals_provider(self, accepted_proposals_provider):
        return await self.InitiatorBehaviour.accept_proposals_provider(
            accepted_proposals_provider
        )

    async def reject_proposals_provider(self, rejected_proposals_provider):
        return await self.InitiatorBehaviour.reject_proposals_provider(
            rejected_proposals_provider
        )


class ProviderCNETNegotiationBehaviour(CNETNegotiationBehaviour):
    ALL_METADATA_CONDITIONS = (
        InitiatorBehaviour.metadata_conditions_lst
        + ParticipantBehaviour.metadata_conditions_lst
    )

    async def run(self):
        """phased based - participant related"""
        # print(f"[PARTICIPANT {self.agent.name}] Start participant")

        # 1. Sync
        await self._sync()

        # 2. Phase 1 Ende abwarten (MIT GRACE PERIOD)
        await self._wait_for_phase_end(phase_1=True)

        # print(f"[PARTICIPANT {self.agent.name}] Phase 1 ended, Round {self._round}: CFP received={self._cfp_received}")

        if self._cfp_received:
            self.agent.EnvInterface.pre_reaction = False
            self.agent.agents.in_end_negotiation(self._round, self.agent.name)
            self.ParticipantBehaviour.round_finish_management.set_round_finish_waiting()

            end_negotiation_task = asyncio.create_task(self._end_negotiation())

            # Phase 2
            await self._wait_for_phase_end(phase_1=False)

            await end_negotiation_task

            await self.ParticipantBehaviour.process_executions_on_hold_handling.request_process_executions_available(
                round_ended=True
            )
        else:
            if (
                self.agent.agents.get_current_round()[1]
                == self.agent.agents.max_round_cycles - 1
            ):
                # last cycle of the round
                if self.agent.reaction_expected:
                    self.agent.reaction_expected = False
                    await self.agent.change_handler.go_on(agent_name=self.agent.name)
                else:
                    self.agent.EnvInterface.pre_reaction = True

            self.agent.agents.not_in_end_negotiation(self._round, self.agent.name)

        # print(f"[PARTICIPANT {self.agent.name}] Round {self._round} finished, ready for next")

        self._cfp_received = False

    async def _wait_for_phase_end(self, phase_1: bool):
        """Warte auf Phase-Ende mit Fallback für nicht-initialisierte Runden"""
        if phase_1:
            # ✅ 2. Warte auf Phase-Ende-Signal (MIT KeyError-Handling!)
            try:
                await self.agent.agents.get_planning_proposal_ended_status(self._round)
            except KeyError:
                # FALLBACK: Round was not initialized → keine CFPs erwartet
                # print(f"[WAIT {self.agent.name}] Round {self._round} not initialized - "
                #       f"no CFPs expected in this round")
                # print(f"[PARTICIPANT {self.agent.name}] Phase 1 ended for Round {self._round}")
                return
            except Exception as e:
                print(f"[WAIT {self.agent.name}] ERROR waiting for phase end: {e}")
                import traceback

                traceback.print_exc()
                return

            if self._background_tasks:
                max_wait = 2.0

                done, pending = await asyncio.wait(
                    self._background_tasks,
                    timeout=max_wait,
                    return_when=asyncio.ALL_COMPLETED,
                )

                if pending:
                    print(
                        f"[WAIT {self.agent.name}] WARNING: {len(pending)} tasks still running!"
                    )

        else:
            # Phase 2
            try:
                await self.get_round_finished_status()
            except Exception as e:
                print(f"[WAIT {self.agent.name}] ERROR in phase 2: {e}")
                import traceback

                traceback.print_exc()

    async def _sync(self):
        """Sync rounds of negotiation"""
        # print(self.agent.name, "Sync")
        self._round, skip_complete_round = await self.agent.agents.ready_for_next_round(
            self.agent.name
        )
        self.ParticipantBehaviour._planning_phase.set_round(self._round)

    async def _end_negotiation(self):
        # print(self.agent.name, "Start")
        (
            proposals_to_accept,
            requests_shelved,
        ) = await self.ParticipantBehaviour._scheduling_phase.process_scheduling()
        await self.ParticipantBehaviour._response_phase.process_response(
            proposals_to_accept, requests_shelved
        )

    async def _route_message(
        self, msg_content, msg_sender, msg_ontology, msg_performative
    ):
        """Route message to correct behaviour(s)"""

        if msg_ontology == "CFP":
            # print(f"[DEBUG {self.agent.name}] CFP received in round {self._round}, setting flag to True")
            self._cfp_received = True
            handler = self.ParticipantBehaviour.message_handling_func_mapper.get(
                msg_performative
            )

        elif msg_ontology == "PLANNING_PROPOSAL":
            if msg_performative in [
                "propose",
                "refuse",
                "refuse-proposal",
                "update-proposal",
            ]:
                handler = self.InitiatorBehaviour.message_handling_func_mapper.get(
                    msg_performative
                )
            elif msg_performative in ["reject-proposal", "accept-proposal"]:
                handler = self.ParticipantBehaviour.message_handling_func_mapper.get(
                    msg_performative
                )
            else:
                return

        elif msg_ontology == "COORDINATION":
            handler = self.ParticipantBehaviour.message_handling_func_mapper.get(
                msg_performative
            )

        else:
            return

        task = asyncio.create_task(handler(msg_content, msg_sender))
        # print(self.agent.name, msg_performative, msg_content)

        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
