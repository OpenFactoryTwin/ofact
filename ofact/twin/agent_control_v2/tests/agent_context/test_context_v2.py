# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Tests for the v2 changes of the agent context (shared, order, resource, order_pool).

Plain unittest (runs under pytest as well).
"""

import unittest
from uuid import uuid4

from ofact.twin.agent_control_v2.agent_context.order import (
    OrderKind,
    OrderOutcome,
    OrderProgress,
    ValueAddedProcessState,
)
from ofact.twin.agent_control_v2.agent_context.order_pool import OrderPoolContext
from ofact.twin.agent_control_v2.agent_context.resource import (
    ScheduledProcessExecutionState,
    LocalSchedule,
    TimeWindow,
)
from ofact.twin.agent_control_v2.agent_context.shared import NegotiationProgress
from ofact.twin.agent_control_v2.utils.messaging_models import (
    EntityRequestCFP,
    EntityRequestProposal,
    PriorityChart,
    ValueAddedProcessNode,
    ProcessExecutionCFP,
)


def _pe_cfp():
    return ProcessExecutionCFP(
        subject="assemble",
        cfp_id=uuid4(),
        sender_id="oa@x",
        deadline_tick=10,
        preferred_tick_window=(0, 100),
    )


def _supply_cfp():
    return EntityRequestCFP(
        subject="part",
        cfp_id=uuid4(),
        sender_id="ra@x",
        deadline_tick=10,
        target_location="s1",
    )


def _apc():
    """a -> c, b -> c (a and b parallel, c needs both)."""
    return PriorityChart(
        product_configuration_id="t",
        vaps={
            1: ValueAddedProcessNode(id=1, name="a", successors=[3]),
            2: ValueAddedProcessNode(id=2, name="b", successors=[3]),
            3: ValueAddedProcessNode(id=3, name="c", predecessors=[1, 2]),
        },
    )


class ParticipantProposalDecisionTest(unittest.TestCase):
    def test_participant_marks_own_proposal_addressed_by_jid(self):
        np = NegotiationProgress("order_agent_1")  # owner id is the agent name
        cfp_id = np.add_record(_supply_cfp(), is_initiator=False)
        np.add_proposal(
            EntityRequestProposal(
                proposal_id=uuid4(),
                sender_id="order_agent_1@localhost",
                cfp_id=cfp_id,
                delivery_tick=0,
            )
        )
        np.set_proposal_decision(cfp_id, "order_agent_1@localhost")
        proposal = np.get_record(cfp_id).proposals["order_agent_1@localhost"]
        self.assertTrue(proposal.accepted)


class NegotiationBranchTreeTest(unittest.TestCase):
    def setUp(self):
        self.np = NegotiationProgress("ra")
        self.parent = self.np.add_record(_pe_cfp(), is_initiator=False)

    def test_child_is_linked_both_ways(self):
        child = self.np.add_record(_supply_cfp(), parent_id=self.parent)
        self.assertEqual(self.np.get_record(self.parent).child_ids, [child])
        self.assertEqual(self.np.get_record(child).parent_id, self.parent)

    def test_unknown_parent_raises(self):
        with self.assertRaises(KeyError):
            self.np.add_record(_supply_cfp(), parent_id=uuid4())

    def test_open_then_covered(self):
        cfp = _supply_cfp()
        child = self.np.add_record(cfp, parent_id=self.parent)
        self.assertTrue(self.np.children_open(self.parent))
        self.assertFalse(self.np.children_covered(self.parent))
        self.np.add_proposal(
            EntityRequestProposal(
                proposal_id=uuid4(), sender_id="oa@x", cfp_id=child, delivery_tick=5
            )
        )
        self.np.set_proposal_decision(child, "oa@x", accepted=True)
        self.assertFalse(self.np.children_open(self.parent))
        self.assertTrue(self.np.children_covered(self.parent))

    def test_dropped_child_is_decided_but_not_covered(self):
        child = self.np.add_record(_supply_cfp(), parent_id=self.parent)
        self.np.drop(child)
        self.assertFalse(self.np.children_open(self.parent))
        self.assertFalse(self.np.children_covered(self.parent))

    def test_no_children_is_covered(self):
        self.assertTrue(self.np.children_covered(self.parent))

    def test_accept_cfp_sets_accepted(self):
        self.np.accept_cfp(self.parent)
        self.assertTrue(self.np.get_record(self.parent).accepted)


class OrderProgressTest(unittest.TestCase):
    def setUp(self):
        self.op = OrderProgress("oa")
        self.oid = uuid4()
        self.request_id = uuid4()
        self.op.add_record(
            self.oid,
            _apc(),
            current_tick=0,
            kind=OrderKind.CUSTOMER,
            requester_id="opa@x",
            request_id=self.request_id,
        )

    def _request_and_award(self, limit=None, tick=1):
        candidates = self.op.get_possible_vaps(self.oid, limit=limit)
        mapping = {c.instance_id: uuid4() for c in candidates}
        self.op.mark_vaps_requested(self.oid, mapping, tick)
        self.op.end_planning_cycle(self.oid, list(mapping), tick)
        return candidates, mapping

    def test_requester_is_stored(self):
        record = self.op.get_record(self.oid)
        self.assertEqual(
            (record.requester_id, record.request_id), ("opa@x", self.request_id)
        )

    def test_parallel_vaps_in_flight(self):
        candidates, _ = self._request_and_award(limit=2)
        self.assertEqual({c.vap_name for c in candidates}, {"a", "b"})
        self.assertEqual(len(self.op.get_record(self.oid).in_flight), 2)

    def test_order_candidates_decide_before_the_limit(self):
        candidates = self.op.get_possible_vaps(
            self.oid, limit=1, order_candidates=lambda c: list(reversed(c))
        )
        self.assertEqual([c.vap_name for c in candidates], ["b"])

    def test_without_order_candidates_the_vap_id_order_stays(self):
        candidates = self.op.get_possible_vaps(self.oid, limit=1)
        self.assertEqual([c.vap_name for c in candidates], ["a"])

    def test_request_ahead_while_in_flight(self):
        self._request_and_award(limit=1)  # "a" in flight
        candidates = self.op.get_possible_vaps(self.oid)  # must not crash, offers "b"
        self.assertEqual([c.vap_name for c in candidates], ["b"])

    def test_nothing_to_request_is_not_finished(self):
        self._request_and_award(limit=2)
        self.assertEqual(self.op.get_possible_vaps(self.oid), [])
        self.assertIsNone(self.op.is_finished(self.oid))

    def test_find_in_flight_by_negotiation(self):
        candidates, mapping = self._request_and_award(limit=1)
        record, instance = self.op.find_in_flight(mapping[candidates[0].instance_id])
        self.assertEqual((record.order_id, instance.vap_name), (self.oid, "a"))

    def test_full_run_is_done(self):
        _, mapping = self._request_and_award(limit=2)
        for instance_id in mapping:
            self.op.set_vap_result(
                self.oid, instance_id, completed=True, current_tick=5
            )
        _, mapping = self._request_and_award()  # "c" now eligible
        for instance_id in mapping:
            self.op.set_vap_result(
                self.oid, instance_id, completed=True, current_tick=9
            )
        self.assertEqual(self.op.is_finished(self.oid), OrderOutcome.DONE)

    def test_retry_budget_turns_failure_into_failed(self):
        _, mapping = self._request_and_award(limit=1)
        (instance_id,) = mapping
        self.op.set_vap_result(
            self.oid, instance_id, completed=False, current_tick=3, retry_budget=1
        )
        self.assertIsNone(self.op.is_finished(self.oid))  # one retry left
        _, mapping = self._request_and_award(limit=1)
        self.op.set_vap_result(
            self.oid, instance_id, completed=False, current_tick=6, retry_budget=1
        )
        failed = self.op.get_record(self.oid).vap_progress[1][0]
        self.assertEqual(failed.state, ValueAddedProcessState.FAILED)
        self.assertEqual(self.op.is_finished(self.oid), OrderOutcome.FAILED)

    def test_postponed_candidates_back_to_eligible(self):
        candidates = self.op.get_possible_vaps(self.oid)
        mapping = {c.instance_id: uuid4() for c in candidates}
        self.op.mark_vaps_requested(self.oid, mapping, 1)
        self.op.end_planning_cycle(self.oid, [], 2)  # nothing awarded
        record = self.op.get_record(self.oid)
        self.assertEqual(record.active_candidates, [])
        self.assertTrue(
            all(c.state == ValueAddedProcessState.ELIGIBLE for c in candidates)
        )

    def test_set_vap_executing_v1_api(self):
        candidates = self.op.get_possible_vaps(self.oid)
        mapping = {c.instance_id: uuid4() for c in candidates}
        self.op.mark_vaps_requested(self.oid, mapping, 1)
        self.op.set_vap_executing(self.oid, candidates[0].instance_id, 2)
        record = self.op.get_record(self.oid)
        self.assertEqual(
            record.executing_instance.instance_id, candidates[0].instance_id
        )
        self.assertEqual(candidates[1].state, ValueAddedProcessState.ELIGIBLE)


class ResourceStateReservationTest(unittest.TestCase):
    def setUp(self):
        self.rs = LocalSchedule("ra")
        self.window = TimeWindow(start=10, end=20)  # half-open: ticks 10..19 (ADR 0024)

    def test_reservation_blocks_the_window(self):
        self.rs.reserve_time_window(
            "cfp1", self.window, valid_until=5, requester_id="oa@x"
        )
        self.assertEqual(self.rs.get_possible_time_windows(10, 20, 10), [])
        with self.assertRaises(ValueError):
            self.rs.book_time_window("cfp2", self.window)

    def test_commit_keeps_requester_and_becomes_due(self):
        self.rs.reserve_time_window(
            "cfp1", self.window, valid_until=5, requester_id="oa@x"
        )
        scheduled_pe = self.rs.commit_process_execution("cfp1")
        self.assertEqual(
            (scheduled_pe.state, scheduled_pe.requester_id, scheduled_pe.valid_until),
            (ScheduledProcessExecutionState.PENDING, "oa@x", None),
        )
        self.assertEqual(self.rs.get_due_process_executions(10), [scheduled_pe])

    def test_expired_reservation_frees_the_window(self):
        self.rs.reserve_time_window("cfp1", self.window, valid_until=5)
        self.assertEqual(len(self.rs.release_expired(6)), 1)
        self.assertEqual(len(self.rs.get_possible_time_windows(10, 20, 10)), 1)
        with self.assertRaises(ValueError):
            self.rs.commit_process_execution("cfp1")  # too late

    def test_one_tick_window_can_be_booked(self):
        window = self.rs.get_possible_time_windows(5, 100, 1)[0]
        scheduled_pe = self.rs.book_time_window("cfp1", window)
        self.assertEqual(scheduled_pe.duration_planned, 1)  # T-0129

    def test_reserved_is_not_due(self):
        self.rs.reserve_time_window("cfp1", self.window, valid_until=50)
        self.assertEqual(self.rs.get_due_process_executions(15), [])

    def test_cancel_frees_and_pop_drops_cancelled(self):
        self.rs.reserve_time_window("cfp1", self.window, valid_until=50)
        self.rs.cancel_process_execution("cfp1")
        self.assertEqual(len(self.rs.get_possible_time_windows(10, 20, 10)), 1)
        self.assertEqual(self.rs.pop_done_process_executions(), [])
        self.assertIsNone(self.rs.find_process_execution_by_cfp("cfp1"))


class OrderPoolContextTest(unittest.TestCase):
    def test_new_fields_and_reset(self):
        ctx = OrderPoolContext()
        ctx.released[42] = "oa@x"
        ctx.release_requested = True
        ctx.reset()
        self.assertEqual((ctx.released, ctx.release_requested), ({}, False))


if __name__ == "__main__":
    unittest.main()
