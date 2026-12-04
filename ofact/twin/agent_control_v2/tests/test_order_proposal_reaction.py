# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the OrderAgent's release acceptance (OrderProposalReaction).

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_order_proposal_reaction.py
"""

from types import SimpleNamespace
from uuid import uuid4

from ofact.twin.agent_control_v2.agent_context.order import OrderProgress
from ofact.twin.agent_control_v2.behaviours.order import (
    RELEASE_SUBJECT,
    OrderProposalReaction,
)
from ofact.twin.agent_control_v2.utils.messaging_models import EntityRequestCFP

OA_JID = "order_agent_7@localhost"


def _accepted_release():
    behaviour = OrderProposalReaction()
    behaviour.agent = SimpleNamespace(
        name="order_agent_7",
        jid=OA_JID,
        order_progress=OrderProgress(owner_agent_id="order_agent_7"),
        time_provider=SimpleNamespace(current_tick=3),
        get=lambda key: None,
    )
    cfp = EntityRequestCFP(
        subject=RELEASE_SUBJECT,
        cfp_id=uuid4(),
        sender_id="opa@localhost",
        deadline_tick=10,
        target_location="",
    )
    behaviour.handle_accepted(cfp, proposal=None)
    return behaviour


def test_accepted_release_creates_order_record():
    behaviour = _accepted_release()
    assert len(list(behaviour.agent.order_progress.iter_records())) == 1


def test_accepted_release_wakes_own_agent_in_current_tick():
    behaviour = _accepted_release()
    request = behaviour.restart_tick_request_collection()
    assert request.wake_targets_immediately == [OA_JID]
