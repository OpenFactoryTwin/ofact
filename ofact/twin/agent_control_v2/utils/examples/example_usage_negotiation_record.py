from uuid import uuid4
from ofact.twin.agent_control_v2.utils.messaging_models import (
    ProcessExecutionCFP,
    ProcessExecutionProposal,
)
from ofact.twin.agent_control_v2.agent_context.shared import NegotiationProgress

# 1. Setup context
ctx = NegotiationProgress(owner_agent_id="agent_initiator")

# 2. Initiator Case: Agent erstellt CFP
cfp_initiator = ProcessExecutionCFP(
    subject="welding_task_A",
    cfp_id=uuid4(),
    sender_id="agent_initiator",
    deadline_tick=100,
    preferred_tick_window=(80, 95),
)
neg_id_1 = ctx.add_record(cfp_initiator)

# 3. Proposal von externem Agenten "erhalten"
proposal_1 = ProcessExecutionProposal(
    proposal_id=uuid4(),
    sender_id="agent_beta",
    cfp_id=cfp_initiator.cfp_id,
    proposed_tick_window=(85, 90),
    metadata={"cost": 42.0, "quality": "high"},
)
ctx.add_proposal(proposal_1)

# 4. Responder Case: Externer CFP empfangen
cfp_responder = ProcessExecutionCFP(
    subject="painting_task_B",
    cfp_id=uuid4(),
    sender_id="external_agent",
    deadline_tick=150,
    preferred_tick_window=(120, 140),
)
neg_id_2 = ctx.add_record(cfp_responder, is_initiator=False)

# 5. Proposal wird angenommen (vom Initiator)
ctx.set_proposal_decision(neg_id_1, proposal_1.sender_id)

# 6. Beispiel für get_records() – nur Initiator-Seite
initiator_records = ctx.get_records(initiator=True)
print("\n--- Initiator Records Only ---")
for k, v in initiator_records.items():
    print(f"{k}: {v}")

# 7. Finaler Dump
print("\n--- Dump Negotiation Records ---")
print(ctx)
