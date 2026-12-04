
## Adding Custom Decision Logic to an Agent

To implement domain-specific behavior in agents, you subclass existing FSM-based behaviors and override 
 the required decision functions. This allows you to plug in your own decision logic without modifying the base architecture.

### Example: Participant Agent Responding to CFPs

Use the abstract behavior `ParticipantCFPResponseBehaviour` as a base. 
It defines a full lifecycle for responding to CFPs using a structured FSM:

```text
IDLE → LISTEN → EVALUATE → BUILD → SEND → IDLE
```

To use it, subclass and implement:

* `eval_cfp_fn(cfp)` – decide whether to respond to a CFP
* `build_proposal_fn(cfp)` – generate a proposal if accepted

Each agent using this behavior will automatically:

1. Wake up via the TimeProvider (IDLE)
2. Listen for new CFP messages (LISTEN)
3. Evaluate each CFP (EVALUATE)
4. Generate proposals if accepted (BUILD)
5. Send proposals (SEND)

using the injected code that you implemented.
