---
status: as-is
verified: 2026-11-02
---

<!-- This file was developed with AI assistance. -->

# 11. Risks and technical debt

## 11.1 Systemic limits (paradigm-induced)

| Risk | Impact | Assessment |
|------|--------|------------|
| No globally optimal schedule | Throughput loss in tightly coupled scenarios | Conscious trade-off for autonomy |
| High message overhead | Runtime/network load for large systems | Consequence of recursive CFP chains and speculative branches |
| Assumption "well-behaved agents" | No tolerance for failure, non-response, misbehaviour | **High risk** for production operation |

## 11.2 Technical debt / open blocks

State after the MVP epics E-012 … E-017 (2026-11-01). Closed since the thesis:
`OrderProgress` and `LocalSchedule` exist; decisions are rule based and
configurable; actual-PEs come back through the Simulation Execution v2
(started / finished / failed); retries and failure reasons exist; scenarios are
YAML files (ADR 0021); the v2 test suite covers the agents, the engine and the
change handler; t_shirt runs end to end (20/20 orders).

| Debt | Impact | Priority |
|------|--------|----------|
| No ResourceRequests (planning tree) | Further resources of other agents can only be `dispatched` by the execution | Medium |
| Dispatched transporters are not relocated | A box's AGV "jumps" to the box; travel time missing | Medium |
| Deviation feedback (delay within tolerance) not sent to the agents | Agents learn about delays only through failures | Medium |
| Agents do not write the `Order` (release / delivery dates) | WIP must be counted with `ACTIVE_ORDER_AGENTS`; StateModel-based KPIs miss order dates | Medium |
| SPADE knowledge base is agent-wide; v2 send FSMs bind their own context, the protected base `behaviours/initiator.py` does not | Direct users of the base FSM must not run two in parallel | Medium |
| OPA `periodic` trigger polls every tick while orders wait; `event` (t_shirt default since 2026-11-02) does not poll. FSM state machinery still dominates the profile | Polling cost only in `periodic` mode; the GATE_DUEDATE tick/datetime unit mix is unverified for datetime planned starts | Low |
| Initiator states scan all negotiation records per pass | Cost grows with open negotiations | Low |
| Benchmark target value not set; fair baseline (both runs end when the orders are done): v2 2.3 s vs v1 3.6 s (WIP 3), 61 vs 120 messages per order, mean lead time v2 +3 % (WIP 3) / +8 % (WIP 4) | Performance claim measured, no target yet (E-016 T-0112, T-0126) | Low |

## 11.3 Outlook / planned measures

1. ResourceRequests (resource pools: done, ADR 0023)
2. Relocation of dispatched resources, stochastic durations and disturbances
3. Profile-driven optimisation of the FSM step overhead (event-driven OPA
   trigger: done 2026-11-02)
4. Benchmark target value (fair v1 vs v2 baseline, E-016 T-0126); scenario
   configurator page in `ofact_ui` (T-0115)
5. Plug in and compare advanced agent types (RL, hybrid heuristics,
   resource-specific policies); pilot in the IoT Factory of the HSBI
