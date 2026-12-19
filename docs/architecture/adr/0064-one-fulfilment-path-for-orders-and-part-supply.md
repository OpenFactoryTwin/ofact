<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0064. One fulfilment path for Orders and part supply in the Order Agent

- Status: accepted (2026-12-19, user)
- Date: 2026-12-19
- Affects:
    - `ofact/twin/agent_control_v2/utils/messaging_models.py` (`EntityRequestCFP`: items, destination, due tick)
    - `ofact/twin/agent_control_v2/agents/order_pool.py` (release request with item and destination)
    - `ofact/twin/agent_control_v2/behaviours/resource.py` (one supply request per VAP)
    - `ofact/twin/agent_control_v2/behaviours/order.py` (both requests through one fulfilment path)
    - new `ofact/twin/agent_control_v2/services/fulfilment.py` (the steps as a service)
- Related: ADR 0022 (carrier binding), ADR 0029 (retry after free capacity)
- Epic: E-034; picture `docs/assets/imgs/agent_control_v2/unified_entity_request.svg`

## Context

The Order Agent answers two requests with the same message (`EntityRequestCFP`) but on two separate code paths in
`OrderCFPResponder`, chosen by the subject:

- the **release** of an Order by the Order Pool Agent (`release_order`): one Order, no destination, no time; the
  check always accepts; Work Order resolution and execution follow after the acceptance;
- the **supply** of a part for a Resource Agent (`supply_<type>`): one part per request and one request per missing
  unit; the agent finds the part, requests its transport and answers with the delivery time.

The two paths share no code, the same idea (can I deliver it, what do I have to do, do it, report) is written twice,
`kit_policy` has no set to act on, and a VAP that misses several parts opens several negotiations.

## Decision

1. **One request format.** An `EntityRequestCFP` carries
    - `items`: a set of requested items; each item is an **entity type with an amount**, optionally bound to a
      concrete part (`part_id`) or Order (`order_identification`). The binding is needed today because a main part
      keeps its entity type while it is processed (a printed t-shirt has the type of a blank one); it can be dropped
      once entity types reflect the state;
    - `destination_ids`: the resources the items must reach, i.e. the last resource of the Processes (supply: the
      station of the VAP; release: the resources that can run the last VAP of the Order, filled at the release);
    - `due_tick`: the planned delivery date of the Order, or the latest start of the VAP.

    The old single fields `part_id` and `target_location_id` on the request are replaced by the items and
    `destination_ids`.
2. **The release** is a set of one Order (one item: the product entity type, amount 1, bound to the Order).
3. **The supply** of a Resource Agent is one request per VAP with all missing items; equal entity types are merged
    into one item with an amount.
4. **One fulfilment path** in the Order Agent, with the same steps for both kinds of request:

    | Step | Order (sales) | Part supply |
    |---|---|---|
    | 1 In stock? | no (the product does not exist yet) | where is the part? |
    | 2.0 Produce: derive a Work Order from the VAPs | from the Feature Pool | not built: refuse (as today) |
    | 2.1 Transport to the destination: derive the transport Processes | not derived up front: when the Resource Agent of a VAP misses the main part, it sends a supply request (right column) | transport Process to the destination |
    | 3 Work Order resolution: batch or split | one Work Order, no batching | one transport per item, no batching |
    | 4 Work Order execution | request the VAPs | request the transports |
    | 5 Completion | completion report | record the result of the transport |

    The steps live in a service (`services/fulfilment.py`) with one strategy per kind of request; the behaviours only
    call it. Kind-specific differences stay inside the strategy, e.g. the release is answered before steps 2 to 4,
    the supply after its transport is negotiated.
5. **Partial sets:** all or nothing (`kit_policy: ALL_OR_NOTHING`), which is today's behaviour; one delivery tick for
    the set, the latest of its items.
6. **No behaviour change.** The t_shirt and bicycle_world event logs stay identical; runtime is measured before and
    after (A/B).

## Consequences

- Positive: one place for each step, the same names in code and documentation, steps testable without agents;
  fewer supply negotiations when a VAP misses several parts; the request already carries what later checks need
  (set, destination, time).
- Negative: the message format changes (all constructors, including tests); the release resolves the last VAP of
  the Order once more (cost measured, cached per product if noticeable).
- Not covered: producing a missing part (step 2 for supply), batching and splitting (step 3), partial sets, sets of
  several Orders; each is a later decision.

## Implementation (E-034, 2026-12-19)

- Request format and one supply request per VAP (T-0359); the release destination is cached per product
  configuration (`WorkOrderResolver.final_destination_ids`).
- `services/fulfilment.py` holds steps 1 to 3 of both kinds and the promised delivery tick (T-0360); the Work Order
  execution of the Order (steps 4 and 5) stays in `behaviours/order.py`.
- The event logs of t_shirt and bicycle_world are identical to the state before; the runtime A/B shows no difference
  beyond the run-to-run spread. In both scenarios a VAP misses at most one part, so the merged request does not
  reduce the number of negotiations there.

## Alternatives considered

- **Keep two paths, only document them in parallel:** no code change, but the duplication and the missing set stay.
- **Keep `part_id` as an alias next to the items:** smaller diff, but two ways to say the same thing.
- **Request concrete parts only:** simple, but not general; types with amounts are what Resources actually need.
