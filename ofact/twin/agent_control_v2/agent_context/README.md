<!-- This file was developed with AI assistance. -->

# agent_context

Shared agent-level state that outlives a single behaviour. Each agent gets the context
object (s) it needs, attached in `setup()`, so all FSM behaviours can coordinate through them.

| Module        | Scope                | Main entry point                    | Used by                          |
|---------------|----------------------|-------------------------------------|----------------------------------|
| `order.py`    | Order execution      | `OrderProgress`                     | Order-Agent                      |
| `resource.py` | Schedule & resources | `LocalSchedule`, `OrderPoolContext` | Resource-Agent, Order-Pool-Agent |
| `shared.py`   | Negotiations (CFP)   | `NegotiationProgress`               | all agents                       |

## order.py

Tracks which value-added processes (VAPs) of an order are pending, eligible, requested,
executing or completed. `OrderProgress` provides the planning API (`get_possible_vaps`,
`mark_vaps_requested`, `set_vap_executing`, `set_vap_result`) and cascades eligibility to
successor VAPs on completion.

## resource.py

`LocalSchedule` answers "when can I do this job?" (`get_possible_time_windows`), books
time windows and tracks the job lifecycle (PENDING → EXECUTING → DONE) including connected
sub-resources. `OrderPoolContext` holds the order queue, capacity control and release strategy.

## shared.py

`NegotiationProgress` stores every CFP an agent sent or received, all related proposals,
their ratings and the final accept/reject decisions.
