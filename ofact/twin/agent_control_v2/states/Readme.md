# FSM States for Agents

This folder contains all FSM state definitions used by SPADE agents in the system.
States are grouped by their usage scope and agent type to maximize reusability and maintain clean separation of concerns.
The modular structure ensures atomic logic, avoids context dependencies, and enables composability—shared states
(e.g., in common.py) are designed to work across agents without relying on OA/RA-specific attributes,
while agent-specific states (e.g., order.py/resource.py) encapsulate specialized behavior.

## Structure

- `basic.py`: Abstract base classes for FSM states. Provides reusable functionality like logging, transitions, or context access.
- `common.py`: Reusable FSM states shared by both OrderAgent (OA) and ResourceAgent (RA). Includes lookup, CFP, proposal handling, etc.
- `order.py`: OA-specific FSM states for planning, delegation, and coordination of value-added processes.
- `resource.py`: RA-specific FSM states for scheduling, execution, and availability management of physical resources.

Each state is a subclass of `spade.behaviour.State` and designed for composability into FSM behaviours.

---

## Implementation Details

### Abstract Base State Generalisation

All FSM states inherit from `DigitalTwinFSMState`, which adds structured logging for entry and exit. 
To enforce architectural discipline and simplify transitions, two specialized base classes are provided:
- `LinearState`: represents a state with a single fixed successor. Typical for linear process steps or loopable conditions.
- `BranchingState`: allows binary decision-making with two explicit transitions (e.g., `goto_success()` and `goto_failure()`).

Both subclasses are abstract and require the implementing state to define the `run()` method.

This separation of transition semantics and logic improves:
- **Clarity**: transition paths are defined in the FSM topology, not inside state logic.
- **Maintainability**: future changes to FSM flow can be handled centrally without modifying state internals.
- **Reusability**: shared states remain self-contained and agnostic to the overall flow.

#### Possible Extensions
More complex transition patterns (e.g., conditional routing or multi-path branches) can be added via specialized subclasses like:
- `ConditionalBranchingState`: dynamic transitions based on runtime evaluation
- `DecisionState`: resolves next state based on internal logic or external data


