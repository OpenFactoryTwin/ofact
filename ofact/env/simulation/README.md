# Simulation

Input: Planned Process Execution, Order Event
Output: Actual Process Execution

A process execution (with entity_type "PLAN"") or an order is added to the planned events queue.
The planned process execution is added at the timestamp of the planned executed_start_time, by a single timestamp.
In general PLAN process execution are added at the end of all events from a second.
In contrast, ACTUAL at the beginning. This ensures that sequential process execution are executed in the right order.

When it stops

Ensuring the availability of required entities (resources and parts) by entity queues

conveyor belt process execution plan
