<!-- This file was developed with AI assistance. -->

# Services

Services are used by agents of agent_control_v2 to interact with the state model or the simulation.
The *agent control v1* couples agents tightly to the complex global State-Model (including Features,
ValueAddedProcesses (VAPs), ProcessExecutions, assembly priority information. 


# 1. WorkOrderResolver

## Motivation
Agents of the *agent control v2* receive only the relevant/necessary information for their decision-making scope 
and lose the power to mess up the global state model =).

## Core Functions
The WorkOrderResolver decouples agents by providing small, serializable dependency graphs (PriorityChart)
containing IDs and names of VAPs indexed by hashed product configurations.
Agents of the *agent control v2* receive only the relevant/necessary information for their decision-making scope
and lose the power to mess up the global state model =).

- `get_product_configuration_id(sales_order)`: Returns config hash; generates and caches PriorityChart if new configuration
- `get_priority_chart(config_id)`: Returns PriorityChart for agents; None if not found

## Integration Points
**Created:** DigitalTwin initialization (singleton, injected with state_model)

**Called by:**
- OrderRelease: `get_product_configuration_id()` when SalesOrder arrives
- OrderAgent: `get_priority_chart()` during production planning (retrieve VAP dependencies)

---

## 2. Change Handler v2

## Motivation
Agents of the *agent control v2* get access to the RealWorld/Simulation. They can Subscribe on actual_PEs and register
PE's for execution.
## Core Functions
TODO - This Service is not yet implemented. If You Attempt orient on Solutions of WorkOrderResolver. 
## Integration Points
**Created:** DigitalTwin initialization (singleton, injected with state_model)

**Called by:**
TODO - This Service is not yet implemented.

