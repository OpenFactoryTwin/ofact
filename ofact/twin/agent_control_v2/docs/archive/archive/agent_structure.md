## Agent Generalisation

The revised agent architecture introduces a generalized design that streamlines system behaviour and enforces a clear separation of responsibilities. All agents inherit from a common abstract base class, _DigitalTwinAgent_, which consolidates infrastructure-level concerns: it provides access to the digital twin via a  _change_handler_, manages time abstraction through a _time_provider_, provides a structured data storage through _agent_context_-objects and enables agent discovery using a _contact_provider_. This base class defines a consistent operational scaffold, allowing specialized agents to focus on domain logic without replicating common functionality.

![generalisation.png](assets/generalisation.png)

As seen in the Figure order agents and resource agents represent the two main actor types in the system. While both build on the same infrastructure and operate on the shared digital twin, their responsibilities and planning strategies differ fundamentally.

The underlying logic can be summarized as follows:

> An order agent asks: _“How can I get part P to location L by time T?”_  
> A resource agent asks: _“Which task should I schedule on resource R at time T?”_

**Order agents** are responsible for orchestrating the end-to-end fulfillment of a single production order. They do not represent physical entities on the shopfloor but act as cognitive agents that decompose product requirements into executable steps and coordinate their fulfillment across multiple resources. Their behaviour follows a recurring planning cycle in which the next required part or state is identified and recursively requested from the system:

```C
while True:
    wait_for(new order or next planning trigger)
    determine the next required part/destination/time triple
    if (part is available from a known buffer):
        plan and reserve delivery -> via resource agents
    else if (part can be derived from product features):
        derive value-added processes
        generate assembly priority chart
        while (unfinished value-added processes):
	        plan and coordinate next step -> via resource agents
    else:
        fail and report order as unfulfillable
```

This structure enables continuous, feedback-driven planning. In the current implementation, agents only plan one step ahead at each decision point to allow for dynamic re-planning and integration of real-time feedback. While the push-based planning (which derives the required process chain from product features) could be extended by an additional pull-based planning (which explore possible upstream processes that could yield the required part) in the future, this is not in scope of this work.

**Resource agents** represent functional units on the shopfloor, such as assembly stations, AGVs, or warehouses. Their primary task is to autonomously maintain and optimize the local schedule of their resource, including dependency resolution and monitoring of execution. If a task is feasible, the agent validates required preconditions (e.g., material availability or other resource dependencies) and prepares a proposal. In some cases, the resource cannot fulfill all requirements alone. In these situations, the agent generates new sub-requests to resolve outstanding dependencies, such as requesting the delivery of required parts via an order agent. Their core behaviour can be summarized as:

```C
while True:
    wait_for(new execution-request)
	if (task is feasible in schedule):
		check material/resource dependencies
		if dependencies require external support:
			request dependency-resolution -> via order agents
			validate feasibility
		respond with offering
	    if (acceptance):
	        reserve schedule slots
	        report plan-PE
	        monitor execution 
	        report actual-PE
		inform sub-dependencies on acceptance
```

This structure allows resource agents to take local responsibility for execution feasibility while delegating upstream planning where needed. The final execution is monitored in real time and recorded in the digital twin. All decisions are made based on local information, supporting the decentralized and modular nature of the system.

## Interaction Design
The communication model underlying the agent-based architecture follows a strict separation of concerns: Order agents coordinate the fulfillment of production requirements, while resource agents manage the execution capabilities of physical resources. Since Order agents depend on Resource agents for production capacity and vice versa for task allocation, they must engage in negotiations to collaboratively develop feasible production schedules. All interaction occurs via structured FIPA Contract Net Protocol (CNET) negotiations between these two roles — no lateral communication is permitted. This clear division allows planning problems to be recursively decomposed across agent layers while maintaining localized autonomy and encapsulation.

![CFP-Chain.png](assets/CFP-Chain.png)

The Figure illustrates the recursive interaction flow that underpins execution planning. It alternates between _PE Requests_ and _Supply Requests_ for supporting materials or dependencies. Order agents act as initiators for _PE Requests_, issuing CFPs to resource agents for specific operations that contribute to a product’s assembly. Resource agents, upon receiving such requests, evaluate whether the operation is feasible based on current resource state, schedule availability, and required inputs. If additional support is needed, they issue nested _Supply Requests_ to order agents and wait for their responses before proceeding.
This recursive resolution yields a speculative planning tree, in which each branch represents a consistent plan that could be executed if accepted. Proposals are only issued if all sub-requirements in that branch can be satisfied. Conversely, final acceptance decisions travel top-down: once an upstream request is accepted, all dependent sub-proposals in that branch are confirmed and instantiated as plan-PEs. The system thus ensures consistency across the entire execution chain while preserving decentralized control.

This interaction model promotes modular planning, avoids premature commitment, and allows multiple branches to be evaluated in parallel. The restriction to structured agent pairs (order–resource) reduces coordination complexity and eliminates negotiation deadlocks.

For example, consider a factory-level resource agent tasked with shipping a customer-specific product _Citybike_WD25f_. It initiates a supply request: _CFP(part_id, deadline, shipping_location)_. An order agent receives the request, checks for part availability, and — failing that — derives a set of value-added processes (VAPs) to produce the part. It then issues one or more PE-requests, each containing candidate process identifiers, preferred execution time windows, and response deadlines, to appropriate resource agents. These agents evaluate feasibility and, if needed, recursively delegate material or capability requests downward.

During this resolution process, CFPs include metadata such as order context, and cfp-branch information. This ensures that related sub-requests (e.g., multiple transports for the same part) can be grouped, and that resource agents avoid over-reservation by recognizing exclusive alternatives. Only one branch will eventually be accepted, allowing speculative planning without violating constraints.
To formalize timing, all CFPs include a deadline for proposal submission (enforcing bounded responsiveness), and a the desired execution window (driving temporal coordination). This enable fairness across competing agents and helps to avoid starvation in multi-agent environments. This design grants agents operational flexibility: they may reject infeasible requests immediately, respond early when a favorable schedule match is found, or delay their response strategically in anticipation of better offers.

Notably, multiple alternative branches may be evaluated concurrently when the assembly priority graph offers alternatives. This allows for competitive resolution and fallback planning without introducing a tight coupling. The resulting negotiation graph supports asynchronous, decentralized coordination, and a self-stabilizing planning mechanism that remains robust even in dynamic execution environments. Despite the emergent complexity of the resulting negotiation graph, each agent operates within a simple and deterministic interaction loop. Planning requests, feasibility evaluation, and recursive delegation follow clear local rules, enabling agents to remain lightweight and focused. What would require complex reasoning in a centralized solver emerges here from repeated application of simple local rules, allowing the system to scale without increasing individual agent complexity.