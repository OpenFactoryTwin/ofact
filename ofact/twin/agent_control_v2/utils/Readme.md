<!-- This file was developed with AI assistance. -->

# utils

The `utils` folder contains utility classes and functions for use within the Spade-based agent application.
The primary goal of this folder is to provide common tools and helpers that can be shared across various agent behaviors
and agent interactions for commonly required tasks.


## Structure

1. **agent_context**: Contains shared agent-level models that represent both short-term and long-term planning state.
2. **contact_provider**: Provides interfaces to retrieve other agents based on searching for offered capabilities 
3. **template_store**: Defines a basic set of such templates for communication between agents and offers functionality 
  to build custom templates based on metadata-dictionaries and combine multiple ones.
4. **time_provider**: Defines a flexible interface to synchronize agent behaviors (e.g. Deadlines, Schedules etc.)
based on ticks – either driven by real-world time (ticks = seconds, no pausing/no jumping) or simulation environments 
(simulated ticks - wait for agents to finish before advancing and jumping in time if nothing happens).
5. **messaging_models**: Contains message-oriented models used for inter-agent communication, such as CFPs and Proposals.


## Usage

You can import and use the utilities from this folder in your agent and behavior code as follows:
```python
from  ofact.twin.agent_control_v2.utils import <utility_class_or_function>
```

---


## Details

### 1. agent_context
Contains shared agent-level models that represent both short-term and long-term planning state.
Separation of concerns:


| Topic        | Data              | Logic               |
| ------------ | ----------------- | ------------------- |
| Negotiations | NegotiationRecord | NegotiationProgress |
| Orders       | OrderRecord       | OrderProgress       |

---

#### 1.1 NegotiationProgress

stores the state of each active negotiation with other agents.
To allow for simultaneous CFPs, each negotiation-progress is stored using a unique ID.
A Negotiation-Progress contains the original call for proposal message, the incoming proposals,
the result of the evaluation of the proposals and finally the decision which proposal was accepted.

Candidate agents are determined by a dedicated lookup state and registered before the CFP is sent.
Behaviours remain loosely coupled but coordinate through this shared object to maintain a consistent view of the negotiation progress across FSM states.

This results in the following internal structure. Obviously all fields but the CFP are empty on creation.


```python
{
  "<neg_id>": {
    "cfp": CFP(..., deadline=..., capability=...),
    "proposals": {
      "<agent_id>": {
        "proposal": AgentProposal(...),
        "rating": 0.82,
        "accepted": True
      },
      ...
    }
  }
}
```


#### Example
Proposals are typically added in a message handler state that receives incoming responses from other agents:

```python
async def run(self):
    msg = await self.receive(timeout=5)
    if msg:
        data = json.loads(msg.body)
        proposal = AgentProposal(
            agent_id=msg.sender.name,
            timeslot=data["timeslot"],
            metadata=data.get("metadata", {}),
        )
        context.negotiation_progress.add_proposal(data["negotiation_id"], proposal)
```
---

#### 1.2 OrderProgress
Used only by Order Agents! </br>
Manages execution state and production planning for all current orders of an order agent, that need value added 
processes (VAPs) for completion. *Simple transport organization supply-orders are handled separately!*
OrderProgress is the main service class that FSM behaviors interact with. It maintains per Order an OrderRecord instance
and provides business logic methods for production planning decisions (query and mutation on order execution state).
After initialization of an OrderRecord VAPs a managed in a loop consisting of 4 Stages until the production is completed. 

**Main Features**

- Instance-level Execution Tracking (current State, Retry-Count, Postpone-Count)
- Build accordingly to the FSM-States of the Agents
- Automated precondition-management
- Caching of Frontiers to safe on execution time
- Integrates advanced Error-Handling and Logging. (E.g. Orphan-Detection, illegal state transitions etc.)

**Usage during Runtime**
0. Init (`add_record`) –  creating an entry for a new Order (OrderAgent got SUPPLY-CFP for a multistep-production)
    - Converts FaltAPC-message Object to internal APC with VAP-Instances that have progress information
    - Setup of Frontiers-cache
1. Stage 1 – Selecting potential candidates for execution    
    - `get_possible_vaps()` liefert aktuell ausführbare Schritte (ELIGIBLE)
2. Stage 2 – Connecting Negotiations
    - `mark_vaps_requested()` sets backlinks to parallely running CFPs (Negotiation-id's) for easy matching
3. Stage 3 – Agent Scheduling selected which VAP will be executed    
    - `set_vap_executing()` postpones other candidates and holds the selected until it finished        
4. Stage 4 – Handle the execution result    
    - `set_vap_result()` will reevaluate predecessors for remaining VAPs and set Frontiers on success.        

---

#### 1.3 RessourceState
Used only by Resource Agents! </br>
Manages the execution schedule and resource availability for a resource agent.
RessourceState is the main service class that FSM behaviors interact with. It maintains a portfolio of scheduled jobs
and tracks connected resources (buffers, tools, personnel).
Jobs progress through a lifecycle of 3 states until completion.

**Main Features**

- Execution tracking per scheduled process execution (current State, Plan vs. Actual Times, Success Status)
- Built to align with FSM-States of the Agents
- Conflict Detection for time window bookings
- Connected Resource Management with availability windows
- Integrated Validation for resource and scheduling constraints

**Usage during Runtime**
0. Init – Connected resources can be registered via `add_connected_resource()`
1. Stage 1 – Finding Available Time Windows
    - `get_possible_time_windows()` returns candidate slots for job execution
2. Stage 2 – Booking Time Windows
    - `book_time_window()` reserves a slot and creates a ScheduledProcessExecution in PENDING state
3. Stage 3 – Executing Jobs
    - `get_due_process_executions()` returns jobs ready for execution (state == PENDING and plan_start <= current_tick)
    - `set_job_executing()` transitions job to EXECUTING and records actual start time
4. Stage 4 – Completing Jobs
    - `set_execution_result()` transitions job to DONE, records actual end time and success status
    - `pop_done_jobs()` retrieves and removes completed jobs

---

### 2. contact_provider
Handles how agents discover other agents capable of executing specific tasks by abstracting capability search logic behind a unified interface.

#### Key Features
* **Unified Interface**: Each agent owns a `ContactProvider` that abstracts how candidate agents are retrieved, allowing easy swapping of implementation (e.g., REST-based or local).
* **Flexible Search**: Uses `CapabilitySearch` models to express search criteria like capability name, type, details, and optional sorting or limits.
* **Dynamic Registration (REST)**: The `RESTContactProvider` syncs the agent’s capabilities to a centralized service during `setup()` and supports runtime updates and deletions.
* **Feature Flags**: Agents can check supported features (e.g., sorting, type filtering, updates) via `supports(...)`.

#### Example
```python
provider = ContactProvider.create_contact_provider("rest", agent)
# <initialize agent.capabilities>
provider.setup()

results = provider.find_candidates(
    CapabilitySearch(
        capability_name="welding",
        capability_type="PROCESS_EXECUTION",
        sort_by_detail="expected_duration",
    )
)
```

---

### 3. template_store
Provides a central place for defining and managing message templates used in SPADE agent communication to help avoid 
duplication, reduces risk of mismatched expectations between sender and receiver agents, and generally improving
maintainability.

#### Key Features
- **Default Templates**: Predefined templates for typical FIPA CNET-based interactions for both `EXECUTE` and `PLAN` ontologies.
These cover the full proposal lifecycle: `cfp`, `propose`, `accept-proposal`, `reject-proposal`, and `inform`.
- **Custom Template Creation**: Allows generation of individual templates from a metadata dictionary via `create_OWLS_template(...)`.
- **Template Combination**: Offers `get_combined_template(...)` to merge multiple templates into a 
single XOR-combined template – useful for agents listening to multiple message types simultaneously.

#### Example
```python
store = TemplateStore()

# Combine multiple templates into a single one
combined_tpl = store.get_combined_template([store.CFP_EXECUTE, store.CFP_PLAN])
agent.add_behaviour(some_behaviour, combined_tpl)
```

---

### 4. time_provider (REST-based)
The REST-based Time Provider connects to a central Time Management Server, configured via URL and port in the settings.
Each agent behavior runs until it reaches a point where it requires time progression or input from other agents. 
At that point, it calls the `await_tick` function to:
- schedule itself to be resumed at a specific tick (e.g., a deadline),
- immediately wake specific agents for the current tick (typically to process messages).

**Aggregation:**
An agent can have multiple behaviors making independent wake-up requests. These are automatically aggregated. 
However, the source behavior of each request is not tracked — each behavior must decide for itself whether to act on a given tick.
If no wake-up tick is specified, the agent will passively wait for external triggers by default.
The Time Provider may return tick `-1` if *all* agents are passively waiting. 
This signals that the simulation has reached a halt, and the service will shut down automatically.

**Service Lifecycle:**
Before starting a new simulation, the service must be reset via the `/reset` endpoint.
Once all agents have registered (implicitly by sending their first request), 
the simulation loop must be started explicitly by calling the `/start` endpoint.

#### Example
```python
tick = await self.agent.time_provider.await_tick(
    TickRequest(
        client_id="my_id", wake_self_at_tick=n, wake_targets_immediately=["other_id"]
    )
)
```

---

### 5. messaging_models

Contains models for structured inter-agent communication based on the FIPA CNET protocol (Call for Proposals, Proposals, etc.).
This enables consistency and therefore parsing and validation of the message body for all messages within the agent-system.

Therefore, this module defines message payload models used by all agents to negotiate tasks like transport, assembly, or supply of resources.  
The models are based on Pydantic for type-safety, validation, and serialization compatibility with message exchange formats (e.g. JSON via SPADE).

The core abstraction is `CFP`, with specialized subclasses `ProcessExecutionCFP` and `EntityRequestCFP`, each describing a different kind of requested action.  
A similar abstraction is used for modeling `Proposal` responses.

#### Example
```python
msg = await self.receive(timeout=5)
if msg:
    data = json.loads(msg.body)
    cfp = ProcessExecutionCFP.parse_obj(data)
    if cfp.subject.startswith("transport"):
        await self.handle_transport_request(cfp)
```