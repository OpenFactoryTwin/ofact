# AgentControl v2
This is a reimplementation of all Agents, they can be used instead of the original **agent_control**.
In an ideal case it will be a drop-in replacement, however it might need changes in the scenario - therefore a new major
version.

## Major Changes
- Agents are using Finite-State-Machine-Based behaviours reducing the per-file-complexity by a good margin.
- Agent Generalisation changed quite a bit by differentiating between planning and executing agents.

## Why
- Original structure was "built to work". There is a lot of "interesting" stuff happening that makes it quite hard to do changes and additions. 
Also, it is quite hard for new People to get started.
- Documentation is not well maintained - this makes it even harder
- We learned a lot throughout the process of building v1 
and, we think that using Finite State Machines should be very profitable, especially for our more complex agents.

## Planned Features
- Caching object for each agent (state/progress): Stores information that might be needed multiple times to avoid re-calculation
- Setting: Quality of communication: 
  - 0 Classic: jobs are sent to a defined agent and must be executed by this agent
  - 1 Consent: agents have to answer only based  on their knowledge without further research with "accept" or "cancel"
  - 2 Proposal: agents will do research, reasoning, scheduling etc. to do an informed answer on Proposals
  - 3 Economy: agents will maximise their profit/value 
- Setting: Contacts Style
  - 0 Organisation: When creating all agents they will receive a list of all existing agents to know who they can contact to solve a subtask
  - 1 ServiceProvider: A REST-Service-url that the Agents need to use to get to know who they can contact to solve a subtask

---
# Thoughts while developing
the following section is only for development notes and should be either deleted or moved over to some other part of the documentation. 

## Realization of a Setting for variants of retrieving an agent for a certain task/job
Sketching the Idea and how to realize it
- Each agent will get a "ContactProvider"-object
- It will handle the specifics of how to retrieve a (list of) potential contacts.
- ContactProvider has a function retrieve_agents_for_job(search_configuration:SearchConfiguration, limit:int=0)
  - SearchConfiguration is a class which stores some kind of search-filter: Jobname, max_duration, max_distance, ...)
  - limit is a cap of the length of the responded list of agents. 0 sets no limit.
- There are multiple Subclasses of ContactProvider
  - OrganisationContactProvider: Stores the original Organisation Object with all agents and can directly resolve queries.
  - RESTContactProvider: Uses a REST-Service so answer the queries using an external service shared between all agents

**design choices**
- a ContactProvider-object allows different styles of retrieving agent names while keeping the implementation the same on agent-side of programming allowing for swapping approaches 
- a SearchConfiguration object allows for futur changes and additions (like price...) in search criteria while maintaining support for simply searching for a job name

**open Topics**
- How to handle the differences during initialization?
- Should the ContactProvider allow agents to change their offered capabilities (e.g. in case of defects, change of agent preference etc.?)

## Realization of a Setting for variants of communication styles
Sketching the Idea and how to realize it
- Generally speaking I have not jet developed an idea because communication is quite complex and could ne be bundled up as easy...

## Realization of a Caching-Object for each agent
Sketching the Idea and how to realize it
- ...