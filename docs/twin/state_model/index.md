<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# State Model

## Overview

The state model describes a virtual "state" of the environment.
The description contains immaterial objects (orders, processes, etc.) as well as material objects 
that have a physical counterpart (machines, etc.) on the shop floor.

If only the state is described, we call it "static" state model.
In contrast, the "dynamic" state model extends the "static" one with the historical and future changes/ dynamics. 
In general, it is the same object, but additionally holds the dynamics.
This principle is comparable to the version control that stores the git commits, 
where each node holds the state, but also the version history is accessible. 
In contrast to git commits, also planned attribute changes in the future are storable.

The process-oriented modeling approach suits especially for learning applications.

Figure 1 shows the areas of the State Model and how they connect.

```mermaid
flowchart LR
    subgraph sales["Sales"]
        O["Order<br/><small>features chosen by the customer</small>"]
    end
    subgraph processes["Processes"]
        P["Process / value-added Process<br/><small>with its process models</small>"]
        PE["ProcessExecution<br/><small>planned or executed</small>"]
    end
    subgraph entities["Entities"]
        R["Resources"]
        PA["Parts"]
    end
    O -- "features map to" --> P
    P -- "executed as" --> PE
    PE -- "changes" --> R
    PE -- "changes" --> PA
```

<p class="ofact-caption">Figure 1: The areas of the State Model and how they connect.</p>

Table 1 lists the pages of this section.

| Page | Content |
|---|---|
| [Entities](entities.md) | resources (stationary, non-stationary) and parts |
| [Sales](sales.md) | Orders, features and product configurations |
| [Processes](processes.md) | value-added Processes, priority chart, ProcessExecutions |
| [Process models](process_models.md) | resource, transition, transformation, quality and process time model |

<p class="ofact-caption">Table 1: Pages of the State Model.</p>

## How are changes tracked?

- Process Executions
   - stored centrally in the state model
   - describes a batch of DT Object attribute changes

- Dynamic Attributes
   - stored decentralized at each DT object
   - describes a DT Object attribute changes history


- Digital Twin State Model
    - provides a central access point to all DT objects
    - provides general high-level requests such as "How many orders are currently in progress?"

## Notice
This work is licensed under the [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode).
