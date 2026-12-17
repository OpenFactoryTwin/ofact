<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Processes

In the work order, the features are mapped to value added processes. 
Value added processes, in contrast to normal processes, are mapped to a feature and 
have predecessor and successor (value added) processes.
Through the predecessor and successor processes, a priority chart is defined for each order individually 
based on the features chosen, respectively, the process associated with them. The priority chart describes the processes 
as well as the possible sequences of the processes a product has to pass to be finished.

Through ***processes*** that are executed, the participating entities (resources and parts) can change their state
and eventually, the system state.
How the system can be changed is described in ***process models***. 
The process models are namely, the resource, transition, transformation, quality, and time model.

## Process executions

All dynamics of the system are capsuled in ***process executions (PE)***. 
The PEs can have two states: planned describing the future of the production system and executed describing the past. 
Within the process, the possibilities and restrictions of its execution are defined to
ensure that the progress of the digital twin is consistent with the possible real behavior.

How a Process may change the system is described in its [process models](process_models.md).
