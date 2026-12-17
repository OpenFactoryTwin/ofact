<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Process models

Every Process carries five process models. Together they describe what the Process needs and how it changes the
system (Table 1):

| Model | Question |
|---|---|
| Resource model | which resources must work together? |
| Transition model | where do entities go (position or resource change)? |
| Transformation model | how are the entities transformed? |
| Quality model | how does the quality change? |
| Process time model | how long does it take? |

<p class="ofact-caption">Table 1: The five process models and the question each answers.</p>

## Resource model

The resource model includes a set of resource groups. 
Each of them is a combination of different resources that are required to execute the process. 

> **Example:**
> 
> A picking process requires the resources' worker and picking station that builds a resource group. 
> A picking robot and the picking station can build an alternative resource group. 
> Both are able to execute the process, but only one of them is chosen for the actual process execution.
> 
> Next to *'greater'* resources also tools can be part of a resource model.

## Transition model

The transition model outlines spatial position changes or resource assignments (e.g., from a box into the shelf).
Therefore, it contains possible origins and destination. 

> **Example:**
> 
> A *transport transition* could be described through two picking stations, one as origin and the other as destination.
> 
> A *resource assignment transition* could be described through a transport resource and a (stationary) storage, 
> also one as origin and the other as destination. 
> As example, a part can be stored in the transport resource, which was stored in the storage before.
> 
> A special case of the *resource assignment transition* is the incoming goods transition (source behavior) 
> as well as the customer delivery (sink behavior). 
> In these cases, the origin or the destination remains empty.

## Transformation model

The transformation model describes how entities are transformed within the process.
To describe the transformation, a directed acyclic graph (DAG) is designed based on entity transformation nodes. 
Since every entity transformation node contains parent and children’s nodes, 
the relations within the graph are described decentralized. 
The root nodes of the graph are stored in the transformation model
Each entity transformation node contains mainly the type of the entity and 
the amount needed that will be transformed in the children nodes.

Hence, the entity types required for the transformation can be derived through iterating over the root nodes 
of the transformation model. 
Next to the entity types, the transformation type and the input output behavior of the entity transformation nodes
describe how the entities are transformed.
These are based on the manufacturing processes defined in DIN 8580:

- Primary Processing Operations
  - Shaping Operations
  - Property Operations
  - Surface Operations
- Secondary Assembly Operations
  - Permanent joining Operations
  - Fastening Operations

The input output behavior differentiates between:
- ***EXIST***: Part is neither created nor destroyed by the process it has to exist before and still exists at the end
- ***CREATED***: Part is created in the process
- ***DESTROYED***: Part is destroyed at the end of the process (e.g., scrap bad quality, parts with no further tracking)

The transformation type differentiates between:
- ***MAIN_ENTITY***: Necessary to start the process if not created.
Part leaves the process unchanged or extended
- ***BLANK***: Necessary to start the process if not created. 
Part is transformed/ processed.
The entity type is changed, but the attributes remain untouched (no further parts attached) (e.g., bending)
- ***SUB_PART***: Necessary to start the process if not created. 
- Part is built into the main_entity and can be taken apart later (e.g., assembly, packing)
- ***INGREDIENT***: Necessary to start the process if not created. 
Part ist transformed into or
combined with the main entity. Cannot be removed later (e.g., surface coating)
- ***DISASSEMBLE***: SubParts can be disassembled in the children nodes.
- ***SUPPORT***: Necessary to marry (NonStationaryResource and Parts) or
(NonStationaryResource and NonStationaryResource).
The marriage is needed to create a (longer) connection, for example, for transport.
E.g.: AGV and main_product (can be identified if the SUPPORT is also found in the successor processes) or
Bin and screws.
- ***UNSUPPORT***: cancel/ undo the SUPPORT transformation.

> **Example:**
> 
> In general, the root nodes are depicted in the first column (0) and the end nodes in the last column.
> In the transformation model only the root nodes are stored.

Figure 1 explains the symbols, Figure 2 shows the first group of transformations.

<div align="center">
  <img src="../../../assets/imgs/transformations%20legend.png" width="600" height="300" />
  <p class="ofact-caption">Figure 1: Legend of the transformation figures.</p>


  <img src="../../../assets/imgs/transformations%20I.png" width="1000" height="600" />
  <p class="ofact-caption">Figure 2: Transformations I.</p>
</div>

> ***(1) Part Assembly:***
> 
> In the assembly, a subpart is added to the main entity. 
> E.g., the gears are appended to the bicycle frame but can be disassembled later if necessary.
> 
> ***(2) Part Disassembly:***
> 
> In the disassembly, a subpart is removed from the main entity.
> E.g., the gears are removed from the bicycle frame (for example, because the bicycle has a defect).
> 
> ***(1) Equipment Assembly:***
> 
> In the assembly, equipment is added to the main entity. 
> E.g., the drill bit is appended to the drill machine but can be disassembled later if necessary.
> 
> ***(2) Equipment Disassembly:***
> 
> In the disassembly, equipment is removed from the main entity.
> E.g., the drill bit is removed from the drill machine (for example, because other equipment is required).
> 
> ***(5) Blank Processing:***
> 
> A blank is processed to a main entity. 
> This means no additional materials are added to the entity, but the part properties change.
> E.g., a handlebar rod is bend to a handlebar.
> 
> ***(6) Ingredient processing:***
> 
> An ingredient (part) is added to the main entity. 
> The ingredient cannot be removed.
> E.g., a coating is added to the main part. 
> 

Figure 3 shows the second group of transformations.

<div align="center">
  <img src="../../../assets/imgs/transformations%20II.png" width="400" height="400" />
  <p class="ofact-caption">Figure 3: Transformations II.</p>
</div>

> ***(7) Support:***
> 
> The support is a carrier resource. 
> Therefore, a part or a resource (main entity) is linked with its carrier resource.
> E.g., a part is stored in a box or a box is stored on an AGV.
> 
> ***(8) Unsupport:***
> 
> The unsupport is used to undo the support action.
> E.g., a part is removed from a box, or a box is removed from an AGV it is situated in.
> 
> ***(9) Assembly with support:***
> 
> In the assembly, a subpart is added to the main entity. 
> Additionally, to this transformation, the main part is supported before the assembly.
> Use Case: Required to describe the state that the carrier resource is used in the process.
> E.g., the AGV is required as a carrier within the assembly process and in combination with the bicycle.
> This means that it is not valid, that the bicycle frame is not on the AGV.
> 
> ***(10) Quality Inspection:***
> 
> In the quality inspection, the quality of entity is checked that is associated with the entity transformation node.
> E.g., the quality of the bicycle frame is checked.
>
> ***(9) (Incoming) goof supply:***
> 
> To model a goof supply (from outside the considered environment, e.g., from a supplying company), 
> the io_behaviour CREATED is combined with the transformation_type MAIN_ENTITY.
> E.g., the gear is delivered from the gear supplying company and stored in the incoming storage.
> 
> ***(10) Customer delivery:***
> 
> In contrast to the goof supply, the io_behaviour DESTROYED is combined with the transformation_type MAIN_ENTITY.
> Meaning, the entity cannot be used anymore in the digital twin state model.
> E.g., the bicycle frame is delivered to the customer and is removed from the outgoing storage.

## Quality model

The quality model describes the behavior of the quality during PE.

> **Example:**
> 
> In 30 % of the process executions, the process is not successful, leading to output entity(ies) with low quality.

## Process time model

The process time model of the PE describes the process lead-time which varies from process to process. They define
how much time a process needs to be executed.

> **Example:**
> 
> A process takes 60 seconds to finish the execution.

## How are resource capabilities modelled?
In general, a resource has capabilities that enable the resource to execute processes.
The state model takes up this idea from the other direction. 
This means that the process has a resource model that contains different resource groups.
Each resource group contains a combination of resource types (entity types) 
that are able to execute the process with each other.

The advantage of this approach:
- resource groups are defined (not only one resource is required for a process execution)
- learning of the resource model is easier since most datasets are log files that allow "easy" 
  derivation of process executions.
  Since the resource model is, as all models, a model of the process, the learning follows a standard way.
