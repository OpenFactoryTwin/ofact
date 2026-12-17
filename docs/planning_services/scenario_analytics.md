<!-- This file was developed with AI assistance. -->
# Scenario Analytics with OFacTAna

The scenario analytics (OFacTAna) analyses one or more Scenarios: it calculates key performance indicators (KPIs) and
schedules, so that Scenarios can be compared. It is part of the Planning Services and serves users such as production
planners and controllers through the dashboard of the [OFacT UI](../ofact_ui/ofact_ui.md). Figure 1 shows its two
outputs, KPI and schedule analytics.

<div align="center">
  <img src="../../assets/imgs/scenario analytics marketing picture.png" width="300" height="300" />
  <p class="ofact-caption">Figure 1: KPI and schedule analytics with OFacTAna.</p>
</div>

## Overview

OFacTAna builds on the State Model. It takes the ProcessExecutions of a Scenario and writes one row per
ProcessExecution into the event log. Each ProcessExecution references its resources, parts, Process and Order, so all
information the KPIs need can be taken from there. The KPIs are calculated from the event log and shown on the
dashboard. Figure 2 shows this workflow.

<div align="center">
  <img src="../../assets/imgs/kpi_analytics_workflow.png" width="500" height="300" />
  <p class="ofact-caption">Figure 2: Analytics workflow: from the ProcessExecutions to the KPIs on the dashboard.</p>
</div>

### Event Log Tables

One table is not enough to describe the relations between ProcessExecutions, Orders, parts and resources. Table 1
lists the tables of the event log.

| Table                      | Brief Summary                                                                           |
|----------------------------|-----------------------------------------------------------------------------------------|
| Process Execution          | Each row contains a process execution.                                                  |
| Process Execution Order    | Each row contains a feature, order and process execution combination.                   |
| Process Execution Part     | Each row contains a part and process execution combination.                             |
| Process Execution Resource | Each row contains a resource and process execution combination.                         |
| Order                      | Each row contains an order.                                                             |
| Resource Inventory         | Each row contains a storage, stored entity, quantity and process execution combination. |
| Digital Twin               | Combines the process execution tables                                                   |

<p class="ofact-caption">Table 1: Tables of the event log.</p>

#### Process Execution

The process execution table contains all process executions of the state model. Table 2 lists its columns.

| Column Name                            | Description                                                                      |
|----------------------------------------|----------------------------------------------------------------------------------|
| Process Execution ID (int32)           | Unique Identification of the Process Execution (Reference for all other columns) |
| Event Type (str)                       | PLAN or ACTUAL (np.nan if not available)                                         |
| Start Time (datetime64[ns])            | Start Time of the Process Execution                                              |
| End Time (datetime64[ns])              | End Time of the Process Execution                                                |
| Process ID (int32)                     | Unique Identification of the Process                                             |
| Process Name (str)                     | Name of the Process                                                              |
| Process Type (str)                     | Process or ValueAddedProcess                                                     |
| Process Category (str)                 | Main Material Flow (Order) or Supporting Material Flow (...)                     |
| Resulting Quality (float)              | Resulting Quality of the Process Execution                                       |
| Main Resource ID (int32)               | Main Resource executed the Process                                               |
| Origin ID (int32)                      | Origin Resource from the Process Execution                                       |
| Destination ID (int32)                 | Destination Resource from the Process Execution                                  |
| Order ID (int32)                       | Unique Identification of the Order associated with the Process Execution         |
| Source (str)                           |                                                                                  |
| Connected Process Execution ID (int32) |                                                                                  |

<p class="ofact-caption">Table 2: Columns of the Process Execution table.</p>

#### Process Execution Order

The process execution table contains all process executions of the state model Table 3 lists its columns.

| Column Name                  | Description                                                                         |
|------------------------------|-------------------------------------------------------------------------------------|
| Process Execution ID (int32) | Unique Identification of the Process Execution (Reference for all other columns)    |
| Order ID (int32)             | Unique Identification of the Order associated with the Process Execution            |
| Order Name (str)             | Name of the Order associated with the Process Execution                             |
| Order Identifier (str)       | Identifier of the Order coming from physical world                                  |
| Feature Requested ID (int32) | Unique Identification of the feature processed by the Process Execution             |
| Feature Requested Name (str) | Name of the feature processed by the Process Execution                              |
| Customer ID (int32)          | Unique Identification of the customer demand the product processed by the execution |
| Customer Name (str)          | Name of the customer demand the product processed by the execution                  |

<p class="ofact-caption">Table 3: Columns of the Process Execution Order table.</p>

#### Process Execution Part

The process execution table contains all process executions of the state model Table 4 lists its columns.

| Column Name                         | Description                                                                                  |
|-------------------------------------|----------------------------------------------------------------------------------------------|
| Process Execution ID (int32)        | Unique Identification of the Process Execution (Reference for all other columns)             |
| Part Involved ID (int32)            | Unique Identification of the Part processed in the Process Execution                         |
| Part Involved Name (str)            | Name of the Part processed in the Process Execution                                          |
| Part Transformation Node ID (int32) | Unique Identification of the Transformation Node processed the part in the Process Execution |
| Entity Type ID (int32)              | Unique Identification of the Entity Type from the Part                                       |
| Entity Type Name (str)              | Name of the Entity Type from the Part                                                        |

<p class="ofact-caption">Table 4: Columns of the Process Execution Part table.</p>

#### Process Execution Resource

The process execution table contains all process executions of the state model Table 5 lists its columns.

| Column Name                       | Description                                                                                            |
|-----------------------------------|--------------------------------------------------------------------------------------------------------|
| Process Execution ID (int32)      | Unique Identification of the Process Execution (Reference for all other columns)                       |
| Resource Used ID (int32)          | Unique Identification of the Resource executing the Process                                            |
| Resource Used Name (str)          | Name of the Resource executing the Process                                                             |
| Resource Type (str)               | Type (class name) of the Respirce executing the Process                                                |
| Superior Resource Used ID (int32) | Unique Identification of the superior Resource executing the Process (e.g., StoragePlace -> Warehouse) |

<p class="ofact-caption">Table 5: Columns of the Process Execution Resource table.</p>

#### Order

The order table contains all orders of the state model Table 6 lists its columns.

| Column Name                            | Description                                                                |
|----------------------------------------|----------------------------------------------------------------------------|
| Order ID (int32)                       | Unique Identification of the Order (Reference for all other columns)       |
| Order Name (str)                       | Name of the Order associated with the Process Execution                    |
| Order Identifier (str)                 | Identifier of the Order coming from physical world                         |
| Release Date (datetime64[ns])          | Release Date of the Order                                                  |
| Delivery Date Planned (datetime64[ns]) | Delivery Date Planned of the Order                                         |
| Delivery Date Actual (datetime64[ns])  | Delivery Date Actual of the Order                                          |
| Customer ID (int32)                    | Unique Identification of the Customer associated with the Order            |
| Customer Name (str)                    | Name of the Customer associated with the Order                             |
| Product ID (int32)                     | Unique Identification of the Product associated with the Order             |
| Product Entity Type ID (int32)         | Unique Identification of the Product Entity Type associated with the Order |

<p class="ofact-caption">Table 6: Columns of the Order table.</p>

#### Storage Inventory

The resource inventory table contains all resource inventories of the state model Table 7 lists its columns.

| Column Name                          | Description                                                                           |
|--------------------------------------|---------------------------------------------------------------------------------------|
| Process Execution ID (int32)         | Unique Identification of the Process Execution (Reference for all other columns)      |
| Event Type (str)                     | PLAN or ACTUAL (np.nan if not available)                                              |
| Storage Resource ID (int32)          | Unique Identification of the storage, an entity is stored (add) or extracted (remove) |
| Superior Storage Resource ID (int32) | Unique Identification of the superior resource of the storage resource                |
| Part ID (int32)                      | Unique Identification of the part stored/ extracted from the storage resource         |
| Part Type ID (int32)                 | Unique Identification of the part type stored/ extracted from the storage resource    |
| Resource ID (int32)                  | Unique Identification of the resource stored/ extracted from the storage resource     |
| Timestamp (datetime64[ns])           | Timestamp the storing/extraction take place                                           |
| Quantity (int32)                     | Quantity sored/extracted                                                              |

<p class="ofact-caption">Table 7: Columns of the Storage Inventory table.</p>

#### Digital Twin

The digital twin table contains all ProcessExecution tables concatenated.

## Architecture

Figure 3 shows the components of OFacTAna. The user works with two interaction points; both reach the multi scenario
handler through an interface.

<div align="center">
  <img src="../../assets/imgs/ofactana_architecture.png" width="500" height="300" />
  <p class="ofact-caption">Figure 3: Architecture of OFacTAna.</p>
</div>

Table 8 describes each component.

| Component | Responsibility |
|---|---|
| Multi scenario handler | Manages the Scenarios, current state or simulated; makes them comparable and keeps or deletes them |
| Single scenario handler | Manages one Scenario with its ID and name; gives access to the business logic and the repository services |
| Business logic | Calculates KPIs, figures and schedules, always from the ProcessExecutions of the Scenario's State Model |
| Interface | Lets the dashboard pull the KPI calculation |
| Repository services | Optionally persist the Scenarios to a SQL database (PostgreSQL via `psycopg2`): the raw event log tables and the calculated KPIs |

<p class="ofact-caption">Table 8: Components of OFacTAna.</p>

Without the repository services the Scenarios live in memory only. Figure 4 shows the KPI dashboard that the
interface feeds.

<div align="center">
  <img src="../../assets/imgs/ofactana.png" width="600" height="300" />
  <p class="ofact-caption">Figure 4: KPI dashboard.</p>
</div>
