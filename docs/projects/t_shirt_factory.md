<!-- This file was developed with AI assistance. -->
# T-Shirt Factory

`projects/t_shirt` is a small t-shirt factory and the example project of OFacT.
Customers order a **basic printed** or a **detailed printed** t-shirt (black or white). Figure 1 shows its material flow.

```mermaid
flowchart LR
    W[Main Warehouse] -->|Main Part AGV| SP[Screen Printer]
    W -->|Main Part AGV| DTG[Direct to Garment Printer]
    W -.->|Individual Part AGV| SP
    W -.->|Individual Part AGV| DTG
    SP --> D[customer delivery]
    DTG --> D
```

<p class="ofact-caption">Figure 1: Material flow of the t-shirt factory.</p>

Table 1 maps the elements of the factory to the State Model.

| Element | In the State Model |
|---|---|
| Work stations | Screen Printer (basic printing), Direct to Garment Printer (detailed printing) |
| Warehouse | Main Warehouse with storages for t-shirts and materials |
| Transport | 12 AGVs (ActiveMovingResource): Main Part AGVs carry the t-shirt, Individual Part AGVs the material |
| Value added processes | produce black / white t-shirt, screen printing (basic), direct to garment printing (detailed), main part unloading, customer delivery |

<p class="ofact-caption">Table 1: The t-shirt factory in the State Model.</p>

## Scenarios

The Scenarios in `models/scenarios/` compare the factory with and without flexibility (Table 2):

| Scenario | What it shows |
|---|---|
| `t_shirt_no_flexibility` | basic printing runs only on the Screen Printer |
| `t_shirt_flexibility` | the Direct to Garment Printer is an alternative for basic printing; label attaching before or after printing; the Order Agent takes the least utilized possible step first |
| `*_screen_printer_failures`, `*_dtg_printer_failures` | the same with a failing printer (fails after 60 min of work, 30 min repair) |

<p class="ofact-caption">Table 2: Scenarios of the t-shirt factory.</p>

All Scenarios use the same Orders, Agent Model and release, so the KPIs are comparable.
Run one from Python (see [Quick Start](../index.md#quick-start)) or compare them side by
side in the Scenario Analytics of the [OFacT UI](../ofact_ui/ofact_ui.md).

## Data

`data/` contains the event data of the factory (`orders.xlsx`, `executions.xlsx`,
`resource_layout.xlsx`, OCEL). The data-driven model generation of the OFacT UI
generates the State Model from it.
