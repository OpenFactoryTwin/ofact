---
status: as-is
verified: 2026-09-08
---

<!-- This file was developed with AI assistance. -->

# 3. Context and scope

## 3.1 Business context

| Neighbour | Direction | Information exchanged |
|-----------|-----------|-----------------------|
| Order source / customer | → System | Production order with feature configuration (11 feature clusters) |
| Digital Twin (Ofact State Model) | ↔ System | Read processes/resources/stocks, write plan-PEs |
| Execution environment (real shop floor **or** simulation engine) | → System | actual-PEs, execution deviations `⚠️ _open_` return channel |
| Shop floor resources | ↔ System | Assembly stations 1–5, supermarket/warehouse, AGVs |

## 3.2 Technical context

| Interface | Protocol | Purpose |
|-----------|----------|---------|
| Agent ↔ Agent | XMPP (SPADE), FIPA-CNET | CFP, Propose, Accept/Reject |
| Agent ↔ Directory Facilitator | HTTPS/REST (JSON) | `POST /capabilities`, `POST /search` |
| Agent ↔ Time Management Service | HTTPS/REST (JSON, blocking) | `POST /wait_for_tick_or_trigger`, `/start`, `/reset` |
| Agent ↔ Digital Twin | In-process (`change_handler`) | plan-PE creation, state queries |
