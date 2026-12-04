---
status: as-is
verified: 2026-09-08
---

<!-- This file was developed with AI assistance. -->

# 7. Deployment view

| Node / process | Artifact | Technology | Note |
|----------------|----------|------------|------|
| XMPP server | — | XMPP broker | Message transport for SPADE |
| Agent process(es) | Agent Control V2 | Python + SPADE | n agents, asynchronous |
| DF service | Service Provider | FastAPI | stateless → horizontally replicable; storage abstraction (currently an in-memory DataFrame) |
| Time service | Time Management | FastAPI | central tick controller, `/docs` Swagger UI |
| Digital Twin | Ofact State Model | Python (in-process) | plan-PE / actual-PE |
| Log store | Rotating files | Filesystem | daily rotation, configurable retention |

## Operating modes

Identical agent code for both _real-time control_ (tick = wall-clock second) and
_simulation_ (idle intervals are skipped, discrete-event style).

`⚠️ _open_`: container/deployment description, security and network concept.
