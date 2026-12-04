---
status: as-is
verified: 2026-09-08
---

<!-- This file was developed with AI assistance. -->

# 2. Architecture constraints

## 2.1 Technical constraints

| Constraint | Explanation |
|------------|-------------|
| Python | Prescribed by the Ofact platform |
| SPADE | Agent framework; behaviours, `FSMBehaviour`, message templates |
| XMPP | Transport for agent communication (SPADE-internal) |
| FastAPI | Infrastructure services as REST + Swagger UI |
| Ofact state model | Orders, entities (parts/resources), processes, plan-PE / actual-PE |
| FIPA standards | FIPA00023 (Agent Management/DF), FIPA00029 (Contract Net) |

## 2.2 Organizational / conventional constraints

| Constraint | Explanation |
|------------|-------------|
| Time budget of the master thesis | No complete end-to-end scenario validated |
| Baseline compatibility | The BicycleWorld scenario remains the reference scenario |
| Coding standard | PEP8, docstrings, `README.md` per subpackage, ADRs for key decisions |
| Logging | Central dual-channel logging instead of `print` |

> Vocabulary must follow the framework glossary at
> `docs/architecture/12-glossary.md`; no synonyms.
