---
status: as-is
verified: 2026-09-08
---

<!-- This file was developed with AI assistance. -->

# 1. Introduction and goals

The system is the **control layer** of the OpenFactoryTwin platform (Ofact) for
**matrix-structured manufacturing systems (MMS)**. It plans and controls
production processes _and_ the associated material supply in an integrated
fashion via a decentralized multi-agent system (MAS).

This version is a **new architecture (redesign)** of a prototype that worked
functionally but was strongly centralized (a global `Agents` organisation
object, a central scheduler, shared agent state).

## 1.1 Task statement

| # | Requirement | Description |
|---|-------------|-------------|
| F1 | Order processing | Break production orders down into executable process steps and schedule them |
| F2 | Integrated material supply | Part availability and transport capacity (AGV) are part of the planning decision, not an afterthought |
| F3 | Decentralized negotiation | Coordination exclusively via FIPA Contract Net between Order and Resource agents |
| F4 | Agent discovery | Capability-based search for negotiation partners (FIPA Directory Facilitator) |
| F5 | Time control | Operation both in real time (shop floor) and accelerated simulation |
| F6 | Digital Twin connection | Create plan-PEs; `⚠️ _open_` return channel for actual-PEs |

## 1.2 Quality goals

| Prio | Quality goal | Scenario / motivation |
|------|--------------|-----------------------|
| 1 | **Modularity / extensibility** | New agent strategies (e.g. RL agents) can be plugged in without touching the core |
| 2 | **Performance** | ... |
| 3 | **Agent autonomy** | No global state, no central planning instance; local decisions |
| 4 | **Maintainability / comprehensibility** | Research code: PEP8, speaking names, docs, low onboarding hurdle |
| 5 | **Testability** | Components can be instantiated and tested in isolation |
| 6 | **Scalability** | Recursive negotiation instead of a central solver; agents stay lightweight |
| 7 | **Robustness (partial failure)** | Aspired; `⚠️ _open_` not implemented (no retries/timeouts) |

**Explicitly not a goal:** globally optimal schedules — in dynamic, distributed
environments this is not practical anyway.

## 1.3 Stakeholders

| Role | Expectation of the architecture |
|------|---------------------------------|
| Researchers / PhD students | Quickly plug in new negotiation and learning strategies |
| Supervisors (Prof. Schwede, A. Freiter) | Scientific traceability, comparability to the baseline |
| Students / newcomers | Readable, documented code |
| Ofact platform development | Clean separation control layer ↔ Digital Twin |
| Potential industry partner (IoT Factory HSBI Gütersloh) | Transferability to real hardware |
