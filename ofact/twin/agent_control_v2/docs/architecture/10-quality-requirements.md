---
status: as-is
verified: 2026-09-08
---

<!-- This file was developed with AI assistance. -->

# 10. Quality requirements

## 10.1 Quality tree

```text
Maintainability ── Modularity, readability, testability, documentation
Flexibility     ── Replaceable backends, injectable agent strategies
Autonomy        ── Local decisions, no global state
Scalability     ── Constant agent complexity, replicable services
Robustness      ── Partial-failure tolerance (⚠️ aspired, open)
```

## 10.2 Quality scenarios

| ID | Scenario | Expected reaction |
|----|----------|-------------------|
| Q1 | An additional identical assembly station is introduced | Registers capabilities in the DF, is found by searches from now on — no reconfiguration |
| Q2 | A researcher replaces the proposal evaluation with an RL agent | Only `evaluate_proposals_fn` is replaced; protocol and states unchanged |
| Q3 | Simulation without activity over long time intervals | Time service jumps to the next scheduled tick; no computation in between |
| Q4 | Part not available in buffer | Resource agent issues a supply-CFP downwards; proposal only for a satisfiable branch |
| Q5 | All agents passive, no wake-ups open | Time service detects the fixpoint, sends tick `-1`, simulation terminates |
| Q6 | DF backend switched to a distributed DB | Only the storage adapter is swapped; service logic and agent code unchanged |
| Q7 | Agent stops responding | `⚠️ _open_` no timeout/retry mechanism — behaviour undefined |
