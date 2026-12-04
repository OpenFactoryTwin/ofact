# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0025. One shared SSL context for the in-process runtime of agent_control_v2

- Status: accepted
- Date: 2026-11-02
- Affects:
    - `ofact/twin/agent_control_v2/simulate.py` — `ScenarioSimulation` build and
      tear-down (the window in which the shared context is active)
    - `ofact/twin/agent_control_v2/utils/shared_ssl_context.py` — install /
      uninstall of the shared context
- Related:
    - ADR 0019 (v2 simulation runtime) — in-process runtime, no XMPP connection
    - `ofact/twin/agent_control_v2/agents/basic.py` — `_async_connect` replaces the
      spade client by `_InProcessClient` in in-process mode

## Context

spade builds an `XMPPClient` in `Agent._async_start` for every agent before it
connects (`spade/agent.py`). Its base `slixmpp.xmlstream.XMLStream.__init__`
calls `ssl.create_default_context()`, which loads the complete system
certificate store each time. In the in-process runtime
`DigitalTwinAgent._async_connect` immediately replaces that client by
`_InProcessClient`; the SSL context is built and never used.

Measured on t_shirt (2026-11-02, 20 orders, WIP 3): 36 agents, 36 contexts,
about 0.9 s of a 1.3–2.2 s simulation run. The cost grows linearly with the
number of agents (every Order Agent is a spade agent).

Options:

- **A1 — patch per agent start** (swap `ssl.create_default_context` around
  `super()._async_start()`): rejected. The window spans awaits; agents start
  concurrently, nested save/restore can leave the patch installed for good.
- **A2 — one shared context per in-process run** (chosen): while a
  `ScenarioSimulation` runs, `ssl.create_default_context()` *without
  arguments* returns one context built once; every other call passes through
  to the original function. Installed in `build()`, removed in `_tear_down()`,
  like the existing swap of `TIME_PROVIDER_KIND` / `CONTACT_PROVIDER_KIND`.
- **B — own `_async_start` without slixmpp client** in `DigitalTwinAgent`:
  cleanest at run time but copies spade's start sequence (presence, plugin
  hooks, behaviours); breaks silently on spade updates. Kept as a fallback.
- **C — keep as is**: 0.9 s fixed cost per run, more with more orders.

## Decision

1. In the in-process runtime of agent_control_v2, `ScenarioSimulation`
   installs a shared default SSL context for the duration of the run (A2).
2. Only calls without arguments are served from the shared context; calls with
   `purpose`, `cafile`, `capath` or `cadata` go to the original function.
3. Install and removal are reference-counted and always paired
   (`try/finally` in `run`), so a failed run or nested runs restore the
   original function.
4. The XMPP runtime (REST time provider, real connections) is not affected:
   the swap is only active inside `ScenarioSimulation`, which runs in-process
   only (ADR 0019).

## Consequences

- About 0.9 s less per t_shirt run; agent start cost no longer depends on the
  certificate store.
- During a run, code in the same process that calls
  `ssl.create_default_context()` without arguments gets the shared context.
  Mutating it (e.g. `verify_mode`) would affect the others. The in-process
  runtime opens no network connections, so no caller uses it for real TLS.
- A library-internal detail (slixmpp builds the context in its constructor) is
  relied on for the saving, not for correctness: if slixmpp changes, the
  saving disappears, behaviour stays the same.
- Tests: the shared context is returned only inside the window, calls with
  arguments pass through, the original function is restored after a run and
  after a failing run, nested installs restore correctly.
