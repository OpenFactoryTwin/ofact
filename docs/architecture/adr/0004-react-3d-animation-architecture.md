<!-- This file was developed with AI assistance. -->

# 0004. React 3D rendering library and animation architecture for factory_visualization

- Status: accepted
- Date: 2026-09-17
- Affects: ofact_ui/modules/factory_visualization (react/ + callbacks.py + layout.py), operator_view/physical_model/
- Epic: E-003 (physical_model → React migration)

## Context

The legacy `physical_model/` module renders a Dash-native 3D view and a
replay animation. E-003 migrates it to a React microfrontend embedded in the
`../../../ofact_ui` Dash module via an iframe and a typed
`postMessage` bridge (ADR 0003). Before any visualization code is written
(T-0019–T-0023) we must settle two decisions: which React 3D library to use,
and who drives the animation frames.

The existing `physical_model/callbacks.py` computes entity positions
server-side via `ofact/env/replay.py` `Replay` and pushes frames on a
`dcc.Interval` (`fl_tick`). The React scaffold at
`../../../ofact_ui` (Vite + React + TypeScript, port
3000) already implements the `FvMessage` postMessage contract
(`state:init`/`state:update` Dash→React, `selection:change`/`navigation:request`/
`resize` React→Dash) mirrored by the Python validator in `callbacks.py`.

## Decision

We will use **react-three-fiber with drei** as the React 3D library, and we
will drive animation with **Option A — Dash-driven frames**: Python keeps the
position-interpolation logic and pushes each frame to React over
`postMessage`, exactly as the legacy module does today.

### Library choice: react-three-fiber + drei

The visualization is a React component inside the existing Vite + React +
TypeScript scaffold. react-three-fiber (R3F) provides a declarative, React
idiomatic wrapper over three.js and integrates with the component tree,
state, and hooks already in use; drei supplies common helpers (grids,
controls, environment) that the factory floor scene needs. three.js is the
renderer underneath either way, so both options carry the same core bundle;
R3F adds only a thin declarative layer on top. Plain three.js was rejected
because it pushes imperative scene-graph management and manual
render-loop/lifecycle handling into React, duplicating what R3F already
solves and increasing per-component boilerplate.

### Animation model: Option A (Dash-driven)

Python-side `physical_model/callbacks.py` (later ported to
`factory_visualization/callbacks.py`) continues to compute entity positions
server-side. A `dcc.Interval` (`fl_tick`) advances the animation and pushes a
`state:update` frame to React via `postMessage`; React renders whatever frame
it receives. This reuses the existing, tested Python interpolation logic
(`_get_replay_positions`, `_get_fallback_positions`, `_moving_positions`,
`ofact/env/replay.py` `Replay`) and keeps the time source and simulation
state in one place (the Dash server), so no logic is duplicated and the
client never needs the raw replay event log.

## Consequences

- Positive: no duplication of position-interpolation logic; the Dash server
  stays the single owner of simulation state and time; R3F keeps the React
  scene declarative and composable with the existing scaffold and `FvMessage`
  bridge.
- Negative: per-frame latency and overhead from a Dash callback roundtrip on
  every `dcc.Interval` tick; animation smoothness is bounded by the interval
  rate and network/iframe messaging, not by the browser's 60 fps loop; R3F +
  drei add dependencies and a learning surface beyond plain three.js.
- Follow-up: new constraint in ch. 05 of the architecture docs; the React side
  must keep the `FvMessage` `state:update` contract in sync with the Python
  validator in `factory_visualization/callbacks.py`.

## Alternatives considered

| Option | Rejected because |
|---|---|
| Plain three.js (no R3F) | Imperative scene-graph and render-loop management inside React components; more boilerplate and lifecycle handling; three.js core is bundled either way so there is no meaningful bundle saving |
| Option B — React-driven animation (local `requestAnimationFrame`, replay log sent once, TS port of `_get_replay_positions`/`_get_fallback_positions`/`_moving_positions`) | Duplicates the interpolation logic in TypeScript, creating two divergent implementations that must be kept in sync; rejected despite the smoother 60 fps it would allow because reuse and a single time source outweigh the latency of Option A |

## References

- ADR 0003 — plugin interface, callback-ID prefixing, and the typed
  `postMessage` bridge that `factory_visualization` implements.
- `../../../ofact_ui` — the `FvMessage`
  contract (`state:update`) this decision relies on.
