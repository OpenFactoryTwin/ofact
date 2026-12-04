<!-- This file was developed with AI assistance. -->

# 0015. Serve the fv React bundle from the Dash server (production first)

- Status: accepted
- Date: 2026-10-09
- Affects: webui/modules/factory_visualization (react/vite.config.ts, static.py,
  layout.py, callbacks.py)
- Epic: E-003 (physical_model → React migration)

## Context

The `factory_visualization` module embeds its React microfrontend via an
iframe (ADR 0003). So far the iframe loaded the Vite dev server
(`http://localhost:3000`), so the visualization only worked while a Node
process was running; the production build (`react/dist`) existed but no route
served it. Normal app operation (combined shell on Port 8050, standalone
wrapper on Port 8053, other user machines, server operation) cannot assume a
dev server. The plugin interface (ADR 0003) has exactly three callables and
both shells already call `register_callbacks(app)`.

## Decision

We serve the built bundle from the embedding Dash app itself, production
first: `register_callbacks(app)` additionally registers Flask routes on
`app.server` that serve `react/dist` under `/fv/react/` (via Flask's
`send_from_directory`, already a Dash dependency), and the iframe in
`layout.py` loads `/fv/react/index.html` by default; the Vite dev server
stays opt-in for HMR development via the environment variable
`FV_REACT_DEV=1`. Vite builds with `base: "./"` so the bundle's asset URLs
resolve under the `/fv/react/` mount on any host and port. If `react/dist` is
missing, the route answers 404 with a build hint.

## Consequences

- Positive: the visualization works in every shell without a Node process
  and is same-origin with its host; `register_callbacks` remains the single
  activation point; `dist/` stays a git-ignored build artifact.
- Negative: after changing React code, `npm run build` must be run once per
  machine (the 404 hint documents this); `register_callbacks` registers a
  static route in addition to callbacks.
- Follow-up: the postMessage bridge stays unchanged (`'*'` target origin,
  the `event.source` check is origin-agnostic); reuse this serving pattern
  for other static assets only after a new proposal.

## Alternatives considered

| Option | Rejected because |
|---|---|
| Keep the Vite dev server as the only bundle source | requires a permanently running Node process on every machine; not deployable |
| Copy `dist/` into the served assets folder (`app.py` `SERVED_ASSETS`) | mixes build artifacts into another module's source folder; Dash 4 serves exactly one assets folder |
| Add a fourth plugin callable (`register_static`) | grows the ADR 0003 interface for one consumer that `register_callbacks` already covers |
