# OFacT Factory Visualization (React microfrontend)

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

Vite + React + TypeScript microfrontend for the factory visualization. It runs
on its own dev server (Port 3000) during development and is embedded in the
Dash app via an `<iframe>` (T-0016). Communication between Dash and React is a
typed `postMessage` API (ADR 0003).

## Development

```bash
npm install
npm run dev        # Vite dev server on http://localhost:3000 (HMR enabled)
npm run build      # type-check (tsc) + production build into dist/
npm run preview    # serve the production build
```

## Test page

Open `http://localhost:3000/test-host.html` while `npm run dev` is running.
The test host embeds the microfrontend in an iframe, sends `state:init` /
`state:update`, and logs everything the app posts back (`selection:change`,
`position:change`, `navigation:request`, `resize`).

## postMessage API

Every message is a JSON-serializable object `{ type, payload }` with `type` as
the discriminator. Types live in `src/types.ts`; the Dash-side validator
(T-0016) mirrors them. Keep both in sync.

### Dash → React

| type          | payload                                          | purpose                          |
|---------------|--------------------------------------------------|----------------------------------|
| `state:init`  | `{ stateModelRef, snapshot }`                    | initial state model snapshot     |
| `state:update`| `{ objectId, changes: [{ attribute, value }] }`  | incremental state change         |

### React → Dash

| type                 | payload                              | purpose                                      |
|----------------------|--------------------------------------|----------------------------------------------|
| `selection:change`   | `{ objectId, objectType? }`          | user selected an object in the view          |
| `position:change`    | `{ objectId, x, y }`                 | user dragged a stationary resource (T-0022)  |
| `navigation:request` | `{ view, params? }`                  | user requests navigation to a view           |
| `resize`             | `{ height, width }`                  | report content size for iframe sizing        |

### Example

```js
// host -> app
frame.contentWindow.postMessage(
  { type: "state:init", payload: { stateModelRef: "model-1", snapshot: {} } },
  "*"
);

// app -> host
window.parent.postMessage(
  { type: "selection:change", payload: { objectId: "res-1" } },
  "*"
);
```

## Notes

- The `snapshot` payload in `state:init` is opaque until T-0017 defines the
  scene structure consumed by the 3D visualization.
- `resize` is sent on mount and on window resize so the Dash side can size the
  iframe.
