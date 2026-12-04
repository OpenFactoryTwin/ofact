<!-- This file was developed with AI assistance. -->

# `docs/in_revision/` — quarantine for superseded docs

This folder quarantines stale or contradictory docs that would mislead readers
but may retain historical value. Separating them from trustworthy docs lets a
reader know that anything **outside** `in_revision/` is current.

## Convention

- **Purpose:** quarantine for stale/contradictory docs that would mislead
  readers but may retain historical value; separates them from trustworthy
  docs so a reader knows anything outside `in_revision/` is current.
- **Naming:** `docs/in_revision/<name>.md` — preserve the original filename for
  traceability. Example: `docs/in_revision/order_pool_agent_restructuring.md`.
- **Banner:** each quarantined doc carries a header banner noting the
  supersession, the superseding ADR, and that the file is kept for historical
  reference only — e.g. "> **IN REVISION — superseded by ADR 0008.** Reason:
  ... See `docs/architecture/adr/0008-...md`. Historical reference only; do not
  use as a current spec."
- **Lifecycle:** stale/contradictory → move to `in_revision/` (with banner) →
  either updated and moved back, or removed once the supersession is fully
  captured in ADRs / arc42.

## Entries

| File | Superseded by | Relocated from | Moved on |
|------|---------------|----------------|----------|
| `order_pool_agent_restructuring.md` | ADR 0008 | `ofact/twin/agent_control_v2/docs/` | 2026-10-05 |
