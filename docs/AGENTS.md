# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# AGENTS.md — docs/

This file supplements the repository-root `AGENTS.md`. Global rules (style,
guardrails, DoD, read-order) live there and apply unchanged here.
Only the rules below are specific to the `docs/` tree.

## Scope
Documentation site for the OFacT framework. Markdown content is rendered with
**MkDocs Material** (custom `overrides/home.html`, `stylesheets/extra.css`).
A second, Sphinx-based code-doc setup is described in `docs/dev/` but not
configured here.

## Dev environment and commands
- No Node/yarn. MkDocs config (`mkdocs.yml`) is not currently in the repo and
  `mkdocs` is not installed in `.venv`, so a local site build is not runnable
  today. When `mkdocs.yml` is added, the commands will be `mkdocs serve` and
  `mkdocs build`.
- Until then, treat `docs/` as Markdown source only; verify links and rendering
  manually.

## Content structure rules
- `docs/architecture/` (arc42): numbered `NN-kebab-case.md` (`01-...` to `12-...`).
  Add a new chapter with the next sequential number; do not renumber existing
  files.
- `docs/architecture/adr/`: ADRs numbered `NNNN-kebab-case.md` (`0000-...`).
  Use `0000-template.md`. The root `AGENTS.md` read-order points here.
- `docs/twin/`, `docs/env/`, `docs/planning_services/`, `docs/projects/`:
  one kebab-case Markdown file per component; not numbered.
- `docs/dev/`: developer guides (setup, git, docker, exceptions, how-tos).
- `docs/assets/imgs/`: shared images.
- Heading style: sentence case, matching existing docs (e.g. `## Introduction`,
  `### Entities`). Do not switch to title case.
- Line wrapping: hard-wrap Markdown prose at ~120 characters. Tables are
  exempt (one row per line). This is a docs convention only and does not affect
  Python line length (Ruff, 88).

## arc42 frontmatter (mandatory)
Every file under `docs/architecture/` carries YAML frontmatter that the root
`AGENTS.md` read-order depends on. Preserve and update it on every edit:

```yaml
---
status: as-is      # or: stub
verified: <YYYY-MM-DD>
---
```

- `status: as-is` — trustworthy; may be cited as justification.
- `status: stub` — placeholder; never cite it, ask instead.
- Bump `verified` to today's date whenever you change the chapter's content.
- Only mark a chapter `as-is` if its content matches the code.

## Update policy
- A behavior or structure change in `ofact/twin/`, `ofact/env/`, or
  `ofact/planning_services/` should be reflected in the matching file under
  `docs/twin/`, `docs/env/`, or `docs/planning_services/`.
- A decision recorded as an ADR in `docs/architecture/adr/` supersedes prose in
  component docs; update the component doc to point to the ADR.
- Note: there is a second, older ADR collection at
  `docs/dev/ArchitectureDecisionRecords/` (MADR-style, table-tracked). New
  decisions go to `docs/architecture/adr/`, not the legacy folder.

## Licensing
- Code is Apache 2.0; documentation is CC-BY-4.0 (see root `README.md` Notice).
- Keep `# SPDX-License-Identifier: Apache-2.0` headers intact on any file that
  already carries one.
- AI-assistance marker: add `<!-- This file was developed with AI assistance. -->`
  directly under the SPDX header (and after any YAML frontmatter). Keep it on
  later edits; do not remove it. See root `AGENTS.md` for the global rule.
- New images/binary assets: record their source/license in the nearest
  `README.md` or a caption; no REUSE `.license` sidecar convention here.

## Quality
- Prefer small, focused docs diffs; no drive-by reformatting.
- Keep terminology aligned with `docs/architecture/12-glossary.md` and the
  implementation. No invented synonyms.
- Keep examples and command snippets consistent with the current install
  (`uv pip install -e ".[<extra>]"`) and test (`pytest -q`) workflows.
