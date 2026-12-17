---
status: as-is
verified: 2026-09-03
---

<!-- This file was developed with AI assistance. -->

# 2. Architecture constraints

Constraints that influence the architecture but are not design decisions (those are in chapter 9).
## 2.1 Technical constraints

Table 1 lists the technical constraints.

| Constraint | Value / fact |
|-------------|--------------|
| Language / version | Python `>= 3.12` |
| Repository shape | Monorepo, flat top-level packages (`ofact/`, `projects/`, `../../ofact_ui`) |
| Build backend and frontend | `setuptools` (dynamic version from `ofact.__version__`, deps from `requirements.txt`) |
| Installer | `uv` (recommended) or `pip >= 23.0`, editable install |
| Linting / formatting | Ruff: `select = ["E", "F"]`, `ignore = ["E501"]`, line length 88, double quotes, isort with `known-first-party = ["ofact"]` |
| Testing | `pytest` (only configured runner) |
| Optional components | Extras gate optional deps: `[agents]`, `[frontend]`, `[frontend-analytics]`, `[learning]`, `[tutorial]`, `[all]` |
| Agent runtime | XMPP-based: `spade`, `slixmpp`, `pyjabber` (extra `[agents]`) |
| Frontend | Dash + Plotly (`dash`, `dash-bootstrap-components`, `dash-vtk`, `plotly`) (extra `[frontend]`) |
| Operating systems | Linux, Windows | `pyproject.toml` classifiers |
| Core independence | The State Model (`ofact/twin/state_model/`) runs with the core install only; agents, frontend, learning and tutorial are opt-in |

<p class="ofact-caption">Table 1: Technical constraints.</p>

> Note: type checking (mypy), coverage, import-linter and pip-audit are **not**
> configured today (see root `AGENTS.md` Commands section). They are goals in
> ADR-0002, not current constraints.

## 2.2 Organizational constraints

Table 2 lists the organisational constraints.

| Constraint | Fact |
|-------------|------|
| Origin | Research project of HSBI and Fraunhofer ISST |
| Team | Small maintainer group (see chapter 1.3); no dedicated ops team |
| License | Code: Apache 2.0; documentation: CC-BY-4.0 |
| Release state | working version |
| Hosting | GitHub (`OpenFactoryTwin/ofact`), issues and feature requests via templates |

<p class="ofact-caption">Table 2: Organisational constraints.</p>

## 2.3 Conventions

- All code, comments, docstrings and identifiers in **English**.
- Terminology uses only terms from `12-glossary.md`; no invented synonyms (e.g. `Order` not "request", 
  `Process` not "task").
- Commit and PR titles follow **conventional commits**  (e.g. `fix: ...`).
- New dependency, new module, new pattern, or changed public API requires an
  ADR first, recorded in `docs/architecture/adr/`.
- Ruff style baseline applies to every change (4 spaces, line 88, double quotes,
  import blocks stdlib / third-party / local).
