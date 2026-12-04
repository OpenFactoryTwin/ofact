<!-- This file was developed with AI assistance. -->

# Agent Control v2 — Architecture (arc42)

Component-level arc42 documentation for the `agent_control_v2` module, the
reimplementation of `agent_control` based on Finite-State-Machine behaviours.

**System:** Agent-Based Decentralized Scheduling with Integrated Material
Supply (Ofact Agent Control V2)
**Source:** Master thesis R. Sliwinski (1238518), HSBI, July 2025
**Version:** 1.0 (derived from the thesis) — as of 2026-09-07

> Note: points the thesis does not cover are marked `⚠️ _open_`.

## Purpose

This documentation **accompanies the restructuring** of `agent_control` into
`agent_control_v2`. It is maintained alongside the code so the new structure,
its decisions and its open points stay visible while the reimplementation
progresses. When a chapter's content is verified against the code, its
frontmatter `status` flips from `stub` to `as-is`.

## Reading guide

| You are about to...              | Read        |
|----------------------------------|-------------|
| understand the module            | 01, 03, 05  |
| change a behaviour / agent       | 05, 06, 08  |
| record / review a decision       | 09          |
| touch legacy `agent_control`     | 11 first    |

## Status of chapters

All chapters are now `as-is` (verified against the thesis-derived content).
Never cite a `stub` chapter as justification — ask instead.

| Ch | File                                | Status |
|-----|-------------------------------------|--------|
| 01  | 01-introduction-goals.md            | as-is  |
| 02  | 02-constraints.md                   | as-is  |
| 03  | 03-context-scope.md                 | as-is  |
| 04  | 04-solution-strategy.md             | as-is  |
| 05  | 05-building-blocks.md               | as-is  |
| 06  | 06-runtime-view.md                  | as-is  |
| 07  | 07-deployment-view.md               | as-is  |
| 08  | 08-crosscutting-concepts.md          | as-is  |
| 09  | 09-architecture-decisions.md         | as-is  |
| 10  | 10-quality-requirements.md           | as-is  |
| 11  | 11-risks-technical-debt.md           | as-is  |
| 12  | 12-glossary.md                      | as-is  |

See the repository-root `AGENTS.md` and `docs/architecture/` for the
framework-level arc42 that this component doc fits into. The framework
glossary at `docs/architecture/12-glossary.md` is the single source of truth
for vocabulary and takes precedence over the component glossary (chapter 12).
