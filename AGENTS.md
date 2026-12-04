# AGENTS.md

<!-- This file was developed with AI assistance. -->

Repository-wide guidance for all coding agents. Source of truth for architecture is `docs/architecture/` (arc42), not
the code.

## Read order and precedence

- Start here for global rules; nearest file wins.
- Then the closest module file, if present: `ofact/<module>/AGENTS.md`.
- Then the current task file under `docs/tasks/`, if one exists.

| Before you...               | Read                                                                          |
|-----------------------------|-------------------------------------------------------------------------------|
| change code in one module   | `architecture/05-building-blocks.md`, `12-glossary.md`                        |
| change code across modules  | + `08-crosscutting-concepts.md`, `09-architecture-decisions.md`               |
| touch legacy / frozen code  | `11-risks-technical-debt.md` FIRST                                            |
| add a dependency or pattern | `09-architecture-decisions.md`, then write an ADR in `docs/architecture/adr/` |
| add a feature               | `01-introduction-goals.md`, `03-context-scope.md`, `05`, `08`                 |

Only trust chapters marked `status: as-is`. Never cite a `stub` chapter - ask instead. Current status: `01`–`12` are
`as-is`.

## Layout and tooling

- Python 3.12, venv in `.venv`, top-level packages `ofact/`, `projects/`, `ofact_ui/`.
- Install: `uv pip install -e ".[dev]"` (minimum); add extras as needed:
  `[agents]`, `[ofact_ui]`, `[ofact_ui-analytics]`, `[learning]`, `[tutorial]`, `[all]`.
- Run all commands from the repository root.

## Commands

- test:      `pytest -q`
- format:    `ruff format .`
- lint:      `ruff check . --fix`

## Global invariants

- Use only terms from `12-glossary.md`; never invent synonyms (e.g. `Order` not `request`, `Process` not `task`).
- A `ProcessExecution` is always in state `planned` (future) or `executed` (past).
- The `StateModel` (static structure) and `Agent Control` (behaviour) are separate; 
  control logic lives in agents, not in the `StateModel`.
- The `StateModel` is the central, single source for all `DigitalTwinObject`s. (central point for domain language)

## Scope discipline

- Change only the files listed in the current task file. Anything else: stop and ask.
- One concern per change set, target below ~400 changed lines. If it grows: propose a split.
- Keep diffs focused; no drive-by reformatting, no opportunistic refactoring.
- Behaviour change and refactoring are always separate commits, never one.
- New dependency, new module, new abstraction layer, changed public API:
  propose it first, then an ADR in `docs/architecture/adr/`, then code.

## Testing policy

- New and changed code in `ofact/twin/` and `ofact/env/`: tests are mandatory.
- Untested legacy code: write characterisation tests (snapshot / golden master) first, get them green, then change
  behaviour.
- `projects/` and `ofact_ui/`: tests are welcome but do not block small focused changes.
- Reuse existing fixtures from the nearest `tests/` directory instead of inventing ad-hoc data.
- One behaviour per test. Do not mock our own domain code.

## Style and quality baseline

- Ruff-enforced: 4 spaces, line length 88, double quotes, import blocks stdlib / third-party / local.
- Ruff config: `select = ["E", "F"]`, `ignore = ["E501"]`, `known-first-party = ["ofact"]`.
- Type hints on every new or changed public function.
- Google-style docstrings on every public module, class and function.
- Module docstring: first line "This file is <what it is>.", then one usage example.
- Inline comments stay light: one sentence, only for genuinely difficult blocks.
- Do not end single-line comments with a trailing period.
- Tests need no explanatory comments unless a case is genuinely non-obvious.
- Naming: use only terms from `12-glossary.md`. No synonyms.
- Keep the `# SPDX-License-Identifier: Apache-2.0` header intact; on any change to a file, bump the copyright year range
  end to the current year.
- AI-assistance marker: on any file changed with AI assistance, add a marker line directly under the SPDX header —
  Python `# This file was developed with AI assistance.`, Markdown
  `<!-- This file was developed with AI assistance. -->` (after frontmatter). Keep it on later edits; do not remove it.
- Commit and PR titles follow conventional commits with scope, e.g. `fix(state-model): ...`.

## Language

All code, comments, docstrings and identifiers in **English**.

## Communication

Be concise. Lead with the key point. Prefer a short summary over long lists.

## Ask for Context

If intent, domain rules or business logic are unclear, ask one targeted question before writing code. Never invent
domain rules.

## Step-by-Step

Restate the overall goal at each step, e.g. "Step 2/4 - validation layer; goal: fully tested order pipeline". Each step
must be testable on its own. Stop at the checkpoint and wait for validation before continuing.

## Task workflow

- Exactly one work item is active, in `docs/tasks/active/`:
  either a file `T-NNNN-slug.md` or an epic folder `E-NNN-slug/`.
- For an epic: read `epic.md`, then `progress.md`, then only the sub-task named in `active_task:`. Do not read ahead
  into later sub-tasks.
- Resume from the "Next step" block. Do not re-plan the epic.
- `epic.md` and all files in `tasks/` are read-only for you. If a spec is wrong or incomplete, stop and ask.
- `progress.md` is yours: keep frontmatter and "Next step" accurate before ending a session; append one Log entry per
  closed sub-task. Append-only.
- Stop when a milestone is reached and wait for validation. A milestone must leave the repo green - never end a session
  mid-milestone without saying so in "Next step".
- Never change `status:` and never move folders between lifecycle dirs.

## Guardrails

- Never commit, push, merge, tag, release or deploy unless explicitly requested.
- Never install dependencies, edit lock files, or fetch from the network unprompted.
- Never delete files or change public APIs without proposing the change first.
- Never delete, skip or weaken a test to make the suite pass. Report the failure.
- Never edit CI config or baselines to silence a violation.
- Never read or print secrets, tokens or `.env` files. If such content appears, stop and ask before continuing.

## Definition of Done

1. Every acceptance criterion from the task file listed, with how you verified it.
2. test, format, lint - all green, commands pasted.
3. One concern, under ~400 lines.
4. `docs/` updated if behaviour, structure or a decision changed.
5. Summary: what changed, what you deliberately did NOT change, open risks.

## Maintainer note - keeping this file effective

Guidance for whoever edits this file, not runtime rules for agents:

- Keep it short, structured, imperative. Adding a rule means removing one.
- Prefer concrete project facts and runnable commands over generic advice.
- Anything an agent could guess correctly does not belong here.
- Do not duplicate `docs/architecture/`; link or defer instead.
- Every hard rule should be enforceable by a command in the Commands section.
