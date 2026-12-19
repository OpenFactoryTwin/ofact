<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Documentation guidelines

Rules for the MkDocs site (`docs/`, rendered with MkDocs Material). They keep existing and new pages uniform. Collected
from the reviews of the user (2026-12-17); the general Markdown rules (sentence case, ~120 characters per line,
arc42 frontmatter) are in `docs/AGENTS.md`.

## Language and structure

- All site content is in **English**.
- **Top down:** start a topic with the big picture (what it is, where it sits), then go down step by step into the
  parts. A reader who stops after the first section still has the right overview.
- Write for the **developer and the user**: take them along with figures and examples, not with long prose.
- **Headings are formal and precise:** `Overview`, `Configuration`, `Running a scenario`, not conversational phrases
  such as `Where it sits`.
- Describe the modelled system as a **production and/or logistics system**, not only as a factory, where the
  statement is general.
- The execution side is the **simulation execution or the real world**; do not write as if only the simulation
  existed.
- Use the terms of the glossary (`docs/architecture/12-glossary.md`): Order, Process, ProcessExecution, resource.

## Vision: what is not built yet

- Do not collect the not-yet-built on a separate page. Mark it **where it belongs in the content**, with a vision box:

  ```markdown
  ??? vision "Vision: ResourceRequests for further resources"
      A further resource of another Resource Agent will be requested with a ResourceRequest … Not built yet: …
  ```

  The box type `vision` (`docs/stylesheets/extra.css`) is orange with an eye icon. Write it collapsible (`???`), so
  the page shows what works today and the reader opens the vision on demand.
- Everything outside a vision box must work today. Inside it, say clearly what exists (e.g. a setting that is not
  read), what is planned and what is still an open question.

## Examples across pages

- Describe a component top down: first the parts at a glance (figure plus short table), then each part in detail.
- Use **one running example** through related pages (e.g. the same t_shirt Order for every agent and for the Order
  walkthrough), so the reader recognises it on each page.

## Figures

- **Every figure has a caption** directly below it, numbered per page, short and crisp:

  ```html
  <p class="ofact-caption">Figure 1: Agent Control v2 in the Digital Twin: plans go out, feedback comes back.</p>
  ```

  The class `ofact-caption` (`docs/stylesheets/extra.css`) sets it small, centred and grey.
- **Every figure is introduced before it appears**: a sentence in the text names it and says what it shows, e.g.
  "Figure 2 shows which messages the agents of one Order exchange." The reader knows what to look for before seeing it.
- **Figures are centred.** Mermaid diagrams and images that stand alone in a paragraph are centred by the stylesheet;
  do not centre by hand.
- **Figures must stay readable.** Keep only the blocks the figure is about; drop peripheral ones (e.g. an output
  file) and mention them in the text instead. Prefer a top-down layout (`flowchart TB`) or nested subgraphs over a
  long left-to-right chain, which the page shrinks until it is unreadable.
- Diagrams are **Mermaid** in the Markdown (flowchart, sequence, state, class diagrams); no exported images of
  diagrams.
- **Illustrations** (e.g. the cards on the home page) are own SVGs in the colours of the OFacT UI
  (`ofact_ui/assets/base.css`):

  | Colour | Variable | Use |
  |---|---|---|
  | `#179C7D` | `--fhg-green` | main areas |
  | `#2E3A3F` | `--anthracite` | outlines, structure |
  | `#FDA621` | `--hsbi-primary` | accent, one or two elements per picture |
  | `#E3F1ED` | `--fhg-green-tint` | background |

- **SVG figures get a width** where they are embedded, e.g.
  `![Alt text](../assets/imgs/figure.svg){ width="720" }`. An SVG with only a `viewBox` has no size of its own; in a
  centred paragraph the browser draws it 0 wide, the page shows an empty space although the file opens on its own.
- No images from third parties (e.g. websites) without the right to use them.

## Tables

- **Every table has a caption** directly below it, numbered per page separately from the figures:
  `<p class="ofact-caption">Table 1: The tasks of the Order Agent with the example.</p>`.
- **Every table is introduced before it appears**, like a figure: "Table 2 lists the settings of this task.", or
  a lead-in sentence that ends with "(Table 3):".

## Examples

- Code examples must run as shown; run them once before publishing.
- Show only what the reader needs at that point; long or rarely needed examples go to the detail pages, not to the
  home page.

## Checks before publishing

```bash
NO_MKDOCS_2_WARNING=1 .venv/bin/mkdocs build --strict
```

The build must pass without warnings. Mermaid is rendered only in the browser: look at changed figures with
`.venv/bin/mkdocs serve` (http://127.0.0.1:8000/ofact/).
