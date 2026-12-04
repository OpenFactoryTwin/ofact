# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0014. Embedding-based value grouping in EventLogPreprocessing

- Status: proposed
- Date: 2026-10-10 (Decisions 8–10 added 2026-10-13)
- Affects:
    - `ofact/env/data_integration/preprocessing/preprocessing/value_grouping.py`
      (new `EmbeddingValueGrouper` + `EmbeddingValueGroupingConfig`, extended
      by an other bucket, analysis helpers and — Decisions 8–10 — cluster
      linkage, the Pre/Core/Post strategy structure, taxonomy and LLM cores)
    - `ofact/env/data_integration/preprocessing/standardization/event_log_standard.py`
      (new `EventLogSpecialHandling.GROUP_VALUES_EMBEDDING` token)
    - `ofact/env/data_integration/preprocessing/data_entry_mapping.py`
      (new `is_value_grouping_embedding()` helper, extended by parsed token
      parameters)
    - `ofact/env/data_integration/mapper_initialization.py`
      (`_parse_special_handling()` accepts a parameterized token form)
    - `ofact/env/data_integration/preprocessing/preprocessing/preprocessing.py`
      (`EventLogPreprocessing.preprocess()` gains a value-grouping step)
    - `ofact/env/data_integration/pipeline_building_blocks.yaml`
      (`special_handling_options` gains the token; validation compares token
      names only)
    - `ofact/env/data_integration/interim_results.py`
      (grouping-analysis tables exported through the existing xlsx path)
    - `../../../ofact_ui` and
      `../../../ofact_ui`
      (read-only model_generation review view rendering the artifacts, T-0066)
    - `ofact/env/data_integration/copilot/llm_client.py` (client pattern for
      the Decision 10 LLM core to reuse — lazy `openai` import, api key from
      the environment, `None` without a key)
    - `ofact/env/data_integration/tests/test_embedding_value_grouping.py` (new)
    - `pyproject.toml` (new `[embeddings]` optional extra)
- Related:
    - `ofact/env/data_integration/preprocessing/preprocessing/value_grouping.py`
      (`ValueGrouper` — the pre-existing difflib string-similarity grouper this
      ADR's `EmbeddingValueGrouper` sits beside, reusing its
      `group(values) -> dict[original, canonical]` contract and its
      most-frequent-canonical / custom-overrides semantics)

## Context

Event-log `PROCESS` columns (e.g. tk_uhde `Kurztext`, ~2000 distinct VAP names
like `Drehen;_Rohr_ø119/50_x_938_(G/P)`, `Sägen`, `TRENNEN`, `Vorwärmen und
Schweißen`) carry many semantically equivalent variants that differ in casing,
punctuation, ordering and wording. The existing `ValueGrouper` collapses only
near-duplicates via `difflib.SequenceMatcher` string ratio; it cannot group
semantically related but lexically dissimilar names (`Sägen` vs `TRENNEN`, the
many `Drehen;_Rohr_…` variants vs `Drehen`). Three forces require an embedding
option:

1. **Semantic clustering is needed for usable process models.** Without it,
   each wording variant becomes its own `Process`, fragmenting the model and
   breaking aggregation by process.
2. **A local, dependency-isolated path is required.** Embeddings pull in a
   heavyweight stack (torch + a model download). It must stay optional so the
   framework imports and runs without it, and so projects opt in explicitly.
3. **The yml already has a per-column activation hook.** `special_handling`
   (tokens like `ffill`, `timedelta`, `CLASSIFY_SUBTYPE`) is the established,
   token-based, no-parameter way to switch on a per-column preprocessing
   behaviour. A new token is the consistent way to expose grouping.

Working the tk_uhde `Kurztext` column with the implemented grouper surfaced
three further forces, answered by the decisions below:

4. **Per-column granularity tuning is required.** One module default
   (`similarity_threshold = 0.75`) cannot fit every column: two semantically
   equal `Drehen;_Rohr_…` variants stayed split while the same threshold also
   controls how eagerly distinct processes merge elsewhere. Threshold, tail
   bucket and model must be settable per `DataEntryMapping`.
5. **Granularity is a human decision, informed by artifacts.** A column is
   grouped towards a reporting level (5–9 groups) or a working level
   (15–40 groups); the right level is judged iteratively from a frequency
   list and a threshold sweep, and once judged it must be recorded
   reproducibly in the mapping configuration.
6. **Parameter entries must survive `ast.literal_eval`.**
   `mapper_initialization._parse_special_handling()` parses the
   `special_handling` entry with `ast.literal_eval`, so per-column parameters
   have to be expressed as a Python literal inside the token list.

## Decision

We will add an embedding-based value grouper as an optional capability, exposed
through a new `special_handling` token, with all heavyweight imports lazy. The
token gains a parameterized form; a human fixes granularity per column in an
artifact-based review loop whose decisions persist in the mapping
configuration.

### Decision 1 — new `[embeddings]` optional extra

`pyproject.toml` gains an `[embeddings]` extra (`sentence-transformers`).
It is added to the `all` aggregate but is **not** a base dependency, so
`ofact` imports and the difflib `ValueGrouper` keep working without it.

### Decision 2 — `EmbeddingValueGrouper` in `value_grouping.py`

A new `EmbeddingValueGrouper` + `EmbeddingValueGroupingConfig` sits beside
`ValueGrouper` and reuses its public contract `group(values) -> dict[original,
canonical]`, its most-frequent-canonical selection (ties broken alphabetically)
and its `custom_overrides` semantics (overrides keyed by original value,
applied after grouping). `sentence_transformers` and `numpy` are imported
**lazily inside methods**, so the module imports cleanly without the extra.
A `fold_near_duplicates_first` option (default `True`) runs the difflib
`ValueGrouper` first to collapse cheap near-duplicates, reducing the set that
is embedded. Clustering is cosine similarity (normalised embeddings) over a
threshold graph resolved by connected components (union-find) — no extra
clustering dependency (e.g. HDBSCAN).

### Decision 3 — expose via the `special_handling` token, applied in `preprocess()`

A new `EventLogSpecialHandling.GROUP_VALUES_EMBEDDING` token (string value
`"GROUP_VALUES_EMBEDDING"`) reuses the existing yml hook, mirroring
`CLASSIFY_SUBTYPE`, and comes in two forms: the bare string keeps the sensible
defaults baked into `EmbeddingValueGroupingConfig` (backward compatible —
existing yml files keep working); the parameterized dict form carries
per-column parameters (Decision 5). `EventLogPreprocessing.preprocess()` gains
a value-grouping step applied after standardisation/rename and after the column
merge, before persistence: for every mapper whose `special_handling` contains
the token in either form, the column's unique values are grouped and the column
is rewritten to canonical values in place. `DataEntryMapping` gains
`is_value_grouping_embedding()` mirroring `is_classified_subtype()`,
recognizing both forms.

### Decision 4 — hermetic tests override the single network touchpoint

`EmbeddingValueGrouper._embed()` is the only method that loads the model and
touches the network. Unit and integration tests subclass / monkeypatch
`_embed()` to return deterministic vectors, so the test suite runs without
`sentence-transformers` installed and without any model download.

The parameter parsing, the other bucket and the analysis helpers below are
tested the same way — deterministic fake vectors, no network.

### Decision 5 — parameterized token: per-column parameters in the token entry

The `special_handling` entry is parsed with `ast.literal_eval`, so parameters
travel inside the token list as a dict literal:

```python
[
    {
        "GROUP_VALUES_EMBEDDING": {
            "similarity_threshold": 0.70,
            "min_share": 0.01,
            "other_label": "Sonstiges",
            "model_name": "paraphrase-multilingual-MiniLM-L12-v2",
            "custom_overrides": {"Drehen;_Rohr_ø119/50_x_938_(G/P)": "Drehen"},
        }
    }
]
```

The dict body maps 1:1 onto `EmbeddingValueGroupingConfig` fields; unknown
keys fail loudly at parse time. `mapper_initialization._parse_special_handling()`
splits each entry into token name and parameter mapping;
`is_value_grouping_embedding()` matches the token name of either form;
validation against `pipeline_building_blocks.yaml::special_handling_options`
compares token names only, so the registry stays unchanged. `preprocess()`
builds one `EmbeddingValueGroupingConfig` per column from the parsed
parameters, falling back to module defaults for missing keys. A per-column
`model_name` override is allowed; models are cached per preprocessing run, so
several grouped columns never reload the same model.

`similarity_threshold` is the granularity knob. The yml persists the
threshold; the resulting group count is an outcome, not an input. The level
guidance (reporting level 5–9, working level 15–40 groups) is recorded as a
comment next to the threshold — the group-count decision is documented, not
machine-enforced (see Alternatives).

### Decision 6 — other bucket: `min_share` cut on group shares, `other_label`

`min_share` (default `0.0` — behaviour unchanged, pure clustering) with
`other_label` (default `"Other"`, e.g. `"Sonstiges"` for a German report
language) implements the 1%-cut of the review workflow. After clustering,
every group whose share of the column's non-null values is below `min_share`
collapses into the single canonical `other_label` group, which does not count
towards the group number. The cut applies to group shares, never to raw value
shares: a productive `Process` spread over many rare wordings (thirty `Drehen`
variants, 0.5% each, 15% combined) is already one group and must survive the
cut. `custom_overrides` remain the escape hatch and can map a value out of the
other bucket explicitly.

### Decision 7 — analysis helpers and an artifact-based review loop

Three read-only helpers sit next to `group()` in `value_grouping.py`:

- `frequency_report(values)` — every distinct form with count and share,
  sorted by frequency; the basis for judging a column's relevance and its
  long tail before grouping.
- `sweep_thresholds(values, thresholds, **parameters)` — one embedding pass
  for the whole grid, clustered per threshold; reports per threshold the group
  count (excluding the other bucket), the coverage (share of non-null values
  mapped to a real group), the largest group's share and the other bucket's
  share — the data for the threshold/group-count diagram.
- `sweep_thresholds_groups(values, thresholds, **parameters)` (added
  2026-10-12) — the same sweep, additionally listing per threshold every
  group: canonical form, member values with per-value counts, group count and
  share. Both sweep helpers derive their rows from the assignment maps of one
  shared embedding pass, so the compound numbers agree with the metrics by
  construction. This helper backs the webui groups list below the sweep
  diagram.

`preprocess()` never invokes them. The review loop is artifact-based: run the
helpers, inspect the frequency list and the sweep (tables exported as xlsx
through the existing interim-results path for human inspection), then adjust
the yml parameters — granularity too coarse: lower the threshold or split
groups via `custom_overrides`; too fine: raise the threshold or merge groups
via `custom_overrides` — and re-run. The settled mapping configuration entry is
the decision protocol: parameters, overrides, the resulting group count and
surrounding comments record the column's granularity level, threshold, bucket
settings, each override's rationale, and per-group notes (canonical name,
boundary, example values). No pipeline mode pauses for human input; the
model_generation webui Table View renders the same artifacts read-only today
(T-0066, validated 2026-10-12), and the copilot proposal mechanism remains the
later interactive surface on top of them.

### Decision 8 — cluster linkage: leader clustering instead of connected components

Connected components (single linkage) let two clusters merge through a chain
of individually plausible edges: one chance edge joins whole components, and
the cluster diameter is unbounded. On tk_uhde this produced catch-all groups —
`FERTIG DREHEN` absorbing `Nachstreichen` and `Maßkontrolle` — that no
threshold tuning can split, because no single edge falls below the threshold;
that failure mode motivated this addendum. `EmbeddingValueGroupingConfig` gains
`linkage: Literal["single", "leader"] = "leader"`. Leader clustering mirrors
the difflib `ValueGrouper`: the most frequent unassigned value becomes a
center and absorbs only values similar to the center itself (frequency order,
ties alphabetical), so the cluster diameter stays bounded by the threshold
and transitive chaining is structurally impossible. The `group()` contract
thereby has one default cluster semantics in both groupers;
`linkage: "single"` remains an explicit, documented opt-in reproducing the
previous output. The default switch is a deliberate behaviour change: token
columns keep parsing (the token surface is unchanged; `linkage` rides the
parameterized body and is validated through the dataclass fields like
Decision 5), but every embedding-grouped column changes its group counts and
per-column thresholds must be re-picked with the sweep view (Decision 7).
Known cost: two frequent, close centers can split a semantically uniform set —
deterministic (frequency, then alphabetical), but a granularity shift to
judge in the review loop.

### Decision 9 — Pre / Core / Post structure with a thin strategy protocol

Grouping decomposes into three stages, of which only one is method-specific:

- **Pre** — text normalization and the optional difflib pre-fold
  (`fold_near_duplicates_first`, Decision 2).
- **Core** — the clustering decision: difflib, embedding (Decision 8),
  taxonomy, LLM (Decision 10).
- **Post** — most-frequent-canonical selection, `min_share` bucket cut
  (Decision 6), `custom_overrides`.

The post steps become method-independent module functions
(`assign_from_clusters`, `apply_bucket_cut`, `apply_overrides`) shared by
`group()` and the sweep helpers, ending the duplication between them (the
sweep path currently re-implements canonical/cut/override and reaches into
private members of a grouper instance). The pre stage fixes two observed
defects:

- The pre-fold hard-wires `ValueGrouper()` defaults (threshold 0.85). It gains
  a flat `fold_similarity_threshold: float = 0.85` config field — and through
  the 1:1 field-to-body mapping of Decision 5 a per-column yml parameter. A
  nested `fold_config` dict was rejected (see Alternatives).
- Embeddings receive the original representatives today; normalization only
  feeds the fold. `embed_normalized: bool = False` records that behaviour as
  the default; `True` is the evaluation variant, switched only on
  gold-sample evidence (the defect is observed, the gain is not).

Cores implement a thin `ValueGroupingStrategy` protocol
(`cluster(values, frequency) -> list[list[str]]`) — no registry, no factory,
no configuration inheritance. A deterministic `TaxonomyGrouper` core joins the
module: rule/lexicon matches on German composite heads (verb stems such as
`dreh`, `fräs`, `bohr`, `schleif`, `prüf`, `streich`, `härt`) route a value
into a category or leave it unassigned. Cores are partial: an unassigned value
passes to the next stage, so a column can chain cores (hard rules first, a
model core for the remainder); the concrete composition of a column arrives
with the respective cores (Follow-up). The public contract
`group(values) -> dict[original, canonical]` is unchanged — for the
similarity cores the canonical form stays the most frequent original
member of the cluster; amended 2026-10-17 in T-0070 for the taxonomy
core: rule clusters route to the category name (`original -> category`,
the frozen artifact form of Decision 10) and unmatched values map to
themselves.

### Decision 10 — LLM classification only in the review path; the pipeline consumes a frozen mapping artifact

An `LlmValueGrouper` core classifies each value independently against a
curated category list (`categories`, optional `category_descriptions`,
`few_shot`). Classification against a fixed target set makes chaining
structurally impossible — no value is ever compared to another value, and the
chosen category granularity replaces the similarity threshold as the primary
parameter. Responses are validated against the list; an invalid or unknown
category falls to `other_label` and is logged, and `allow_new_categories`
exists for exploration runs only. Three boundaries hold:

- **Review path only.** `preprocess()` never calls the LLM. A review run
  (Decision 7 loop) classifies a column, caches responses and exports a
  frozen mapping artifact: original → category, written by
  `save_frozen_grouping` as a project-side `frozen_grouping_<column>.yml`
  (`load_frozen_grouping` reads it strictly, provenance keys `model` and
  `categories` optional; `custom_overrides_snippet` renders the
  `initial.yml` block). The pipeline consumes that artifact through the
  existing `custom_overrides` — no new pipeline mechanism. This is distinct
  from the rejected
  API-*embeddings* alternative: network and cost stay out of `group()`, and
  the pipeline stays local, deterministic and replayable.
- **Client pattern, not new surface.** The core reuses the Copilot client
  pattern (`copilot/llm_client.py`: lazy `openai` import, api key and model
  roles from the environment, `None` without a key, so the caller degrades to
  the deterministic path). `openai` stays undeclared and lazy as in the
  Copilot — no new managed dependency — and the model name stays environment
  configuration, never an ofact default. The import-direction question is
  settled (2026-10-17, T-0071): the core takes its client through the
  existing `LlmLabellerClient` seam — each caller injects its client
  (`get_llm_client()` at the call site), `value_grouping.py` imports no
  client and `copilot/llm_client.py` stays untouched, so preprocessing
  grows no Copilot dependency.
- **Hermetic tests** (Decision 4): the suite mocks the client and never
  touches the network.

## Consequences

- Positive:
    - `PROCESS` columns can be collapsed semantically, producing usable process
      models instead of one `Process` per wording variant.
    - The capability is opt-in and isolated: no extra imports or runtime cost
      unless a column carries the token **and** the `[embeddings]` extra is
      installed.
    - The yml surface stays consistent with the existing `special_handling`
      token mechanism (no new per-column config schema).
    - The difflib `ValueGrouper` and its tests are untouched; the embedding path
      is purely additive.
    - Granularity is controllable per column — threshold, bucket and model via
      the parameterized token, module defaults via the bare token — resolving
      the token-only limitation.
    - Review artifacts (frequency list, threshold sweep and, per threshold,
      the group lists) feed the human granularity decision through two
      read-only surfaces today: the xlsx export and, since T-0066, the
      model_generation webui Table View, which renders the frequency table,
      the sweep diagram and the groups of the selected threshold from the
      same helper tables (no apply path).
    - The other bucket keeps report-level group counts (5–9) usable by bundling
      the long tail of one-off wordings.
    - The cluster diameter is bounded: the single-link catch-all groups
      observed on tk_uhde are structurally impossible, and the shared
      contract carries one default cluster semantics across both groupers.
    - The post steps exist exactly once: sweep helpers, xlsx export and webui
      render the same numbers by construction, and every future core reuses
      them instead of re-implementing them.
    - Taxonomy and LLM cores give the review loop methods that do not depend
      on a similarity valley: auditable rules for clear-headed composites,
      classification against a curated list for the ambiguous remainder.
- Negative:
    - A column carrying the token without the extra installed fails at runtime
      with a clear `ImportError` from the lazy import (no silent skip).
    - The parameterized token is more verbose than the bare string, must stay
      a valid Python literal, and adds dict-key unpacking to token validation
      and `is_value_grouping_embedding()`.
    - `min_share` can sweep genuinely distinct but rare activities into the
      other bucket: information loss, opt-in (default `0.0` keeps today's
      behaviour) and correctable per value via `custom_overrides`.
    - The kwarg-based wiring tests from the pre-token planning
      (`test_preprocessing_grouping.py`, which expected a `value_grouping=`
      kwarg on `DataEntryMapping`) were removed with the superseded wiring
      path (2026-10-10): they describe a *different* wiring path not pursued
      here, and the integration behaviour on the token path is covered by
      `test_embedding_value_grouping.py`.
    - Decision 8 is a planned behaviour change: every embedding-grouped column
      produces different group counts on re-run, so per-column thresholds must
      be re-picked (sweep view); a column wanting the old output pins
      `linkage: "single"` explicitly.
    - Leader clustering can split a semantically uniform set when two
      frequent centers lie close together — deterministic, but a granularity
      shift to judge per column.
    - Taxonomy rules are a curated inventory like `custom_overrides`; a
      composite head no rule matches stays unassigned for the next stage to
      catch or the review to notice.
    - Decision 10 review runs cost network calls and money, and the category
      list is manual curation — contained by the review-path-only boundary;
      the LLM core also inherits the Copilot's undeclared `openai` dependency
      and therefore runs only where that stack is installed.
- Follow-up:
    - The copilot proposal mechanism as the interactive successor of the
      read-only webui view: proposing mapping-configuration parameter changes
      (e.g. a different `similarity_threshold`) from the rendered artifacts.
    - Splitting a composite free-text column into sub-columns (e.g.
      `Drehen;_Rohr_ø…` → process plus part attributes) is upstream column
      derivation, not value grouping; it needs its own `special_handling`
      extension and proposal.
    - The difflib `GROUP_VALUES` token is wired through the same step
      (2026-10-11), but the analysis artifacts stay embedding-only: the
      threshold sweep and its group lists do not exist for difflib-only
      columns; extending them needs difflib-based sweep helpers.
    - Webui ergonomics details: closing the analysis modal by a backdrop
      click (the footer button only, today) and a display cap for very large
      other buckets in the groups table.
    - Gold sample: ~100 hand-labelled values per column under review; a run
      matrix (difflib / embedding single / embedding leader / taxonomy / LLM)
      reusing `_sweep_metrics` plus a method diff (which values two runs
      disagree on) — the basis for any statement about which method suits a
      column. First live run (2026-10-17, tk_uhde `Kurztext`, 300-value gold
      sample): gold F1 0.205 (difflib 0.85) / 0.061 (embedding single 0.75) /
      0.469 (embedding leader 0.75), the leader sweep peaking at F1 0.552 at
      threshold 0.80 — absolute numbers bounded by the single-model gold
      passes (both ran as one LLM at `temperature=0.0`, the second
      cache-identical), the method ordering is the robust statement.
    - The gold-sample probe's annotation passes run via an LLM labeller in
      `value_grouping.py` (`label_gold_sample` with an injected client,
      `fill_agreed_labels`, `save_gold_sample`; review path only, Decision
      10): agreed pairs pre-fill the final label, the human adjudication of
      the remains keeps the gold standard human-approved. A webui section
      triggers the passes. The labeller asks the client in chunks of at
      most 50 values (one `complete()` per chunk, `temperature=0.0`,
      `response_format` json object) with the FhGenie client's 120 s
      request timeout (2026-10-17): the endpoint measurement showed
      prompts beyond ~2k chars never answered (the former 600 s SDK
      default burned) and key fidelity degraded with list size — chunking
      keeps both failure modes out and shrinks the retry scope from ~30
      minutes to per-chunk seconds, and the timeout bounds a hung
      request instead of stalling the pass for ten minutes. Values
      sharing a labeller key — case-folded, stripped of surrounding
      whitespace and of trailing `:.,;` punctuation — never share a
      chunk, which makes every per-chunk key unique under that key;
      response keys drifting from a requested value only by case,
      whitespace or that trailing punctuation are mapped back to it when
      unambiguous (each acceptance logged, everything else fails the
      pass; label agreement itself stays strict, so distinct labels never
      falsely agree). Both drift forms observed live (2026-10-17,
      `temperature=0.0`) were deterministic — `Masskontrolle` vs
      `MASSKONTROLLE` (three identical observations) and the dropped
      trailing colon on `Einlagern / Uhde Lg.Nr.:` — so strict-only would
      deadlock the probe.
    - `TaxonomyGrouper` and `LlmValueGrouper` as their own tasks, including
      the rule curation per value inventory, the frozen-artifact format and
      the client import direction.
    - Chained core composition as per-column configuration once several
      cores exist (e.g. taxonomy first, a model core for the remainder).

## Alternatives considered

| Option | Rejected because |
|---|---|
| New top-level `value_grouping` yml field per column | Introduces a new per-column config schema; the `special_handling` token hook already switches per-column behaviours (`CLASSIFY_SUBTYPE`) and was the chosen direction. |
| HDBSCAN / agglomerative clustering via scikit-learn | Adds a clustering dependency; connected components on a cosine-threshold graph is sufficient, dependency-free (numpy only) and deterministic. |
| API-based embeddings (OpenAI / …) | External dependency, per-call network and cost; a local model is the requirement. |
| Wire the difflib `ValueGrouper` through the pipeline in the same change | Separate concern; the kwarg-based wiring path planned in T-0043 was superseded by the token (its test file was removed with it, 2026-10-10). Kept out of scope. |
| Make `sentence-transformers` a base dependency | Heavyweight stack (torch + model download) must not be forced on all consumers; the optional-extra + lazy-import design keeps it isolated. |
| `target_group_count` in yml (choose the threshold so the group count hits n) | Connected components reach group counts in discrete steps; an exact count is not enforceable, so the yml persists the true machine parameter (`similarity_threshold`); 5–9 / 15–40 remain documented human guidance. |
| Value-level 1%-cut (drop rare raw values before clustering) | Would erase productive activities spread over many rare wordings (thirty variants, 0.5% each, 15% combined); the cut therefore applies to group shares after clustering. |
| Blocking interactive mode (pipeline pauses for human grouping decisions) | Requires checkpoint/resume machinery plus a UI; the artifact-based loop (xlsx analysis, yml decision, re-run) reaches the same decisions without a new runtime mode, and a later webui surface reuses the same artifacts. |
| Sub-column splitting (`Drehen;_Rohr_ø…` → process + part-attribute columns) inside this ADR | Deriving several columns from one is a different pipeline concern upstream of value grouping, with its own schema and validation surface; needs its own proposal. |
| Leader clustering as the *only* linkage (drop `single`) | Columns reviewed under the old behaviour must stay reproducible; `linkage: "single"` documents the escape hatch while the default moves on. |
| Complete / average linkage via scikit-learn | New clustering dependency (Decision 2's rationale); average linkage bounds nothing — leader bounds the diameter with no library. |
| Nested `fold_config` dict in the token body | The token body maps 1:1 onto flat dataclass fields (Decision 5); a nested dict needs its own parse-and-validate layer for a single knob. |
| LLM classification inside the pipeline `group()` path | Network and cost in the productive path; the frozen-artifact loop keeps `preprocess()` local, deterministic, replayable (same rationale as the rejected API-embeddings row). |
| Plugin registry / factory / config inheritance for strategy cores | Three to four implementations do not justify a registration layer; the thin protocol documents the seam without one. |
| A larger local embedding model instead of the taxonomy/LLM cores | The failure on short isolated compounds is a missing similarity valley, not model size; a heavier download adds cost without separating `FERTIG DREHEN` from `Nachstreichen`. |
