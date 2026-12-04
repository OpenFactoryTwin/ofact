<!-- This file was developed with AI assistance. -->
# preprocessing/preprocessing

This folder hosts the event-log preprocessing stage: `preprocessing.py`
(`EventLogPreprocessing`, driven by `DataEntryMapping` objects), `raw_preprocessing.py`
and — the focus of this README — `value_grouping.py` (ADR 0014).

## `value_grouping.py` — what it is

A pandas-free module that collapses the wording variants of one event-log column into
canonical forms. Every core exposes the same contract — `group(values) -> dict[str, str]`,
mapping each original value to its canonical form. The pipeline wires the deterministic
cores through `special_handling` tokens on the `DataEntryMapping`; the gold-sample and
LLM helpers run on the review path only and never inside the pipeline.

## Flow chart

```mermaid
graph TD
    subgraph PIPE["Pipeline: EventLogPreprocessing (deterministic, production)"]
        C["event-log column<br/>with wording variants"]
        C -->|"special_handling:<br/>GROUP_VALUES"| VG["ValueGrouper<br/>difflib near-duplicates<br/>(pure stdlib)"]
        C -->|"special_handling:<br/>GROUP_VALUES_EMBEDDING"| EG["EmbeddingValueGrouper<br/>Pre: fold near-duplicates<br/>Core: leader clustering on embeddings<br/>Post: bucket cut + overrides"]
        VG --> M["dict[str, str]<br/>original → canonical"]
        EG --> M
        M --> W["event-log column rewritten<br/>to canonical values"]
    end

    subgraph REV["Review path (artifacts, never invoked by the pipeline)"]
        RC["column under review"]
        RC --> GS["gold sample: draw values →<br/>LLM labeller (2 passes) →<br/>adjudication → save (yml)"]
        GS --> RM["run_matrix / method_diff —<br/>cores measured against gold labels"]
        RC --> TG["TaxonomyGrouper<br/>curated stems (rules)"]
        RC --> LG["LlmValueGrouper<br/>curated categories,<br/>injected LLM client"]
        TG --> RM
        LG --> RM
        LG --> FA["frozen mapping artifact<br/>original → category (yml)<br/>save_frozen_grouping /<br/>load_frozen_grouping"]
    end

    FA -. "custom_overrides on the<br/>grouping config (initial.yml)" .-> EG
```

## The four cores

| Core | Config | Groups by | Invoked by |
|------|--------|-----------|------------|
| `ValueGrouper` | `ValueGroupingConfig` | difflib string similarity,<br/>most-frequent canonical | pipeline token `GROUP_VALUES` |
| `EmbeddingValueGrouper` | `EmbeddingValueGroupingConfig` | sentence-transformers embeddings<br/>(lazy import, `embeddings` extra),<br/>leader linkage by default, Pre/Core/Post | pipeline token `GROUP_VALUES_EMBEDDING` |
| `TaxonomyGrouper` | `TaxonomyValueGroupingConfig` | curated stems in casefolded tokens;<br/>matched → category name,<br/>unmatched → itself | review caller (no pipeline token) |
| `LlmValueGrouper` | `LlmValueGroupingConfig` | LLM classifies chunks of ≤50 values<br/>against curated categories;<br/>other answers → `other_label` | review caller only (ADR 0014 D10);<br/>pipeline consumes the artifact<br/>via `custom_overrides` |

Shared post steps of the embedding, taxonomy and LLM cores: `_apply_bucket_cut`
(groups below `min_share` collapse into `other_label`) and `_apply_overrides`
(`custom_overrides` last). The difflib `ValueGrouper` applies overrides only.

## Review helpers (never called by the pipeline)

Gold sample (`load_gold_sample`, `draw_gold_sample_values`, `gold_sample_agreement`,
`compare_to_gold_sample`, `save_gold_sample`, `fill_agreed_labels`), method quality
(`run_matrix`, `method_diff`, `sweep_gold_sample`, `frequency_report`,
`sweep_thresholds`), the two-pass LLM labeller `label_gold_sample` with an
injected client (`LlmLabellerClient` seam — this module imports no client),
and the frozen mapping artifact of an LLM review run (`save_frozen_grouping`,
strict `load_frozen_grouping`, `custom_overrides_snippet` — the pipeline
consumes it as `custom_overrides` on the grouping config).

## Tests and docs

Hermetic tests (no model download, no network, stubbed LLM clients) live in
`ofact/env/data_integration/tests/`: `test_value_grouping.py` (difflib),
`test_embedding_value_grouping.py` (embedding, taxonomy, LLM core),
`test_value_grouping_gold_sample.py` (gold sample, labeller) and
`test_group_values_embedding_token.py` (pipeline wiring). Prose documentation:
`docs/env/data_integration.md`; decisions: `docs/architecture/adr/0014-embedding-value-grouping.md`.
