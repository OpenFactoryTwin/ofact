<!-- This file was developed with AI assistance. -->

# 0018. Configurable value grouping tiers

- Status: proposed
- Date: 2026-10-14
- Affects: ofact.env.data_integration.preprocessing (value_grouping.py), ofact/env/data_integration/mapper_initialization.py, docs/env/data_integration.md, pyproject.toml (extras), requirements.txt

## Context

Value grouping on free-text columns serves two application classes: fixing
spelling variants of the same term (stdlib suffices, runs on every install)
and resolving synonyms plus domain hierarchies such as
"Drehen+Fräsen → Zerspanen" (needs a curated lexicon/taxonomy, fuzzy matching,
embeddings). Today the tool choice is hard-wired per pipeline token
(`GROUP_VALUES` = lexical core, `GROUP_VALUES_EMBEDDING` = embedding core);
there is no per-column way to switch normalization options or to chain cores.
`rapidfuzz` and `snowballstemmer` are not declared anywhere; `yaml` is imported
by six modules of `data_integration` but declared only in the `frontend`
extra. ADR 0014 (Decisions 8-10) stays in force: thin
`ValueGroupingStrategy` protocol, no registry, local deterministic
production path.

## Decision

1. "Tier 1 (minimal) / Tier 2 (standard)" are recommendation bundles in the
   user guide, not a code mechanism. The configurable elements stay
   individually selectable per column: normalization options as plain
   config fields, the core chain as a `strategy` list, post options as the
   existing fields (`min_share`, top-k, `custom_overrides`).
2. Each grouped column may set
   `strategy: [taxonomy, lexical, embedding]` in the project yml; the order
   defines precedence (first matching core wins). Defaults keep today's
   behaviour exactly (`GROUP_VALUES` lexical, `GROUP_VALUES_EMBEDDING`
   embedding). All new normalization fields default to off, so existing
   project files are unchanged.
3. `rapidfuzz` and `snowballstemmer` become the optional extra `grouping`
   (mirroring the existing `embeddings` extra). Without the extra the lexical
   core keeps its stdlib path (`difflib`, no stemming, no fuzzy pre-fold).
   `pyyaml` is declared in `requirements.txt` because `data_integration`
   already imports it.

## Consequences

- Positive: Tier 1 runs on a bare stdlib install; the upgrade path per column
  is a yml edit; the chosen tools are auditable in the project yml; no new
  core API, no registration layer.
- Negative: more config fields to document; a full Tier 2 column needs two
  extras (`grouping`, `embeddings`); switching a new normalization option on
  deliberately changes that column's grouping results (review loop re-picks
  the threshold afterwards).
- Follow-up: user-guide section mapping application case to tier, delivered
  with the review-loop flowchart and its default heuristics (1% cut, 40%
  split, 15% other, 5-9 report / 15-40 work-level groups).

## Alternatives considered

| Option | Rejected because |
|---|---|
| `tier:` preset field expanding to fixed tool sets | second meaning next to the individual fields; hides the actual tool choice |
| Hard-coded tier implementations | removes the per-column control the application cases need |
| fuzzy-matching library as a core requirement | Tier 1 must run stdlib-only on minimal installs |
