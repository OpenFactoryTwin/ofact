# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is a pandas-free value-grouping module for event-log columns.

It collapses near-duplicate text values (case, whitespace, parenthetical
suffixes, minor typos) to a canonical representative before standardization
and aggregation.

`ValueGrouper` does string-similarity grouping (difflib). `EmbeddingValueGrouper`
does semantic grouping via sentence-transformers (optional `[embeddings]`
extra; heavy imports are lazy so the module imports without it) and
composes the ADR 0014 Decision 9 pipeline: Pre normalizes and folds cheap
near-duplicates, Core clusters the representatives behind the
`ValueGroupingStrategy` protocol, Post turns clusters into the final mapping
(`min_share` bucket cut, `custom_overrides`).
`TaxonomyGrouper` does deterministic rule/lexicon routing (ADR 0014
Decision 9, T-0070): curated stems match as substrings inside the
casefolded tokens of a value (German composite heads like `Plandrehen`
keep their `dreh` matchable), category declaration order is the match
priority, matched values map to their category name (the frozen-artifact
form `original -> category` of Decision 10) and unmatched values map to
themselves; the core ships no rules — every use curates its own
inventory, and the shared Post bucket cut and overrides apply unchanged.
`LlmValueGrouper` classifies values against a curated category list
with an injected LLM client (ADR 0014 Decision 10, T-0071): the review
caller declares the target categories (per-category descriptions and
few-shot examples shape one German prompt per chunk of at most 50
values at ``temperature=0.0``), answers resolve to the declared
spelling, an answer outside the list routes its value to
``other_label`` with a logged warning (``allow_new_categories`` exists
for exploration runs only) and the shared Post bucket cut and
overrides apply unchanged. Review path only — the pipeline never
invokes the core; its ``original -> category`` result reaches the
pipeline solely through the frozen mapping artifact consumed as
``custom_overrides``.
`frequency_report`, `sweep_thresholds` and `sweep_thresholds_groups` are
read-only analysis helpers for the artifact-based granularity review
(ADR 0014); the gold-sample helpers (`load_gold_sample`,
`draw_gold_sample_values`, `gold_sample_agreement`, `compare_to_gold_sample`,
`run_matrix`, `sweep_gold_sample`, `method_diff`) make grouping-method
quality measurable against a hand-labelled project sample, the LLM
labeller (`label_gold_sample` with an injected client, `fill_agreed_labels`,
`save_gold_sample`) runs the probe's annotation passes (ADR 0014
follow-up), and the frozen mapping artifact helpers (`save_frozen_grouping`,
strict `load_frozen_grouping`, `custom_overrides_snippet`) persist a
review run's ``original -> category`` result as the project-side record
the pipeline consumes through ``custom_overrides`` (ADR 0014 Decision 10);
the preprocessing pipeline never invokes any of them.
Usage: from preprocessing.value_grouping import (
    ValueGrouper, ValueGroupingConfig,
    EmbeddingValueGrouper, EmbeddingValueGroupingConfig,
    TaxonomyGrouper, TaxonomyValueGroupingConfig,
    LlmValueGrouper, LlmValueGroupingConfig,
    ValueGroupingStrategy,
    frequency_report, sweep_thresholds, sweep_thresholds_groups,
    load_gold_sample, run_matrix, method_diff,
    label_gold_sample, fill_agreed_labels, save_gold_sample,
    save_frozen_grouping, load_frozen_grouping, custom_overrides_snippet,
)
"""

from __future__ import annotations

import difflib
import json
import logging
import random
import re
from collections import Counter
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Literal,
    Protocol,
    runtime_checkable,
)

from ofact.paths import expand_root_dir_token, to_root_dir_token

if TYPE_CHECKING:
    import numpy as np

_PAREN_SUFFIX_RE = re.compile(r"\s*\([^)]*\)\s*$")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9äöüß]+", re.IGNORECASE)
logger = logging.getLogger(__name__)


@dataclass
class ValueGroupingConfig:
    """Configuration for :class:`ValueGrouper`.

    Attributes:
        similarity_threshold: Minimum ``difflib.SequenceMatcher`` ratio for
            two normalized values to be grouped together.
        normalize_case: Lower-case all values before comparison.
        normalize_whitespace: Collapse runs of whitespace to a single space
            and strip leading/trailing whitespace.
        strip_parenthetical_suffix: Remove trailing ``(...)`` suffixes before
            comparison.
        normalize_non_alphanumeric: Replace non-alphanumeric runs (excluding
            German umlauts) with a single space.
        custom_overrides: Manual variant-to-canonical mappings applied after
            similarity grouping.
    """

    similarity_threshold: float = 0.85
    normalize_case: bool = True
    normalize_whitespace: bool = True
    strip_parenthetical_suffix: bool = False
    normalize_non_alphanumeric: bool = True
    custom_overrides: dict[str, str] | None = None


class ValueGrouper:
    """Collapse near-duplicate text values to a canonical representative.

    The grouper is pandas-free: it operates on plain strings and returns a
    ``dict[str, str]`` mapping each original value to its canonical form.
    """

    def __init__(self, config: ValueGroupingConfig | None = None):
        """Initialize the grouper with an optional config.

        Args:
            config: Grouping configuration. Defaults to
                :class:`ValueGroupingConfig` with all defaults when ``None``.
        """
        self.config: ValueGroupingConfig = config or ValueGroupingConfig()

    def group(self, values: list[str]) -> dict[str, str]:
        """Group near-duplicate values and return a variant-to-canonical mapping.

        Args:
            values: List of original text values (may contain duplicates).

        Returns:
            Mapping from each original value to its canonical representative.
        """
        if not values:
            return {}

        frequency = Counter(values)
        unique_originals = list(frequency.keys())
        normalized = {orig: self._normalize(orig) for orig in unique_originals}

        norm_to_originals: dict[str, list[str]] = {}
        for orig in unique_originals:
            norm_to_originals.setdefault(normalized[orig], []).append(orig)

        sorted_norms = sorted(
            norm_to_originals.keys(),
            key=lambda n: (-sum(frequency[o] for o in norm_to_originals[n]), n),
        )

        assigned: dict[str, str] = {}
        remaining = set(unique_originals)

        for center_norm in sorted_norms:
            if not remaining:
                break
            center_members = [
                o for o in norm_to_originals[center_norm] if o in remaining
            ]
            if not center_members:
                continue
            cluster = list(center_members)
            for orig in remaining - set(cluster):
                ratio = difflib.SequenceMatcher(
                    None, center_norm, normalized[orig]
                ).ratio()
                if ratio >= self.config.similarity_threshold:
                    cluster.append(orig)
            canonical = self._most_frequent(cluster, frequency)
            for member in cluster:
                assigned[member] = canonical
                remaining.discard(member)

        return _apply_overrides(assigned, self.config.custom_overrides)

    def _normalize(self, value: str) -> str:
        """Normalize a single value per the config flags.

        Normalization order: parenthetical suffix -> case ->
        non-alphanumeric -> whitespace.

        Args:
            value: The original text value.

        Returns:
            The normalized form used for similarity comparison.
        """
        result = value
        if self.config.strip_parenthetical_suffix:
            result = _PAREN_SUFFIX_RE.sub("", result)
        if self.config.normalize_case:
            result = result.lower()
        if self.config.normalize_non_alphanumeric:
            result = _NON_ALNUM_RE.sub(" ", result)
        if self.config.normalize_whitespace:
            result = " ".join(result.split())
        return result

    @staticmethod
    def _most_frequent(members: list[str], frequency: Counter) -> str:
        """Select the most frequent original form; ties broken alphabetically.

        Args:
            members: List of original values in a cluster.
            frequency: Frequency counter of all original values.

        Returns:
            The canonical representative.
        """
        return min(members, key=lambda m: (-frequency[m], m))


# ── Embedding grouping pipeline: Pre / Core / Post (ADR 0014 Decision 9) ────


@dataclass
class EmbeddingValueGroupingConfig:
    """Configuration for :class:`EmbeddingValueGrouper`.

    Attributes:
        model_name: HuggingFace model id for ``sentence-transformers``. The
            multilingual MiniLM is a CPU-friendly default that covers German.
        similarity_threshold: Minimum cosine similarity for two values to be
            grouped into the same cluster.
        linkage: Cluster shape rule (ADR 0014 Decision 8). ``"leader"``
            (default): the most frequent unassigned value becomes a center
            and a value joins only if its similarity to the *center* meets
            ``similarity_threshold``, so groups stay star-shaped instead of
            chaining transitively. ``"single"``: transitive connected
            components over the threshold graph (the historical behaviour).
        fold_near_duplicates_first: Run the difflib :class:`ValueGrouper` first
            to collapse cheap near-duplicates, reducing the set that is embedded.
        fold_similarity_threshold: ``difflib`` ratio the pre-fold
            :class:`ValueGrouper` uses when ``fold_near_duplicates_first`` is
            enabled.
        embed_normalized: Hand the normalized representative strings to the
            embedding model instead of the original representatives
            (evaluation variant, ADR 0014 Decision 9). ``False`` (default)
            records the historical behaviour: normalization feeds the
            pre-fold comparison only. The mapping stays original-keyed with
            original canonicals either way; flip this only on gold-sample
            evidence.
        min_share: Minimum share of the column's non-null values a group must
            reach to survive; groups below it collapse into the single
            ``other_label`` bucket. The cut applies to group shares after
            clustering, never to raw value shares. ``0.0`` (default) keeps pure
            clustering behaviour.
        other_label: Canonical value all groups below ``min_share`` collapse
            to (e.g. ``"Sonstiges"`` for a German report language).
        custom_overrides: Manual variant-to-canonical mappings applied after
            semantic grouping (keyed by the original value). Applied last, so
            they can map a value out of the other bucket explicitly.
    """

    model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"
    similarity_threshold: float = 0.75
    linkage: Literal["single", "leader"] = "leader"
    fold_near_duplicates_first: bool = True
    fold_similarity_threshold: float = 0.85
    embed_normalized: bool = False
    min_share: float = 0.0
    other_label: str = "Other"
    custom_overrides: dict[str, str] | None = None

    def __post_init__(self) -> None:
        """Validate the linkage mode.

        Raises:
            ValueError: If ``linkage`` is neither ``"single"`` nor
                ``"leader"``.
        """
        if self.linkage not in ("single", "leader"):
            raise ValueError(
                f"linkage must be 'single' or 'leader', got {self.linkage!r}"
            )


# ── Pre stage: representatives for the embedding pass ───────────────────────


def _reduce_to_representatives(
    config: EmbeddingValueGroupingConfig, frequency: Counter
) -> tuple[list[str], Counter, dict[str, str] | None, dict[str, str] | None]:
    """Reduce the original values to representatives for the embedding pass.

    The cheap difflib :class:`ValueGrouper` fold runs first (unless disabled)
    so only representatives pay the embedding pass. With ``embed_normalized``
    the model texts are the normalized representatives; otherwise the model
    sees the original representatives (historical behaviour).

    Args:
        config: Grouping configuration (``fold_near_duplicates_first``,
            ``fold_similarity_threshold``, ``embed_normalized``).
        frequency: Frequency counter of the original values.

    Returns:
        Four-tuple ``(representatives, representative frequency counter,
        near-duplicate map original -> representative, embed texts)``; the
        map is ``None`` when folding is disabled and ``embed_texts`` is
        ``None`` unless ``embed_normalized`` is set.
    """
    if not config.fold_near_duplicates_first:
        representatives = list(frequency.keys())
        embed_texts = None
        if config.embed_normalized:
            normalizer = ValueGrouper(ValueGroupingConfig())
            embed_texts = {
                representative: normalizer._normalize(representative)
                for representative in representatives
            }
        return representatives, frequency, None, embed_texts

    fold_grouper = ValueGrouper(
        ValueGroupingConfig(similarity_threshold=config.fold_similarity_threshold)
    )
    near_map = fold_grouper.group(list(frequency.keys()))
    rep_to_originals: dict[str, list[str]] = {}
    for original in frequency:
        rep_to_originals.setdefault(near_map[original], []).append(original)
    rep_frequency = Counter(
        {
            rep: sum(frequency[original] for original in originals)
            for rep, originals in rep_to_originals.items()
        }
    )
    representatives = list(rep_to_originals.keys())
    embed_texts = None
    if config.embed_normalized:
        embed_texts = {
            representative: fold_grouper._normalize(representative)
            for representative in representatives
        }
    return representatives, rep_frequency, near_map, embed_texts


# ── Core stage: cluster math over similarity matrices ───────────────────────


def _similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Return the pairwise cosine-similarity matrix of unit embeddings.

    Args:
        embeddings: 2-D array with one embedding row per value.

    Returns:
        Symmetric matrix of pairwise cosine similarities.
    """
    import numpy as np

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = embeddings / norms
    return unit @ unit.T


def _clusters_from_similarities(
    values: list[str], similarities: np.ndarray, threshold: float
) -> list[list[str]]:
    """Union-find connected components over the threshold similarity graph.

    Args:
        values: Distinct values to cluster, in embedding-row order.
        similarities: Pairwise cosine similarities; row/column ``i``
            belongs to ``values[i]``.
        threshold: Minimum similarity for two values to be connected.

    Returns:
        List of clusters, each a list of the values it contains.
    """
    parent = list(range(len(values)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    n = len(values)
    for i in range(n):
        for j in range(i + 1, n):
            if similarities[i, j] >= threshold:
                union(i, j)

    by_root: dict[int, list[str]] = {}
    for i, value in enumerate(values):
        by_root.setdefault(find(i), []).append(value)
    return list(by_root.values())


def _leader_clusters_from_similarities(
    values: list[str],
    similarities: np.ndarray,
    threshold: float,
    frequency: Counter,
) -> list[list[str]]:
    """Star-shaped leader clusters over the threshold similarity graph.

    The most frequent unassigned value (ties broken alphabetically)
    becomes the leader of a group; a value joins only if its similarity
    to the *leader* itself meets the threshold (ADR 0014 Decision 8).
    Similarity to an already-absorbed member never chains a value in.
    Deterministic; no extra clustering dependency.

    Args:
        values: Distinct values to cluster, in embedding-row order.
        similarities: Pairwise cosine similarities; row/column ``i``
            belongs to ``values[i]``.
        threshold: Minimum similarity to the leader for a value to join.
        frequency: Frequency counter over ``values``; ranks the leaders.

    Returns:
        List of clusters, each a list of the values it contains.
    """
    index_by_value = {value: i for i, value in enumerate(values)}
    order = sorted(values, key=lambda value: (-frequency[value], value))
    remaining = set(values)
    clusters: list[list[str]] = []
    for leader in order:
        if leader not in remaining:
            continue
        cluster = [leader]
        remaining.discard(leader)
        leader_index = index_by_value[leader]
        for candidate in order:
            if candidate not in remaining:
                continue
            candidate_index = index_by_value[candidate]
            if similarities[leader_index, candidate_index] >= threshold:
                cluster.append(candidate)
                remaining.discard(candidate)
        clusters.append(cluster)
    return clusters


def _clusters_by_linkage(
    config: EmbeddingValueGroupingConfig,
    values: list[str],
    frequency: Counter,
    similarities: np.ndarray,
    threshold: float,
) -> list[list[str]]:
    """Cluster per the ``linkage`` config from a fixed similarity matrix.

    ``"single"`` delegates to :func:`_clusters_from_similarities`
    (transitive connected components); ``"leader"`` to
    :func:`_leader_clusters_from_similarities` (star-shaped groups).

    Args:
        config: Grouping configuration (``linkage``).
        values: Distinct values to cluster, in embedding-row order.
        frequency: Frequency counter over ``values``; ranks leader centers.
        similarities: Pairwise cosine similarities; row/column ``i``
            belongs to ``values[i]``.
        threshold: Minimum similarity for two values to be grouped.

    Returns:
        List of clusters, each a list of the values it contains.
    """
    if config.linkage == "single":
        return _clusters_from_similarities(values, similarities, threshold)
    return _leader_clusters_from_similarities(
        values, similarities, threshold, frequency
    )


# ── Core stage: clustering behind the strategy protocol ──────────────────────


@runtime_checkable
class ValueGroupingStrategy(Protocol):
    """Cluster strategy for the Core stage (ADR 0014 Decision 9).

    A core receives the distinct representatives and their frequencies and
    returns clusters; it never sees the raw column and never assigns
    canonical forms (that is the Post stage). Deliberately no registry, no
    factory and no configuration inheritance: each grouper wires its
    concrete core directly (the embedding core in
    :class:`EmbeddingValueGrouper`, the taxonomy core in
    :class:`TaxonomyGrouper`); chaining cores per column remains a
    follow-up, not part of this protocol.
    """

    def cluster(self, values: list[str], frequency: Counter) -> list[list[str]]:
        """Cluster ``values``; return the clusters with their members.

        Args:
            values: Distinct values to cluster.
            frequency: Frequency counter over ``values``; may rank centers.

        Returns:
            List of clusters, each a list of the values it contains.
        """
        ...


class _EmbeddingStrategy:
    """Embedding core: cluster representatives over one embedding pass.

    Wraps the model seam of :class:`EmbeddingValueGrouper` (its ``_embed``
    bound method, the documented test hook) and the cluster math above.
    Reads ``similarity_threshold`` and ``linkage`` from the wiring, never
    from the raw column.
    """

    def __init__(
        self,
        embed: Callable[[list[str]], np.ndarray],
        config: EmbeddingValueGroupingConfig,
        embed_texts: dict[str, str] | None = None,
    ):
        """Initialize the embedding core.

        Args:
            embed: Bound ``_embed`` method of the owning grouper; the lazy
                model seam (tests patch it).
            config: Grouping configuration (``similarity_threshold``,
                ``linkage``).
            embed_texts: Pre-stage model texts keyed by value; ``None``
                embeds the values themselves (historical behaviour).
        """
        self._embed = embed
        self._config = config
        self._embed_texts = embed_texts

    def _texts(self, values: list[str]) -> list[str]:
        """Model texts for ``values``: pre-normalized or the values themselves."""
        if self._embed_texts is None:
            return values
        return [self._embed_texts[value] for value in values]

    def cluster(self, values: list[str], frequency: Counter) -> list[list[str]]:
        """Embed once and cluster per the configured linkage.

        Args:
            values: Distinct values to cluster.
            frequency: Frequency counter over ``values``; ranks leader centers.

        Returns:
            List of clusters, each a list of the values it contains.
        """
        if len(values) == 1:
            # One representative covers every value; skip the embedding pass.
            return [list(values)]
        embeddings = self._embed(self._texts(values))
        similarities = _similarity_matrix(embeddings)
        return _clusters_by_linkage(
            self._config,
            values,
            frequency,
            similarities,
            self._config.similarity_threshold,
        )

    def clusters_per_threshold(
        self, values: list[str], frequency: Counter, thresholds: list[float]
    ) -> dict[float, list[list[str]]]:
        """Embed once and reuse the similarities across the threshold grid.

        Sweep-specific core API (the protocol method re-embeds per call):
        one embedding pass serves every threshold.

        Args:
            values: Distinct values to cluster.
            frequency: Frequency counter over ``values``; ranks leader centers.
            thresholds: Similarity thresholds to sweep; duplicates collapse
                into one key.

        Returns:
            Mapping ``threshold -> clusters`` in ``thresholds`` order.
        """
        if len(values) == 1:
            # One representative covers every value; skip the embedding pass.
            return {threshold: [list(values)] for threshold in thresholds}
        embeddings = self._embed(self._texts(values))
        similarities = _similarity_matrix(embeddings)
        return {
            threshold: _clusters_by_linkage(
                self._config, values, frequency, similarities, threshold
            )
            for threshold in thresholds
        }


# ── Post stage: clusters to the final mapping ────────────────────────────────


def _assign_from_clusters(
    clusters: list[list[str]],
    rep_frequency: Counter,
    frequency: Counter,
    near_map: dict[str, str] | None,
) -> dict[str, str]:
    """Turn clusters into the variant-to-canonical mapping.

    Most-frequent-canonical selection over each cluster (ties broken
    alphabetically), then every original value is routed to the canonical
    of its representative via the Pre-stage fold map.

    Args:
        clusters: Clusters over the representatives.
        rep_frequency: Frequency counter over the representatives.
        frequency: Frequency counter over the original values.
        near_map: Pre-fold map original -> representative; ``None`` when
            folding is disabled (representatives are the originals).

    Returns:
        Mapping from each original value to its canonical group.
    """
    rep_canonical: dict[str, str] = {}
    for cluster in clusters:
        canonical = ValueGrouper._most_frequent(cluster, rep_frequency)
        for representative in cluster:
            rep_canonical[representative] = canonical
    return {
        original: rep_canonical[
            near_map[original] if near_map is not None else original
        ]
        for original in frequency
    }


def _apply_bucket_cut(
    assigned: dict[str, str],
    frequency: Counter,
    config: EmbeddingValueGroupingConfig
    | TaxonomyValueGroupingConfig
    | LlmValueGroupingConfig,
) -> dict[str, str]:
    """Collapse groups below ``min_share`` into the other bucket.

    The cut applies to group shares after clustering, never to raw value
    shares: a productive group spread over many rare wordings survives as
    long as its combined share reaches ``min_share``.

    Args:
        assigned: Mapping from each original value to its canonical group.
        frequency: Frequency counter of the original values.
        config: Grouping configuration (``min_share``/``other_label``); the
            embedding, taxonomy and LLM grouping configs share these two fields.

    Returns:
        The mapping with every group whose share of the column's non-null
        values is below ``min_share`` collapsed to ``other_label``.
    """
    min_share = config.min_share
    if min_share <= 0.0:
        return assigned
    total = sum(frequency.values())
    if total == 0:
        return assigned
    group_counts: Counter = Counter()
    for original, target in assigned.items():
        group_counts[target] += frequency[original]
    below = {
        target for target, count in group_counts.items() if count / total < min_share
    }
    if not below:
        return assigned
    other_label = config.other_label
    return {
        original: (other_label if target in below else target)
        for original, target in assigned.items()
    }


def _apply_overrides(
    assigned: dict[str, str], overrides: dict[str, str] | None
) -> dict[str, str]:
    """Apply manual variant-to-canonical mappings last.

    Overrides apply only to values the pipeline already assigned, so an
    override can never introduce a value the clustering never saw.

    Args:
        assigned: Mapping from each original value to its canonical group
            after the bucket cut.
        overrides: Manual variant-to-canonical mappings; ``None`` or empty
            keeps ``assigned`` unchanged.

    Returns:
        The mapping with every override key present in ``assigned``
        remapped to its override target.
    """
    if not overrides:
        return assigned
    return {
        original: overrides.get(original, target)
        for original, target in assigned.items()
    }


class EmbeddingValueGrouper:
    """Collapse semantically similar text values to a canonical representative.

    Same public contract as :class:`ValueGrouper`: ``group(values)`` returns a
    ``dict[str, str]`` mapping each original value to its canonical form, with
    most-frequent-canonical selection (ties broken alphabetically) and
    ``custom_overrides`` applied last. ``group()`` composes the ADR 0014
    Decision 9 pipeline: Pre (:func:`_reduce_to_representatives`) folds
    near-duplicates to representatives, Core (:class:`_EmbeddingStrategy`
    behind the :class:`ValueGroupingStrategy` protocol) clusters them per
    the configured ``linkage``, Post (:func:`_assign_from_clusters`,
    :func:`_apply_bucket_cut`, :func:`_apply_overrides`) builds the final
    mapping.

    Heavyweight imports (``sentence_transformers``, ``numpy``) are lazy: the
    module imports cleanly without the ``[embeddings]`` extra, and the model is
    loaded only on first :meth:`_embed`. Tests override :meth:`_embed` to avoid
    the model and the network.
    """

    def __init__(self, config: EmbeddingValueGroupingConfig | None = None):
        """Initialize the grouper with an optional config.

        Args:
            config: Grouping configuration. Defaults to
                :class:`EmbeddingValueGroupingConfig` with all defaults when
                ``None``.
        """
        self.config: EmbeddingValueGroupingConfig = (
            config or EmbeddingValueGroupingConfig()
        )
        self._model: object | None = None

    def group(self, values: list[str]) -> dict[str, str]:
        """Group semantically similar values and return a variant-to-canonical map.

        Composes the ADR 0014 Decision 9 pipeline: Pre folds near-duplicates
        to representatives, the embedding core clusters them, Post builds the
        mapping.

        Args:
            values: List of original text values (may contain duplicates).

        Returns:
            Mapping from each original value to its canonical representative.
            Groups below ``min_share`` are collapsed to ``other_label``;
            ``custom_overrides`` are applied last.
        """
        if not values:
            return {}

        frequency = Counter(values)
        representatives, rep_frequency, near_map, embed_texts = (
            _reduce_to_representatives(self.config, frequency)
        )
        strategy = _EmbeddingStrategy(self._embed, self.config, embed_texts)
        clusters = strategy.cluster(representatives, rep_frequency)
        assigned = _assign_from_clusters(clusters, rep_frequency, frequency, near_map)
        assigned = _apply_bucket_cut(assigned, frequency, self.config)
        return _apply_overrides(assigned, self.config.custom_overrides)

    def _embed(self, values: list[str]) -> np.ndarray:
        """Embed values via the configured sentence-transformers model.

        Lazy-loads the model on first call. This is the only network touchpoint;
        tests override this method to avoid the dependency and the download.

        Args:
            values: Strings to embed.

        Returns:
            2-D array of embeddings, one row per value.
        """
        import numpy as np
        from sentence_transformers import SentenceTransformer

        if self._model is None:
            self._model = SentenceTransformer(self.config.model_name)
        return np.asarray(self._model.encode(values, convert_to_numpy=True))


# ── Taxonomy grouping pipeline: deterministic rule routing (ADR 0014 D9, T-0070) ─


_TAXONOMY_STEM_RE = re.compile(r"^[a-z0-9äöüß]+$")


@dataclass
class TaxonomyValueGroupingConfig:
    """Configuration for :class:`TaxonomyGrouper`.

    Attributes:
        rules: Curated category inventory: ``category -> stems``, in
            declaration order. A stem matches as a substring inside the
            casefolded tokens of a value (German composite heads: the stem
            ``dreh`` matches ``Plandrehen`` and ``Fertigdrehen``); the
            first declared category with a matching stem wins. The core
            ships no rules: every use curates and passes its own inventory
            (the framework stores no project lexicon).
        min_share: Minimum share of the column's values a group must reach
            to survive; groups below it collapse into the single
            ``other_label`` bucket. The cut applies to group shares after
            routing, never to raw value shares. ``0.0`` (default) keeps
            pure routing behaviour.
        other_label: Canonical value all groups below ``min_share`` collapse
            to (e.g. ``"Sonstiges"`` for a German report language).
        custom_overrides: Manual variant-to-canonical mappings applied after
            rule routing (keyed by the original value). Applied last, so
            they can re-route a value the rules matched or map a value out
            of the other bucket explicitly.
    """

    rules: dict[str, list[str]] | None = None
    min_share: float = 0.0
    other_label: str = "Other"
    custom_overrides: dict[str, str] | None = None

    def __post_init__(self) -> None:
        """Validate the rule inventory and the category names.

        Raises:
            ValueError: If a category is not a non-empty string, a
                category has no stems, a stem is not a string or is
                empty/whitespace-only, or a stem carries characters
                outside the token alphabet (letters/digits including
                German umlauts).
        """
        if not self.rules:
            return
        for category, stems in self.rules.items():
            if not isinstance(category, str) or not category.strip():
                raise ValueError("rules categories must be non-empty strings")
            if not stems or not any(
                isinstance(stem, str) and stem.strip() for stem in stems
            ):
                raise ValueError(f"rules category {category!r} has no stems")
            for stem in stems:
                if not isinstance(stem, str) or not stem.strip():
                    raise ValueError(f"rules category {category!r} has an empty stem")
                if not _TAXONOMY_STEM_RE.match(stem.casefold()):
                    raise ValueError(
                        f"rules category {category!r} has stem {stem!r} with "
                        "characters outside the token alphabet "
                        "(letters/digits incl. umlauts)"
                    )


def _taxonomy_tokens(value: str) -> list[str]:
    """Split a value into casefolded comparison tokens.

    Args:
        value: Original text value to tokenize.

    Returns:
        Non-empty tokens over the shared ``_NON_ALNUM_RE`` alphabet
        (``[^a-z0-9äöüß]+``), casefolded; umlauts stay inside tokens, and
        an all-punctuation value yields ``[]``.
    """
    return [token for token in _NON_ALNUM_RE.split(value.casefold()) if token]


class _TaxonomyStrategy:
    """Taxonomy core: route values into curated categories.

    Implements the :class:`ValueGroupingStrategy` protocol. Reads the rule
    inventory from the wiring (its own casefolded copy — the config's dict
    is never mutated) and never sees the raw column.
    """

    def __init__(self, config: TaxonomyValueGroupingConfig):
        """Initialize the taxonomy core from a validated config.

        Args:
            config: Grouping configuration with the curated rule inventory.
        """
        self._categories: dict[str, list[str]] = (
            {
                category: [stem.casefold() for stem in stems]
                for category, stems in config.rules.items()
            }
            if config.rules
            else {}
        )

    def category_of(self, value: str) -> str | None:
        """Return the category a value routes to, or ``None``.

        Args:
            value: Original text value.

        Returns:
            The first declared category one of whose stems matches as a
            substring inside a casefolded token of the value; ``None``
            when no rule matches (stems never match across token borders).
        """
        tokens = _taxonomy_tokens(value)
        for category, stems in self._categories.items():
            for stem in stems:
                if any(stem in token for token in tokens):
                    return category
        return None

    def cluster(self, values: list[str], frequency: Counter) -> list[list[str]]:
        """Cluster ``values`` into category groups plus unmatched singletons.

        Args:
            values: Distinct values to route.
            frequency: Frequency counter over ``values``; unused (rule
                routing is frequency-independent), kept for protocol
                compatibility with frequency-ranking cores.

        Returns:
            One cluster per category holding its matched values (a
            category without matches yields no cluster); every unmatched
            value as a singleton cluster, so the Post stage and the review
            keep it visible for the next stage to catch.
        """
        category_members: dict[str, list[str]] = {}
        singletons: list[str] = []
        for value in values:
            category = self.category_of(value)
            if category is None:
                singletons.append(value)
            else:
                category_members.setdefault(category, []).append(value)
        return [*category_members.values(), *[[value] for value in singletons]]


class TaxonomyGrouper:
    """Route values into curated categories via deterministic stem matching.

    Same public contract as the other groupers: ``group(values)`` returns a
    ``dict[str, str]`` mapping each original value to its canonical form.
    Matching: a stem matches as a substring inside a casefolded token
    (German composite heads, ADR 0014 Decision 9), and category
    declaration order is the match priority. Canonical form: the category
    name (the frozen-artifact form ``original -> category`` of Decision
    10), unmatched values map to themselves — there is no
    most-frequent-canonical selection over rule clusters. The core is
    partial by design: a composite head no rule matches stays unassigned
    (value maps to itself) for the next stage to catch or the review to
    notice, and a false route a rule produces (e.g. ``Prüfmontage`` under
    a ``prüf`` rule) surfaces in the artifacts instead of silently. Post
    applies the shared :func:`_apply_bucket_cut` and
    :func:`_apply_overrides` (``custom_overrides`` last).

    The core ships no rules: every use curates and passes its inventory as
    ``rules`` (the ADR 0014 stems ``dreh``, ``fräs``, ``bohr``,
    ``schleif``, ``prüf``, ``streich``, ``härt`` are examples, not
    defaults), so a config without ``rules`` routes nothing and every
    value maps to itself.
    """

    def __init__(self, config: TaxonomyValueGroupingConfig | None = None):
        """Initialize the grouper with an optional config.

        Args:
            config: Grouping configuration. Defaults to
                :class:`TaxonomyValueGroupingConfig` with all defaults when
                ``None``.
        """
        self.config: TaxonomyValueGroupingConfig = (
            config or TaxonomyValueGroupingConfig()
        )

    def group(self, values: list[str]) -> dict[str, str]:
        """Route values into categories; return the variant-to-canonical map.

        Args:
            values: List of original text values (may contain duplicates).

        Returns:
            Mapping from each original value to its category — matched
            values to their category name, unmatched values to themselves.
            Groups below ``min_share`` collapse to ``other_label``;
            ``custom_overrides`` are applied last.
        """
        if not values:
            return {}

        frequency = Counter(values)
        strategy = _TaxonomyStrategy(self.config)
        assigned = {value: strategy.category_of(value) or value for value in frequency}
        assigned = _apply_bucket_cut(assigned, frequency, self.config)
        return _apply_overrides(assigned, self.config.custom_overrides)


# ── Analysis helpers (artifact-based review loop; never called by the pipeline) ─


def frequency_report(values: list[str]) -> list[tuple[str, int, float]]:
    """Report every distinct value with count and share, sorted by frequency.

    The basis for judging a column's relevance and its long tail before
    grouping (ADR 0014 Decision 7). Pandas-free; uses no embeddings.

    Args:
        values: Original text values (may contain duplicates; non-null).

    Returns:
        Tuples ``(value, count, share)`` sorted by count (descending), ties
        broken alphabetically (ascending). Empty input returns ``[]``.
    """
    frequency = Counter(values)
    total = sum(frequency.values())
    if total == 0:
        return []
    ranked = sorted(frequency.items(), key=lambda item: (-item[1], item[0]))
    return [(value, count, count / total) for value, count in ranked]


def suggest_min_share(values: list[str]) -> float:
    """Suggest a ``min_share`` cutoff from the column's raw value distribution.

    Heuristic, not exact: it reads the frequency of the *input* values
    (the same table ``frequency_report`` builds in step 1), not the
    eventual group shares — a method has not run yet at this point, and
    computing this is cheap enough to offer before a run. The input's
    long tail is a reasonable proxy for the grouped long tail, since
    grouping only merges spelling variants, it rarely turns a rare value
    into a frequent one.

    Sorts values by frequency (descending), builds the cumulative-share
    curve, and finds its "knee" — the point of maximum perpendicular
    distance from the straight line joining the curve's first and last
    point (the standard scree-plot elbow method). Everything up to and
    including the knee is treated as "kept"; the midpoint between the
    knee's share and the next (smaller) one is suggested as the cutoff
    below which values collapse into the "other" bucket.

    Args:
        values: Original text values (may contain duplicates; non-null).

    Returns:
        A suggested ``min_share`` fraction (0..1), rounded to 3 decimals;
        ``0.0`` when there are fewer than 3 distinct values (no tail to
        find a knee in) or all distinct values occur equally often (no
        knee — collapsing none of them is the safe default).
    """
    frequency = Counter(values)
    counts = sorted(frequency.values(), reverse=True)
    n = len(counts)
    if n < 3 or counts[0] == counts[-1]:
        return 0.0
    total = sum(counts)
    shares = [count / total for count in counts]
    cumulative: list[float] = []
    running = 0.0
    for share in shares:
        running += share
        cumulative.append(running)
    x0, y0 = 0.0, cumulative[0]
    x1, y1 = 1.0, cumulative[-1]
    dx, dy = x1 - x0, y1 - y0
    norm = (dx**2 + dy**2) ** 0.5 or 1.0
    best_index, best_distance = 0, -1.0
    for index, cumulative_share in enumerate(cumulative):
        x = index / (n - 1)
        distance = abs(dx * (cumulative_share - y0) - dy * (x - x0)) / norm
        if distance > best_distance:
            best_index, best_distance = index, distance
    if best_index >= n - 1:
        return 0.0
    # The knee is the last point kept, not the cutoff itself: ``min_share``
    # must sit strictly between its share and the next (smaller) one, or a
    # value exactly at the knee's share would wrongly collapse too (the
    # pipeline's cut is ``group_share < min_share``).
    threshold = (shares[best_index] + shares[best_index + 1]) / 2
    return round(threshold, 3)


_EMPTY_SWEEP_REPORT: dict[str, int | float] = {
    "group_count": 0,
    "coverage": 0.0,
    "largest_group_share": 0.0,
    "other_share": 0.0,
}


def _sweep_settings(parameters: dict[str, Any]) -> EmbeddingValueGroupingConfig:
    """Validate sweep ``parameters`` and build the grouping configuration.

    Shared by both sweep helpers; raises before any embedding happens, so
    invalid input never pays for one.

    Args:
        parameters: :class:`EmbeddingValueGroupingConfig` fields except
            ``similarity_threshold``, which is the sweep variable.

    Returns:
        The validated grouping configuration.

    Raises:
        TypeError: If ``parameters`` contains ``similarity_threshold`` or an
            unknown key.
    """
    if "similarity_threshold" in parameters:
        raise TypeError(
            "similarity_threshold is the sweep variable; pass thresholds via"
            " the thresholds argument, not parameters"
        )
    valid_parameters = {
        field.name
        for field in fields(EmbeddingValueGroupingConfig)
        if field.name != "similarity_threshold"
    }
    unknown = sorted(set(parameters) - valid_parameters)
    if unknown:
        raise TypeError(
            f"unknown sweep parameters: {unknown}; valid: {sorted(valid_parameters)}"
        )
    return EmbeddingValueGroupingConfig(**parameters)


def _sweep_run(
    values: list[str], thresholds: list[float], config: EmbeddingValueGroupingConfig
) -> tuple[Counter, dict[float, dict[str, str]]]:
    """Embed the values once and assign every value per threshold.

    Shared core of both sweep helpers, composed from the same Pre/Core/Post
    stages as :meth:`EmbeddingValueGrouper.group`: Pre folds the
    representatives, the embedding core clusters them per threshold over one
    embedding pass, Post (canonical selection, ``min_share`` bucket cut,
    ``custom_overrides``) assigns every value per threshold.

    Args:
        values: Original text values (may contain duplicates).
        thresholds: Similarity thresholds to sweep. Duplicate thresholds
            collapse into one assignment.
        config: Validated grouping configuration.

    Returns:
        The value frequency counter and, per threshold in ``thresholds``
        order, the mapping ``original value -> canonical`` (or the other
        bucket's label). Empty values yield empty assignments.
    """
    frequency = Counter(values)
    if not frequency:
        return frequency, {}

    representatives, rep_frequency, near_map, embed_texts = _reduce_to_representatives(
        config, frequency
    )
    # The grouper instance is the model seam: it owns the lazy model cache
    # and the ``_embed`` test hook; only its embedding is borrowed here.
    strategy = _EmbeddingStrategy(
        EmbeddingValueGrouper(config)._embed, config, embed_texts
    )
    clusters_per_threshold = strategy.clusters_per_threshold(
        representatives, rep_frequency, thresholds
    )
    assignments: dict[float, dict[str, str]] = {}
    for threshold, clusters in clusters_per_threshold.items():
        assigned = _assign_from_clusters(clusters, rep_frequency, frequency, near_map)
        assigned = _apply_bucket_cut(assigned, frequency, config)
        assignments[threshold] = _apply_overrides(assigned, config.custom_overrides)
    return frequency, assignments


def _sweep_metrics(
    assigned: dict[str, str], frequency: Counter, total: int, other_label: str
) -> dict[str, int | float]:
    """Aggregate one threshold's assignments into the sweep metrics.

    Args:
        assigned: Mapping ``original value -> canonical`` (or the other
            bucket's label) as built by ``_sweep_run``.
        frequency: Counter over the original values.
        total: Total number of values behind the assignments.
        other_label: The other bucket's canonical label.

    Returns:
        The four metrics exactly as reported by :func:`sweep_thresholds`;
        ``group_count`` is an ``int``, the shares are floats.
    """
    counts: Counter = Counter()
    for original, target in assigned.items():
        counts[target] += frequency[original]
    real_groups = {
        target: count for target, count in counts.items() if target != other_label
    }
    return {
        "group_count": len(real_groups),
        "coverage": sum(real_groups.values()) / total,
        "largest_group_share": (
            max(real_groups.values()) / total if real_groups else 0.0
        ),
        "other_share": counts.get(other_label, 0) / total,
    }


def _sweep_groups(
    assigned: dict[str, str], frequency: Counter, total: int, other_label: str
) -> list[dict]:
    """List one threshold's groups with members, counts and shares.

    Args:
        assigned: Mapping ``original value -> canonical`` (or the other
            bucket's label) as built by ``_sweep_run``.
        frequency: Counter over the original values.
        total: Total number of values behind the assignments.
        other_label: The other bucket's canonical label.

    Returns:
        One entry per group, largest first (ties alphabetical), the
        other-bucket entry appended last. Each entry is ``{"canonical",
        "count", "share", "members"}`` with members as ``[value, count]``
        pairs sorted by frequency (descending), ties alphabetical.
    """
    counts: Counter = Counter()
    members: dict[str, list[str]] = {}
    for original, target in assigned.items():
        counts[target] += frequency[original]
        members.setdefault(target, []).append(original)
    ordered = sorted(
        counts, key=lambda target: (target == other_label, -counts[target], target)
    )
    return [
        {
            "canonical": target,
            "count": counts[target],
            "share": counts[target] / total,
            "members": [
                [value, frequency[value]]
                for value in sorted(
                    members[target], key=lambda value: (-frequency[value], value)
                )
            ],
        }
        for target in ordered
    ]


def sweep_thresholds(
    values: list[str], thresholds: list[float], **parameters: Any
) -> dict[float, dict[str, int | float]]:
    """Sweep similarity thresholds over one shared embedding pass.

    Clustered per threshold via the configured ``linkage``; reports per
    threshold the data for the threshold/group-count diagram (ADR 0014
    Decision 7): the group count (excluding the other bucket), the coverage
    (share of the column's non-null values mapped to a real group), the
    largest group's share and the other bucket's share. The values are
    embedded once for the whole grid. The report reflects the full grouping
    pipeline, so ``min_share``/``other_label`` and ``custom_overrides`` in
    ``parameters`` are included.

    Args:
        values: Original text values (may contain duplicates).
        thresholds: Similarity thresholds to sweep, in report order. Duplicate
            thresholds collapse into one report row.
        **parameters: :class:`EmbeddingValueGroupingConfig` fields except
            ``similarity_threshold``, which is the sweep variable.

    Returns:
        Mapping ``threshold -> {"group_count", "coverage",
        "largest_group_share", "other_share"}`` in ``thresholds`` order.

    Raises:
        TypeError: If ``parameters`` contains ``similarity_threshold`` or an
            unknown key. Raised before any embedding happens.
    """
    config = _sweep_settings(parameters)
    frequency, assignments = _sweep_run(values, thresholds, config)
    if not frequency:
        return {threshold: dict(_EMPTY_SWEEP_REPORT) for threshold in thresholds}
    total = sum(frequency.values())
    return {
        threshold: _sweep_metrics(assigned, frequency, total, config.other_label)
        for threshold, assigned in assignments.items()
    }


def sweep_thresholds_groups(
    values: list[str], thresholds: list[float], **parameters: Any
) -> dict[float, dict[str, Any]]:
    """Sweep thresholds and report metrics plus group membership per threshold.

    The interactive counterpart of :func:`sweep_thresholds` (ADR 0014
    Decision 7): one shared embedding pass yields, per threshold, the exact
    :func:`sweep_thresholds` metrics plus the groups behind them — each
    group's canonical value with its member values — so a review surface can
    list the groups of a selected threshold without recomputing or
    re-embedding. Metrics and membership come from the same assignment maps,
    so they cannot drift apart.

    Args:
        values: Original text values (may contain duplicates).
        thresholds: Similarity thresholds to sweep, in report order. Duplicate
            thresholds collapse into one report row.
        **parameters: :class:`EmbeddingValueGroupingConfig` fields except
            ``similarity_threshold``, which is the sweep variable.

    Returns:
        Mapping ``threshold -> {"metrics": <the exact
        :func:`sweep_thresholds` report row>, "groups": [{"canonical",
        "count", "share", "members": [[value, count], ...]}, ...]}`` in
        ``thresholds`` order. Groups are sorted by count (descending), ties
        alphabetically; the other-bucket entry is appended last. Members are
        sorted by frequency (descending), ties alphabetical.

    Raises:
        TypeError: If ``parameters`` contains ``similarity_threshold`` or an
            unknown key. Raised before any embedding happens.
    """
    config = _sweep_settings(parameters)
    frequency, assignments = _sweep_run(values, thresholds, config)
    if not frequency:
        return {
            threshold: {"metrics": dict(_EMPTY_SWEEP_REPORT), "groups": []}
            for threshold in thresholds
        }
    total = sum(frequency.values())
    return {
        threshold: {
            "metrics": _sweep_metrics(assigned, frequency, total, config.other_label),
            "groups": _sweep_groups(assigned, frequency, total, config.other_label),
        }
        for threshold, assigned in assignments.items()
    }


# ── Gold sample: hand-labelled probe basis for method comparison (ADR 0014
# follow-up; review path only, the pipeline never invokes it) ──────────────────


def _gold_label_key(label: str) -> str:
    """Return the comparison key for a gold-sample group label.

    Args:
        label: Original label string from the gold-sample file.

    Returns:
        The label with surrounding whitespace removed and case-folded, so
        casing and stray spaces do not fake disagreement.
    """
    return label.strip().casefold()


@dataclass
class GoldSampleEntry:
    """One distinct column value with its manual probe labels.

    Attributes:
        value: Original column value, the exact string as it occurs in the
            data.
        label_a: First annotator's group label; ``None`` until assigned.
        label_b: Second annotator's group label; ``None`` until assigned.
        label: Final adjudicated group label; ``None`` until assigned.
    """

    value: str
    label_a: str | None = None
    label_b: str | None = None
    label: str | None = None


@dataclass
class GoldSample:
    """A hand-labelled column sample loaded from a project yml file.

    The file is project content (gold labels are domain knowledge); the
    format is framework contract (ADR 0014 follow-up): top-level keys
    ``source``, ``column``, ``annotators`` and ``entries``; each entry holds
    ``value``, ``label_a``, ``label_b`` and ``label``.

    Attributes:
        source: Data snapshot the sample was drawn from.
        column: Column name the values belong to.
        annotators: Labelling colleagues; empty until the probe starts.
        entries: Distinct values with their labels, in file order.
    """

    source: str
    column: str
    annotators: list[str]
    entries: list[GoldSampleEntry]


def _gold_label_field(raw: Any, context: str) -> str | None:
    """Validate one raw label field; blank labels count as unlabelled.

    Args:
        raw: Raw yml value of a label field.
        context: Position description for the error message.

    Returns:
        The original label string, or ``None`` for ``null`` and blank labels.

    Raises:
        ValueError: If ``raw`` is neither a string nor ``null``.
    """
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(
            f"{context} must be a string or null, got {type(raw).__name__}"
        )
    if not raw.strip():
        return None
    return raw


def load_gold_sample(path: str | Path) -> GoldSample:
    """Load a project gold-sample yml file.

    Strict schema: exactly the top-level keys ``source``, ``column``,
    ``annotators`` and ``entries``; each entry exactly ``value``, ``label_a``,
    ``label_b`` and ``label``. Labels may be ``null`` (draft pass); blank
    strings count as ``null``. Label comparisons elsewhere use stripped,
    case-folded labels; the file keeps the original strings. A
    ``${ROOT_DIR}`` token in ``source`` expands against the repo root
    (:func:`ofact.paths.expand_root_dir_token`); ``save_gold_sample``
    re-serializes it.

    Args:
        path: Path to the project yml file.

    Returns:
        The loaded sample, entries in file order.

    Raises:
        ValueError: If the document or an entry violates the schema.
    """
    # pyyaml is a core dependency (requirements.txt); kept function-local so
    # the module stays import-light at the same seam as the model import
    import yaml

    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("gold sample file must contain a yml mapping")
    required = {"source", "column", "annotators", "entries"}
    missing = sorted(required - set(document))
    unknown = sorted(set(document) - required)
    if missing or unknown:
        raise ValueError(
            f"gold sample top-level keys are wrong; missing: {missing or 'none'},"
            f" unknown: {unknown or 'none'}; expected exactly {sorted(required)}"
        )
    for key in ("source", "column"):
        raw = document[key]
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"gold sample {key} must be a non-empty string")
    annotators = document["annotators"]
    if not isinstance(annotators, list) or any(
        not isinstance(name, str) or not name.strip() for name in annotators
    ):
        raise ValueError("gold sample annotators must be a list of non-empty strings")
    raw_entries = document["entries"]
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ValueError("gold sample entries must be a non-empty list")
    entry_keys = {"value", "label_a", "label_b", "label"}
    entries: list[GoldSampleEntry] = []
    seen: set[str] = set()
    for index, raw_entry in enumerate(raw_entries):
        where = f"gold sample entry #{index + 1}"
        if not isinstance(raw_entry, dict):
            raise ValueError(f"{where} must be a yml mapping")
        missing_keys = sorted(entry_keys - set(raw_entry))
        unknown_keys = sorted(set(raw_entry) - entry_keys)
        if missing_keys or unknown_keys:
            raise ValueError(
                f"{where} keys are wrong; missing: {missing_keys or 'none'},"
                f" unknown: {unknown_keys or 'none'}; expected exactly"
                f" {sorted(entry_keys)}"
            )
        value = raw_entry["value"]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{where} value must be a non-empty string")
        if value in seen:
            raise ValueError(f"gold sample contains a duplicate entry for {value!r}")
        seen.add(value)
        entries.append(
            GoldSampleEntry(
                value=value,
                label_a=_gold_label_field(raw_entry["label_a"], f"{where} label_a"),
                label_b=_gold_label_field(raw_entry["label_b"], f"{where} label_b"),
                label=_gold_label_field(raw_entry["label"], f"{where} label"),
            )
        )
    return GoldSample(
        source=str(expand_root_dir_token(document["source"])),
        column=document["column"],
        annotators=list(annotators),
        entries=entries,
    )


def draw_gold_sample_values(values: list[str], count: int, seed: int) -> list[str]:
    """Draw distinct column values for a gold sample, deterministically.

    Uniform draw over the distinct values (the long tail hosts the method
    differences; the frequency list stays the tool for mass judgements),
    ordered by descending frequency with alphabetical tie-breaks, so the
    sample file can be annotated from the top. A fixed ``seed`` makes the
    draw reproducible; the sample size is a review-probe decision, never a
    code default.

    Args:
        values: Original column values (may contain duplicates).
        count: Number of distinct values to draw.
        seed: Seed of the pseudo-random draw.

    Returns:
        Up to ``count`` distinct values; every distinct value when the column
        holds fewer; ``[]`` for an empty column.

    Raises:
        ValueError: If ``count`` is not a positive integer.
    """
    if not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be a positive integer, got {count!r}")
    frequency = Counter(values)
    distinct = list(dict.fromkeys(values))
    if not distinct:
        return []
    if count >= len(distinct):
        drawn = distinct
    else:
        drawn = random.Random(seed).sample(distinct, count)
    return sorted(drawn, key=lambda value: (-frequency[value], value))


def gold_sample_agreement(gold_sample: GoldSample) -> dict[str, int | float]:
    """Report the interrater agreement of the two-annotator probe.

    Labels are compared stripped and case-folded; the file keeps the original
    strings. Two measures: the exact label agreement over the doubly-labelled
    entries, and the partition agreement over all pairs of doubly-labelled
    entries — two sortings that only rename their groups agree in the
    partition sense, hence the share is rename-robust.

    Args:
        gold_sample: The loaded sample.

    Returns:
        ``{"entries", "final_labelled", "agreement_labelled",
        "label_agreement_share", "partition_agreement_share"}``; the shares
        range from 0.0 to 1.0 and are 0.0 while nothing is labelled.
    """
    entries = gold_sample.entries
    doubly_labelled = [
        entry
        for entry in entries
        if entry.label_a is not None and entry.label_b is not None
    ]
    same = sum(
        _gold_label_key(entry.label_a) == _gold_label_key(entry.label_b)
        for entry in doubly_labelled
    )
    agreeing_pairs = 0
    pairs = 0
    for index, left in enumerate(doubly_labelled):
        for right in doubly_labelled[index + 1 :]:
            pairs += 1
            same_for_a = _gold_label_key(left.label_a) == _gold_label_key(right.label_a)
            same_for_b = _gold_label_key(left.label_b) == _gold_label_key(right.label_b)
            agreeing_pairs += same_for_a == same_for_b
    return {
        "entries": len(entries),
        "final_labelled": sum(1 for entry in entries if entry.label is not None),
        "agreement_labelled": len(doubly_labelled),
        "label_agreement_share": same / len(doubly_labelled)
        if doubly_labelled
        else 0.0,
        "partition_agreement_share": (agreeing_pairs / pairs if pairs else 0.0),
    }


def compare_to_gold_sample(
    mapping: dict[str, str], gold_sample: GoldSample, other_label: str = "Other"
) -> dict[str, int | float | list]:
    """Compare one grouping run against the final gold labels.

    Pairwise judgement over the labelled sample values (labels stripped and
    case-folded): a pair is co-grouped by gold when both values carry the
    same final label, and co-grouped by the run when both map to the same
    canonical. Pairs the run sends entirely to the other bucket are excluded
    from the judgement (they carry no grouping information; their extent
    shows up in ``gold_other_share``). From the remaining pairs:
    co-grouped by gold and by the run (``gold_correct_pair_count``),
    co-grouped only by the run (``gold_wrongly_merged_pair_count``),
    co-grouped only by gold (``gold_wrongly_split_pair_count``); precision,
    recall and F1 derive from these pair counts. The disagreement value
    pairs are kept as review lists.

    Args:
        mapping: One run's grouping result (``value -> canonical`` or the
            other-bucket label).
        gold_sample: The loaded sample; only entries with a final label
            count.
        other_label: The run's other-bucket label.

    Returns:
        ``{"gold_labelled", "gold_evaluated", "gold_missing_from_mapping",
        "gold_other_share", "gold_correct_pair_count",
        "gold_wrongly_merged_pair_count", "gold_wrongly_split_pair_count",
        "gold_precision", "gold_recall", "gold_f1", "gold_wrongly_merged_pairs",
        "gold_wrongly_split_pairs"}``; the metrics are 0.0 when fewer than
        two evaluable values exist.
    """
    labelled = [entry for entry in gold_sample.entries if entry.label is not None]
    usable = [entry for entry in labelled if entry.value in mapping]
    other_count = sum(1 for entry in usable if mapping[entry.value] == other_label)
    wrongly_merged: list[list[str]] = []
    wrongly_split: list[list[str]] = []
    correct_pairs = 0
    for index, left in enumerate(usable):
        for right in usable[index + 1 :]:
            if (
                mapping[left.value] == other_label
                and mapping[right.value] == other_label
            ):
                continue
            same_gold = _gold_label_key(left.label) == _gold_label_key(right.label)
            same_run = mapping[left.value] == mapping[right.value]
            if same_gold and same_run:
                correct_pairs += 1
            elif same_run:
                wrongly_merged.append([left.value, right.value])
            elif same_gold:
                wrongly_split.append([left.value, right.value])
    precision = (
        correct_pairs / (correct_pairs + len(wrongly_merged))
        if correct_pairs + len(wrongly_merged)
        else 0.0
    )
    recall = (
        correct_pairs / (correct_pairs + len(wrongly_split))
        if correct_pairs + len(wrongly_split)
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "gold_labelled": len(labelled),
        "gold_evaluated": len(usable),
        "gold_missing_from_mapping": len(labelled) - len(usable),
        "gold_other_share": other_count / len(usable) if usable else 0.0,
        "gold_correct_pair_count": correct_pairs,
        "gold_wrongly_merged_pair_count": len(wrongly_merged),
        "gold_wrongly_split_pair_count": len(wrongly_split),
        "gold_precision": precision,
        "gold_recall": recall,
        "gold_f1": f1,
        "gold_wrongly_merged_pairs": wrongly_merged,
        "gold_wrongly_split_pairs": wrongly_split,
    }


def run_matrix(
    runs: dict[str, dict[str, str]],
    values: list[str],
    other_label: str = "Other",
    gold_sample: GoldSample | None = None,
) -> dict[str, dict[str, int | float | list]]:
    """Assemble the method run matrix for one column (ADR 0014 follow-up).

    One row per named run: the exact :func:`sweep_thresholds` metrics,
    computed by the shared ``_sweep_metrics`` over ``values`` (group count,
    coverage, largest group share, other share), plus — when a gold sample is
    given — the full :func:`compare_to_gold_sample` report of that run; the
    ``gold_``-prefixed keys stay disjoint from the sweep metrics. Difflib,
    embedding single-linkage and embedding leader runs enter now; taxonomy
    (T-0070) and LLM (T-0071) rows join the same matrix later.

    Args:
        runs: Named grouping results, each ``value -> canonical`` (or the
            other-bucket label) and produced from exactly ``values``.
        values: The column's original values behind every run.
        other_label: The runs' other-bucket label.
        gold_sample: Optional loaded sample for the gold metrics.

    Returns:
        ``name -> row`` in ``runs`` order; ``{}`` for empty ``runs``.

    Raises:
        ValueError: If ``runs`` is non-empty but ``values`` is empty, or a
            mapping contains values absent from ``values``.
    """
    frequency = Counter(values)
    if runs and not frequency:
        raise ValueError("values must not be empty when runs are given")
    total = sum(frequency.values())
    matrix: dict[str, dict[str, int | float | list]] = {}
    for name, mapping in runs.items():
        foreign = sorted(set(mapping) - set(frequency))[:5]
        if foreign:
            raise ValueError(
                f"run {name!r} contains values that are not in values, e.g."
                f" {foreign}; the run matrix compares runs of one column"
            )
        row: dict[str, int | float | list] = dict(
            _sweep_metrics(mapping, frequency, total, other_label)
        )
        if gold_sample is not None:
            row.update(compare_to_gold_sample(mapping, gold_sample, other_label))
        matrix[name] = row
    return matrix


def method_diff(
    mapping_a: dict[str, str],
    mapping_b: dict[str, str],
    name_a: str = "a",
    name_b: str = "b",
) -> dict[str, dict[str, str]]:
    """List the values two grouping runs disagree on (ADR 0014 follow-up).

    Diffing happens in the canonical namespace: only values present in both
    mappings count, and only those with differing targets are reported. Gold
    label strings live in a different namespace and are never compared here;
    comparisons against gold go through :func:`compare_to_gold_sample`.

    Args:
        mapping_a: First run's grouping result.
        mapping_b: Second run's grouping result.
        name_a: Row key for ``mapping_a``'s target.
        name_b: Row key for ``mapping_b``'s target.

    Returns:
        ``value -> {name_a: target_a, name_b: target_b}`` for the
        disagreeing values, keys sorted alphabetically.
    """
    return {
        value: {name_a: mapping_a[value], name_b: mapping_b[value]}
        for value in sorted(set(mapping_a) & set(mapping_b))
        if mapping_a[value] != mapping_b[value]
    }


def sweep_gold_sample(
    values: list[str],
    thresholds: list[float],
    gold_sample: GoldSample,
    **parameters: Any,
) -> dict[float, dict[str, int | float | list]]:
    """Sweep thresholds and compare every run against the gold sample.

    One shared embedding pass, as :func:`sweep_thresholds`; per threshold the
    exact sweep metrics plus the full :func:`compare_to_gold_sample` gold
    report, both drawn from the same assignment maps, so the numbers cannot
    drift apart. The gold comparison itself needs no embeddings; entries
    without a final label are skipped by it.

    Args:
        values: Original text values (may contain duplicates).
        thresholds: Similarity thresholds to sweep, in report order. Duplicate
            thresholds collapse into one report row.
        gold_sample: The loaded sample for the gold metrics.
        **parameters: :class:`EmbeddingValueGroupingConfig` fields except
            ``similarity_threshold``, which is the sweep variable.

    Returns:
        ``threshold -> row`` (sweep metrics plus gold metrics) in
        ``thresholds`` order. Empty values yield the empty-metric rows plus
        zero gold metrics, mirroring :func:`sweep_thresholds`.

    Raises:
        TypeError: If ``parameters`` contains ``similarity_threshold`` or an
            unknown key. Raised before any embedding happens.
    """
    config = _sweep_settings(parameters)
    frequency, assignments = _sweep_run(values, thresholds, config)
    if not frequency:
        return {
            threshold: {
                **dict(_EMPTY_SWEEP_REPORT),
                **compare_to_gold_sample({}, gold_sample, config.other_label),
            }
            for threshold in thresholds
        }
    total = sum(frequency.values())
    return {
        threshold: {
            **_sweep_metrics(assigned, frequency, total, config.other_label),
            **compare_to_gold_sample(assigned, gold_sample, config.other_label),
        }
        for threshold, assigned in assignments.items()
    }


# ── LLM gold-sample labeller: annotation passes via an injected client (ADR
# 0014 Decision 10; review path only, the pipeline never invokes it) ────────────


_GOLD_ASSISTANCE_MARKER = "# This file was developed with AI assistance."
_LABELLER_EXCERPT_CHARS = 200
# Endpoint measurement 2026-10-17: prompts beyond ~2k chars / 50 values
# never answered (600 s read timeout, full SDK retry cycle) and key
# fidelity already drifted at 50 values. Chunks stay small on purpose;
# values sharing a labeller key never share a chunk (see _labeller_key).
_LABELLER_CHUNK_SIZE = 50
# Second live pass (2026-10-17): the response dropped a trailing colon
_LABELLER_TRAILING_PUNCTUATION = ":.,;"


class LlmLabellerClient(Protocol):
    """Structural seam for the LLM clients injected into the review path.

    Deliberately no import of the LLM client package (``cross_cutting/llm``): any client with
    ``complete(messages, **kwargs) -> str`` qualifies, which matches the
    existing LLM client (``cross_cutting/llm``). The seam serves both ADR 0014
    Decision 10 consumers — the gold-sample labeller and the LLM value
    grouper (settled in T-0071) — and each caller injects its client
    (``get_llm_client()`` at the call site): ``value_grouping.py``
    itself imports no client.
    """

    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """Answer ``messages`` with one raw response string.

        Args:
            messages: Chat messages (``role`` -> ``content``).
            **kwargs: Client-specific call parameters; the labeller passes
                ``temperature=0.0`` and ``response_format={"type":
                "json_object"}`` per chunk (clients without structured
                output support simply ignore the kword).

        Returns:
            The raw response text of the model.
        """
        ...


def _llm_response_excerpt(response: str) -> str:
    """Return a bounded excerpt of a raw labeller response for errors.

    Args:
        response: Raw `complete()` string of the client.

    Returns:
        The first characters of ``response``, never longer than
        :data:`_LABELLER_EXCERPT_CHARS` plus an ellipsis marker.
    """
    if len(response) <= _LABELLER_EXCERPT_CHARS:
        return response
    return response[:_LABELLER_EXCERPT_CHARS] + " ..."


def _labeller_key(value: str) -> str:
    """Return the comparison key for a labeller value or response key.

    Labeller keys fold case and surrounding whitespace and drop trailing
    ``:`` ``,`` ``.`` ``;`` characters; the second live pass answered
    ``Einlagern / Uhde Lg.Nr.:`` without its trailing colon, so key
    comparison tolerates that drift too. Only the labeller uses this
    key — labels compare via the stricter :func:`_gold_label_key`.

    Args:
        value: Requested value or response key of one labeller pass.

    Returns:
        The value stripped, case-folded and freed of trailing punctuation.
    """
    return value.strip().casefold().rstrip(_LABELLER_TRAILING_PUNCTUATION)


def _labeller_chunks(values: list[str], size: int) -> list[list[str]]:
    """Split request values into chunks of at most ``size`` values.

    Values that share a labeller key never share a chunk: whenever the
    next value would repeat a key already present, the chunk closes
    early. Request order is preserved across chunks, so a given value
    list always produces the same chunks and prompts.

    Args:
        values: Values to annotate, in request order.
        size: Maximum values per chunk (chunks may be smaller).

    Returns:
        The value chunks, each at most ``size`` long and free of
        labeller-key duplicates.
    """
    chunks: list[list[str]] = []
    current: list[str] = []
    folds: set[str] = set()
    for value in values:
        fold = _labeller_key(value)
        if len(current) >= size or fold in folds:
            chunks.append(current)
            current = []
            folds = set()
        current.append(value)
        folds.add(fold)
    if current:
        chunks.append(current)
    return chunks


def _labeller_messages(
    gold_sample: GoldSample,
    values: list[str],
    granularity_hint: str | None = None,
) -> list[dict[str, str]]:
    """Build the German annotation prompt for one labeller pass.

    Args:
        gold_sample: The sample whose column and source are named.
        values: The unlabelled values to annotate, in request order.
        granularity_hint: Extra rule line spelling out how coarse or fine
            "gleicher Inhalt" is meant (e.g. collapse size/pressure/angle
            variants of the same part into one group, or keep every such
            variant as its own group); ``None`` keeps the original,
            granularity-agnostic prompt unchanged.

    Returns:
        A one-message chat for :meth:`LlmLabellerClient.complete`.
    """
    prompt = (
        "Sortiere die folgenden Werte einer Spalte in Gruppen mit gleichem"
        " Inhalt.\n"
        "\n"
        f"Datenquelle: {gold_sample.source}\n"
        f"Spalte: {gold_sample.column}\n"
        "\n"
        "Regeln:\n"
        "- Werte, die denselben Inhalt bezeichnen, gehören in dieselbe"
        " Gruppe.\n"
        + (f"- {granularity_hint}\n" if granularity_hint else "")
        + "- Vergib für jede Gruppe ein kurzes, aussagekräftiges Label.\n"
        "- Jeder Wert gehört zu genau einer Gruppe.\n"
        "\n"
        "Antworte ausschließlich mit einem JSON-Objekt und ohne weitere"
        " Erklärungen:\n"
        "- Jeder Schlüssel ist exakt eine der unten aufgeführten"
        " Zeichenketten.\n"
        "- Jeder Wert ist das Gruppenlabel dieser Zeichenkette.\n"
        "\n"
        "Werte:\n" + json.dumps(values, ensure_ascii=False)
    )
    return [{"content": prompt, "role": "user"}]


def _resolve_labeller_key_drift(
    missing_keys: list[str], extra_keys: list[str]
) -> dict[str, str] | None:
    """Map drifted response keys back to requested values when benign.

    Benign drift: every extra key folds (:func:`_labeller_key` — case,
    whitespace, trailing punctuation) to exactly one missing key and
    every missing key is claimed at most once, so the rename is a
    bijection between extra and missing keys. Chunking keeps requested
    values unique under that fold (:func:`_labeller_chunks`), which
    is what makes the single-candidate case the normal one.

    Args:
        missing_keys: Requested values the response did not answer.
        extra_keys: Response keys that no requested value spells.

    Returns:
        Mapping of each extra key to the requested value it answers,
        or ``None`` when the mismatch is not a resolvable drift.
    """
    if not missing_keys or not extra_keys:
        return None
    fold_to_missing: dict[str, list[str]] = {}
    for missing_key in missing_keys:
        fold_to_missing.setdefault(_labeller_key(missing_key), []).append(missing_key)
    claims: dict[str, str] = {}
    claimed: set[str] = set()
    for extra_key in extra_keys:
        candidates = fold_to_missing.get(_labeller_key(extra_key), [])
        if len(candidates) != 1 or candidates[0] in claimed:
            return None
        claims[extra_key] = candidates[0]
        claimed.add(candidates[0])
    if len(claimed) != len(missing_keys):
        return None
    return claims


def _parse_labeller_response(
    response: str, requested: list[str], context: str = "gold-sample labeller"
) -> dict[str, str]:
    """Parse one LLM response into the requested value -> label map.

    Surrounding prose and markdown code fences are tolerated by cutting
    the payload to the first ``{`` and the last ``}`` before parsing; the
    payload itself must be exactly one JSON object answering every
    requested value with a non-blank string label. Response keys that
    differ from a requested value only in case, surrounding whitespace
    or trailing punctuation are mapped back to that value when every
    such pair is unambiguous; each acceptance is logged as a warning.
    Any other mismatch fails. The function serves both ADR 0014
    Decision 10 consumers — the gold-sample labeller and the LLM value
    grouper — with ``context`` naming the caller in every error and
    drift message.

    Args:
        response: Raw `complete()` string of the client.
        requested: Values asked for, in request order.
        context: Caller name prefixed to every error and drift message.

    Returns:
        The stripped group label per requested value, in request order.

    Raises:
        ValueError: If the payload is not one JSON object, its keys
            cannot be resolved to the requested values (only unambiguous
            case/whitespace/punctuation drift resolves, everything else
            fails; up to ten examples per direction in the message) or
            a label is not a non-blank string. Every message carries a
            bounded excerpt of the raw response.
    """
    start, end = response.find("{"), response.rfind("}")
    payload = response[start : end + 1] if 0 <= start < end else response
    try:
        document = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{context} response is not valid JSON"
            f" ({error}); response: {_llm_response_excerpt(response)!r}"
        ) from None
    if not isinstance(document, dict):
        raise ValueError(
            f"{context} response is not one JSON object;"
            f" response: {_llm_response_excerpt(response)!r}"
        )
    requested_set = set(requested)
    extra_keys = sorted(set(document) - requested_set)
    missing_keys = sorted(requested_set - set(document))
    if missing_keys or extra_keys:
        drift = _resolve_labeller_key_drift(missing_keys, extra_keys)
        if drift is None:

            def examples(values: list[str]) -> str:
                return ", ".join(repr(value) for value in values[:10])

            raise ValueError(
                f"{context} response keys do not match the"
                " requested values; missing:"
                f" [{examples(missing_keys)}], unexpected:"
                f" [{examples(extra_keys)}] (up to ten examples each);"
                f" response: {_llm_response_excerpt(response)!r}"
            )
        for extra_key, missing_key in sorted(drift.items()):
            logger.warning(
                f"{context} key drift accepted: response key"
                f" {extra_key!r} mapped back to requested value"
                f" {missing_key!r}"
            )
            document[missing_key] = document.pop(extra_key)
    labels: dict[str, str] = {}
    for value in requested:
        raw_label = document[value]
        if not isinstance(raw_label, str) or not raw_label.strip():
            raise ValueError(
                f"{context} returned a non-string or blank label"
                f" for {value!r};"
                f" response: {_llm_response_excerpt(response)!r}"
            )
        labels[value] = raw_label.strip()
    return labels


def label_gold_sample(
    gold_sample: GoldSample,
    llm_client: LlmLabellerClient,
    slot: Literal["label_a", "label_b"],
    annotator_name: str,
    granularity_hint: str | None = None,
) -> GoldSample:
    """Fill one annotation slot of a gold sample with chunked LLM passes.

    Review-path helper for the value grouping probe (ADR 0014 Decision 10):
    the still-unlabelled values of ``slot`` are split into chunks of at most
    :data:`_LABELLER_CHUNK_SIZE` values (values sharing a labeller key never
    share a chunk) and each chunk is one :meth:`LlmLabellerClient.complete`
    call at ``temperature=0.0`` (resume semantics; existing labels in that
    slot are never overwritten). Response keys drifting from a requested
    value only by case, whitespace or trailing punctuation are mapped back
    to it (see :func:`_parse_labeller_response`); any other contract
    violation fails the whole pass.
    The endpoint measurement behind the chunking: prompts beyond ~2k chars
    never answered and key fidelity degraded with list size. The input
    sample is not mutated; the returned copy keeps source, column and the
    entry order and appends ``annotator_name`` to ``annotators`` once.
    When no entry in the slot is unlabelled, no client call happens and
    ``annotators`` stays unchanged.

    Args:
        gold_sample: The sample to annotate.
        llm_client: Any client with ``complete(messages, **kwargs) -> str``.
        slot: Annotation slot to fill, ``"label_a"`` or ``"label_b"``.
        annotator_name: Provenance of the pass (e.g. the model name);
            a non-blank string.
        granularity_hint: Extra rule line for :func:`_labeller_messages`
            spelling out how coarse or fine "gleicher Inhalt" is meant for
            this pass (e.g. collapse size/pressure/angle variants of the
            same part into one group, or keep every variant distinct);
            ``None`` keeps the original, granularity-agnostic prompt. Two
            samples labelled with different hints are two different ground
            truths and belong in two different gold-sample files — this
            function does not record which hint produced a given label.

    Returns:
        A new :class:`GoldSample` with the pass labels stored stripped.

    Raises:
        ValueError: If ``slot`` is not ``"label_a"``/``"label_b"`` or
            ``annotator_name`` is blank (both before any client call), or
            if the response fails the contract of
            :func:`_parse_labeller_response`.
    """
    if slot not in ("label_a", "label_b"):
        raise ValueError(f"slot must be 'label_a' or 'label_b', got {slot!r}")
    if not isinstance(annotator_name, str) or not annotator_name.strip():
        raise ValueError(
            f"annotator_name must be a non-blank string, got {annotator_name!r}"
        )
    open_values = [
        entry.value for entry in gold_sample.entries if getattr(entry, slot) is None
    ]
    copied_annotators = list(gold_sample.annotators)
    if not open_values:
        return GoldSample(
            source=gold_sample.source,
            column=gold_sample.column,
            annotators=copied_annotators,
            entries=list(gold_sample.entries),
        )
    labels: dict[str, str] = {}
    for chunk in _labeller_chunks(open_values, _LABELLER_CHUNK_SIZE):
        response = llm_client.complete(
            _labeller_messages(gold_sample, chunk, granularity_hint),
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        labels.update(_parse_labeller_response(response, chunk))
    entries = [
        replace(entry, **{slot: labels[entry.value]})
        if getattr(entry, slot) is None
        else entry
        for entry in gold_sample.entries
    ]
    if annotator_name not in copied_annotators:
        copied_annotators.append(annotator_name)
    return GoldSample(
        source=gold_sample.source,
        column=gold_sample.column,
        annotators=copied_annotators,
        entries=entries,
    )


def fill_agreed_labels(gold_sample: GoldSample) -> GoldSample:
    """Pre-fill the final label where both annotation passes agree.

    Review-path helper: sets ``label`` to the original ``label_a`` string
    on every entry whose final label is still ``None`` and whose two slot
    labels are set and equal under the stripped, case-folded comparison.
    Explicit final labels are never overwritten; the disagreement remains
    stay open for the human adjudication (the final label stays a
    human-approved gold standard). The input sample is not mutated.

    Args:
        gold_sample: The sample after both annotation passes.

    Returns:
        A new :class:`GoldSample` with the agreed pairs pre-filled;
        ``annotators`` is carried over unchanged.
    """
    entries = [
        replace(entry, label=entry.label_a)
        if entry.label is None
        and entry.label_a is not None
        and entry.label_b is not None
        and _gold_label_key(entry.label_a) == _gold_label_key(entry.label_b)
        else entry
        for entry in gold_sample.entries
    ]
    return GoldSample(
        source=gold_sample.source,
        column=gold_sample.column,
        annotators=list(gold_sample.annotators),
        entries=entries,
    )


def save_gold_sample(gold_sample: GoldSample, path: str | Path) -> Path:
    """Write a gold sample back to its loader-compatible project yml.

    Review-path helper: dumps the sample in the :func:`load_gold_sample`
    format (top-level ``source``, ``column``, ``annotators``, ``entries``;
    entry keys exactly ``value``, ``label_a``, ``label_b``, ``label`` in
    that order, unicode kept readable) and prefixes the AI-assistance
    marker line. Any prior comment header of the file is dropped. A
    ``source`` under the repo root serializes with the ``${ROOT_DIR}``
    token (:func:`ofact.paths.to_root_dir_token`); relative values pass
    through unchanged.

    Args:
        gold_sample: The sample to persist.
        path: Target yml path; parent directories are not created.

    Returns:
        The path the sample was written to.

    Raises:
        OSError: If the target path cannot be written.
    """
    import yaml

    document = {
        "source": to_root_dir_token(gold_sample.source),
        "column": gold_sample.column,
        "annotators": list(gold_sample.annotators),
        "entries": [
            {
                "value": entry.value,
                "label_a": entry.label_a,
                "label_b": entry.label_b,
                "label": entry.label,
            }
            for entry in gold_sample.entries
        ],
    }
    target = Path(path)
    target.write_text(
        _GOLD_ASSISTANCE_MARKER
        + "\n"
        + yaml.safe_dump(document, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return target


# ── LLM grouping core: classification against curated categories (ADR 0014
# Decision 10, T-0071; review path only, the pipeline never invokes it) ────────


@dataclass
class LlmValueGroupingConfig:
    """Configuration for the LLM value grouper (ADR 0014 Decision 10).

    The category list is the primary parameter — it replaces the
    similarity threshold of the embedding core and the rule inventory of
    the taxonomy core. There is deliberately no ``column`` field: the
    config describes one curated target set, not a pipeline step.

    Attributes:
        categories: Curated category list; the declaration order is the
            prompt and cluster order. Entries must be unique (exact and
            case-folded) and non-blank.
        category_descriptions: Optional one-line description per
            category (exact key spelling) that goes into the prompt.
        few_shot: Optional ``(value, category)`` example pairs that go
            into the prompt; the category must be declared.
        instructions: Optional free-text rule for the prompt (e.g. which
            attributes count as "just a variant" — the review dialog's
            granularity instruction, the same text the gold-sample passes
            get).
        allow_new_categories: Exploration-only switch; strict mode
            (the default) routes every answer outside ``categories`` to
            ``other_label`` with a logged warning.
        min_share: Share of values a group must reach to survive the
            Post bucket cut.
        other_label: Bucket for groups cut by ``min_share`` and for
            unresolvable answers in strict mode.
        custom_overrides: Explicit ``original -> canonical`` pairs
            applied last; the frozen mapping artifact of the review
            feeds the pipeline through this field only.
    """

    categories: list[str]
    category_descriptions: dict[str, str] | None = None
    few_shot: list[tuple[str, str]] | None = None
    instructions: str | None = None
    allow_new_categories: bool = False
    min_share: float = 0.0
    other_label: str = "Other"
    custom_overrides: dict[str, str] | None = None

    def __post_init__(self) -> None:
        """Validate the category list, descriptions and few-shot pairs.

        Raises:
            ValueError: If ``categories`` is missing, empty or not a
                list, a category is not a non-blank string, a category
                is declared twice (exact or case-folded), a
                ``category_descriptions`` key is not a declared category
                (exact spelling) or its value is not a non-blank string,
                or a ``few_shot`` row is not a ``(value, category)``
                tuple with a non-blank value and a declared category.
        """
        if not isinstance(self.categories, list) or not self.categories:
            raise ValueError("categories must be a non-empty list of category names")
        seen: set[str] = set()
        seen_folds: set[str] = set()
        for category in self.categories:
            if not isinstance(category, str) or not category.strip():
                raise ValueError("categories entries must be non-empty strings")
            if category in seen:
                raise ValueError(f"categories entry {category!r} is declared twice")
            fold = category.casefold()
            if fold in seen_folds:
                raise ValueError(
                    f"categories entry {category!r} duplicates a category case-folded"
                )
            seen.add(category)
            seen_folds.add(fold)
        if self.category_descriptions:
            for category, description in self.category_descriptions.items():
                if category not in self.categories:
                    raise ValueError(
                        f"category_descriptions key {category!r} is not a"
                        " declared category"
                    )
                if not isinstance(description, str) or not description.strip():
                    raise ValueError(
                        f"category_descriptions entry for {category!r} must be"
                        " a non-blank string"
                    )
        if self.few_shot:
            for index, pair in enumerate(self.few_shot):
                if not isinstance(pair, tuple) or len(pair) != 2:
                    raise ValueError(
                        f"few_shot row {index} must be a (value, category) tuple"
                    )
                value, category = pair
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"few_shot row {index} must hold a non-blank value"
                    )
                if category not in self.categories:
                    raise ValueError(
                        f"few_shot row {index} names category {category!r},"
                        " which is not declared"
                    )


def _llm_grouping_messages(
    config: LlmValueGroupingConfig, values: list[str]
) -> list[dict[str, str]]:
    """Build the German classification prompt for one grouping chunk.

    Args:
        config: Grouping configuration (categories, optional
            descriptions and few-shot examples, ``allow_new_categories``).
        values: The distinct values to classify, in request order.

    Returns:
        A one-message chat for :meth:`LlmLabellerClient.complete`.
    """
    descriptions = config.category_descriptions or {}
    lines = [
        "Ordne jeden der folgenden Werte einer Spalte genau einer Kategorie zu.",
        "",
        "Kategorien:",
    ]
    lines += [
        f"- {category} — {descriptions[category]}"
        if category in descriptions
        else f"- {category}"
        for category in config.categories
    ]
    if config.few_shot:
        lines += [
            "",
            "Beispiele (Wert -> Kategorie):",
            json.dumps(dict(config.few_shot), ensure_ascii=False),
        ]
    if config.instructions and config.instructions.strip():
        lines += ["", "Hinweise zur Einteilung:", config.instructions.strip()]
    lines += [
        "",
        "Regeln:",
        "- Jeder Wert gehört zu genau einer Kategorie.",
        "- Nenne den Kategorienamen exakt wie aufgeführt.",
    ]
    if config.allow_new_categories:
        lines.append(
            "- Passt keine aufgezählte Kategorie, vergib eine neue kurze Kategorie."
        )
    else:
        lines.append("- Verwende nur die aufgezählten Kategorien, keine neuen.")
    lines += [
        "",
        "Antworte ausschließlich mit einem JSON-Objekt und ohne weitere Erklärungen:",
        "- Jeder Schlüssel ist exakt eine der unten aufgeführten Zeichenketten.",
        "- Jeder Wert ist der Kategoriename dieser Zeichenkette.",
        "",
        "Werte:",
        json.dumps(values, ensure_ascii=False),
    ]
    return [{"content": "\n".join(lines), "role": "user"}]


class _LlmStrategy:
    """LLM core: classify values against the curated categories.

    Implements the :class:`ValueGroupingStrategy` protocol through the
    injected client, chunked like the labeller and memoized against the
    shared ``classified`` memo the grouper owns. The ``_new_categories``
    map (first answer spelling per case-folded new category) is per-run
    state — exploration mode only.
    """

    def __init__(
        self,
        config: LlmValueGroupingConfig,
        llm_client: LlmLabellerClient,
        classified: dict[str, str | None],
    ) -> None:
        """Initialize the LLM core with a validated config and client.

        Args:
            config: Grouping configuration with the curated categories.
            llm_client: Client answering the classification prompts.
            classified: Shared value -> category memo the grouper owns;
                values already present are never asked again.
        """
        self._config = config
        self._client = llm_client
        self._classified = classified
        self._declared: dict[str, str] = {
            category.casefold(): category for category in config.categories
        }
        self._new_categories: dict[str, str] = {}

    def _category_of_answer(self, answer: str) -> str | None:
        """Resolve one answer to a category name, or ``None``.

        Ladder: a case-folded match on a declared category returns the
        declared spelling; exploration mode keeps the first spelling of
        any other answer; strict mode returns ``None``. There is no
        trailing-punctuation tolerance on purpose — the parser already
        guarantees a stripped, non-blank answer.

        Args:
            answer: The model's category answer for one value, already
                stripped by the parser.

        Returns:
            The declared or first-seen category name, or ``None`` when
            the answer matches nothing and new categories are off.
        """
        stripped = answer.strip()
        declared = self._declared.get(stripped.casefold())
        if declared is not None:
            return declared
        if self._config.allow_new_categories:
            return self._new_categories.setdefault(stripped.casefold(), stripped)
        return None

    def classify(self, values: list[str]) -> dict[str, str | None]:
        """Classify values against the declared categories via the client.

        One ``complete()`` call per chunk of at most
        :data:`_LABELLER_CHUNK_SIZE` open values at ``temperature=0.0``
        and ``response_format={"type": "json_object"}`` — chunking and
        transport contract are the labeller's (key drift maps back with
        a warning; transport violations fail the whole pass and leave
        the shared memo untouched: all-or-nothing). An answer outside
        the declared list logs a warning and records ``None`` for the
        value.

        Args:
            values: Distinct values to classify, in request order.

        Returns:
            The category (or ``None`` for an unresolvable answer) per
            requested value, in request order.
        """
        open_values = [value for value in values if value not in self._classified]
        resolved: dict[str, str | None] = {}
        for chunk in _labeller_chunks(open_values, _LABELLER_CHUNK_SIZE):
            response = self._client.complete(
                _llm_grouping_messages(self._config, chunk),
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            answers = _parse_labeller_response(
                response, chunk, context="LLM value grouper"
            )
            for value, answer in answers.items():
                category = self._category_of_answer(answer)
                if category is None:
                    logger.warning(
                        "LLM value grouper: answer %r for value %r is not"
                        " one of the declared categories %r; the value routes"
                        " to %r",
                        answer,
                        value,
                        self._config.categories,
                        self._config.other_label,
                    )
                resolved[value] = category
        self._classified.update(resolved)
        return {value: self._classified[value] for value in values}

    def cluster(self, values: list[str], frequency: Counter) -> list[list[str]]:
        """Cluster ``values`` into declared-category groups plus singletons.

        Args:
            values: Distinct values to classify, in request order.
            frequency: Frequency counter over ``values``; unused
                (classification is frequency-independent), kept for
                protocol compatibility with frequency-ranking cores.

        Returns:
            One cluster per declared category holding its matched
            values, in declaration order; every value without a
            declared category (invalid answers, exploration-mode new
            categories) as a singleton cluster. ``group()`` bypasses
            ``cluster()``: the category name already is the canonical
            form, so there is nothing to select.
        """
        categories = self.classify(values)
        members: dict[str, list[str]] = {}
        for value in values:
            category = categories[value]
            if category is not None:
                members.setdefault(category, []).append(value)
        clusters: list[list[str]] = []
        clustered: set[str] = set()
        for category in self._config.categories:
            if category in members:
                clusters.append(members[category])
                clustered.update(members[category])
        clusters.extend([value] for value in values if value not in clustered)
        return clusters


class LlmValueGrouper:
    """Classify values into curated categories with an injected LLM client.

    Same public contract as the other groupers: ``group(values)`` returns
    the mapping from each original value to its canonical form. This is
    the review-path core of ADR 0014 Decision 10 for values whose
    meaning neither a similarity threshold nor a stem rule can reach:
    the caller declares the target categories
    (:class:`LlmValueGroupingConfig`), the injected client classifies
    per value chunk (:class:`_LlmStrategy`), answers resolve to the
    declared spelling and an answer outside the list routes its value
    to ``other_label`` with a logged warning — every value gets a
    category, nothing maps to itself. The canonical form is the
    category name (the frozen-artifact form ``original -> category`` of
    Decision 10), so ``group()`` bypasses the cluster stage as with the
    taxonomy core; Post applies the shared :func:`_apply_bucket_cut`
    and :func:`_apply_overrides` (``custom_overrides`` last). No
    ``special_handling`` token exists: ``preprocess()`` never builds
    this grouper — the review path does, and the frozen mapping
    artifact its classification yields feeds the pipeline only through
    ``custom_overrides``. The grouper keeps an in-process memo so
    repeated ``group()`` calls never re-bill the model: the durable
    record is the artifact, not a cache. ``allow_new_categories``
    exists for exploration runs only.

    Usage: review caller with a client —
        grouper = LlmValueGrouper(get_llm_client(),
                                  LlmValueGroupingConfig(categories=[...]))
        mapping = grouper.group(values)
    """

    def __init__(
        self,
        llm_client: LlmLabellerClient,
        config: LlmValueGroupingConfig,
    ) -> None:
        """Initialize the grouper with its injected client and config.

        Args:
            llm_client: Any client with ``complete(messages, **kwargs)
                -> str`` (injected — ``value_grouping.py`` imports no
                client; review callers pass e.g. ``get_llm_client()``).
            config: Grouping configuration with the curated category
                list.

        Raises:
            ValueError: If ``llm_client`` is ``None`` — the realistic
                degradation of ``get_llm_client()`` without a key; the
                review caller then degrades to a deterministic core.
        """
        if llm_client is None:
            raise ValueError(
                "LlmValueGrouper requires an injected LLM client; without"
                " one the review caller degrades to a deterministic core"
            )
        self.config = config
        self._client = llm_client
        self._classified: dict[str, str | None] = {}

    def group(self, values: list[str]) -> dict[str, str]:
        """Classify values into the categories; return the mapping.

        Args:
            values: List of original text values (may contain
                duplicates).

        Returns:
            Mapping from each original value to its category — answers
            outside the declared categories route to ``other_label``.
            Groups below ``min_share`` collapse to ``other_label`` and
            ``custom_overrides`` are applied last. Values already
            classified by an earlier call are answered from the memo
            without a client call.

        Raises:
            ValueError: If a client response violates the transport
                contract (:func:`_parse_labeller_response` with the
                ``"LLM value grouper"`` context); a failing pass leaves
                the memo untouched.
        """
        if not values:
            return {}
        frequency = Counter(values)
        strategy = _LlmStrategy(self.config, self._client, self._classified)
        categories = strategy.classify(list(frequency))
        assigned = {
            value: (category if category is not None else self.config.other_label)
            for value, category in categories.items()
        }
        assigned = _apply_bucket_cut(assigned, frequency, self.config)
        return _apply_overrides(assigned, self.config.custom_overrides)


# ── Frozen mapping artifact: the review record the pipeline consumes (ADR 0014
# Decision 10, T-0071; the review path writes it, custom_overrides reads it —
# no new pipeline mechanism) ────────────────────────────────────────────────


def _validated_frozen_mapping(mapping: Any, where: str) -> dict[str, str]:
    """Validate a frozen-grouping mapping; return it unchanged.

    Args:
        mapping: Candidate mapping from a review result or an artifact file.
        where: Error prefix naming where the mapping came from.

    Returns:
        The validated mapping, every key and value a non-blank string.

    Raises:
        ValueError: If the mapping is empty, not a dict, or any key or
            value is not a non-blank string.
    """
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"{where} mapping must be a non-empty mapping")
    for key, value in mapping.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{where} mapping keys must be non-empty strings")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{where} mapping for {key!r} must be a non-empty string")
    return mapping


def save_frozen_grouping(
    mapping: dict[str, str],
    column: str,
    path: str | Path,
    *,
    model: str | None = None,
    categories: list[str] | None = None,
    instructions: str | None = None,
) -> Path:
    """Write a frozen mapping artifact to its project yml file.

    Review-path helper: persists the ``original -> category`` result of a
    grouping review run as the project-side record, prefixed with the
    AI-assistance marker like a saved gold sample. The conventional file
    name is ``frozen_grouping_<column>.yml`` beside the project
    configuration; parent directories are not created.

    Args:
        mapping: Non-empty mapping from original value to category; the
            given order is kept.
        column: Name of the reviewed event-log column.
        path: Target yml path.
        model: Optional provenance — name of the client model behind the
            mapping.
        categories: Optional provenance — the category list the mapping
            was reviewed against.
        instructions: Optional provenance — the instruction text the LLM
            got with the categories.

    Returns:
        The path the artifact was written to.

    Raises:
        ValueError: If the mapping, column or provenance arguments are
            malformed; nothing is written then.
        OSError: If the target path cannot be written.
    """
    import yaml

    if not isinstance(column, str) or not column.strip():
        raise ValueError("frozen grouping column must be a non-empty string")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError("frozen grouping model must be a non-empty string")
    if categories is not None and (
        not isinstance(categories, list)
        or not categories
        or any(not isinstance(name, str) or not name.strip() for name in categories)
    ):
        raise ValueError(
            "frozen grouping categories must be a non-empty list of non-empty strings"
        )
    _validated_frozen_mapping(mapping, "frozen grouping to save")
    document: dict[str, Any] = {"column": column}
    if model is not None:
        document["model"] = model
    if categories is not None:
        document["categories"] = list(categories)
    if instructions is not None and instructions.strip():
        document["instructions"] = instructions.strip()
    document["mapping"] = dict(mapping)
    target = Path(path)
    # Same AI-assistance marker a saved gold sample carries
    target.write_text(
        _GOLD_ASSISTANCE_MARKER
        + "\n"
        + yaml.safe_dump(document, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return target


def load_frozen_grouping(path: str | Path) -> dict[str, str]:
    """Load a frozen mapping artifact written by :func:`save_frozen_grouping`.

    Strict loader in the :func:`load_gold_sample` tradition: the document
    must carry exactly the top-level keys ``column`` and ``mapping``, plus
    the optional provenance keys ``model`` and ``categories`` (type-checked
    when present, never cross-checked against the mapping — a human may
    hand-edit the artifact). Provenance is not returned: the mapping is
    the pipeline-relevant part.

    Args:
        path: Path to the project yml file.

    Returns:
        The ``original -> category`` mapping in file order.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the document violates the frozen-grouping schema.
    """
    import yaml

    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("frozen grouping file must contain a yml mapping")
    required = {"column", "mapping"}
    optional = {"model", "categories", "instructions"}
    missing = sorted(required - set(document))
    unknown = sorted(set(document) - required - optional)
    if missing or unknown:
        raise ValueError(
            f"frozen grouping top-level keys are wrong; missing: {missing or 'none'},"
            f" unknown: {unknown or 'none'}; expected exactly {sorted(required)},"
            f" optional provenance keys {sorted(optional)}"
        )
    if not isinstance(document["column"], str) or not document["column"].strip():
        raise ValueError("frozen grouping file column must be a non-empty string")
    if "model" in document and (
        not isinstance(document["model"], str) or not document["model"].strip()
    ):
        raise ValueError("frozen grouping file model must be a non-empty string")
    if "categories" in document:
        raw = document["categories"]
        if (
            not isinstance(raw, list)
            or not raw
            or any(not isinstance(name, str) or not name.strip() for name in raw)
        ):
            raise ValueError(
                "frozen grouping file categories must be a non-empty list"
                " of non-empty strings"
            )
    if "instructions" in document and not isinstance(document["instructions"], str):
        raise ValueError("frozen grouping file instructions must be a string")
    return dict(_validated_frozen_mapping(document["mapping"], "frozen grouping file"))


def custom_overrides_snippet(path: str | Path) -> str:
    """Render a frozen mapping artifact as a ``custom_overrides`` block.

    Review-path helper: reads the artifact with :func:`load_frozen_grouping`
    and dumps one ``custom_overrides:`` block the user pastes under the
    column's grouping parameters in the project configuration file
    (``initial.yml``), re-indenting as needed.

    Args:
        path: Path to the project yml file.

    Returns:
        Yaml text with the single key ``custom_overrides`` mapping each
        original value to its category, file order kept.
    """
    import yaml

    mapping = load_frozen_grouping(path)
    return yaml.safe_dump(
        {"custom_overrides": mapping}, allow_unicode=True, sort_keys=False
    )
