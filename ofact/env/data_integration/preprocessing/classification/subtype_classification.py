# This file was developed with AI assistance.
"""
#############################################################
Apache License, Version 2.0 — SPDX-License-Identifier: Apache-2.0
#############################################################

Post-aggregation subtype classification.

Runs on the merged, standardized event log (after Aggregation, before
ObjectsCollection). For every mapper whose special_handling contains
CLASSIFY_SUBTYPE, the target column is overwritten row-wise. Dispatch is based
on the mapped default class (process vs. resource). Columns without a matching
strategy keep their mapped default.

Process strategy (see notebook 02_process_classification), evaluated per
process across ALL its rows:
    Signal 1 (location): Origin == Destination  → stays at one station
    Signal 2 (parts):    any Part column filled → installs a component

    | SameLocation | HasPart | Group | Subtype              |
    |--------------|---------|-------|----------------------|
    | No           | No      | A     | Process'   (transport)|
    | Yes          | No      | B     | ValueAddedProcess'   |
    | Yes          | Yes     | C     | ValueAddedProcess'   |
    | No           | Yes     | ---   | UNKNOWN → keep default|

Resource strategy (see notebook Scenario3_ProcessDiscovery_Clean_v2,
section 4 — bipartite mobility approach), evaluated across ALL events of the
log. Only participating resource columns take part; origin, destination and
main resource columns do not (ADR 0033):
    Signal 1: duration_cv — coefficient of variation (sample std / mean) of
              the event durations a resource participates in
    Signal 2: partner_duration_cv — median duration_cv of the resources
              co-occurring in the same events
    The unweighted resource interaction graph is split spectrally via the
    normalized signless Laplacian (smallest eigenvector, exact 1D 2-means);
    the cluster with the higher median duration_cv AND the lower median
    partner_duration_cv is mobile (NonStationaryResource'), the other one
    stationary (StationaryResource').
    Degenerate (no duration variation, no spectral separation) or ambiguous
    cases (cluster profiles disagree) keep the mapped default.

Both families are refined by the reviewed overrides from the subtype review
artifact (subtype_overrides.yml, ADR 0041): valid entries win over the
computed proposal, stale entries are warned about and ignored.
"""

from __future__ import annotations

import logging
import weakref
from itertools import combinations

import numpy as np
import pandas as pd

from ofact.env.data_integration.preprocessing.data_entry_mapping import DataEntryMapping
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogStandardClasses as C,
    EventLogProcessExecutionAttributes as A,
)

logger = logging.getLogger(__name__)

# attributes that name a resource of the execution but are no participating
# resources (ADR 0033)
_NON_PARTICIPATING_RESOURCE_ATTRIBUTES = (
    A.ORIGIN.string,
    A.DESTINATION.string,
    A.MAIN_RESOURCE.string,
)

# resource classes whose default can be refined to the other family member
_RESOURCE_CLASSES = (
    C.STATIONARY_RESOURCE.string,
    C.NON_STATIONARY_RESOURCE.string,
)


def _duration_cv(values) -> float:
    """Coefficient of variation of the event durations one resource takes part in.

    Exactly as defined in the paper: sample standard deviation / mean event
    duration. With only one event the standard deviation is 0; with a mean
    that is not positive the result is 0.
    """
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if len(values) <= 1:
        return 0.0
    mean_value = float(values.mean())
    if mean_value <= 0:
        return 0.0
    return float(values.std(ddof=1)) / mean_value


def _two_means_labels_1d(values: np.ndarray) -> np.ndarray | None:
    """Exact SSE-optimal 2-clustering of one-dimensional values.

    Deterministic replacement for ``KMeans(n_clusters=2)`` on the smallest
    eigenvector: after sorting, the optimal split is a single cut point, so
    the within-cluster sum of squares is minimized over all n-1 cuts.

    Args:
        values: One feature per node (the spectral values).

    Returns:
        Cluster labels (0 for the lower values, 1 for the higher ones);
        ``None`` when the values carry no separation at all.
    """
    values = np.asarray(values, dtype=float)
    n = values.size
    if n < 2 or values[0] == values[-1]:
        return None
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    prefix_sum = np.concatenate(([0.0], np.cumsum(ordered)))
    prefix_square = np.concatenate(([0.0], np.cumsum(ordered**2)))
    sizes = np.arange(1, n)
    left_sse = prefix_square[1:n] - prefix_sum[1:n] ** 2 / sizes
    right_sse = (prefix_square[n] - prefix_square[1:n]) - (
        prefix_sum[n] - prefix_sum[1:n]
    ) ** 2 / (n - sizes)
    cut = int(np.argmin(left_sse + right_sse))
    ordered_labels = np.zeros(n, dtype=int)
    ordered_labels[cut + 1 :] = 1
    labels = np.empty(n, dtype=int)
    labels[order] = ordered_labels
    return labels


def _mobile_cluster_index(
    own_cv: np.ndarray, partner_cv: np.ndarray, labels: np.ndarray
) -> int | None:
    """Index of the mobile cluster, named via its duration profile.

    The mobile cluster has the higher median own duration_cv AND the lower
    median partner_duration_cv (both rules must name the same cluster, as in
    the paper).

    Args:
        own_cv: duration_cv per node.
        partner_cv: partner_duration_cv per node.
        labels: cluster label (0/1) per node.

    Returns:
        The mobile cluster label, or ``None`` when the rules disagree.
    """
    own_medians = np.array([np.median(own_cv[labels == label]) for label in (0, 1)])
    partner_medians = np.array(
        [np.median(partner_cv[labels == label]) for label in (0, 1)]
    )
    by_own = int(np.argmax(own_medians))
    by_partner = int(np.argmin(partner_medians))
    if by_own != by_partner:
        return None
    return by_own


class SubtypeClassification:
    def __init__(
        self,
        data_entry_mappers: list[DataEntryMapping],
        subtype_overrides: dict | None = None,
    ) -> None:
        self._mappers = data_entry_mappers
        self._subtype_mappers = [
            m for m in data_entry_mappers if m.is_classified_subtype()
        ]
        # subtype_overrides: reviewed corrections from the subtype review
        # artifact (ADR 0041), {family: {name: class string}}; the review
        # caller (UI / approve step) writes the artifact
        overrides = subtype_overrides or {}
        self._process_overrides = dict(overrides.get("process") or {})
        self._resource_overrides = dict(overrides.get("resource") or {})
        # mapped default class string -> family strategy
        self._strategies = {
            C.PROCESS.string: self._classify_process,
            C.VALUE_ADDED_PROCESS.string: self._classify_process,
            C.STATIONARY_RESOURCE.string: self._classify_resource,
            C.NON_STATIONARY_RESOURCE.string: self._classify_resource,
        }
        # id(df) -> (weak reference to the frame, mobility classes): the
        # classification must run on pristine resource columns, while classify()
        # overwrites the target columns mapper by mapper (frame kept alive only
        # weakly, so a recycled id cannot produce a stale hit)
        self._mobility_cache: dict[int, tuple] = {}

    # ── review metadata (ADR 0041) ───────────────────────────────────────────
    def requested_families(self) -> set[str]:
        """Families ("process" / "resource") whose mappers request CLASSIFY_SUBTYPE."""
        families: set[str] = set()
        for mapper in self._subtype_mappers:
            if mapper.state_model_class in (
                C.PROCESS.string,
                C.VALUE_ADDED_PROCESS.string,
            ):
                families.add("process")
            elif mapper.state_model_class in _RESOURCE_CLASSES:
                families.add("resource")
        return families

    def is_interactive(self) -> bool:
        """True if any subtype mapper requests the interactive review (ADR 0041)."""
        return any(
            bool(mapper.get_subtype_classification_parameters().get("interactive"))
            for mapper in self._subtype_mappers
        )

    @staticmethod
    def _apply_overrides(
        computed: dict[str, str], overrides: dict[str, str], family: str
    ) -> dict[str, str]:
        """Refine computed subtype classes with reviewed overrides (ADR 0041).

        Overrides for names the event log no longer contains are ignored
        with a warning (stale review entry).
        """
        for name, class_string in overrides.items():
            if name not in computed:
                logger.warning(
                    "subtype override for unknown %s '%s' is ignored", family, name
                )
                continue
            computed[name] = class_string
        return computed

    def classify(self, logs_by_source: dict) -> dict:
        for _, df in logs_by_source.items():
            for mapper in self._subtype_mappers:
                col = mapper.get_new_column_name()
                if col not in df.columns:
                    continue
                strategy = self._strategies.get(mapper.state_model_class)
                if strategy is None:
                    logger.warning(
                        "No subtype strategy for class %s — keeping default.",
                        mapper.state_model_class,
                    )
                    continue
                df[col] = strategy(df, mapper, col)
        return logs_by_source

    # ── column lookup via mappers (robust against get_new_column_name naming) ──
    def _find_column(self, df, *, state_model_attribute=None, state_model_class=None):
        for m in self._mappers:
            if (
                state_model_attribute is not None
                and m.state_model_attribute != state_model_attribute
            ):
                continue
            if (
                state_model_class is not None
                and m.state_model_class != state_model_class
            ):
                continue
            name = m.get_new_column_name()
            if name in df.columns:
                return name
        return None

    def _find_columns(self, df, *, state_model_class):
        cols = []
        for m in self._mappers:
            if m.state_model_class != state_model_class:
                continue
            name = m.get_new_column_name()
            if name in df.columns and name not in cols:
                cols.append(name)
        return cols

    def classify_process_subtypes(self, df) -> dict[str, str]:
        """
        Return {process_name: class_string} for ONE event log.
        Process-only: resources are not name-classifiable this way.
        Empty dict when no mapper requests CLASSIFY_SUBTYPE -> caller
        falls back to ValueAddedProcess' (legacy behavior).
        """
        process_class_by_name: dict = {}
        if not self._subtype_mappers:
            return process_class_by_name

        process_col = self._find_column(df, state_model_attribute=A.PROCESS.string)
        if process_col is None:
            return process_class_by_name

        for mapper in self._subtype_mappers:
            if mapper.state_model_class in _RESOURCE_CLASSES:
                continue  # resources are classified by classify_resource_subtypes
            strategy = self._strategies.get(mapper.state_model_class)
            if strategy is None:
                logger.warning(
                    "No subtype strategy for class %s — skipping.",
                    mapper.state_model_class,
                )
                continue
            series = strategy(df, mapper, col=None)  # row-wise result
            for process_name, group in df.groupby(process_col):
                process_class_by_name[process_name] = series.loc[group.index].iloc[0]
        return self._apply_overrides(
            process_class_by_name, self._process_overrides, "process"
        )

    # ── family: PROCESS ───────────────────────────────────────────────────────
    def _classify_process(self, df, mapper, col=None):
        vap, proc = C.VALUE_ADDED_PROCESS.string, C.PROCESS.string
        default = mapper.state_model_class

        process_col = self._find_column(df, state_model_attribute=A.PROCESS.string)
        origin_col = self._find_column(df, state_model_attribute=A.ORIGIN.string)
        destination_col = self._find_column(
            df, state_model_attribute=A.DESTINATION.string
        )
        part_cols = self._find_columns(df, state_model_class=C.PART.string)

        result = pd.Series([default] * len(df), index=df.index, dtype="object")
        if process_col is None or origin_col is None or destination_col is None:
            logger.warning(
                "Process classification skipped — missing "
                "process/origin/destination column."
            )
            return result

        for _, group in df.groupby(process_col):
            same_location = (group[origin_col] == group[destination_col]).all()
            has_part = bool(part_cols) and group[part_cols].notna().any().any()

            if not same_location and not has_part:  # Transport and other processes
                subtype = proc
            elif same_location:  # VAP
                subtype = vap
            else:  # unknown -> keep default
                subtype = default
            result.loc[group.index] = subtype
        return result

    # ── family: RESOURCE ──────────────────────────────────────────────────────
    def classify_resource_subtypes(self, df: pd.DataFrame) -> dict[str, str]:
        """
        Return {resource_name: class_string} for ONE event log, using the
        bipartite mobility approach (see module docstring).

        Resource-only: evaluated across all events of the log; origin,
        destination and main resource columns do not participate (ADR 0033).
        Empty dict when no RESOURCE mapper requests CLASSIFY_SUBTYPE or the
        log is not classifiable -> caller keeps the mapped defaults
        (legacy behavior).
        """
        if not any(
            mapper.state_model_class in _RESOURCE_CLASSES
            for mapper in self._subtype_mappers
        ):
            return {}
        return dict(self._resource_mobility(df))

    def _participating_resource_columns(self, df: pd.DataFrame) -> list[str]:
        """Participating resource id columns present in the frame.

        Origin, destination and main resource columns name a resource of the
        execution but are no participating resources (ADR 0033).
        """
        columns: list[str] = []
        for mapper in self._mappers:
            if mapper.state_model_class not in _RESOURCE_CLASSES:
                continue
            if mapper.state_model_attribute in _NON_PARTICIPATING_RESOURCE_ATTRIBUTES:
                continue
            name = mapper.get_new_column_name()
            if name in df.columns and name not in columns:
                columns.append(name)
        return columns

    def _resource_mobility(self, df: pd.DataFrame) -> dict[str, str]:
        """Mobility classes {resource_name: class_string} for one frame.

        Cached per frame: classify() overwrites the target columns row by
        row, so later resource mappers must not re-read the modified
        participating columns.
        """
        key = id(df)
        cached = self._mobility_cache.get(key)
        if cached is not None and cached[0]() is df:
            return cached[1]
        mobility = self._apply_overrides(
            self._compute_resource_mobility(df), self._resource_overrides, "resource"
        )
        self._mobility_cache[key] = (weakref.ref(df), mobility)
        return mobility

    def _compute_resource_mobility(self, df: pd.DataFrame) -> dict[str, str]:
        """Bipartite mobility classification over all events of one frame."""
        events = self._long_resource_events(df)
        if events is None:
            logger.warning(
                "Resource classification skipped — missing resource/start/end columns."
            )
            return {}
        if events.empty:
            logger.warning(
                "Resource classification skipped — no valid resource events."
            )
            return {}

        nodes = sorted(events["resource"].unique())
        if len(nodes) < 2:
            logger.warning(
                "Resource classification skipped — fewer than two resources."
            )
            return {}

        duration_cv = (
            events.groupby("resource")["_duration"].apply(_duration_cv).reindex(nodes)
        )
        if float(duration_cv.max()) == 0.0:
            logger.warning("Resource classification skipped — no duration variation.")
            return {}
        own_cv = duration_cv.to_numpy(dtype=float)

        node_index = {name: i for i, name in enumerate(nodes)}
        adjacency = self._interaction_adjacency(events, node_index)

        degrees = adjacency.sum(axis=1)
        inv_sqrt_degree = np.zeros_like(degrees, dtype=float)
        nonzero = degrees > 0
        inv_sqrt_degree[nonzero] = 1.0 / np.sqrt(degrees[nonzero])
        normalized_adjacency = (
            inv_sqrt_degree[:, None] * adjacency * inv_sqrt_degree[None, :]
        )
        signless_laplacian = np.eye(len(nodes), dtype=float) + normalized_adjacency

        eigenvalues, eigenvectors = np.linalg.eigh(signless_laplacian)
        spectral_value = eigenvectors[:, int(np.argmin(eigenvalues))]
        labels = _two_means_labels_1d(spectral_value)
        if labels is None:
            logger.warning("Resource classification skipped — no spectral separation.")
            return {}

        partner_cv = self._partner_duration_cv(own_cv, adjacency)
        mobile_cluster = _mobile_cluster_index(own_cv, partner_cv, labels)
        if mobile_cluster is None:
            logger.warning(
                "Resource classification ambiguous — the cluster duration "
                "profiles disagree — keeping the mapped default."
            )
            return {}

        return {
            name: C.NON_STATIONARY_RESOURCE.string
            if labels[node_index[name]] == mobile_cluster
            else C.STATIONARY_RESOURCE.string
            for name in nodes
        }

    def _long_resource_events(self, df: pd.DataFrame) -> pd.DataFrame | None:
        """Per-event resource records (row position, resource name, duration).

        One record per distinct resource and event with a valid start/end
        duration (the same resource appears at most once per event).

        Returns:
            The records as a frame with ``_row``, ``resource`` and
            ``_duration`` columns; ``None`` when the frame has neither
            participating resource columns nor start and end time columns.
        """
        resource_cols = self._participating_resource_columns(df)
        start_col = self._find_column(
            df, state_model_attribute=A.EXECUTION_START_TIME.string
        )
        end_col = self._find_column(
            df, state_model_attribute=A.EXECUTION_END_TIME.string
        )
        if not resource_cols or start_col is None or end_col is None:
            return None

        duration = (
            pd.to_datetime(df[end_col], errors="coerce")
            - pd.to_datetime(df[start_col], errors="coerce")
        ).dt.total_seconds()
        events = df[resource_cols].copy()
        events["_row"] = np.arange(len(df))
        events["_duration"] = duration
        events = events[events["_duration"].notna()]
        if events.empty:
            return pd.DataFrame(columns=["_row", "resource", "_duration"])
        long = events.melt(
            id_vars=["_row", "_duration"],
            value_vars=resource_cols,
            value_name="resource",
        )
        long = long.dropna(subset=["resource"])
        if long.empty:
            return long[["_row", "resource", "_duration"]]
        long["resource"] = long["resource"].map(lambda value: str(value).strip())
        long = long[long["resource"] != ""]
        return long[["_row", "resource", "_duration"]].drop_duplicates(
            ["_row", "resource"], keep="first"
        )

    def _interaction_adjacency(
        self, events: pd.DataFrame, node_index: dict[str, int]
    ) -> np.ndarray:
        """Unweighted symmetric adjacency of resources co-occurring in an event."""
        adjacency = np.zeros((len(node_index), len(node_index)), dtype=float)
        for names in events.groupby("_row")["resource"].apply(list):
            for source, target in combinations(sorted(names), 2):
                i, j = node_index[source], node_index[target]
                adjacency[i, j] = 1.0
                adjacency[j, i] = 1.0
        return adjacency

    def _partner_duration_cv(
        self, own_cv: np.ndarray, adjacency: np.ndarray
    ) -> np.ndarray:
        """Median duration_cv over the interaction partners of each resource.

        Every distinct partner counts exactly once; resources without
        partners get 0.
        """
        partner_cv = np.zeros(len(own_cv), dtype=float)
        for i in range(len(own_cv)):
            partners = np.flatnonzero(adjacency[i])
            if partners.size:
                partner_cv[i] = float(np.median(own_cv[partners]))
        return partner_cv

    def _classify_resource(self, df, mapper, col):
        """Return StationaryResource' / NonStationaryResource' per row.

        Row-wise view of the bipartite mobility classification: each row's
        resource name is mapped to its class; unknown or missing resources
        keep the mapped default.
        """
        mobility = self._resource_mobility(df)
        default = mapper.state_model_class

        def class_for(value):
            if pd.isna(value):
                return pd.NA
            return mobility.get(str(value).strip(), pd.NA)

        return df[col].map(class_for).fillna(default)
