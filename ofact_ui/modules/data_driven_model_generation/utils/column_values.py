# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file loads the standardized values of one mapping column for review modals.

The value grouping modal (ADR 0014) and the value extraction modal both
start from the same input: the non-null values one ``DataEntryMapping``
row produces after the pipeline chain adapter -> raw preprocessing ->
standardization. This module runs that chain once per review run and keeps
the result in a small server-side cache, so a later method or rule run
never repeats it. It holds no Dash state and registers no callbacks.

Usage example:
    values = load_column_values(run_context)          # ColumnValues
    key = run_cache_key(run_context)
    VALUES_CACHE.put(key, values.values)
    VALUES_CACHE.get(key)                             # list[str] | None
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from ofact.env.data_integration.config import PIPELINE_CONFIG_PATH, PipelineType


class ColumnValuesError(Exception):
    """Expected, user-facing failure while loading column values."""


@dataclass(frozen=True)
class ColumnValues:
    """Values of one mapping column after standardization.

    Attributes:
        source_name: Name of the source the mapping belongs to.
        column: Internal column name (``get_new_column_name()``).
        values: Non-null cell values as strings, in row order.
    """

    source_name: str
    column: str
    values: list[str]


def ident_key(value: object) -> int | None:
    """Normalize a table cell identification (int, float or str) to an int.

    Args:
        value: Cell value; NaN and garbage string forms are rejected.

    Returns:
        The identification as int, or None when it cannot be normalized.
    """
    try:
        return int(float(str(value)))
    except (TypeError, ValueError, OverflowError):
        return None


def run_cache_key(run_context: object) -> tuple | None:
    """Build the server-side cache key from an armed run context.

    Identification, external column, filepath and project path identify
    one review run.

    Args:
        run_context: Armed run context (a modal's run store data).

    Returns:
        The hashable cache key, or None when the context is empty.
    """
    row = run_context if isinstance(run_context, dict) else {}
    ident = ident_key(row.get("identification"))
    if ident is None:
        return None
    return (
        ident,
        str(row.get("external") or ""),
        str(row.get("filepath") or ""),
        str(row.get("project_path") or ""),
    )


class ValuesCache:
    """Bounded LRU cache ``run key -> column values`` shared by the modals."""

    def __init__(self, maxsize: int = 4):
        """Create an empty cache.

        Args:
            maxsize: Number of runs kept; the least recently used is evicted.
        """
        self.maxsize = maxsize
        self._items: OrderedDict[tuple, list[str]] = OrderedDict()

    def put(self, key: tuple | None, values: list[str]) -> None:
        """Store (or refresh) one run's values; a None key is ignored."""
        if key is None:
            return
        self._items.pop(key, None)
        self._items[key] = values
        while len(self._items) > self.maxsize:
            self._items.popitem(last=False)

    def get(self, key: tuple | None) -> list[str] | None:
        """Return one run's values, or None on a miss (e.g. after a restart)."""
        if key is None or key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key]


VALUES_CACHE = ValuesCache()


def load_column_values(run_context: dict, log_prefix: str = "[values]") -> ColumnValues:
    """Run the pipeline chain for one mapping row and return its column values.

    Loads the saved configuration, finds the mapping by identification and
    runs adapter -> raw preprocessing -> standardization — the same chain
    as the pipeline, without the preprocessing stage (no extraction, no
    grouping), so the values are the raw standardized cell contents.
    Read-only. Progress prints to the server console under ``log_prefix``.

    Args:
        run_context: Armed run context with ``identification``,
            ``filepath`` and ``project_path``.
        log_prefix: Console prefix of the calling modal.

    Returns:
        Source name, column name and the non-null values as strings.

    Raises:
        ColumnValuesError: No configuration loaded, mapping not found, or
            its column missing from the standardized event log.
        Exception: Whatever the adapter or the standardization raises.
    """
    path = run_context.get("filepath") or PIPELINE_CONFIG_PATH
    if not path:
        raise ColumnValuesError(
            "No pipeline configuration loaded. Open or create a configuration first."
        )
    print(
        f"{log_prefix} load start  ident={run_context.get('identification')}"
        f"  external='{run_context.get('external') or ''}'  cfg={path}"
    )
    from ofact.env.data_integration.mapper_initialization import (
        get_data_transformation_model,
    )
    from ofact.env.data_integration.preprocessing.preprocessing.raw_preprocessing import (
        AdapterToRawPreprocessorMapper,
    )

    sources, _, _, _ = get_data_transformation_model(
        path,
        run_context.get("project_path") or ".",
        PipelineType.MODEL_GENERATION,
    )
    ident = ident_key(run_context.get("identification"))
    mapper, source = None, None
    for candidate in sources:
        for data_entry_mapping in candidate.get("data_entry_mappings") or []:
            if ident_key(data_entry_mapping.identification) == ident:
                mapper, source = data_entry_mapping, candidate
                break
        if mapper is not None:
            break
    if mapper is None:
        raise ColumnValuesError(
            f"Mapping {run_context.get('identification')} not found in the"
            " configured sources. Save the mapping first."
        )

    column = mapper.get_new_column_name()
    raw_df = source["adapter"].get_data(None, None)
    preprocessed = AdapterToRawPreprocessorMapper.get_preprocessor(
        source["adapter"]
    ).preprocess(raw_df=raw_df, start_datetime=None, end_datetime=None)
    standardized, _ = source["standardization_class"](
        source["data_entry_mappings"]
    ).standardize(event_log_df=preprocessed, store=False)
    print(f"{log_prefix} standardized  rows={len(standardized)}")

    if column not in standardized.columns:
        raise ColumnValuesError(
            f"Column '{column}' is not present in the standardized event log."
            " Check the mapping's external column and its source."
        )
    values = standardized[column].dropna().astype(str).tolist()
    print(f"{log_prefix} values  total={len(values)}")
    return ColumnValues(str(source.get("name") or ""), column, values)
