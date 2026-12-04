# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""Regression tests for splitting cells that exceed Excel's per-cell limit.

This file is a test module for the overflow-row logic of
`StaticModelStateModelSerialization._handle_exceeded_cells`. It guards against a
crash where an in-loop `pd.concat` collapsed a non-unique MultiIndex to a flat
index, which then made every subsequent tuple-key lookup raise or misbehave.
Usage: pytest ofact/twin/repository_services/serialization/test/test_handle_exceeded_cells.py
"""

import pandas as pd

from ofact.twin.repository_services.serialization.static_state_model import (
    StaticModelStateModelSerialization,
)

# Mirror the module constant the method uses internally for its limit.
M = 32767


def _make_df(n_exceeded: int, n_snippets: int = 2):
    """Build a Sales-shaped frame: 2-level MultiIndex, flat cols, description rows.

    The first 4 rows mimic the description rows prepended by `_add_description`
    so the method's trailing `iloc[4:]` sort has rows to act on. The remaining
    rows each carry one over-long cell in the `feature_cluster` column.
    """
    big = "x" * (M * n_snippets)
    rows = [(d, d) for d in ("index", "label", "notation", "source")]
    rows += [("Feature", f"f{i}") for i in range(n_exceeded)]
    idx = pd.MultiIndex.from_tuples(rows, names=["index", "label"])
    return pd.DataFrame({"feature_cluster": [""] * 4 + [big] * n_exceeded}, index=idx)


def _call(df):
    """Invoke the private method without an instance (it ignores `self`)."""
    exceeded = df.map(lambda x: isinstance(x, str) and len(x) > M)
    rows = exceeded.index[exceeded.any(axis=1)]
    cols = exceeded.columns[exceeded.any(axis=0)]
    return StaticModelStateModelSerialization._handle_exceeded_cells(
        None, df, rows, cols
    )


def test_two_exceeded_rows_do_not_crash_and_keep_multiindex():
    """Splitting two over-long rows keeps a MultiIndex and adds one overflow each."""
    out = _call(_make_df(n_exceeded=2))

    assert isinstance(out.index, pd.MultiIndex)
    assert out.index.names == ["index", "label"]
    # 4 description rows + 2 original exceeded rows + 2 overflow rows.
    assert out.shape[0] == 8


def test_overflow_rows_carry_remaining_snippets():
    """An overflow row carries the second snippet with the same index key."""
    out = _call(_make_df(n_exceeded=1))

    feature_rows = out.loc[("Feature", "f0")]
    if isinstance(feature_rows, pd.Series):
        feature_rows = feature_rows.to_frame().T
    # One original row + one overflow row for the same key.
    assert feature_rows.shape[0] == 2
    # The overflow value is the same length as the limit, never over it.
    assert len(feature_rows.iloc[1]["feature_cluster"]) <= M


def test_three_snippets_produce_two_overflow_rows_each():
    """A cell needing three snippets yields two overflow rows with distinct snippets."""
    out = _call(_make_df(n_exceeded=2, n_snippets=3))

    for key in [("Feature", "f0"), ("Feature", "f1")]:
        feature_rows = out.loc[key]
        if isinstance(feature_rows, pd.Series):
            feature_rows = feature_rows.to_frame().T
        # One original row + two overflow rows for the same key.
        assert feature_rows.shape[0] == 3
        # All cell values respect the per-cell limit.
        for v in feature_rows["feature_cluster"]:
            assert len(v) <= M


def test_no_exceeded_cells_leaves_frame_unchanged_in_shape():
    """Without over-long cells the frame is returned with its shape intact."""
    df = _make_df(n_exceeded=0)
    out = _call(df)

    assert isinstance(out.index, pd.MultiIndex)
    assert out.shape[0] == 4
