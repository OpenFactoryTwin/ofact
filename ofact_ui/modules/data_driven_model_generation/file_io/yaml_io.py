# This file was developed with AI assistance.
"""YAML pipeline config I/O and DataFrame loaders."""

from __future__ import annotations

import os

import pandas as pd
import yaml

from ofact.env.data_integration.helper import load_blocks_defaults
from ofact.env.data_integration.config import (
    COLUMNS_GROUP_MAP,
    GENERAL_COLS,
    PIPELINE_CONFIG_PATH,
    SRC_COL_GROUPS,
    SRC_COLS,
)

# Fallback column order when the store is empty
DEFAULT_COL_ORDER: list[str] = list(COLUMNS_GROUP_MAP.keys())

# Columns of the Data Sources table: every src_cols group except the
# stage_fields group (Standardization, Preprocessing).
# The stage values stay in the row records — they feed the DAG sublabels,
# the inline stage editors and the pipeline defaults — they are just noise
# as table columns (see file_callbacks.on_config_file_selected,
# source_callbacks.save_src and ui/tables.sources_table).
_HIDDEN_SRC_COL_GROUPS = ("stage_fields",)
SOURCE_TABLE_COLS: list[str] = [
    col
    for group, cols in SRC_COL_GROUPS.items()
    if group not in _HIDDEN_SRC_COL_GROUPS
    for col in cols
]


# ── Low-level I/O ─────────────────────────────────────────────────────────────


def load_full_config(path: str) -> dict:
    """Return the full config dict with safe defaults for missing keys."""
    if not path or not os.path.exists(path):
        return {
            "general": {c: None for c in GENERAL_COLS},
            "data_sources": [],
            "columns": [],
        }
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return {
        "general": data.get("general") or {c: None for c in GENERAL_COLS},
        "data_sources": data.get("data_sources") or [],
        "columns": data.get("columns") or [],
    }


def save_full_config(path: str, cfg: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump(
            cfg, fh, allow_unicode=True, default_flow_style=False, sort_keys=False
        )


def df_to_yaml_records(df: pd.DataFrame) -> list[dict]:
    """DataFrame → list[dict] with NaN replaced by None."""
    return df.where(pd.notna(df), other=None).to_dict("records")


def create_new_yaml_config(path: str) -> None:
    """Create a new pipeline spec pre-populated with building-blocks defaults."""
    spec = {
        "general": load_blocks_defaults(),
        "data_sources": [],
        "columns": [],
    }
    save_full_config(path, spec)


# ── DataFrame loaders ─────────────────────────────────────────────────────────


def load_sources(path: str = PIPELINE_CONFIG_PATH) -> pd.DataFrame:
    if not path:
        return pd.DataFrame(columns=SRC_COLS)
    rows = load_full_config(path)["data_sources"]
    if not rows:
        return pd.DataFrame(columns=SRC_COLS)
    df = pd.DataFrame(rows)
    for c in SRC_COLS:
        if c not in df.columns:
            df[c] = None
    return df[SRC_COLS].reset_index(drop=True)


def load_columns(path: str = PIPELINE_CONFIG_PATH) -> pd.DataFrame:
    all_cols = list(COLUMNS_GROUP_MAP.keys())
    if not path:
        return pd.DataFrame(columns=all_cols)
    rows = load_full_config(path)["columns"]
    if not rows:
        return pd.DataFrame(columns=all_cols)
    df = pd.DataFrame(rows)
    for c in all_cols:
        if c not in df.columns:
            df[c] = None
    return df[all_cols].reset_index(drop=True)


def load_general(path: str = PIPELINE_CONFIG_PATH) -> pd.DataFrame:
    if not path:
        return pd.DataFrame(columns=GENERAL_COLS)
    gen = load_full_config(path)["general"]
    return pd.DataFrame([{c: gen.get(c) for c in GENERAL_COLS}])
