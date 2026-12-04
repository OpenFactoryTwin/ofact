# utils/debug_export.py
"""Export physical-model data to Excel for standalone testing."""

from __future__ import annotations
import ast
from pathlib import Path
import pandas as pd

_OUT = Path("ofact_ui/modules/data_driven_model_generation/utils/debug_output")


# ── Export ────────────────────────────────────────────────────────────────────


def export_resources(resources: dict) -> None:
    _OUT.mkdir(exist_ok=True)
    pd.DataFrame(resources.get("stationary", [])).to_excel(
        _OUT / "resources_stationary.xlsx", index=False
    )
    pd.DataFrame(resources.get("moving", [])).to_excel(
        _OUT / "resources_moving.xlsx", index=False
    )
    print(f"[debug_export] resources → {_OUT}/")


def export_replay(replay) -> None:
    if replay._replay_table is None or replay._replay_table.empty:
        return
    _OUT.mkdir(exist_ok=True)
    df = replay._replay_table.copy()
    for col in ("start_time", "end_time"):
        if col in df.columns:
            df[col] = df[col].astype(str)
    for col in ("origin_position", "destination_position", "resource_position"):
        if col in df.columns:
            df[col] = df[col].astype(str)
    df.to_excel(_OUT / "replay_table.xlsx", index=False)
    print(f"[debug_export] replay_table ({len(df)} rows) → {_OUT}/")


# ── Load ──────────────────────────────────────────────────────────────────────


def load_resources() -> dict:
    return {
        "stationary": pd.read_excel(_OUT / "resources_stationary.xlsx").to_dict(
            "records"
        ),
        "moving": pd.read_excel(_OUT / "resources_moving.xlsx").to_dict("records"),
    }


def load_replay_table() -> pd.DataFrame:
    df = pd.read_excel(_OUT / "replay_table.xlsx")
    for col in ("start_time", "end_time"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in ("origin_position", "destination_position", "resource_position"):
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: (
                    ast.literal_eval(x)
                    if pd.notna(x) and str(x) not in ("None", "nan")
                    else None
                )
            )
    return df
