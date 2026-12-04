# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is shared utility functions for scenario analytics callbacks.

Import: from ofact_ui.modules.shared.helpers import get_scenario_path, find_section
"""

import base64
import io
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import dash_bootstrap_components as dbc
import pandas as pd
from dash import html
from ofact_ui.styles import BG_PLOT


# ── Config lookup ──────────────────────────────────────────────────────────────


def find_section(config: dict, section_id: str) -> dict:
    for s in config.get("sections", []):
        if s.get("id") == section_id:
            return s
    return {}


def find_component(config: dict, comp_type: str, comp_id: str) -> dict:
    for section in config.get("sections", []):
        for comp in section.get("components", []):
            if comp.get("type") == comp_type and comp.get("id") == comp_id:
                return comp
    return {}


def find_component_by_type(config: dict, comp_type: str) -> dict:
    for section in config.get("sections", []):
        for comp in section.get("components", []):
            if comp.get("type") == comp_type:
                return comp
    return {}


def find_components_by_type(config: dict, comp_type: str) -> List[dict]:
    return [
        comp
        for section in config.get("sections", [])
        for comp in section.get("components", [])
        if comp.get("type") == comp_type
    ]


# ── Path helpers ───────────────────────────────────────────────────────────────


def find_projects_base(project_root: Path, logger) -> Path:
    current = project_root
    for _ in range(8):
        candidate = current / "projects"
        if candidate.exists() and candidate.is_dir():
            return candidate
        current = current.parent

    direct = project_root.parent.parent / "projects"
    if direct.exists():
        return direct

    logger.error(f"❌ Could not find projects/ from {project_root}")
    return project_root


def get_scenario_path(projects_base: Path, settings_state: dict):
    """Returns None when no project is set — callers must guard against None."""
    segments = (settings_state or {}).get("path_segments") or []
    if not segments:
        return None
    path = projects_base
    for seg in segments:
        path = path / seg
    return path


def validate_project_structure(scenario_path: Path, config: dict) -> tuple:
    required = config.get("project_structure", {})
    req_files = required.get("required_files", [])
    req_folders = required.get(
        "required_folders", ["models/state", "models/state/resource"]
    )

    missing = []
    for f in req_files:
        if not (scenario_path / f).exists():
            missing.append(f"📄 {f}")
    for folder in req_folders:
        if not (scenario_path / folder).exists():
            missing.append(f"📁 {folder}")

    return len(missing) == 0, missing


def scan_projects(base_path_str: str, exclude: list, logger) -> list:
    base_path = Path(base_path_str)
    if not base_path.exists():
        logger.warning(f"Projects base path not found: {base_path_str}")
        return []
    return sorted(
        [
            f.name
            for f in base_path.iterdir()
            if f.is_dir() and not f.name.startswith(".") and f.name not in exclude
        ]
    )


def scan_xlsx_files(folder_path: Path, strip_extension: bool, logger) -> list:
    if not folder_path.exists():
        logger.debug(f"📂 Folder not found: {folder_path}")
        return []
    files = sorted(
        [
            f.name
            for f in folder_path.iterdir()
            if f.is_file()
            and f.suffix.lower() == ".xlsx"
            and not f.name.startswith("~$")
        ]
    )
    if not files:
        logger.debug(f"📂 No .xlsx files in: {folder_path}")
        return []
    if strip_extension:
        return [{"label": f[:-5], "value": f[:-5]} for f in files]
    return [{"label": f, "value": f} for f in files]


def scan_pkl_files(path: Path, logger=None) -> list:
    """List all .pkl files in a directory as Dropdown options (stem only)."""
    if not path.exists():
        if logger:
            logger.debug(f"scan_pkl_files: path not found — {path}")
        return []
    return [{"label": f.stem, "value": f.stem} for f in sorted(path.glob("*.pkl"))]


def get_scenarios(project: str, base_path_str: str, logger) -> list:
    scenarios_path = Path(base_path_str) / project / "scenarios"
    if not scenarios_path.exists():
        logger.warning(f"Scenarios path not found: {scenarios_path}")
        return []
    return sorted(
        [
            f.name
            for f in scenarios_path.iterdir()
            if f.is_dir() and not f.name.startswith("_") and not f.name.startswith(".")
        ]
    )


def get_subfolders(project: str, base_path_str: str, logger) -> list:
    project_path = Path(base_path_str) / project
    if not project_path.exists():
        logger.warning(f"Project path not found: {project_path}")
        return []
    return sorted(
        [
            f.name
            for f in project_path.iterdir()
            if f.is_dir() and not f.name.startswith(".") and not f.name.startswith("_")
        ]
    )


# ── DataFrame helpers ─────────────────────────────────────────────────────────


def make_df_serializable(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.copy()
    new_columns = {}
    for col in df_clean.columns:
        if isinstance(col, (pd.Timestamp, datetime)):
            new_columns[col] = col.strftime("%H:%M:%S")
        elif hasattr(col, "hour"):
            new_columns[col] = f"{col.hour:02d}:{col.minute:02d}"
        else:
            try:
                is_na = pd.isna(col)
            except (TypeError, ValueError):
                is_na = False
            new_columns[col] = "unnamed" if is_na else str(col)

    if new_columns:
        df_clean.rename(columns=new_columns, inplace=True)

    for col in df_clean.columns:
        if pd.api.types.is_datetime64_any_dtype(df_clean[col]):
            df_clean[col] = df_clean[col].dt.strftime("%Y-%m-%d %H:%M:%S")
        elif df_clean[col].dtype == "object":
            df_clean[col] = df_clean[col].apply(
                lambda x: str(x) if not pd.isna(x) else ""
            )

    return df_clean.fillna("")


def serialize_schedule(schedule_df: pd.DataFrame) -> list:
    df = schedule_df.copy()
    for col in ["start", "end"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            if hasattr(df[col].dtype, "tz") and df[col].dtype.tz is not None:
                df[col] = df[col].dt.tz_localize(None)
            df[col] = df[col].dt.strftime("%Y-%m-%d %H:%M:%S")
    if "duration" in df.columns:
        df["duration"] = pd.to_numeric(df["duration"], errors="coerce").fillna(0)
    return df.to_dict("records")


# ── UI helpers ────────────────────────────────────────────────────────────────


def create_error_alert(title: str, error_msg: str) -> dbc.Alert:
    return dbc.Alert(
        [
            html.I(className="fas fa-exclamation-triangle me-2"),
            html.Div(
                [
                    html.Strong(title),
                    html.Pre(
                        error_msg,
                        style={
                            "whiteSpace": "pre-wrap",
                            "marginTop": "10px",
                            "maxHeight": "300px",
                            "overflowY": "auto",
                            "backgroundColor": BG_PLOT,
                            "padding": "10px",
                            "borderRadius": "5px",
                            "fontSize": "12px",
                        },
                    ),
                ]
            ),
        ],
        color="danger",
    )


def process_upload(
    contents: str,
    filename: str,
    comp_config: Dict,
    project_root: Path,
    logger,
) -> tuple:
    _, content_string = contents.split(",")
    decoded = base64.b64decode(content_string)
    df = pd.read_excel(io.BytesIO(decoded), sheet_name=comp_config["sheet_name"])
    save_path = comp_config["save_path"]
    if "{filename}" in save_path:
        save_path = save_path.format(filename=filename)
    full_path = project_root / save_path
    full_path.parent.mkdir(parents=True, exist_ok=True)
    if save_path.endswith(".xlsx"):
        df.to_excel(full_path, index=False, sheet_name=comp_config["sheet_name"])
    else:
        with open(full_path, "wb") as f:
            f.write(base64.b64decode(contents.split(",")[1]))
    logger.info(f"✓ {filename} → {save_path}")
    df_clean = make_df_serializable(df)
    alert = dbc.Alert(
        [
            html.I(className="fas fa-check-circle me-2"),
            f"✓ {filename} ({len(df)} rows)",
        ],
        color="success",
    )
    return alert, df_clean.to_dict("records")
