# config.py
"""
#############################################################
This program and the accompanying materials are made available under the
terms of the Apache License, Version 2.0 which is available at
https://www.apache.org/licenses/LICENSE-2.0.

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
License for the specific language governing permissions and limitations
under the License.

SPDX-License-Identifier: Apache-2.0
#############################################################

All DSM editor constants – single source of truth.
"""

# config.py
from __future__ import annotations
from enum import Enum
from pathlib import Path
from ofact.env.data_integration.pipeline_type import PipelineType

import yaml

from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    get_standard_classes,
    get_all_standard_attributes,
    get_handling_options,
)

# ── Runtime config file (no default – set per project) ────────────────────────
PIPELINE_CONFIG_PATH = ""

# ── pipeline_building_blocks.yml – all editor structural constants ─────────────────────
_YAML_PATH = Path(__file__).resolve().parent / "pipeline_building_blocks.yaml"
with open(_YAML_PATH, "r", encoding="utf-8") as _f:
    META_PIPELINE_CONFIG: dict = yaml.safe_load(_f)

ADAPTER_TYPES: list[str] = list(META_PIPELINE_CONFIG["adapters"].keys())

# ── Structural constants (all sourced from pipeline_layout.yml) ───────────────
_src_cols_raw = META_PIPELINE_CONFIG["src_cols"]


def _flatten_src_cols(raw) -> list[str]:
    """Flatten grouped src_cols dict → flat list (backward compat)."""
    if isinstance(raw, list):
        return raw  # old YAML-Style
    result = []
    for fields in raw.values():
        if isinstance(fields, list):
            result.extend(fields)
    return result


def _flatten_columns_group_map(raw: dict) -> dict[str, str]:
    """Flatten nested columns_group_map → flat {col: group_label}."""
    if not raw:
        return {}
    # Already flat (old style): values are strings, not dicts
    first_val = next(iter(raw.values()))
    if not isinstance(first_val, dict):
        return raw
    result = {}
    for group_values in raw.values():
        result.update(group_values)
    return result


# YAML now only supplies display labels for the editor
PIPELINE_TYPE_LABELS: dict[str, str] = META_PIPELINE_CONFIG["pipeline_types"]
BOOL_COLS: list[str] = META_PIPELINE_CONFIG["bool_cols"]
# Für yaml_io, mapper_initialization etc.
SRC_COLS: list[str] = _flatten_src_cols(_src_cols_raw)
SRC_COL_GROUPS: dict = _src_cols_raw
# Fallback for the data-source "name space" field: applied at read time
# (mapper_initialization) and pre-filled on new rows (helper)
DEFAULT_NAME_SPACE: str = "static_model"
GENERAL_COLS: list[str] = META_PIPELINE_CONFIG["general_cols"]
COLUMNS_GROUP_MAP: dict[str, str] = _flatten_columns_group_map(
    META_PIPELINE_CONFIG["columns_group_map"]
)

# ── EventLog enums (Python API – cannot be YAML) ──────────────────────────────
EVENT_LOG_CLASSES: list[str] = get_standard_classes()
EVENT_LOG_ATTRIBUTES: list[str] = get_all_standard_attributes()
EVENT_LOG_HANDLING: list[str] = get_handling_options()

COL_DROPDOWN_COLS: dict[str, list[str]] = {
    "class": EVENT_LOG_CLASSES,
    "attribute": EVENT_LOG_ATTRIBUTES,
    "handling": EVENT_LOG_HANDLING,
}
