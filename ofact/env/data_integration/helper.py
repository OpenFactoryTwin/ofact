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
"""

# This file was developed with AI assistance.

from __future__ import annotations

from pathlib import Path
import yaml

from ofact.paths import expand_root_dir_token, to_root_dir_token

from .config import DEFAULT_NAME_SPACE, SRC_COLS


def get_attr_value(object_, attr_str):
    """Return the attribute value from the object_ that can be an object or a dict"""
    if isinstance(object_, dict):
        value = object_[attr_str]
    else:
        try:
            value = getattr(object_, attr_str)
        except:
            print("Attribute value problem:", object_, attr_str)
            value = getattr(object_, attr_str)

    return value


_BLOCKS_PATH = Path(__file__).parent / "pipeline_building_blocks.yaml"

# Maps data-source stage-field names → building-block sections. Raw
# Preprocessing is absent on purpose: the step executor derives its
# preprocessor from the adapter type (no per-source building block).
_STAGE_FIELD_SECTIONS: dict[str, str] = {
    "Standardization": "standardizations",
    "Preprocessing": "preprocessings",
}


def _first_key(mapping: dict | None) -> str | None:
    return next(iter(mapping), None) if mapping else None


def load_blocks_defaults(blocks_path: Path = _BLOCKS_PATH) -> dict:
    """Return first-key defaults for the general section of a new pipeline spec.

    ``Pipeline Building Blocks Path`` is recorded with the ``${ROOT_DIR}``
    token so generated specs stay portable; legacy absolute values are
    expanded by the readers
    (:func:`ofact.env.data_integration.mapper_initialization._resolve_pipeline_building_blocks_path`).
    """
    with open(blocks_path, "r", encoding="utf-8") as f:
        blocks = yaml.safe_load(f)

    return {
        "Pipeline Building Blocks Path": to_root_dir_token(blocks_path),
        "Objects Collection": _first_key(blocks.get("objects_collections")),
        "Model Creation": _first_key(blocks.get("model_creations")),
        "State Model Update": _first_key(blocks.get("model_updates")),
        "Process Model Update": _first_key(blocks.get("process_model_updates")),
        "State Model Refinement": _first_key(blocks.get("state_model_refinement")),
        "Control Model Creation": None,
        "Control Model Update": None,
        "Validation and Verification": None,
    }


def load_stage_field_defaults(blocks_path: Path = _BLOCKS_PATH) -> dict:
    """Return first-key defaults for data_source stage fields."""
    with open(blocks_path, "r", encoding="utf-8") as f:
        blocks = yaml.safe_load(f)

    return {
        field: _first_key(blocks.get(section))
        for field, section in _STAGE_FIELD_SECTIONS.items()
    }


def new_data_source_entry(
    source_name: str,
    adapter: str | None = None,
    cols: list[str] | None = None,
) -> dict:
    """Return a new data-source row pre-filled with building-block defaults."""
    entry = {c: None for c in (cols if cols is not None else SRC_COLS)}
    entry["source"] = source_name
    if adapter:
        entry["Adapter"] = adapter
    if "name space" in entry:
        entry["name space"] = DEFAULT_NAME_SPACE

    blocks_path = expand_root_dir_token(
        load_blocks_defaults()["Pipeline Building Blocks Path"]
    )
    with open(blocks_path, "r", encoding="utf-8") as f:
        blocks = yaml.safe_load(f)

    for field, section in _STAGE_FIELD_SECTIONS.items():
        if field in entry:
            entry[field] = _first_key(blocks.get(section))

    return entry
