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

Reads a data-source model file (.xlsx or .yaml) and builds all objects
required to run a data-integration or model-generation pipeline:

  - Per-source settings: adapter, standardization, preprocessing,
    column/data-entry mappings, and storage paths.
  - Pipeline-level settings: object-collection, state-model creation /
    update / refinement, and process-model update classes (resolved from
    a "pipeline building blocks" YAML).
  - Aggregation-combination index: maps pairs of sources to the shared
    identification classes that connect them.

Entry point: get_data_transformation_model()
"""

# This file was developed with AI assistance.

# ── Standard library ──────────────────────────────────────────────────────────
import ast
import importlib
import logging
import os
from dataclasses import fields
from pathlib import Path
from typing import Any

# ── Third-party ───────────────────────────────────────────────────────────────
import pandas as pd
import yaml

# ── Project ───────────────────────────────────────────────────────────────────
from ofact.paths import expand_root_dir_token
from ofact.env.data_integration.config import DEFAULT_NAME_SPACE, PipelineType
from ofact.env.data_integration.preprocessing.classification.subtype_review import (
    SUBTYPE_CLASSIFICATION_PARAMETERS,
)
from ofact.env.data_integration.preprocessing.data_entry_mapping import (
    DataEntryMapping,
)
from ofact.env.data_integration.preprocessing.filter import Filter, FilterOptions
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogOrderAttributes,
    EventLogResourceAttributes,
    EventLogSpecialHandling,
    EventLogStandardAttributes,
    EventLogStandardClasses,
    EventLogStandardHandling,
)

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

PIPELINE_TYPE_COLUMN: dict[PipelineType, str] = {
    PipelineType.MODEL_GENERATION: "MG",
    PipelineType.DATA_INTEGRATION: "DI",
}

_EMPTY_STRINGS = {"", "None", "nan", "NaN", "~"}

_COLUMN_MAPPING_FIELDS = [
    "external",
    "MG",
    "DI",
    "identification",
    "reference identification",
    "class",
    "attribute",
    "handling",
    "depends on",
    "value",
    "combination_part",
    "mandatory",
    "action",
    "separator",
    "operation id",
    "old value",
    "replacing value",
    "delete",
    "sort by",
    "time filter",
    "filter operation",
    "filter by",
    "special_handling",
]

# ── Value helpers ─────────────────────────────────────────────────────────────


def _is_set(value: Any) -> bool:
    """Return True only if *value* is a real, non-empty value."""
    if value is None:
        return False
    if isinstance(value, float) and value != value:  # NaN
        return False
    if isinstance(value, str) and value.strip() in _EMPTY_STRINGS:
        return False
    return True


def _get_entry(value: Any) -> Any:
    """Return *value* if it is set, otherwise None."""
    return value if _is_set(value) else None


def _safe_literal(value: Any, *, field: str, default: Any = None) -> Any:
    """
    Safely parse a cell value expected to hold a Python literal
    (bool, int, list, tuple, …).

    Already-parsed non-string values are returned as-is.
    Returns *default* on any parse error instead of executing arbitrary code.
    """
    if value is None:
        return default
    if not isinstance(value, str):
        return value
    stripped_value = value.strip()
    if stripped_value in _EMPTY_STRINGS:
        return default
    try:
        return ast.literal_eval(stripped_value)
    except (ValueError, SyntaxError) as parse_error:
        logger.warning("Could not parse %s value %r: %s", field, value, parse_error)
        return default


# ── YAML / class loading ──────────────────────────────────────────────────────


def _load_yaml(file_path: Path | str) -> dict:
    with open(file_path) as yaml_file:
        return yaml.safe_load(yaml_file)


def _classes_from_config_section(yaml_config: dict, section_name: str) -> dict:
    return {
        key: load_class(class_path)
        for key, class_path in yaml_config[section_name].items()
    }


def load_class(dotted_class_path: str):
    """Dynamically import and return a class given its dotted path string."""
    module_path, class_name = dotted_class_path.rsplit(".", 1)
    return getattr(importlib.import_module(module_path), class_name)


def get_source_specific_object_dicts(pipeline_building_blocks_path):
    yaml_config = _load_yaml(pipeline_building_blocks_path)
    return (
        _classes_from_config_section(yaml_config, "adapters"),
        _classes_from_config_section(yaml_config, "standardizations"),
        _classes_from_config_section(yaml_config, "preprocessings"),
    )


def get_general_object_dicts(pipeline_building_blocks_path):
    yaml_config = _load_yaml(pipeline_building_blocks_path)
    return (
        _classes_from_config_section(yaml_config, "objects_collections"),
        _classes_from_config_section(yaml_config, "model_creations"),
        _classes_from_config_section(yaml_config, "model_updates"),
        _classes_from_config_section(yaml_config, "process_model_updates"),
        _classes_from_config_section(yaml_config, "state_model_refinement"),
    )


# ── Column-level field parsers ────────────────────────────────────────────────


def _parse_state_model_class(column: pd.Series) -> str | None:
    if not _is_set(column["class"]):
        return None
    return EventLogStandardClasses.from_string(column["class"]).string


def _parse_state_model_attribute(column: pd.Series) -> str | None:
    if not _is_set(column["attribute"]):
        return None
    attribute_string = column["attribute"]
    for attribute_enum_class in (EventLogStandardAttributes, EventLogOrderAttributes):
        try:
            return attribute_enum_class.from_string(attribute_string).string
        except KeyError:
            continue
    return EventLogResourceAttributes.from_string(attribute_string).string


def _parse_handling(column: pd.Series) -> str | None:
    if not _is_set(column["handling"]):
        return None
    return EventLogStandardHandling.from_string(column["handling"]).string


def _parse_mandatory(column: pd.Series, pipeline_type: PipelineType) -> bool | None:
    if not _is_set(column["mandatory"]):
        return None
    scope_prefix = column["mandatory"][:2]
    mandatory_value = _safe_literal(
        column["mandatory"][2:], field="mandatory", default=False
    )
    scope_is_active = {
        "MG": pipeline_type == PipelineType.MODEL_GENERATION,
        "DI": pipeline_type == PipelineType.DATA_INTEGRATION,
        "MD": True,
    }
    return mandatory_value if scope_is_active.get(scope_prefix, False) else None


def _parse_combination_part(column: pd.Series) -> tuple | None:
    if not _is_set(column["combination_part"]):
        return None
    sequence_number, requirement = column["combination_part"].split(";")
    return (int(sequence_number), requirement == "required")


def _parse_filter(column: pd.Series) -> Filter | None:
    if not _is_set(column["filter operation"]):
        return None
    return Filter(
        settings={
            frozenset({column["external"]}): (
                FilterOptions.from_string(column["filter operation"]),
                _safe_literal(column["filter by"], field="filter by", default=[]),
            )
        }
    )


def _embedding_parameter_names() -> set[str]:
    """Return the valid GROUP_VALUES_EMBEDDING parameter names (lazy import).

    The config dataclass lives in the value-grouping module; the import is
    deferred to validation time so mapper parsing does not require the
    ``[embeddings]``-adjacent extras at import time.
    """
    from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
        EmbeddingValueGroupingConfig,
    )

    return {field.name for field in fields(EmbeddingValueGroupingConfig)}


def _lexical_parameter_names() -> set[str]:
    """Return the valid GROUP_VALUES parameter names (lazy import).

    The parameterized GROUP_VALUES form carries ``ValueGroupingConfig``
    fields (``similarity_threshold``, ``custom_overrides``, ...); the review
    UI writes difflib runs and frozen taxonomy/LLM results in this form.
    """
    from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
        ValueGroupingConfig,
    )

    return {field.name for field in fields(ValueGroupingConfig)}


def _extraction_parameter_names() -> set[str]:
    """Return the valid EXTRACT_VALUE parameter names (lazy import).

    Mirrors :func:`_embedding_parameter_names`: the ``ValueExtractionConfig``
    dataclass lives in the value-extraction module; the import stays
    deferred so mapper parsing keeps no heavy module at import time.
    """
    from ofact.env.data_integration.preprocessing.preprocessing.value_extraction import (
        ValueExtractionConfig,
    )

    return {field.name for field in fields(ValueExtractionConfig)}


def _validated_special_handling_entry(entry: Any) -> Any:
    """Validate one parsed ``special_handling`` entry, return it unchanged.

    Bare string tokens stay permissive (legacy form). Single-key dict entries
    (the parameterized token form, ADR 0014) are validated strictly: the token
    must be known and must accept parameters, the parameter body must be a
    mapping and all parameter keys must match the token's config dataclass
    fields (``EmbeddingValueGroupingConfig`` for GROUP_VALUES_EMBEDDING,
    ``ValueGroupingConfig`` for GROUP_VALUES, ``ValueExtractionConfig`` for
    EXTRACT_VALUE — the vocabularies live next to their rule core). Token names are compared
    via the ``EventLogSpecialHandling`` registry (the yaml
    ``special_handling_options`` registry mirrors those member names), so
    validation compares token names only and the registry stays unchanged.
    """
    if isinstance(entry, str):
        return entry

    if not isinstance(entry, dict) or len(entry) != 1:
        raise ValueError(
            f"Invalid special_handling entry {entry!r}: expected a bare token string "
            f"or a single-key 'token name → parameters' mapping."
        )

    token, parameters = next(iter(entry.items()))
    valid_tokens = {member.string for member in EventLogSpecialHandling}
    if token not in valid_tokens:
        raise ValueError(
            f"Unknown special_handling token {token!r} in {entry!r}; "
            f"valid tokens: {sorted(valid_tokens)}"
        )
    if token == EventLogSpecialHandling.GROUP_VALUES_EMBEDDING.string:
        valid_parameters = _embedding_parameter_names()
    elif token == EventLogSpecialHandling.GROUP_VALUES.string:
        valid_parameters = _lexical_parameter_names()
    elif token == EventLogSpecialHandling.CLASSIFY_SUBTYPE.string:
        # the subtype review switch (ADR 0041); an empty body behaves like
        # the bare token, so only the key vocabulary is checked
        valid_parameters = set(SUBTYPE_CLASSIFICATION_PARAMETERS)
    elif token == EventLogSpecialHandling.EXTRACT_VALUE.string:
        if not isinstance(parameters, dict) or not parameters:
            raise ValueError(
                f"Parameters of token {token!r} must be a non-empty mapping "
                f"(EXTRACT_VALUE is parameterized-only, pattern is required); "
                f"Entry: {entry!r}"
            )
        valid_parameters = _extraction_parameter_names()
    else:
        raise ValueError(
            f"Special handling token {token!r} takes no parameters; "
            f"use the bare string form instead. Entry: {entry!r}"
        )

    if not isinstance(parameters, dict):
        raise ValueError(
            f"Parameters of token {token!r} must be a mapping, got {type(parameters)}; "
            f"for grouping without parameters use the bare token string."
        )

    unknown = sorted(set(parameters) - valid_parameters)
    if unknown:
        raise ValueError(
            f"Unknown {token} parameters: {unknown}; "
            f"valid parameters: {sorted(valid_parameters)}"
        )
    return entry


def _parse_special_handling(column: pd.Series) -> list:
    if not _is_set(column["special_handling"]):
        return []
    parsed = _safe_literal(
        column["special_handling"], field="special_handling", default=[]
    )
    if not isinstance(parsed, list):
        return parsed
    return [_validated_special_handling_entry(entry) for entry in parsed]


# ── Source / pipeline builders ────────────────────────────────────────────────


def _get_data_entry_mappings(
    data_source_entry: dict,
    column_mappings_df: pd.DataFrame,
    pipeline_type: PipelineType,
) -> list[DataEntryMapping]:
    """Build a DataEntryMapping for every relevant column row."""
    pipeline_type_column_name = PIPELINE_TYPE_COLUMN[pipeline_type]

    for column_name in _COLUMN_MAPPING_FIELDS:
        if column_name not in column_mappings_df.columns:
            column_mappings_df[column_name] = None

    source_row_filter = (
        column_mappings_df["source"] == data_source_entry["source"]
    ) & column_mappings_df[pipeline_type_column_name].notna()
    relevant_columns_df = column_mappings_df.loc[
        source_row_filter, _COLUMN_MAPPING_FIELDS
    ]

    return [
        DataEntryMapping(
            external_name=_get_entry(column["external"]),
            identification=_get_entry(column["identification"]),
            reference_identification=_get_entry(column["reference identification"]),
            state_model_class=_parse_state_model_class(column),
            state_model_attribute=_parse_state_model_attribute(column),
            handling=_parse_handling(column),
            mandatory=_parse_mandatory(column, pipeline_type),
            combination_part=_parse_combination_part(column),
            time_filter=_get_entry(column["time filter"]),
            filter=_parse_filter(column),
            value=_get_entry(column["value"]),
            replacing=(
                _get_entry(column["old value"]),
                _get_entry(column["replacing value"]),
            ),
            special_handling=_parse_special_handling(column),
            required_for_model_generation=column["MG"],
            required_for_data_integration=column["DI"],
        )
        for _, column in relevant_columns_df.iterrows()
    ]


def _get_source_settings(
    data_source_entry: dict,
    project_path,
    column_mappings_df: pd.DataFrame,
    pipeline_type: PipelineType,
    pipeline_building_blocks_path="pipeline_building_blocks.yaml",
) -> dict:
    adapter_dict, standardization_dict, preprocessings_dict = (
        get_source_specific_object_dicts(pipeline_building_blocks_path)
    )

    if data_source_entry["source"][0] == "*":
        data_source_entry["source"] = data_source_entry["mapping"][1:]
        is_general_source = False
    else:
        is_general_source = True

    if not _is_set(data_source_entry.get("path")):
        return {}

    is_sql_source = data_source_entry["Adapter"] == "MSSQL"
    external_source_path = (
        data_source_entry["path"]
        if is_sql_source
        else os.path.join(project_path, os.path.normpath(data_source_entry["path"]))
    )

    sheet_name = data_source_entry.get("sheet_name")
    skiprows = data_source_entry.get("skiprows")
    adapter_settings = {"sheet_name": sheet_name}
    if _is_set(skiprows):
        adapter_settings["skiprows"] = int(skiprows)

    data_entry_mappings = (
        _get_data_entry_mappings(data_source_entry, column_mappings_df, pipeline_type)
        if not column_mappings_df.empty
        else []
    )

    adapter = adapter_dict[data_source_entry["Adapter"]](
        external_source_path=external_source_path,
        data_entry_mappings=data_entry_mappings,
        settings=adapter_settings,
    )

    return {
        "name": data_source_entry["source"],
        "name_space": _get_entry(data_source_entry.get("name space"))
        or DEFAULT_NAME_SPACE,
        "sequence": data_source_entry["sequence"],
        "adapter": adapter,
        "standardization_class": standardization_dict["EventLogStandardization"],
        "preprocessing_class": preprocessings_dict["Preprocessing"],
        "data_entry_mappings": data_entry_mappings,
        "standardized data path": data_source_entry.get("standardized data path"),
        "general": is_general_source,
    }


def _pipeline_settings(pipeline_building_blocks_path, general_df: pd.DataFrame) -> dict:
    (
        objects_collection_dict,
        model_creation_dict,
        model_updates_dict,
        process_model_updates_dict,
        state_model_refinement_dict,
    ) = get_general_object_dicts(pipeline_building_blocks_path)

    first_general_row = general_df.iloc[0]
    pipeline_settings_dict = {
        "Objects Collection": objects_collection_dict[
            first_general_row["Objects Collection"]
        ],
        "State Model Creation": model_creation_dict[
            first_general_row["Model Creation"]
        ],
        "State Model Update": model_updates_dict[
            first_general_row["State Model Update"]
        ],
        "Process Model Update": process_model_updates_dict[
            first_general_row["Process Model Update"]
        ],
        "State Model Refinement": state_model_refinement_dict[
            first_general_row["State Model Refinement"]
        ],
    }
    for setting_key in (
        "process_time_distribution_type",
        "process_time_outlier_handling",
        "process_time_dominance_band",
        "process_time_dominance_share",
    ):
        pipeline_settings_dict[setting_key] = (
            _get_entry(first_general_row[setting_key])
            if setting_key in general_df.columns
            else None
        )
    return pipeline_settings_dict


def _get_storage_settings(data_source_entry: dict, project_path) -> dict:
    if data_source_entry["source"][0] == "*":
        data_source_entry["source"] = data_source_entry["mapping"][1:]

    storage_path = None
    if "standardized data path" in data_source_entry:
        try:
            normalized_storage_path = os.path.normpath(
                data_source_entry["standardized data path"]
            )
            storage_path = os.path.join(project_path, normalized_storage_path)
        except TypeError:
            pass  # leave as None

    return {data_source_entry["source"]: storage_path}


def _identification_classes_for_source(source_df: pd.DataFrame) -> set:
    """Return the set of class values where attribute equals 'identification'."""
    identification_row_filter = (
        source_df["attribute"] == "identification"
    ) & source_df["class"].notna()
    return set(source_df.loc[identification_row_filter, "class"])


def _get_aggregation_combinations_with_connection(
    column_mappings_df: pd.DataFrame,
    aggregation_df: pd.DataFrame,
) -> dict:
    if aggregation_df is None or aggregation_df.empty:
        return {}

    source_pairs = list(zip(aggregation_df["first"], aggregation_df["second"]))
    sources_grouped_by_mapping = column_mappings_df.groupby("mapping")

    return {
        (first_source, second_source): list(
            _identification_classes_for_source(
                sources_grouped_by_mapping.get_group(first_source)
            )
            & _identification_classes_for_source(
                sources_grouped_by_mapping.get_group(second_source)
            )
        )
        for first_source, second_source in source_pairs
    }


def _resolve_pipeline_building_blocks_path(
    general_df: pd.DataFrame, project_path
) -> Path:
    """Resolve the pipeline building blocks YAML path from the config.

    A ``${ROOT_DIR}`` token expands against the repo root
    (:func:`ofact.paths.expand_root_dir_token`) before the usual absolute /
    project-relative fallback chain runs.
    """
    raw_pipeline_building_blocks_path = general_df.iloc[0].get(
        "Pipeline Building Blocks Path"
    )
    if not _is_set(raw_pipeline_building_blocks_path):
        return Path(__file__).resolve().parent / "pipeline_building_blocks.yaml"
    pipeline_building_blocks_path = expand_root_dir_token(
        raw_pipeline_building_blocks_path
    )
    if pipeline_building_blocks_path.is_absolute():
        return pipeline_building_blocks_path
    return Path(str(project_path)) / pipeline_building_blocks_path


def _read_data_source_model(
    data_source_model_path: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load (general, data_sources, columns) DataFrames from .xlsx or .yaml."""
    file_extension = Path(data_source_model_path).suffix.lower()

    if file_extension == ".xlsx":
        return (
            pd.read_excel(data_source_model_path, sheet_name="general"),
            pd.read_excel(data_source_model_path, sheet_name="data sources"),
            pd.read_excel(data_source_model_path, sheet_name="columns", skiprows=1),
        )
    if file_extension in (".yaml", ".yml"):
        yaml_data = _load_yaml(data_source_model_path)
        return (
            pd.DataFrame([yaml_data["general"]]),
            pd.DataFrame(yaml_data["data_sources"]),
            pd.DataFrame(yaml_data["columns"]),
        )
    raise ValueError(f"Unsupported file type: {data_source_model_path}")


# ── Public API ────────────────────────────────────────────────────────────────


def get_data_transformation_model(
    data_source_model_path: str,
    project_path,
    pipeline_type: PipelineType,
):
    """Load and return all data-transformation model components."""
    general_df, adapter_allocation_df, column_mappings_df = _read_data_source_model(
        data_source_model_path
    )
    aggregation_df = pd.DataFrame()
    pipeline_building_blocks_path = _resolve_pipeline_building_blocks_path(
        general_df, project_path
    )

    all_source_settings = [
        _get_source_settings(
            data_source_entry=row,
            project_path=project_path,
            column_mappings_df=column_mappings_df,
            pipeline_type=pipeline_type,
            pipeline_building_blocks_path=pipeline_building_blocks_path,
        )
        for _, row in adapter_allocation_df.iterrows()
    ]
    sources = [
        source_settings for source_settings in all_source_settings if source_settings
    ]

    state_model_adaption_objects = _pipeline_settings(
        pipeline_building_blocks_path, general_df
    )

    storage_path_by_source = {}
    for _, row in adapter_allocation_df.iterrows():
        storage_path_by_source |= _get_storage_settings(
            data_source_entry=row, project_path=project_path
        )

    aggregation_combinations_with_connection = (
        _get_aggregation_combinations_with_connection(
            column_mappings_df, aggregation_df
        )
    )

    return (
        sources,
        state_model_adaption_objects,
        storage_path_by_source,
        aggregation_combinations_with_connection,
    )
