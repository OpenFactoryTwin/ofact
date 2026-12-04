# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

from __future__ import annotations

from enum import Enum
from typing import Optional, TYPE_CHECKING

import pandas as pd

from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogSpecialHandling,
    EventLogStandardClasses,
)

if TYPE_CHECKING:
    from ofact.env.data_integration.preprocessing.filter import Filter


class EntryType(Enum):
    """
    Toggle: toggle mean that the column header is set to the entries unequal nan values.
    """

    TOGGLE = "Toggle"

    @classmethod
    def from_string(cls, string: str):
        return EntryType[string]


def _classified_resource(special_handling: Optional[list]) -> tuple[str, list]:
    """Class and special handling of a column mapped to the generic Resource.

    The generic Resource is no State Model class: such a column belongs to the
    resource family with the default StationaryResource, and its subtype is
    always classified (CLASSIFY_SUBTYPE added when missing), so mobile
    resources become NonStationaryResource.

    Args:
        special_handling: The column's special handling tokens.

    Returns:
        ``(StationaryResource class string, tokens incl. CLASSIFY_SUBTYPE)``.
    """
    tokens = list(special_handling or [])
    token = EventLogSpecialHandling.CLASSIFY_SUBTYPE.string
    if not any(split_special_handling_entry(entry)[0] == token for entry in tokens):
        tokens.append(token)
    return EventLogStandardClasses.STATIONARY_RESOURCE.string, tokens


def split_special_handling_entry(
    entry: object,
) -> tuple[Optional[str], Optional[object]]:
    """Split one ``special_handling`` entry into its token name and parameters.

    The parameterized token form (ADR 0014) allows a single-key mapping
    ``{token: parameters}`` as a list entry alongside the classic bare string
    token, so consumers can compare token names for both forms uniformly.

    Args:
        entry: One ``special_handling`` list element (str or mapping).

    Returns:
        ``(entry, None)`` for a bare string entry; ``(token_name, parameters)``
        for a single-key mapping (parameters NOT coerced, may be any value);
        ``(None, None)`` for anything else (multi-key mapping, other types).

    Example:
        >>> split_special_handling_entry("ffill")
        ('ffill', None)
        >>> split_special_handling_entry({"ffill": None})
        ('ffill', None)
    """
    if isinstance(entry, str):
        return entry, None
    if isinstance(entry, dict) and len(entry) == 1:
        token_name, parameters = next(iter(entry.items()))
        return str(token_name), parameters
    return None, None


class DataEntryMapping:
    """next_id (int): Class-level counter for generating unique identification numbers."""

    next_id: int = int(0)

    @staticmethod
    def get_next_id() -> int:
        """Get the next available unique identifier.

        Returns:
            int: The next sequential ID number.
        """
        return DataEntryMapping.next_id

    def __init__(
        self,
        external_name: str,
        identification: Optional[int] = None,
        reference_identification: Optional[int] = None,
        correlated_entry_ids: Optional[list[int]] = None,
        state_model_class: Optional[str] = None,
        state_model_attribute: Optional[str] = None,
        handling: Optional[str] = None,
        mandatory: bool = False,
        combination_part: Optional[tuple[int, bool]] = None,
        splitting_element: Optional[tuple[str, int]] = None,
        replacing: tuple = None,
        time_filter: Optional[str] = None,
        filter: Optional[Filter] = None,
        value: Optional[object] = None,
        special_handling: Optional[list] = None,
        required_for_model_generation: bool = False,
        required_for_data_integration: bool = False,
    ):
        """
        A class that manages mappings between external data entries and internal state model objects.
        Each column of data point name should have at least one mapping if the content is required.
        since only one to one mappings are allowed, it is also normal that one column has more than one mapping.

        Parameters
        ----------
        identification (int): Unique identifier for this mapping instance.
        external_name (str): Name or identifier used in the external data source.
        reference_id (int): Optional reference ID for linking to other objects.
        correlated_entry_ids: ToDo: required?
        state_model_class: Class of state model object this maps to.
        state_model_attribute: Attribute of state model object this maps to (reference identification).
        handling: e.g. number of a part or resource
        mandatory (bool): Flag indicating if the entry is mandatory. If not, the whole entry is skipped/ deleted.
        combination_part (Optional[int]): ID for combining related parts if applicable.
        example given, combination_part 1 comes after 0 ''.join(1,2,3)
        splitting_element (Optional[tuple[str, int]]): Tuple containing splitting information (attribute name, value)
        if needed.
        replacing: used to replace values (especially None values)
        filter (Optional[Filter]): Optional filter to apply to the data entry.
        entry_type (EntryType): Type of entry
        value: static refinement (not coming from the event logs)
        if value == "INDIVIDUAL_VALUE" for each row another value is used
        required_for_model_generation: states if the column is required for model generation
        required_for_data_integration: states if the column is required for data integration
        """
        if identification is None:
            self.identification: int = self.get_next_id()
            DataEntryMapping.next_id += 1
        else:
            self.identification: int = identification

        self.external_name: str = external_name
        if reference_identification is not None:
            reference_identification = int(reference_identification)
        self.reference_identification: Optional[int] = reference_identification
        if correlated_entry_ids is None:  # used???
            correlated_entry_ids = []
        self.correlated_entry_ids: list[int] = correlated_entry_ids

        if state_model_class == EventLogStandardClasses.RESOURCE.string:
            # the generic Resource never enters the State Model: it is
            # classified into StationaryResource / NonStationaryResource
            # (user, 2026-12-02); StationaryResource is the family default
            state_model_class, special_handling = _classified_resource(special_handling)
        self.state_model_class: str = state_model_class
        self.state_model_attribute: str = state_model_attribute
        self.handling = handling

        self.combination_part: tuple[int, bool] = combination_part
        self.splitting_element = splitting_element

        self.mandatory: bool = (
            mandatory  # ToDo: either or relationships should be handleable
        )

        self.time_filter = time_filter

        if filter is not None:
            filter.add_entry_mapping(self)
        self.filter: Optional[Filter] = filter

        self.value = value
        self.replacing = replacing

        self.special_handling = special_handling

        self.required_for_model_generation = required_for_model_generation
        self.required_for_data_integration = required_for_data_integration

    def get_new_column_name(self):
        new_column_name = self.get_state_model_class_attribute()
        if self.handling is not None:
            if new_column_name != "":
                new_column_name += "_"
            new_column_name += self.handling
        if new_column_name != "":
            new_column_name += "_"
        new_column_name += str(int(self.identification))
        return new_column_name

    def get_state_model_class_attribute(self):
        new_column_name = ""
        if self.state_model_class is not None:
            new_column_name += self.state_model_class
        if self.state_model_attribute is not None:
            if new_column_name != "":
                new_column_name += "_"
            new_column_name += self.state_model_attribute

        return new_column_name

    def get_state_model_class(self):
        return self.state_model_class

    def get_extern_name(self):
        return self.external_name

    def get_value(self):
        return self.value

    def filter_required(self):
        if self.filter is None:
            return False
        return True

    def execute_filter(self, event_log: pd.DataFrame()):
        event_log = self.filter.filter(event_log)
        return event_log

    def handle_entry_type(self, event_log: pd.DataFrame()):
        merge = False
        if self.handling is None:
            return event_log, merge

        if self.handling == EntryType.TOGGLE.value:
            col_name = self.get_new_column_name()
            event_log[col_name] = event_log[col_name].astype("object")
            filter_condition = event_log[col_name] == event_log[col_name]
            event_log.loc[filter_condition, col_name] = self.external_name
            merge = True

        return event_log, merge

    def required(self, mode):
        if mode == PipelineType.MODEL_GENERATION:
            return self.required_for_model_generation
        elif mode == PipelineType.DATA_INTEGRATION:
            return self.required_for_data_integration
        else:
            return None

    def is_classified_subtype(self) -> bool:
        """True if this column's subtype value is refined by post-aggregation
        classification (special_handling contains the bare or parameterized
        CLASSIFY_SUBTYPE token)."""
        for entry in self.special_handling or []:
            entry_token, _ = split_special_handling_entry(entry)
            if entry_token == EventLogSpecialHandling.CLASSIFY_SUBTYPE.string:
                return True
        return False

    def get_subtype_classification_parameters(self) -> dict:
        """Return the parameters of the CLASSIFY_SUBTYPE token (ADR 0041).

        The token can be parameterized: e.g. ``interactive`` (pause the
        pipeline for the subtype review). The review UI writes the parameters
        in this form.

        Returns:
            Parameter mapping of the parameterized token entry; ``{}`` for the
            bare token, a non-dict parameter value or when no token is present.
        """
        for entry in self.special_handling or []:
            entry_token, parameters = split_special_handling_entry(entry)
            if entry_token == EventLogSpecialHandling.CLASSIFY_SUBTYPE.string:
                return parameters if isinstance(parameters, dict) else {}
        return {}

    def is_value_grouping(self) -> bool:
        """True if this column's values are grouped to a canonical representative
        via lexical difflib similarity during preprocessing
        (special_handling contains GROUP_VALUES, bare or parameterized)."""
        token = EventLogSpecialHandling.GROUP_VALUES.string
        for entry in self.special_handling or []:
            entry_token, _ = split_special_handling_entry(entry)
            if entry_token == token:
                return True
        return False

    def is_value_grouping_embedding(self) -> bool:
        """True if this column's values are grouped to a canonical representative
        via embedding similarity during preprocessing
        (special_handling contains GROUP_VALUES_EMBEDDING, bare or parameterized)."""
        token = EventLogSpecialHandling.GROUP_VALUES_EMBEDDING.string
        for entry in self.special_handling or []:
            entry_token, _ = split_special_handling_entry(entry)
            if entry_token == token:
                return True
        return False

    def get_value_grouping_parameters(self, token: Optional[str] = None) -> dict:
        """Return the parameters of this column's value-grouping token.

        Both grouping tokens can be parameterized (ADR 0014): the keys are the
        fields of ``EmbeddingValueGroupingConfig`` (GROUP_VALUES_EMBEDDING) or
        ``ValueGroupingConfig`` (GROUP_VALUES), e.g. ``similarity_threshold``
        or ``custom_overrides`` — the review UI writes them in this form.

        Args:
            token: Grouping token to read (``"GROUP_VALUES"`` or
                ``"GROUP_VALUES_EMBEDDING"``). ``None`` reads the token the
                pipeline applies: GROUP_VALUES_EMBEDDING wins over
                GROUP_VALUES, like the token detection.

        Returns:
            dict: Parameter mapping of the parameterized token entry; ``{}`` for
            the bare token or when no grouping token is present. A non-dict
            parameter value (e.g. ``None``) is also returned as ``{}``.
        """
        tokens = (
            [token]
            if token is not None
            else [
                EventLogSpecialHandling.GROUP_VALUES_EMBEDDING.string,
                EventLogSpecialHandling.GROUP_VALUES.string,
            ]
        )
        for wanted in tokens:
            for entry in self.special_handling or []:
                entry_token, parameters = split_special_handling_entry(entry)
                if entry_token == wanted:
                    return parameters if isinstance(parameters, dict) else {}
        return {}

    def is_value_extraction(self) -> bool:
        """True if a feature is extracted from this column's free text during
        preprocessing (special_handling contains EXTRACT_VALUE)."""
        token = EventLogSpecialHandling.EXTRACT_VALUE.string
        for entry in self.special_handling or []:
            entry_token, _ = split_special_handling_entry(entry)
            if entry_token == token:
                return True
        return False

    def get_value_extraction_parameters(self) -> dict:
        """Return the extraction parameters of this column's EXTRACT_VALUE token.

        Returns:
            dict: Parameter mapping of the token entry (``pattern``, ``type``,
            ``occurrence``, ``unit``, ``default``, ...); ``{}`` for the bare
            token, a non-dict parameter value or when no token is present.
            The pipeline rejects an extraction without ``pattern``.
        """
        token = EventLogSpecialHandling.EXTRACT_VALUE.string
        for entry in self.special_handling or []:
            entry_token, parameters = split_special_handling_entry(entry)
            if entry_token == token:
                return parameters if isinstance(parameters, dict) else {}
        return {}
        return {}
