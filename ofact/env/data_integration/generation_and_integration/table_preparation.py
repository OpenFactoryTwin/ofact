# This file was developed with AI assistance.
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

Table-level preparation (pure pandas, executed once):
Resolves and caches every column-name lookup, detects the time expression, converts all time/date columns to datetime,
and pre-aggregates the event log into the artifacts the object level consumes: one row per order (_orders),
one row per physical entity id (resource / part entity frames), and time-sorted execution groups plus
the global event trace. All dataframe work lives here so the later phases stay pandas-free.
"""

# This file was developed with AI assistance.

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Optional

import pandas as pd

from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogEntityAttributes,
    EventLogGeneralAttributes,
    EventLogProcessExecutionAttributes,
    EventLogOrderAttributes,
    EventLogStandardClasses,
    EventLogStandardHandling,
    EventLogResourceAttributes,
    resolve_event_type,
)
from ofact.env.data_integration.preprocessing.classification.subtype_classification import (
    SubtypeClassification,
)  # ToDo: maybe shifting
from ofact.env.data_integration.preprocessing.classification.subtype_review import (
    family_overrides,
    load_subtype_overrides,
)
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes

from .collection_context import CollectionContext, TimeExpression, ExecutionView
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ofact.env.data_integration.preprocessing.data_entry_mapping import (
        DataEntryMapping,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Module-level column helpers
# ─────────────────────────────────────────────────────────────────────────────


def _nan_to_none(attribute_values):
    """Replace NaN / NaT domain-specific attribute cells with ``None``.

    Empty cells of the event log read as NaN / NaT. Such a value must not
    enter the StateModel: the string serialization of attribute dicts
    renders a NaN as the bare name ``nan``, which the deserializer cannot
    parse back (``ast.literal_eval``).

    Args:
        attribute_values: ``{id: {name: value}}`` (index form) or
            ``[{name: value}, ...]`` (records form).

    Returns:
        The same shape with every NaN / NaT value replaced by ``None``.
    """

    def _clean(value):
        if value is None or value is pd.NaT:
            return None
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    if isinstance(attribute_values, dict):
        return {
            key: {name: _clean(value) for name, value in record.items()}
            for key, record in attribute_values.items()
        }
    return [
        {name: _clean(value) for name, value in record.items()}
        for record in (attribute_values or [])
    ]


def _check_event_single(columns):
    return _check_in_columns(
        columns,
        possible_column_name=EventLogProcessExecutionAttributes.EVENT_TIME_SINGLE.string,
    )


def _check_event_trace(columns):
    return _check_in_columns(
        columns,
        possible_column_name=EventLogProcessExecutionAttributes.EVENT_TIME_TRACE.string,
    )


def _check_start_or_end_event(df):
    """Heuristic: each execution id appears ~twice (a start AND an end row),
    so unique ids ≈ half of all rows (within a 10% tolerance)."""
    execution_column_name = _get_column_name(
        df.columns, EventLogStandardClasses.PROCESS_EXECUTION.string
    )
    if execution_column_name is None:
        raise Exception("Execution ID should be specified")

    execution_id_s = df[execution_column_name].dropna()
    execution_id_unique_s = execution_id_s.unique()

    tolerance = 0.1
    tolerance_lower = 0.5 - tolerance
    tolerance_upper = 0.5 + tolerance
    if (tolerance_lower * len(execution_id_s) < len(execution_id_unique_s)) & (
        len(execution_id_unique_s) < tolerance_upper * len(execution_id_s)
    ):
        return True
    else:
        return False


def _check_start_and_end_event(df):
    """Heuristic: each execution id appears ~once (row is start of one and end
    of another execution), so unique ids ≈ all rows (within a 10% tolerance)."""
    execution_column_name = _get_column_name(
        df.columns, EventLogStandardClasses.PROCESS_EXECUTION.string
    )

    execution_id_s = df[execution_column_name].dropna()
    execution_id_unique_s = execution_id_s.unique()

    tolerance = 0.1
    tolerance_lower = 1 - tolerance
    tolerance_upper = 1 + tolerance
    if (tolerance_lower * len(execution_id_s) < len(execution_id_unique_s)) & (
        len(execution_id_unique_s) < tolerance_upper * len(execution_id_s)
    ):
        return True
    else:
        return False


def _first_with_marker(columns, marker) -> Optional[str]:
    """First column carrying the marker, or None (tolerates several execution columns)."""
    matching = [column for column in columns if marker in column]
    return matching[0] if matching else None


def _check_execution(columns):
    """Executed start AND end time present - layout B carries one such pair per execution column."""
    start_columns = _get_column_names(
        columns, EventLogProcessExecutionAttributes.EXECUTION_START_TIME.string
    )
    end_columns = _get_column_names(
        columns, EventLogProcessExecutionAttributes.EXECUTION_END_TIME.string
    )
    return bool(start_columns) and len(start_columns) == len(end_columns)


def _check_in_columns(columns, possible_column_name):
    return bool([column for column in columns if possible_column_name in column])


def _get_column_name(columns, possible_column_name):
    possible_column_names = _get_column_names(columns, possible_column_name)
    if len(possible_column_names) == 1:
        return possible_column_names[0]
    elif len(possible_column_names) > 1:
        raise Exception(possible_column_names)
    else:
        return None


def _get_number_column_names(columns):
    return [
        column for column in columns if EventLogStandardHandling.NUMBER.string in column
    ]


def _get_column_names(columns, possible_column_name):
    return [column for column in columns if possible_column_name in column]


def _coerce_attribute_value(
    value,
):  # ToDo: use it maybe in the preprocessing earlier in the pipeline
    """Convert string representations of Python literals (tuples, lists, numbers, …) to their native type."""
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value  # keep as string if not parseable


def _in_tolerance(ratio: float, expected: float, tolerance: float = 0.1) -> bool:
    return expected - tolerance < ratio < expected + tolerance


def _as_int(value):
    """Identification/reference values may arrive as float (1.0) - compare them as int."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


# ═════════════════════════════════════════════════════════════════════════════
# Table-level preparation
# ═════════════════════════════════════════════════════════════════════════════


class TablePreparation:
    """
    Table-level preparation (pure pandas, executed once).

    Resolves the time expression, caches every column-name lookup, converts all
    time/date columns to datetime and pre-computes the order / execution groupings.
    """

    def __init__(
        self,
        ctx: CollectionContext,
        data_entry_mapper: list["DataEntryMapping"],
        subtype_overrides_path: Optional[str | Path] = None,
    ):
        self.ctx = ctx
        self.data_entry_mapper = data_entry_mapper
        # subtype review artifact (ADR 0041); the overrides are loaded per
        # run, so an approval between two runs is picked up without a rebuild
        self.subtype_overrides_path = subtype_overrides_path
        self._subtype_classification = SubtypeClassification(data_entry_mapper)

    def run(
        self,
        event_log_df: Optional[pd.DataFrame] = None,
        event_log_file: Optional[str] = None,
    ):
        self._set_initial_settings(
            event_log_df=event_log_df, event_log_file=event_log_file
        )
        self._prepare_tables()

    def _set_initial_settings(
        self,
        event_log_df: Optional[pd.DataFrame] = None,
        event_log_file: Optional[str] = None,
    ):
        """Resolve the time expression and cache every column-name lookup once."""
        ctx = self.ctx
        if event_log_df is not None:
            ctx.df = event_log_df
        elif event_log_file is not None:
            ctx.df = pd.read_csv(event_log_file)
        else:
            raise NotImplementedError

        if not isinstance(ctx.df, pd.DataFrame):
            raise NotImplementedError(
                f"[{self.__class__.__name__}] The event log is not a DataFrame"
            )

        columns = ctx.df.columns

        # --- mapping lists (needed to resolve which columns describe which execution) ---
        ctx.resource_mappings = [
            c
            for c in columns
            if EventLogStandardClasses.STATIONARY_RESOURCE.string in c
        ]
        # origin / destination / main resource name a resource of the execution,
        # they are no further participating resource (ADR 0033)
        located = [
            f"_{attribute.string}_"
            for attribute in (
                EventLogProcessExecutionAttributes.ORIGIN,
                EventLogProcessExecutionAttributes.DESTINATION,
                EventLogProcessExecutionAttributes.MAIN_RESOURCE,
            )
        ]
        ctx.resource_id_columns = [
            c
            for c in ctx.resource_mappings
            if not any(marker in c for marker in located)
        ]
        ctx.part_mappings = [
            c for c in columns if EventLogStandardClasses.PART.string in c
        ]
        ctx.entry_mapper_dict = {
            entry.get_new_column_name(): entry for entry in self.data_entry_mapper
        }

        # --- execution columns + every column describing the leading (PLAN) execution ---
        ctx._execution_id_columns = _get_column_names(
            columns, EventLogStandardClasses.PROCESS_EXECUTION.string
        )
        ctx._col_execution_id = self._resolve_leading_execution_id_column(
            ctx._execution_id_columns
        )
        self._resolve_execution_scoped_columns(ctx, columns)

        # --- time expression detection (needs the execution columns) ---
        ctx.time_expression = self._detect_time_expression(ctx)

        # --- remaining global columns ---
        ctx._col_customer = _get_column_name(
            columns, EventLogStandardClasses.CUSTOMER.string
        )
        ctx._col_product_classes = _get_column_name(
            columns, EventLogOrderAttributes.PRODUCT_CLASSES.string
        )
        ctx._order_columns = _get_column_names(
            columns, EventLogStandardClasses.ORDER.string
        )
        ctx._feature_columns = _get_column_names(
            columns, EventLogStandardClasses.FEATURE.string
        )
        ctx._process_columns_all = _get_column_names(
            columns, EventLogStandardClasses.PROCESS.string
        )
        ctx._number_columns = _get_number_column_names(columns)

        ctx._col_order_numbers_of_product_classes = None
        if ctx._col_product_classes is not None:
            product_class_identification = _as_int(
                self._identification_of(ctx._col_product_classes)
            )
            possible_relations = [
                c
                for c in ctx._number_columns
                if _as_int(ctx.entry_mapper_dict[c].reference_identification)
                == product_class_identification
            ]
            if possible_relations:
                ctx._col_order_numbers_of_product_classes = possible_relations[0]

        ctx._individual_attribute_columns = _get_column_names(
            columns, EventLogGeneralAttributes.INDIVIDUAL_ATTRIBUTE.string
        )

        def _first(names):
            return names[0] if names else None

        ctx.attribute_columns = {
            "order_date": _first(
                _get_column_names(columns, EventLogOrderAttributes.ORDER_DATE.string)
            ),
            "release_date_planned": _first(
                _get_column_names(
                    columns, EventLogOrderAttributes.RELEASE_DATE_PLANNED.string
                )
            ),
            "release_date_actual": _first(
                _get_column_names(
                    columns, EventLogOrderAttributes.RELEASE_DATE_ACTUAL.string
                )
            ),
            "delivery_date_planned": _first(
                _get_column_names(
                    columns, EventLogOrderAttributes.DELIVERY_DATE_PLANNED.string
                )
            ),
            "delivery_date_actual": _first(
                _get_column_names(
                    columns, EventLogOrderAttributes.DELIVERY_DATE_ACTUAL.string
                )
            ),
        }

    def _detect_time_expression(self, ctx) -> Optional[TimeExpression]:
        """How the source encodes event time (single event / start-or-end / start-and-end / execution)."""
        columns = ctx.df.columns
        if _check_event_single(columns):
            print(f"{ctx.source_name}: Single Event")
            return TimeExpression.SINGLE_EVENT
        if _check_event_trace(columns):
            ratio = self._execution_id_ratio()
            if _in_tolerance(ratio, 0.5):  # start AND end row per execution id
                print(f"{ctx.source_name}: START_OR_END Event")
                return TimeExpression.START_OR_END_EVENT
            if _in_tolerance(
                ratio, 1.0
            ):  # each row ends one and starts the next execution
                print(f"{ctx.source_name}: START_AND_END Event")
                return TimeExpression.START_AND_END_EVENT
            raise NotImplementedError(
                f"[{self.__class__.__name__}] unexpected execution id ratio {ratio:.2f}"
            )
        if _check_execution(columns):
            print(f"{ctx.source_name}: Execution")
            return TimeExpression.EXECUTION
        print(
            f"[{self.__class__.__name__}] The event log does not contain a time column"
        )
        return None

    def _execution_id_ratio(self) -> float:
        """Unique execution ids / rows, measured INSIDE one event type of the leading execution.

        Counting over PLAN and ACTUAL rows together (row variant) would halve the ratio and
        mis-detect the time expression. The largest ratio wins so a small ACTUAL remainder
        cannot outvote the main block.
        """
        ctx = self.ctx
        if ctx._col_execution_id is None:
            raise Exception("Execution ID should be specified")

        if ctx._col_event_type is not None and ctx._col_event_type in ctx.df.columns:
            frames = [rows for _, rows in ctx.df.groupby(ctx._col_event_type)]
        else:
            frames = [ctx.df]

        ratios = [
            len(ids.unique()) / len(ids)
            for rows in frames
            if not (ids := rows[ctx._col_execution_id].dropna()).empty
        ]
        return max(ratios) if ratios else 0.0

    def _resolve_execution_scoped_columns(self, ctx, columns):
        """Cache the columns of the LEADING execution.

        The paired-columns layout gives every execution its own times, event type and connected
        reference, so a global lookup would be ambiguous (_get_column_name raises).
        """
        leading_columns = (
            self._columns_of_execution(ctx._col_execution_id)
            if ctx._col_execution_id is not None
            else []
        )

        def scoped(marker):
            return (
                _first_with_marker(leading_columns, marker)
                if leading_columns
                else _get_column_name(columns, marker)
            )

        ctx._col_event_type = scoped(
            EventLogProcessExecutionAttributes.EVENT_TYPE.string
        )
        ctx._col_event_time_single = scoped(
            EventLogProcessExecutionAttributes.EVENT_TIME_SINGLE.string
        )
        ctx._col_event_time_trace = scoped(
            EventLogProcessExecutionAttributes.EVENT_TIME_TRACE.string
        )
        ctx._col_execution_start_time = scoped(
            EventLogProcessExecutionAttributes.EXECUTION_START_TIME.string
        )
        ctx._col_execution_end_time = scoped(
            EventLogProcessExecutionAttributes.EXECUTION_END_TIME.string
        )
        ctx._col_origin = scoped(EventLogProcessExecutionAttributes.ORIGIN.string)
        ctx._col_destination = scoped(
            EventLogProcessExecutionAttributes.DESTINATION.string
        )
        ctx._col_main_resource = scoped(
            EventLogProcessExecutionAttributes.MAIN_RESOURCE.string
        )
        ctx._col_resulting_quality = scoped(
            EventLogProcessExecutionAttributes.RESULTING_QUALITY.string
        )

    def _identification_of(self, column: str) -> Optional[int]:
        """Mapping identification of a column, or None if the column is not mapped."""
        entry_mapper = self.ctx.entry_mapper_dict.get(column)
        return entry_mapper.identification if entry_mapper is not None else None

    def _columns_of_execution(self, execution_id_column: str) -> list[str]:
        """All columns describing one execution id column (times, event type, resources, ...).

        Restricted to columns really present in the event log: a mapping without a source column
        is only a static value (see EventLogStandardization -> static_refinements).
        """
        identification = self._identification_of(execution_id_column)
        return [
            column
            for column in self._get_reference_column_name(identification)
            if column in self.ctx.df.columns
            and column not in self.ctx._execution_id_columns
        ]

    def _static_event_type(
        self, execution_id_column
    ) -> Optional[ProcessExecutionTypes]:
        """Event type mapped as a static value for one execution column (paired-columns layout).

        The paired layout has no event_type column and both execution columns reference each other
        via connected_process_execution, so the type is a property of the COLUMN and is taken from
        the mapping value instead of from the event log.
        """
        identification = self._identification_of(execution_id_column)
        for column_name in self._get_reference_column_name(identification):
            if EventLogProcessExecutionAttributes.EVENT_TYPE.string in column_name:
                return resolve_event_type(
                    self.ctx.entry_mapper_dict[column_name].get_value()
                )
        return None

    def _resolve_leading_execution_id_column(
        self, execution_id_columns
    ) -> Optional[str]:
        """Leading execution id column = the PLAN one (fallback: the first mapped column).

        Entity frames tag their parts with this id, so parts stay attached to the PLAN.
        """
        if not execution_id_columns:
            return None
        plan_columns = [
            column
            for column in execution_id_columns
            if self._static_event_type(column) is not ProcessExecutionTypes.ACTUAL
        ]
        return (plan_columns or execution_id_columns)[0]

    def _time_columns(self) -> list[str]:
        """All time/date columns converted to datetime once - across ALL execution columns."""
        ctx = self.ctx
        candidates = []
        for marker in (
            EventLogProcessExecutionAttributes.EVENT_TIME_SINGLE.string,
            EventLogProcessExecutionAttributes.EVENT_TIME_TRACE.string,
            EventLogProcessExecutionAttributes.EXECUTION_START_TIME.string,
            EventLogProcessExecutionAttributes.EXECUTION_END_TIME.string,
        ):
            candidates += _get_column_names(ctx.df.columns, marker)
        candidates += [
            ctx.attribute_columns.get(key)
            for key in (
                "order_date",
                "release_date_planned",
                "release_date_actual",
                "delivery_date_planned",
                "delivery_date_actual",
            )
        ]

        result: list[str] = []
        for column in candidates:
            if column is not None and column in ctx.df.columns and column not in result:
                result.append(column)
        return result

    def _prepare_tables(self):
        """
        Pure pandas preparation, executed once:
          1. convert all time/date columns to datetime,
          2. pre-compute order groups (on the original, unsorted frame),
          3. build a time-sorted frame + execution groups + global trace for
             the process-execution step.
        """

        ctx = self.ctx
        # 1. one-shot datetime conversion (errors → NaT)
        for col in self._time_columns():
            ctx.df[col] = pd.to_datetime(ctx.df[col], errors="coerce")

        # 2. fully pre-aggregate all order artifacts (no per-order groupby left in phase B)
        self._prepare_order_artifacts()

        # 3. pre-build the resource/part entity tables (one row per entity id)
        self._prepare_entity_frames()

        # 4. time-sorted frame used exclusively by the process-execution builder
        self._prepare_process_executions(ctx)

        # 5. derive per-process subtype (Process' vs ValueAddedProcess'),
        #    refined by the reviewed overrides (ADR 0041)
        self._subtype_classification = self._subtype_classification_with_overrides()
        ctx._process_class_by_name = (
            self._subtype_classification.classify_process_subtypes(ctx.df)
        )

        # 6. derive per-resource mobility (Stationary vs ActiveMovingResource,
        #    bipartite approach, ADR 0040), refined by the same overrides
        ctx._resource_class_by_name = (
            self._subtype_classification.classify_resource_subtypes(ctx.df)
        )

    def _subtype_classification_with_overrides(self) -> SubtypeClassification:
        """Fresh classifier carrying the reviewed subtype overrides, if any.

        An existing artifact without a reviewed_at (pending review) refines
        with an empty overrides section: the proposal runs unreviewed.
        """
        if self.subtype_overrides_path is None:
            return SubtypeClassification(self.data_entry_mapper)
        artifact = load_subtype_overrides(self.subtype_overrides_path)
        return SubtypeClassification(
            self.data_entry_mapper, subtype_overrides=family_overrides(artifact)
        )

    def _prepare_order_artifacts(self):
        """Pure-pandas order aggregations consumed by the object-level order builder."""
        ctx = self.ctx
        ctx._orders = None
        ctx._order_feature_names = {}
        ctx._order_individual_attributes = {}

        if not ctx._order_columns:
            return
        if len(ctx._order_columns) > 1:
            raise NotImplementedError("More than one order column")

        order_col = ctx._order_columns[0]
        grouped = ctx.df.groupby(order_col)
        first_rows = ctx.df.drop_duplicates([order_col]).set_index(
            order_col
        )  # first occurrence per order

        ctx._orders = self._aggregate_orders(grouped, first_rows)

        if ctx._feature_columns:
            ctx._order_feature_names = first_rows[ctx._feature_columns].T.to_dict(
                "list"
            )
        if ctx._individual_attribute_columns:
            ctx._order_individual_attributes = _nan_to_none(
                first_rows[ctx._individual_attribute_columns].to_dict(orient="index")
            )

    def _aggregate_orders(self, grouped, first_rows) -> pd.DataFrame:
        """One vectorized pass producing every per-order scalar the order builder needs."""
        ctx = self.ctx
        ac = ctx.attribute_columns

        orders = pd.DataFrame(index=first_rows.index)
        orders.index.name = "order_id"

        orders["product_class"] = (
            first_rows[ctx._col_product_classes]
            if ctx._col_product_classes is not None
            else None
        )
        orders["number_of_product_classes"] = (
            first_rows[ctx._col_order_numbers_of_product_classes]
            if ctx._col_order_numbers_of_product_classes is not None
            else 1
        )

        match ctx.time_expression:
            case TimeExpression.SINGLE_EVENT:
                time_col = ctx._col_event_time_single
            case TimeExpression.START_OR_END_EVENT | TimeExpression.START_AND_END_EVENT:
                time_col = ctx._col_event_time_trace
            case _:
                time_col = None

        def gmin(col):
            return (
                grouped[col].min()
                if col is not None
                else pd.Series(pd.NaT, index=orders.index)
            )

        def gmax(col):
            return (
                grouped[col].max()
                if col is not None
                else pd.Series(pd.NaT, index=orders.index)
            )

        def gfirst(col):
            return (
                first_rows[col]
                if col is not None
                else pd.Series(pd.NaT, index=orders.index)
            )

        orders["order_date_attr"] = gmin(ac.get("order_date"))
        orders["release_date_planned_attr"] = gmin(ac.get("release_date_planned"))
        orders["release_date_actual_attr"] = gmin(ac.get("release_date_actual"))
        orders["delivery_date_planned_attr"] = gmax(ac.get("delivery_date_planned"))
        orders["delivery_date_actual_attr"] = gmax(ac.get("delivery_date_actual"))
        orders["time_min"] = gmin(time_col)
        orders["time_max"] = gmax(time_col)
        orders["exec_start_first"] = gfirst(ctx._col_execution_start_time)
        orders["exec_end_last"] = gmax(ctx._col_execution_end_time)

        return orders

    def _prepare_entity_frames(self):
        """Pre-build the physical-entity tables (resources and parts) once.

        Domain background
        ------------------
        An *entity* is a physical object referenced by the event log: either a
        (stationary) *resource* that performs work, or a *part* that is worked on.
        Each entity type has its own set of id columns in the event log; every
        such column can reference many rows (events).

        This step collapses those events into ONE row per entity id, so the object
        level only has to instantiate domain objects (no pandas left there):

          * resources -> ``_resource_entity_frames`` (one frame per resource id column)
          * parts      -> ``_part_entity_frames``     (one frame per part id column)

        Origin and destination resources are a special case: they are *referenced*
        by an event but not *created* here with their attributes. Their ids are
        collected separately (``_origin_resource_ids`` / ``_destination_resource_ids``)
        and later taken from the object cache if they already exist.
        """
        ctx = self.ctx
        ctx._resource_entity_frames = []
        ctx._part_entity_frames = []
        ctx._origin_resource_ids = []
        ctx._destination_resource_ids = []

        execution_id_column = ctx._col_execution_id

        # --- resources: origin/destination are referenced, not built here (see below) ---
        resource_id_columns = ctx.resource_id_columns
        resource_number_by_id = self._number_columns_by_id_column(ctx.resource_mappings)
        resource_attribute_markers = [
            attr.string for attr in EventLogResourceAttributes
        ]
        for id_column in resource_id_columns:
            ctx._resource_entity_frames.append(
                self._build_entity_frame(
                    id_column=id_column,
                    id_column_numbers=resource_number_by_id,
                    execution_id_column=execution_id_column,
                    type_marker=EventLogStandardClasses.RESOURCE_TYPE.string,
                    type_default="resource",
                    type_fill_na=True,  # a resource without a type defaults to "resource"
                    individual_attributes_column_names=[],
                    entity_attribute_markers=resource_attribute_markers,
                )
            )

        # --- parts ---
        part_number_by_id = self._number_columns_by_id_column(ctx.part_mappings)
        part_attributes_by_id = self._individual_attributes_by_id_column(
            ctx.part_mappings
        )
        for id_column in ctx.part_mappings:
            ctx._part_entity_frames.append(
                self._build_entity_frame(
                    id_column=id_column,
                    id_column_numbers=part_number_by_id,
                    execution_id_column=execution_id_column,
                    type_marker=EventLogStandardClasses.PART_TYPE.string,
                    type_default="part",
                    type_fill_na=False,  # a part MUST have a type -> keep NaN so the object level raises
                    individual_attributes_column_names=part_attributes_by_id.get(
                        id_column, []
                    ),
                    entity_attribute_markers=[],
                )
            )

        # --- origin / destination resource ids (only referenced, taken from cache later) ---
        # Empty cells mean "no such resource referenced" (e.g. delivery to a customer),
        # so NaN ids are dropped here instead of being resolved to objects.
        if ctx._col_origin is not None:
            ctx._origin_resource_ids = (
                ctx.df.drop_duplicates([ctx._col_origin])[ctx._col_origin]
                .dropna()
                .to_list()
            )
        if ctx._col_destination is not None:
            ids = (
                ctx.df.drop_duplicates([ctx._col_destination])[ctx._col_destination]
                .dropna()
                .to_list()
            )
            ctx._destination_resource_ids = list(set(ids))
        if ctx._col_main_resource is not None:
            ctx._main_resource_ids = (
                ctx.df.drop_duplicates([ctx._col_main_resource])[ctx._col_main_resource]
                .dropna()
                .to_list()
            )

    def _build_entity_frame(
        self,
        id_column,
        id_column_numbers,
        execution_id_column,
        type_marker,
        type_default,
        type_fill_na,
        individual_attributes_column_names,
        entity_attribute_markers,
    ):
        """Collapse all events of ONE entity id column into one row per entity.

        Each resulting row carries everything the object level needs to
        instantiate the domain object:

          * ``entity_id``      – the physical object's id
          * ``entity_type``    – its type (e.g. machine type / part type)
          * ``situated_in``    – the resource it currently resides in (if any)
          * ``number``         – how many identical units this id represents
          * ``tags``           – the execution ids the entity took part in
          * ``individual_attributes`` – domain-specific attributes as one dict, or None
          * plus, for resources, the physical attributes named by
            ``entity_attribute_markers``

        Quantity semantics (kept identical to the former inline logic)
        --------------------------------------------------------------
        * With a dedicated 'number of ...' column the entity is counted PER EVENT
          (one row per event, each carrying its own execution id as a single tag).
        * Without such a column the id represents exactly ONE unit; all its events
          are deduplicated to a single row and their execution ids are collected
          into the tag list.
        """
        ctx = self.ctx
        has_number = id_column in id_column_numbers

        # the row selection every column below is aligned to
        if has_number:
            base = ctx.df[ctx.df[id_column].notna()]  # one row per event
        else:
            base = ctx.df.drop_duplicates([id_column])  # one row per entity id
            base = base[base[id_column].notna()]

        frame = pd.DataFrame(
            {
                "entity_id": base[id_column].to_list(),
                "entity_type": self._referenced_column_values(
                    id_column,
                    type_marker,
                    base,
                    default=type_default,
                    fill_na=type_fill_na,
                ),
                "situated_in": self._referenced_column_values(
                    id_column,
                    EventLogEntityAttributes.SITUATED_IN.string,
                    base,
                    default=None,
                    fill_na=True,
                ),
            }
        )

        # physical resource attributes (empty for parts)
        for attr_marker in entity_attribute_markers:
            frame[attr_marker] = self._referenced_column_values(
                id_column, attr_marker, base, default=None, fill_na=True
            )

        # quantity + the execution ids the entity participated in ("tags")
        if has_number:
            number_column = id_column_numbers[id_column]
            frame["number"] = base[number_column].to_list()
            if execution_id_column:
                frame["tags"] = [[x] for x in base[execution_id_column].to_list()]
            else:
                frame["tags"] = [[] for _ in range(len(frame))]
        else:
            frame["number"] = 1
            if execution_id_column:
                tags_by_id = (
                    ctx.df.groupby(id_column)[execution_id_column].apply(list).to_dict()
                )
                frame["tags"] = [
                    tags_by_id[entity_id] for entity_id in frame["entity_id"]
                ]
            else:
                frame["tags"] = [[] for _ in range(len(frame))]

        # domain-specific ("individual") attributes -> one dict per row, keyed by external name
        if individual_attributes_column_names:
            attribute_names = [
                ctx.entry_mapper_dict[c].external_name
                for c in individual_attributes_column_names
            ]
            renamed = base[individual_attributes_column_names].rename(
                columns=dict(zip(individual_attributes_column_names, attribute_names))
            )
            frame["individual_attributes"] = _nan_to_none(
                renamed.to_dict(orient="records")
            )
        else:
            frame["individual_attributes"] = [None for _ in range(len(frame))]

        return frame

    def _referenced_column_values(self, id_column, marker, base, default, fill_na=True):
        """Values of the column that *describes* ``id_column`` and carries ``marker``.

        In the event log an entity id column (e.g. a resource id) is accompanied by
        descriptor columns that reference it (its type, its location, ...). This
        resolves the one descriptor column matching ``marker`` and returns its
        values aligned to ``base``; ``default`` is used when the column is missing
        (always) or a cell is empty (only when ``fill_na`` is True).
        """
        ctx = self.ctx
        requested_reference = ctx.entry_mapper_dict[id_column].identification
        matching = [
            c
            for c in self._get_reference_column_name(requested_reference)
            if marker in c
        ]
        if not matching:
            return [default] * len(base)
        values = base[matching[0]].to_list()
        if fill_na:
            values = [value if pd.notna(value) else default for value in values]
        return values

    def _get_reference_column_name(self, requested_reference):
        """Columns whose mapping references EXACTLY this identification (1 == 1.0)."""
        requested_reference = _as_int(requested_reference)
        return [
            column_name
            for column_name, data_entry_mapper in self.ctx.entry_mapper_dict.items()
            if _as_int(data_entry_mapper.reference_identification)
            == requested_reference
        ]

    def _number_columns_by_id_column(self, id_columns):
        """Map each entity id column to its dedicated 'number of ...' column, if present."""
        identification_by_column = {
            _as_int(self._identification_of(column)): column for column in id_columns
        }
        return {
            identification_by_column[reference]: number_column
            for number_column in self.ctx._number_columns
            if (
                reference := _as_int(
                    self.ctx.entry_mapper_dict[number_column].reference_identification
                )
            )
            in identification_by_column
        }

    def _individual_attributes_by_id_column(self, id_columns):
        """Map each entity id column to the domain-specific attribute columns describing it."""
        attributes_by_id_column = {}
        for id_column in id_columns:
            matching = [
                column
                for column in self._get_reference_column_name(
                    self._identification_of(id_column)
                )
                if column in self.ctx._individual_attribute_columns
            ]
            if matching:
                attributes_by_id_column[id_column] = matching
        return attributes_by_id_column

    def _prepare_process_executions(self, ctx):
        """Build one sorted, grouped execution view per (execution id column, event type)."""
        ctx._execution_views = self._build_execution_views(ctx)
        # PLAN views first: an ACTUAL execution links to its already built PLAN counterpart
        ctx._execution_views.sort(
            key=lambda view: view.event_type is ProcessExecutionTypes.ACTUAL
        )

        for view in ctx._execution_views:
            sort_column = self._view_sort_column(view)
            if sort_column is not None:
                view.df = view.df.sort_values(by=sort_column).reset_index(drop=True)
            else:
                view.df = view.df.reset_index(drop=True)
            view.groups = list(view.df.groupby(view.execution_id_column))

    def _build_execution_views(self, ctx) -> list[ExecutionView]:
        """Split the event log into one table per execution id column and event type.

        Without any EVENT_TYPE information every view is a PLAN, which keeps the legacy behaviour
        of deriving the ACTUAL executions from the PLAN ones.
        """
        if ctx.time_expression is None:
            return []

        views = []
        for execution_id_column in ctx._execution_id_columns:
            describing_columns = self._columns_of_execution(execution_id_column)
            connected_column = self._resolve_connected_execution_column(
                execution_id_column
            )
            event_type_column = _first_with_marker(
                describing_columns, EventLogProcessExecutionAttributes.EVENT_TYPE.string
            )
            time_columns = {
                "event_time_single_column": _first_with_marker(
                    describing_columns,
                    EventLogProcessExecutionAttributes.EVENT_TIME_SINGLE.string,
                ),
                "event_time_trace_column": _first_with_marker(
                    describing_columns,
                    EventLogProcessExecutionAttributes.EVENT_TIME_TRACE.string,
                ),
                "execution_start_time_column": _first_with_marker(
                    describing_columns,
                    EventLogProcessExecutionAttributes.EXECUTION_START_TIME.string,
                ),
                "execution_end_time_column": _first_with_marker(
                    describing_columns,
                    EventLogProcessExecutionAttributes.EXECUTION_END_TIME.string,
                ),
            }

            default_type = (
                self._static_event_type(execution_id_column)
                or ProcessExecutionTypes.PLAN
            )
            rows_by_event_type = self._split_rows_by_event_type(
                ctx.df, event_type_column, default_type
            )
            for event_type, rows in rows_by_event_type.items():
                views.append(
                    ExecutionView(
                        event_type=event_type,
                        execution_id_column=execution_id_column,
                        df=rows,
                        connected_execution_id_column=connected_column,
                        **time_columns,
                    )
                )
        return views

    def _resolve_connected_execution_column(
        self, execution_id_column: str
    ) -> Optional[str]:
        """Execution column this execution is the counterpart of - resolved structurally.

        An ACTUAL execution column carries 'reference identification: 1', so its PLAN counterpart
        is the execution column with identification 1 - read from the SAME row.
        Example: row 9760 -> ACTUAL "...INDIVIDUAL_VALUE_11" links PLAN "...INDIVIDUAL_VALUE_1".
        """
        entry_mapper = self.ctx.entry_mapper_dict.get(execution_id_column)
        if entry_mapper is None:
            return None
        referenced = _as_int(entry_mapper.reference_identification)
        if referenced is None or referenced == _as_int(entry_mapper.identification):
            return None
        return next(
            (
                column
                for column in self.ctx._execution_id_columns
                if _as_int(self._identification_of(column)) == referenced
            ),
            None,
        )

    @staticmethod
    def _split_rows_by_event_type(df, event_type_column, default_type) -> dict:
        """Rows per event type; empty or unknown cells fall back to default_type."""
        if event_type_column is None:
            return {default_type: df}

        raw_types = [resolve_event_type(value) for value in df[event_type_column]]
        unresolved = sum(1 for event_type in raw_types if event_type is None)
        if unresolved:
            print(
                f"Warning: {unresolved} rows with an empty or unknown '{event_type_column}' "
                f"- handled as {default_type.name}"
            )
        resolved = pd.Series(
            [event_type or default_type for event_type in raw_types], index=df.index
        )
        return {
            event_type: df.loc[resolved == event_type]
            for event_type in ProcessExecutionTypes
            if (resolved == event_type).any()
        }

    def _view_sort_column(self, view) -> Optional[str]:
        match self.ctx.time_expression:
            case TimeExpression.SINGLE_EVENT:
                return view.event_time_single_column
            case TimeExpression.START_OR_END_EVENT | TimeExpression.START_AND_END_EVENT:
                return view.event_time_trace_column
            case TimeExpression.EXECUTION:
                return view.execution_start_time_column
            case _:
                return None
