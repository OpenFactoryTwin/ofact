from __future__ import annotations

from abc import ABCMeta

from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd

from ofact.env.data_integration.pipeline_module import PipelineModule
from ofact.env.data_integration.preprocessing.preprocessing.raw_preprocessing import (
    AdapterToRawPreprocessorMapper,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogStandardAttributes,
)
from ofact.env.data_integration.preprocessing.aggregation.aggregantion import Aggregator
from ofact.env.data_integration.interim_results import (
    InterimResultsConfig,
    InterimResultWriter,
    InterimStage,
)

if TYPE_CHECKING:
    from datetime import datetime

    from ofact.env.data_integration.preprocessing.adapter.table import DataAdapter
    from ofact.env.data_integration.preprocessing.standardization.standardization import (
        EventLogStandardization,
    )
    from ofact.env.data_integration.preprocessing.preprocessing import (
        EventLogPreprocessing,
    )


class Preprocessing(PipelineModule, metaclass=ABCMeta):
    def __init__(
        self,
        sources_adapters: dict[SourceDataProcessing, DataAdapter],
        source_specific_modules: list[SourceDataProcessing],
        interim_results: InterimResultsConfig | bool = False,
    ):
        """

        Parameters
        ----------
        sources_adapters: dict[SourceDataProcessing, DataAdapter]
        source_specific_modules: list[SourceDataProcessing]
        """
        self.sources_adapters = sources_adapters
        self.source_specific_modules = source_specific_modules
        self._last_raw_logs: dict = {}
        self._aggregator = Aggregator(source_specific_modules)

        self.interim_writer = InterimResultWriter(interim_results)
        self._propagate_interim_writer()

        super().__init__(sub_modules=[sources_adapters, source_specific_modules])

    def _propagate_interim_writer(self) -> None:
        for source_specific_module in self.source_specific_modules:
            source_specific_module.set_interim_writer(self.interim_writer)

    def set_interim_writer(self, writer: InterimResultWriter) -> None:
        """Adopt the run-owned writer and hand it to every source module.

        Called by PipelineRun so run_dir, manifest and run context stay shared.
        Example: preprocessing.set_interim_writer(run.interim_writer)
        """
        self.interim_writer = writer
        self._propagate_interim_writer()

    def get_preprocessed_event_logs(
        self,
        start_datetime: Optional[datetime] = None,
        end_datetime: Optional[datetime] = None,
        store_interim_results: bool = False,
    ) -> Optional[dict[SourceDataProcessing, pd.DataFrame]]:
        """
        Executes the full data processing pipeline for each configured source.

        Steps per source:
          1. Retrieve raw data from the source-specific adapter (pure I/O).
          2. Apply source-specific raw preprocessing (transformations, filtering).
          3. Standardize and preprocess the data for digital twin integration.
          4. Post-Preprocessing-Aggregation (EXECUTION-Check, ID-Overlap-Check).

        Args:
            start_datetime (Optional[datetime]): Lower bound of the datetime range. Default: None.
            end_datetime   (Optional[datetime]): Upper bound of the datetime range. Default: None.
            store_interim_results (bool): If True, interim results are persisted as CSV. Default: False.

        Returns:
            Optional[dict[SourceDataProcessing, pd.DataFrame]]:
                Mapping of each source module to its fully preprocessed event log DataFrame.
        """
        if store_interim_results:
            self.interim_writer = InterimResultWriter(store_interim_results)
            self.interim_writer.enable(True)
            self._propagate_interim_writer()
        writer = self.interim_writer

        self._last_raw_logs = {}
        sources_preprocessed_event_logs = {}

        for source_specific_module in self.source_specific_modules:
            source_name = source_specific_module.source_name

            # Step 1: Retrieve raw data from the adapter (pure I/O, no transformations)
            source_adapter = self.sources_adapters[source_specific_module]
            raw_event_log_df = source_adapter.get_data(start_datetime, end_datetime)
            self._last_raw_logs[source_specific_module] = raw_event_log_df
            writer.write(InterimStage.ADAPTER, source_name, raw_event_log_df)

            # Step 2: Apply source-specific raw preprocessing
            # (column transformations, name normalization, datetime row filtering)
            raw_preprocessor = AdapterToRawPreprocessorMapper.get_preprocessor(
                source_adapter
            )
            preprocessed_raw_df = raw_preprocessor.preprocess(
                raw_df=raw_event_log_df,
                start_datetime=start_datetime,
                end_datetime=end_datetime,
            )
            writer.write(
                InterimStage.RAW_PREPROCESSING, source_name, preprocessed_raw_df
            )

            # Step 3: Standardize and preprocess for digital twin integration
            preprocessed_event_log = source_specific_module.get_processed_data(
                event_log_df=preprocessed_raw_df,
                store_interim_results=store_interim_results,
            )

            sources_preprocessed_event_logs[source_specific_module] = (
                preprocessed_event_log
            )

        # Step 4: Post-Preprocessing-Aggregation
        sources_preprocessed_event_logs = self._aggregator.aggregate(
            sources_preprocessed_event_logs
        )

        writer.write_many(
            InterimStage.AGGREGATION,
            {
                module.source_name: df
                for module, df in sources_preprocessed_event_logs.items()
            },
        )

        return sources_preprocessed_event_logs


class SourceDataProcessing:
    def __init__(
        self,
        standardization_module: Optional[EventLogStandardization],
        preprocessing_module: Optional[EventLogPreprocessing],
        data_entry_mapper: list,
        source_name: str = "Standard",
        interim_writer: InterimResultWriter | None = None,
    ) -> None:
        """
        The state model generation object for a data source
        """

        self.standardization_module: Optional[EventLogStandardization] = (
            standardization_module
        )
        self.preprocessing_module: Optional[EventLogPreprocessing] = (
            preprocessing_module
        )
        self.data_entry_mapper: list = data_entry_mapper

        self.source_name = source_name
        self._interim_writer = interim_writer or InterimResultWriter(False)

    def set_interim_writer(self, writer: InterimResultWriter) -> None:
        self._interim_writer = writer

    def get_processed_data(
        self,
        event_log_df: pd.DataFrame,
        standardized_table_path: str | None = None,
        preprocessed_table_path: str | None = None,
        store_interim_results: bool | None = None,
    ):
        if store_interim_results:
            self._interim_writer.enable(True)

        std_df, static_refs = self._get_standardized_event_log(event_log_df)
        pre_df = self._get_preprocessed_event_log(std_df)
        preprocessed_event_log = self._apply_post_processing(pre_df, static_refs)

        # final per-source result (after static refinements + datetime cast)
        self._interim_writer.write(
            InterimStage.PREPROCESSING, self.source_name, preprocessed_event_log
        )
        return preprocessed_event_log

    def _apply_post_processing(
        self, preprocessed_event_log: pd.DataFrame, static_refinements: list
    ) -> pd.DataFrame:
        """Apply static refinements and datetime conversion (shared sub-step)."""
        preprocessed_event_log.reset_index(inplace=True, drop=True)
        for intern_name, value in static_refinements:
            if value != "INDIVIDUAL_VALUE":
                values = [value] * preprocessed_event_log.shape[0]
            else:
                values = np.char.add(
                    intern_name + "_",
                    np.arange(preprocessed_event_log.shape[0]).astype(str),
                )
            preprocessed_event_log[intern_name] = pd.Series(values, name=intern_name)

        for col in [
            c for c in preprocessed_event_log.columns if "time" in c or "date" in c
        ]:
            preprocessed_event_log[col] = pd.to_datetime(
                preprocessed_event_log[col], errors="coerce"
            )
        return preprocessed_event_log

    def _get_standardized_event_log(
        self,
        event_log_df: pd.DataFrame,
        standardized_table_path: str | None = None,
        store_standardized_event_log: bool | None = None,
    ):
        if store_standardized_event_log:
            self._interim_writer.enable(True)

        standardization_module = self.standardization_module(self.data_entry_mapper)
        standardized_event_log, static_refinements = standardization_module.standardize(
            event_log_df=event_log_df, store=False
        )

        self._interim_writer.write(
            InterimStage.STANDARDIZATION,
            self.source_name,
            standardized_event_log,
            meta={"static_refinements": static_refinements},
        )  # needed for a later resume

        return standardized_event_log, static_refinements

    def _get_preprocessed_event_log(
        self,
        standardized_event_log: pd.DataFrame,
        preprocessed_table_path: str | None = None,
        store_preprocessed_event_log: bool | None = None,
    ):
        if store_preprocessed_event_log:
            self._interim_writer.enable(True)

        preprocessing_module = self.preprocessing_module(self.data_entry_mapper)
        return preprocessing_module.preprocess(standardized_event_log, store=False)
