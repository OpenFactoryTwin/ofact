from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

from ofact.env.data_integration.pipeline_module import PipelineModule
from ofact.env.data_integration.validation.dataset_creation import (
    ProcessedDatasetProvision,
)

try:
    from ofact.env.data_integration.validation.models.resnet_bilstm_attn.main import (
        run_bilstm_pipeline,
    )
except ModuleNotFoundError:
    run_bilstm_pipeline = None
try:
    from ofact.env.data_integration.validation.models.decisiontree.baseline import (
        run_decision_tree_pipeline,
    )
except ModuleNotFoundError:
    run_decision_tree_pipeline = None

if TYPE_CHECKING:
    pass


class StateModelValidation(PipelineModule):
    def __init__(self, real_data_path, derived_data_path):
        self._processed_dataset_provision = ProcessedDatasetProvision(
            real_data_path, derived_data_path
        )

        super().__init__(sub_modules=[])

    def validate(self, state_model):
        try:
            data_with_features = (
                self._processed_dataset_provision.get_data_with_features()
            )
            self.execute_validation(data_with_features)

        except Exception as e:
            logging.error("An error occurred: %s", str(e), exc_info=True)
            sys.exit(1)

    def execute_validation(self, final_data):
        # Run each pipeline separately.
        self._run_baseline_pipeline(final_data)
        self._run_bilstm_pipeline(final_data)

    def _run_baseline_pipeline(self, final_data):
        logging.info("Running Baseline (Decision Tree) Pipeline...")
        # run_decision_tree_pipeline is expected to internally do the train/test split.
        run_decision_tree_pipeline(final_data)
        logging.info("Baseline model finished.")

    def _run_bilstm_pipeline(self, final_data):
        logging.info("Running BiLSTM Pipeline...")
        run_bilstm_pipeline(final_data)
        logging.info("BiLSTM model saved.")


if __name__ == "__main__":
    StateModelValidation(get_real_data_path(), get_sim_data_path())
