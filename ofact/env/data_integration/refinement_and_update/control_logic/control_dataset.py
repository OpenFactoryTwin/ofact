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

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Union

import pandas as pd

from ofact.twin.model_learning.data_processing.dt_model_dataset import DTModelDataset

if TYPE_CHECKING:
    from ofact.twin.state_model.processes import ProcessExecution


class ControlDataset(DTModelDataset):
    def get_batch(
        self,
        process_executions: Optional[list[ProcessExecution]] = None,
        consider_actual=False,
    ) -> [pd.DataFrame, pd.Series]:
        process_executions = self._get_process_executions(
            process_executions=process_executions,
            digital_twin_model=self._digital_twin_model,
            consider_actual=consider_actual,
        )

        if not process_executions:
            ID_ = pd.Series()
            feature_batch = pd.DataFrame(
                [], columns=self._sample_extraction.feature_column_names
            )
            _, X, Y = self._split_batch(feature_batch, with_meta_info=False)
            return ID_, X, Y

        meta_info, X_general, Y_general = super().get_batch(
            process_executions, consider_actual
        )
        batch = pd.concat([meta_info, X_general, Y_general], axis=1)

        threshold = len(batch.columns) - 2
        # batch = batch.dropna(thresh=threshold)
        # batch = batch.reset_index(drop=True)

        meta_info, X, Y = self._split_batch(batch)

        return meta_info, X, Y

    def get_learning_parameters_update(self):
        pass  # ToDo: required only for updates ...
