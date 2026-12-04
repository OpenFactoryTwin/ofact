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

classes:
    DTModel: general dt model class, currently used for the process and resource modesls
    ProcessController: general process controller class used for the process and resource models
"""

from __future__ import annotations

from abc import ABCMeta, abstractmethod
from typing import TYPE_CHECKING, Optional

# Imports Part 3: Project Imports
from ofact.twin.state_model.basic_elements import DigitalTwinObject


if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel


class DTModel(DigitalTwinObject, metaclass=ABCMeta):
    def __init__(
        self,
        is_re_trainable: bool = False,
        identification: Optional[int] = None,
        external_identifications: Optional[dict[object, list[object]]] = None,
        domain_specific_attributes: Optional[dict[str, Optional[object]]] = None,
    ):
        """
        General dt model class currently used only for the process models.

        Parameters
        ----------
        is_re_trainable: defines if the model can be re-trained (for example the neural network)
        """

        DigitalTwinObject.__init__(
            self,
            identification=identification,
            external_identifications=external_identifications,
            domain_specific_attributes=domain_specific_attributes,
        )
        self._is_re_trainable: bool = is_re_trainable

    def set_digital_twin_model(
        self, digital_twin_model: StateModel
    ):  # ToDo: change to state_model
        """
        The method should be overwritten if used (intelligent prediction model given)

        Parameters
        ----------
        digital_twin_model: used to get information needed for the feature generation for the lead time prediction
        """
        pass

    def is_re_trainable(self) -> bool:
        if not hasattr(self, "_is_re_trainable"):
            self._is_re_trainable = False  # currently not in the static twin model
        return self._is_re_trainable


class StaticModelController(DigitalTwinObject, metaclass=ABCMeta):  # renaming required
    def __init__(
        self,
        identification: Optional[int] = None,
        external_identifications: Optional[dict[object, list[object]]] = None,
        domain_specific_attributes: Optional[dict[str, Optional[object]]] = None,
    ):
        """
        The process is used as a base class for all process controllers.
        A process controller is used to execute the effects of the process or
        checks if all required elements needed are available.
        The effects, respectively, the requirements are derived from the process model.
        Additionally, the model management is conducted by the process controller,
        which includes versioning and model update (retraining).
        """
        super().__init__(
            identification=identification,
            external_identifications=external_identifications,
            domain_specific_attributes=domain_specific_attributes,
        )

    @abstractmethod
    def get_model(self) -> DTModel:
        """Returns the process_model"""
        pass

    ####################################################################################################################
    # #### METHODS FOR MACHINE LEARNING MODELS
    ####################################################################################################################

    def set_digital_twin(self, digital_twin_model: StateModel):
        """Set the digital twin model after the instantiation of the digital twin model,
        because the process models are firstly instantiated"""
        process_model = self.get_model()
        process_model.set_digital_twin_model(digital_twin_model=digital_twin_model)

    def save_model(self, model_path=None, persistent_saving: bool = False):
        """Save process model (e.g., the weights of the neural network)"""
        process_model = self.get_model()
        if process_model.is_re_trainable():
            process_model.save_prediction_model(model_path, persistent_saving)

    def update_initial(self):
        if self.model_is_re_trainable():
            process_model = self.get_model()
            process_model.update_initial()

    def update_learning_parameters(self, digital_twin_model: StateModel):
        """
        Used to update learning parameters such as the workers available.
        For example, the workers can vary over time, because some workers enter the shop floor or others leave them.
        This is done to hold the models up to date and react to the changes on the shop floor
        """
        if self.model_is_re_trainable():
            model = self.get_model()
            model.update_learning_parameters(digital_twin_model)

    def delete_run_time_attributes(self):
        process_model = self.get_model()
        if process_model.is_re_trainable():
            process_model.delete_run_time_attributes()

    def model_is_re_trainable(self) -> bool:
        process_model = self.get_model()
        if not hasattr(process_model, "is_re_trainable"):
            print(
                "Object has no is_re_trainable method:",
                self.external_identifications,
                type(self),
            )
            raise Exception(self.external_identifications)
        return process_model.is_re_trainable()

    def model_retraining_needed(self):
        process_model = self.get_model()
        return process_model.retraining_needed()

    def retrain(self, test_batch=None, batch_size=None):
        """
        Retrain a duplicate of the process model and replace it if suits better.
        """
        process_model = self.get_model()
        process_model_duplicate: DTModel = process_model.duplicate()
        if not process_model_duplicate.is_re_trainable():
            raise Exception
        process_model_duplicate.retrain(test_batch, batch_size)

        print(f"[{self.__class__.__name__:20}] Retraining finished")
