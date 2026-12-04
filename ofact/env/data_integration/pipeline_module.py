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


class PipelineModule:
    def __init__(self, sub_modules: list = None):
        self._sub_modules = sub_modules

    def add_change_handler(self, change_handler):
        if hasattr(self, "change_handler"):
            self.change_handler = change_handler
        elif hasattr(self, "_change_handler"):
            self._change_handler = change_handler

        for sub_module in self._sub_modules:
            if hasattr(sub_module, "change_handler"):
                sub_module.change_handler = change_handler
            elif hasattr(sub_module, "_change_handler"):
                sub_module._change_handler = change_handler

            # ToDo maybe required later
