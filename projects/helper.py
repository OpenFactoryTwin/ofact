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

from pathlib import Path

_FRAMEWORK_PACKAGE = "ofact"  # stable anchor of the repo layout


def get_project_path(project_name: str) -> str:
    """Return the absolute path to a project folder under ``projects/``.

    Anchors on the ``ofact`` framework package — the stable part of the
    repository layout — and resolves the repo root as its parent. The
    result is independent of the current working directory.

    Example: ``get_project_path("tk_uhde") -> ".../ofact-intern/projects/tk_uhde"``
    """
    here = Path(__file__).resolve()
    for candidate in [here.parent, *here.parent.parents]:
        if (candidate / _FRAMEWORK_PACKAGE).is_dir():
            return str(candidate / "projects" / project_name)
    raise FileNotFoundError(
        f"Could not locate repository root "
        f"(no '{_FRAMEWORK_PACKAGE}/' package above {here})."
    )
