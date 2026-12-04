# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the settings module of the template project.

Usage example:
    from projects.template.settings import PROJECT_PATH

    state_model_path = PROJECT_PATH / "models" / "state" / "mini_model.xlsx"
"""

from pathlib import Path

PROJECT_NAME = "template"
PROJECT_PATH = Path(__file__).parent
