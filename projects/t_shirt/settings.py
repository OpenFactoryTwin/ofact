# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the settings module of the t_shirt project.

t_shirt is a project without a ``scenarios/`` folder: the project root takes the role
of the scenario folder (models, data, results). It runs the v2 agent control only.

Usage example:
    from projects.t_shirt.settings import PROJECT_PATH

    scenario_yaml = PROJECT_PATH / "models" / "scenarios" / "t_shirt.yaml"
"""

from pathlib import Path

PROJECT_NAME = "t_shirt"
PROJECT_PATH = Path(__file__).parent
