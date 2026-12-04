# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the entry point of the template project: it loads the State Model.

Replace ``models/state/mini_model.xlsx`` with the model of your factory and extend
this script, e.g. with a Scenario run (see ``projects/t_shirt``).

Usage example:
    python -m projects.template.main
"""

from ofact.twin.repository_services.persistence import deserialize_state_model
from projects.template.settings import PROJECT_PATH

STATE_MODEL_PATH = PROJECT_PATH / "models" / "state" / "mini_model.xlsx"


def main() -> None:
    """Load the Static State Model and print what it contains."""
    state_model = deserialize_state_model(
        source_file_path=STATE_MODEL_PATH, deserialization_required=True
    )
    print(f"State Model: {STATE_MODEL_PATH.name}")
    print(f"  Resources: {len(state_model.get_all_resources())}")
    print(f"  Processes: {len(state_model.get_all_processes())}")
    print(f"  Orders:    {len(state_model.get_orders())}")


if __name__ == "__main__":
    main()
