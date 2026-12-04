# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the model generation of the tutorial section 02 as a script.

It generates a State Model from the event data in ``data/input/`` with the pipeline
spec ``models/generation/pipeline_spec.yaml`` and stores it (with its Process
Executions) as ``data/output/generated_model.pkl``.

Usage example:
    python projects/tutorial/02_data_integration/1_data_integration.py
"""

from pathlib import Path

from ofact.env.data_integration.pipeline import PipelineType, create_pipeline_run
from ofact.twin.repository_services.persistence import serialize_state_model
from projects.tutorial.settings import PROJECT_PATH

PROJECT = Path(PROJECT_PATH)
SPEC_PATH = PROJECT / "models" / "generation" / "pipeline_spec.yaml"
TARGET_FILE_PATH = PROJECT / "data" / "output" / "generated_model.pkl"


def main() -> None:
    """Generate the State Model from the event data and store it."""
    pipeline_run = create_pipeline_run(
        SPEC_PATH, PROJECT, pipeline_type=PipelineType.MODEL_GENERATION
    )
    state_model = pipeline_run.run_all()
    print(pipeline_run.status)
    serialize_state_model(
        state_model=state_model, target_file_path=TARGET_FILE_PATH, dynamics=True
    )


if __name__ == "__main__":
    main()
