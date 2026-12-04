# This file was developed with AI assistance.
from pathlib import Path

from ofact.env.data_integration.pipeline import AutoModelGenerationPipeline
from ofact.planning_services.model_generation.persistence import serialize_state_model
from projects.t_shirt.settings import PROJECT_PATH

PROJECT_PATH = str(PROJECT_PATH)
data_source_entry_mapper_path = Path(
    str(PROJECT_PATH) + "/models/generation/pipeline_spec.yaml"
)

auto_model_generation_pipeline = AutoModelGenerationPipeline(
    data_source_entry_mapper_path, project_path=PROJECT_PATH
)

state_model = auto_model_generation_pipeline.get_state_model()

digital_twin_result_path = Path(
    str(PROJECT_PATH) + "/models/state/generated_model.xlsx"
)
serialize_state_model(
    state_model=state_model,
    target_file_path=digital_twin_result_path,
    serialization_required=True,
    dynamics=False,
)
# digital_twin_result_path = Path(str(PROJECT_PATH) + "/data/learned_model_validation.pkl")
# serialize_state_model(state_model=state_model, target_file_path=digital_twin_result_path,
#                       dynamics=True)
