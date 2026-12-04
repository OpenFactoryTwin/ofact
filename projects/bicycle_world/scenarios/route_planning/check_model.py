from ofact.planning_services.model_generation.persistence import (
    get_state_model_file_path,
    deserialize_state_model,
)
from ofact.twin.repository_services.deserialization.order_types import OrderType
from ofact.twin.state_model.validation import validate_system
from projects.bicycle_world.settings import PROJECT_PATH


def create_state_model(state_model_file_name, order_amount):
    file_types = ["xlsx", "pkl"]
    file_type = file_types[1]

    if file_type == "xlsx":
        deserialization_required = True
    else:
        deserialization_required = False

    state_model_file_name = f"{state_model_file_name}.{file_type}"
    state_model_file_path = get_state_model_file_path(
        project_path=PROJECT_PATH,
        state_model_file_name=state_model_file_name,
        path_to_model="scenarios/route_planning/models/state/",
    )
    state_model_generation_settings = {
        "order_generation_from_excel": False,
        "customer_generation_from_excel": False,
        "customer_amount": 5,
        "order_amount": order_amount,
        "order_type": OrderType.PRODUCT_CONFIGURATOR,
    }
    state_model = deserialize_state_model(
        state_model_file_path,
        persistence_format=file_type,
        state_model_generation_settings=state_model_generation_settings,
        deserialization_required=deserialization_required,
    )
    return state_model


order_amount = 20
state_model = create_state_model("bicycle_factory", order_amount)


validate_system(state_model)
