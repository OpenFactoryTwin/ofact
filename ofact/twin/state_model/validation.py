import os

from pydantic import TypeAdapter

from ofact.twin.state_model.model import StateModel


def validate_system(state_model: StateModel):
    if os.getenv("VALIDATE", "false") == "true":
        TypeAdapter(StateModel).validate_python(state_model)


# validate_system(state_model)
