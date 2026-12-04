# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the clean load of ResourceFailureModels.

``_instantiate_resource_failure_model`` hands the MTTF / MTTR distributions
to the init under their public names; ``Serializable.from_dict`` copies
unfiltered dict entries into the instance ``__dict__``, so those public keys
would mirror the live distribution objects next to the private attributes.
A save would then write them as object repr (``<SingleValueDistribution
object at ...>``) into the pkl, which the reader cannot parse back — a loaded
and re-saved Dynamic State Model became unloadable.

Usage example:
    pytest -q ofact/twin/repository_services/deserialization/test/test_resource_failure_model_load.py
"""

from pathlib import Path

from ofact.twin.repository_services.deserialization.dynamic_state_model import (
    _instantiate_resource_failure_model,
)
from ofact.twin.repository_services.persistence import (
    deserialize_state_model,
    serialize_state_model,
)

_T_SHIRT = (Path(__file__).resolve().parents[5] / "projects") / "t_shirt"
_DYNAMIC_PKL = _T_SHIRT / "data" / "generated_model.pkl"


def _serialized_failure_model_dict() -> dict:
    """A ResourceFailureModel dict in the form the pkl segment stores it."""
    return {
        "version": "1.0.0",
        "object_type": "ResourceFailureModel",
        "identification": 494,
        "external_identifications": {"static_model": ["_label_attacher_ws_rfm"]},
        "_domain_specific_attributes": None,
        "_is_re_trainable": False,
        "_mean_time_to_failure": {
            "version": "1.0.0",
            "object_type": "SingleValueDistribution",
            "value": 10.0,
        },
        "_mean_time_to_repair": {
            "version": "1.0.0",
            "object_type": "SingleValueDistribution",
            "value": 10.0,
        },
    }


def test_instantiated_failure_model_carries_no_public_attribute_copies():
    model = _instantiate_resource_failure_model(_serialized_failure_model_dict())

    parasitic = [
        key
        for key in vars(model)
        if key in ("mean_time_to_failure", "mean_time_to_repair")
    ]
    assert parasitic == []
    assert model.mean_time_to_failure.get_expected_value() == 10.0
    assert vars(model)["_mean_time_to_repair"].get_expected_value() == 10.0


def test_a_loaded_model_survives_a_dynamic_save_round_trip(tmp_path):
    state_model = deserialize_state_model(
        source_file_path=str(_DYNAMIC_PKL), dynamics=True
    )

    target = tmp_path / "round_trip.pkl"
    serialize_state_model(
        state_model=state_model, target_file_path=str(target), dynamics=True
    )

    reloaded = deserialize_state_model(source_file_path=str(target), dynamics=True)
    assert next(iter(reloaded.get_orders())) is not None
