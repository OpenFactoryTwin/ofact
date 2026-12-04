# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the end-to-end test of the twin workflow across the pages (T-0140).

ADR 0026 on the t_shirt StateModel (the pipeline result is deferred, E-018 Q8):
current StateModel -> default agent model saved -> replay -> duplicate resource and
save as variant -> v2 simulation of baseline and variant -> their KPIs. The steps call the
page functions the callbacks use. The bicycle factory runs the same workflow and
replays its own simulated baseline (slow, about 9 min).

Usage example:
    pytest -q ofact_ui/tests/test_twin_workflow_e2e.py
"""

import logging
import shutil
from pathlib import Path

import pytest

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.planning_services.scenario_analytics import scenario_kpis
from ofact_ui.modules.analytics.callbacks.simulation import (
    load_replay_state_model,
    run_v2_simulation,
)
from ofact_ui.modules.manual_model_generation import resource_duplication
from ofact_ui.modules.manual_model_generation.control_adaption import (
    control_adaption,
)
from ofact_ui.modules.scenario_configurator import view as configurator
from ofact_ui.modules.shared import current_state_model
from ofact_ui.modules.shared.twin_workflow import current_model_badge_text

_LOGGER = logging.getLogger("test-twin-workflow-e2e")

_T_SHIRT = (Path(__file__).resolve().parents[2] / "projects") / "t_shirt"


@pytest.fixture
def project(tmp_path):
    for sub in ("models/state", "models/agents", "data"):
        (tmp_path / sub).mkdir(parents=True)
    shutil.copy(
        _T_SHIRT / "models" / "state" / "t_shirt_factory.xlsx",
        tmp_path / "models" / "state" / "t_shirt_factory.xlsx",
    )
    shutil.copy(
        _T_SHIRT / "results" / "t_shirt_factory.pkl",
        tmp_path / "data" / "t_shirt_factory.pkl",
    )
    control_adaption.reset()
    current_state_model.clear()
    yield tmp_path
    control_adaption.reset()
    current_state_model.clear()


def _params(agents_file, factory_file):
    return {
        "agents_file": agents_file,
        "factory_file": factory_file,
        "order_amount": 3,
        "start_datetime": "2025-07-04T07:00",
        "hours": 2,
        "mode": "simulation",
    }


def test_twin_workflow_from_current_model_to_compared_variant(project):
    static_file = project / "models" / "state" / "t_shirt_factory.xlsx"

    # 1. the model loaded on Manually becomes the current StateModel
    assert control_adaption.load_state_model(str(static_file)) == "ok"
    ref = current_state_model.set_current(
        control_adaption.get_state_model(), "t_shirt_factory", static_file
    )
    assert current_model_badge_text(ref) == "Current model: t_shirt_factory · saved"

    # 2. Agent Model page: derive the default agent model and save it
    data, _ = configurator.derive_current()
    configurator.save_current(data)
    # ADR 0035 split pair: scenario in models/scenarios/, agent model in
    # models/agents/ (save_current messages both)
    baseline_yaml = project / "models" / "agents" / "t_shirt_factory_agents_v2.yaml"
    assert baseline_yaml.exists()
    assert (project / "models" / "scenarios" / "t_shirt_factory.yaml").is_file()

    # 3. Scenario Analytics: replay a saved Dynamic State Model
    replayed, error = load_replay_state_model(
        {"mode": "replay", "factory_file": "t_shirt_factory"},
        project,
        deserialize_state_model,
    )
    assert error is None and replayed.get_process_executions_list()

    # 4. Manually: duplicate a resource and save the thin variant (ADR 0035 §3)
    state_model = control_adaption.get_state_model()
    resource_duplication.duplicate(
        state_model, "screen_printer_ws", "screen_printer2_ws", None
    )
    static_base, scenario_yaml = resource_duplication.save_variant(
        state_model,
        project,
        "t_shirt_factory",
        "two_printers",
        resource_duplication.duplications_of(state_model),
    )
    assert scenario_yaml.is_file()
    assert static_base.stem == "t_shirt_factory_two_printers"

    # 5. Scenario Analytics: v2 simulation of baseline and variant
    baseline, _ = run_v2_simulation(
        _params("t_shirt_factory.yaml", "t_shirt_factory"), project
    )
    variant, _ = run_v2_simulation(
        _params("t_shirt_factory_two_printers.yaml", "t_shirt_factory_two_printers"),
        project,
    )
    resources = {
        r.external_identifications["static_model"][0]
        for r in variant.get_all_resources()
    }
    assert "_screen_printer2_ws" in resources
    for simulated in (baseline, variant):
        assert simulated.get_process_executions_list()

    # 6. Scenario Analytics: KPIs of baseline and variant (ADR 0039)
    kpis = [
        (
            scenario_kpis.get_order_finished(simulated),
            len(simulated.get_orders()),
            scenario_kpis.get_delivery_reliability(simulated),
        )
        for simulated in (baseline, variant)
    ]
    assert [(finished, total) for finished, total, _ in kpis] == [(3, 3), (3, 3)]
    assert all(0.0 <= reliability <= 1.0 for _, _, reliability in kpis)


# ---------- the same workflow on the bicycle factory (E-018, after T-0149) ----------

_BICYCLE = (
    Path(__file__).resolve().parents[2] / "projects" / "bicycle_world" / "scenarios"
) / "current"


@pytest.fixture
def bicycle_project(tmp_path):
    for sub in ("models/state", "models/agents", "data"):
        (tmp_path / sub).mkdir(parents=True)
    shutil.copy(
        _BICYCLE / "models" / "state" / "bicycle_factory.xlsx",
        tmp_path / "models" / "state" / "bicycle_factory.xlsx",
    )
    control_adaption.reset()
    current_state_model.clear()
    yield tmp_path
    control_adaption.reset()
    current_state_model.clear()


def _bicycle_params(agents_file, factory_file):
    return _params(agents_file, factory_file) | {"hours": 6}


def test_twin_workflow_on_the_bicycle_factory(bicycle_project):
    from ofact.twin.repository_services.persistence import serialize_state_model

    project = bicycle_project
    static_file = project / "models" / "state" / "bicycle_factory.xlsx"

    # 1. current StateModel
    assert control_adaption.load_state_model(str(static_file)) == "ok"
    ref = current_state_model.set_current(
        control_adaption.get_state_model(), "bicycle_factory", static_file
    )
    assert current_model_badge_text(ref) == "Current model: bicycle_factory · saved"

    # 2. default agent model
    data, _ = configurator.derive_current()
    configurator.save_current(data)
    assert (project / "models" / "agents" / "bicycle_factory_agents_v2.yaml").exists()
    assert (project / "models" / "scenarios" / "bicycle_factory.yaml").is_file()

    # 3. duplicate the painting station and save the variant
    # 3. duplicate the painting station and save the thin variant
    state_model = control_adaption.get_state_model()
    resource_duplication.duplicate(state_model, "painting_ws", "painting2_ws", None)
    static_base, scenario_yaml = resource_duplication.save_variant(
        state_model,
        project,
        "bicycle_factory",
        "two_paintings",
        resource_duplication.duplications_of(state_model),
    )
    assert scenario_yaml.is_file()

    # 4. v2 simulation of baseline and variant
    baseline, _ = run_v2_simulation(
        _bicycle_params("bicycle_factory.yaml", "bicycle_factory"), project
    )
    variant, _ = run_v2_simulation(
        _bicycle_params(
            "bicycle_factory_two_paintings.yaml", "bicycle_factory_two_paintings"
        ),
        project,
    )

    # 5. replay the simulated baseline, saved as Dynamic State Model
    serialize_state_model(
        state_model=baseline,
        target_file_path=project / "data" / "bicycle_factory.pkl",
        dynamics=True,
    )
    replayed, error = load_replay_state_model(
        {"mode": "replay", "factory_file": "bicycle_factory"},
        project,
        deserialize_state_model,
    )
    assert error is None and replayed.get_process_executions_list()

    # 6. KPIs of the bicycle scenario (ADR 0039)
    finished = [scenario_kpis.get_order_finished(sm) for sm in (baseline, variant)]
    copy_used = any(
        pe.main_resource is not None
        and pe.main_resource.external_identifications.get("static_model")
        == ["_painting2_ws"]
        for pe in variant.get_process_executions_list()
    )
    assert (finished, copy_used) == ([3, 3], True)
