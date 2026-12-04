# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file generates the demo Event Logs (OCEL) of the t_shirt storyline (E-023).

The "real" factory is the Static State Model ``t_shirt_factory_depth_of_value_creation``.
Orders are generated with a fixed seed and a given share of the Feature
``detailed_print_f`` (else ``basic_print_f``); all are known at the start of the shift
(order backlog) and their planned delivery dates follow each other in a fixed interval
after a lead time; the ConWIP release decides when they start. The default v2 scenario simulates
them, and the OCEL (``orders.xlsx`` + ``executions.xlsx``, ADR 0042) is written to
``data/ocel/<name>/``.

Usage example:
    python -m projects.t_shirt.demo_event_log baseline
"""

from __future__ import annotations

import argparse
import dataclasses
import random
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.twin.agent_control_v2.config.default_scenario import (
    derive_scenario_config,
)
from ofact.twin.agent_control_v2.config.release_config import ConWipConfig
from ofact.twin.agent_control_v2.config.scenario_config import (
    FailureSettings,
    ScenarioEnd,
)
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.deserialization.order_types import OrderType
from ofact.twin.repository_services.serialization.event_log import write_event_log
from ofact.twin.state_model.probabilities import SingleValueDistribution
from ofact.twin.state_model.resource_models import (
    ResourceFailureController,
    ResourceFailureModel,
)
from projects.t_shirt.settings import PROJECT_PATH

FACTORY = "t_shirt_factory_depth_of_value_creation"
DETAILED, BASIC = "detailed_print_f", "basic_print_f"
JERSEY = "jersey_print_f"


@dataclass(frozen=True)
class DemoEventLog:
    """Parameters of one demo Event Log."""

    name: str
    order_amount: int
    detailed_share: float
    due_interval: timedelta
    lead_time: timedelta
    start: datetime = datetime(2025, 7, 4, 7)
    seed: int = 42
    run_on: timedelta = timedelta(hours=4)
    con_wip: int = 3
    # resources of the real factory added before the run: (template, new name)
    duplicate: tuple[tuple[str, str], ...] = ()
    # failures of the real factory: (resource, operating seconds to a failure,
    # seconds to repair); a failure pauses the running ProcessExecution (ADR 0036)
    failures: tuple[tuple[str, float, float], ...] = ()
    # raw export (E-030): events after the cut are not exported, events running at
    # the cut have no end time; test Orders before the shift; renamed columns
    export_cut: datetime | None = None
    test_orders: int = 0
    renamed_columns: tuple[tuple[str, str], ...] = ()
    # the real factory model; the jersey factory adds the football jersey (E-030)
    factory: str = FACTORY
    jersey_share: float = 0.0


DEMO_EVENT_LOGS = {
    # 70 Orders, 70 % detailed print; ~43 % late (DTG printer the bottleneck, T-0191)
    "baseline": DemoEventLog(
        "baseline", 70, 0.7, timedelta(minutes=8), timedelta(minutes=80)
    ),
    # step 6 of the storyline: the second DTG printer is in place, the customers order
    # 70 % basic print and more (denser due dates) -> the screen printer is the
    # bottleneck (T-0192)
    "changed_features": DemoEventLog(
        "changed_features",
        70,
        0.3,
        timedelta(minutes=6),
        timedelta(minutes=80),
        duplicate=(("dtg_printer_ws", "dtg_printer2_ws"),),
    ),
    # E-030: 100 Orders from Monday 2026-12-07 07:00, tight due dates (poor delivery
    # reliability) and failures of the DTG printer that lengthen single executions
    "initial": DemoEventLog(
        "initial",
        100,
        0.7,
        timedelta(minutes=8),
        timedelta(minutes=80),
        start=datetime(2026, 12, 7, 7),
        run_on=timedelta(hours=6),
        failures=(("dtg_printer_ws", 5 * 3600.0, 45 * 60.0),),
        export_cut=datetime(2026, 12, 8),
        test_orders=3,
        renamed_columns=(
            ("Resource 0", "Machine A"),
            ("Resource 1", "Machine B"),
            ("Process Name", "Operation"),
        ),
    ),
    # E-030 alternative: the initial data set without failures (user, 2026-12-04)
    "simple": DemoEventLog(
        "simple",
        100,
        0.7,
        timedelta(minutes=8),
        timedelta(minutes=80),
        start=datetime(2026, 12, 7, 7),
        run_on=timedelta(hours=6),
        export_cut=datetime(2026, 12, 8),
        test_orders=3,
        renamed_columns=(
            ("Resource 0", "Machine A"),
            ("Resource 1", "Machine B"),
            ("Process Name", "Operation"),
        ),
    ),
    # E-030: one month later on the optimised factory (second DTG printer, ConWIP 5);
    # the new football jersey (screen and DTG print) loads both printers again; with
    # the same demand but without the jersey the reliability would be 0.94 (single run)
    "one_month_later": DemoEventLog(
        "one_month_later",
        100,
        0.4,
        timedelta(minutes=5),
        timedelta(minutes=80),
        start=datetime(2027, 1, 4, 7),
        run_on=timedelta(hours=6),
        con_wip=5,
        duplicate=(("dtg_printer_ws", "dtg_printer2_ws"),),
        export_cut=datetime(2027, 1, 4, 17, 30),
        test_orders=3,
        renamed_columns=(
            ("Resource 0", "Machine A"),
            ("Resource 1", "Machine B"),
            ("Process Name", "Operation"),
        ),
        factory="t_shirt_factory_jersey",
        jersey_share=0.3,
    ),
}


def _factory_copy(demo: DemoEventLog, folder: Path) -> Path:
    """Copy of the factory with the Feature selection weights of the shares."""
    source = Path(PROJECT_PATH) / "models" / "state" / f"{demo.factory}.xlsx"
    target = folder / source.name
    shutil.copy(source, target)
    workbook = openpyxl.load_workbook(target)
    sheet = workbook["Sales"]
    basic_share = 1 - demo.detailed_share - demo.jersey_share
    weights = {DETAILED: demo.detailed_share * 100, BASIC: basic_share * 100}
    if demo.jersey_share:
        weights[JERSEY] = demo.jersey_share * 100
    header = [cell.value for cell in sheet[2]]
    column = header.index("selection_probability_distribution") + 1
    for row in sheet.iter_rows(min_row=3):
        if row[1].value in weights:
            sheet.cell(
                row=row[0].row, column=column
            ).value = f"SingleValueDistribution({weights[row[1].value]:g})"
    workbook.save(target)
    return target


def _add_failures(state_model, failures: tuple[tuple[str, float, float], ...]) -> None:
    """Give the named resources a failure model with fixed times (E-030)."""
    by_name = {
        str(name).lstrip("_"): resource
        for resource in state_model.get_all_resources()
        for name in (resource.external_identifications or {}).get("static_model", [])
    }
    for name, to_failure, to_repair in failures:
        resource = by_name[name]
        resource._resource_failure_controller = ResourceFailureController(
            resource_failure_model=ResourceFailureModel(
                mean_time_to_failure=SingleValueDistribution(to_failure),
                mean_time_to_repair=SingleValueDistribution(to_repair),
            )
        )


def _test_order_rows(
    orders: pd.DataFrame, executions: pd.DataFrame, amount: int, shift_start: datetime
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test Orders before the shift: copies of the first Order ("TEST-1", ...)."""
    first = orders.sort_values("Release Date").iloc[0]
    steps = executions[executions["Order Identifier"] == first["Identifier"]]
    next_id = int(executions["Process Execution ID"].max()) + 1
    order_rows, execution_rows = [], []
    for number in range(1, amount + 1):
        identifier = f"TEST-{number}"
        offset = shift_start - timedelta(minutes=60 - 15 * (number - 1))
        offset -= steps["Start Time"].min()
        order = first.copy()
        order["Identifier"], order["Customer"] = identifier, "Test"
        for column in ("Order Date", "Release Date", "Delivery Date Actual"):
            order[column] = order[column] + offset
        order["Delivery Date Planned"] = pd.NaT
        order_rows.append(order)
        for _, step in steps.iterrows():
            step = step.copy()
            step["Process Execution ID"], step["Order Identifier"] = next_id, identifier
            step["Start Time"] += offset
            step["End Time"] += offset
            next_id += 1
            execution_rows.append(step)
    return pd.DataFrame(order_rows), pd.DataFrame(execution_rows)


def write_raw(demo: DemoEventLog, target_dir: Path) -> None:
    """Turn the written OCEL into the raw export of the data set (E-030).

    Args:
        demo: The parameters (``export_cut``, ``test_orders``, ``renamed_columns``).
        target_dir: Folder of ``orders.xlsx`` and ``executions.xlsx``.
    """
    orders = pd.read_excel(target_dir / "orders.xlsx")
    executions = pd.read_excel(target_dir / "executions.xlsx")
    orders["Identifier"] = orders["Identifier"].astype(object)
    executions["Order Identifier"] = executions["Order Identifier"].astype(object)
    if demo.test_orders:
        test_orders, test_executions = _test_order_rows(
            orders, executions, demo.test_orders, demo.start
        )
        orders = pd.concat([test_orders, orders], ignore_index=True)
        executions = pd.concat([test_executions, executions], ignore_index=True)
    if demo.export_cut is not None:
        cut = pd.Timestamp(demo.export_cut)
        executions = executions[executions["Start Time"] < cut].copy()
        executions.loc[executions["End Time"] > cut, "End Time"] = pd.NaT
        orders.loc[orders["Delivery Date Actual"] > cut, "Delivery Date Actual"] = (
            pd.NaT
        )
    executions = executions.rename(columns=dict(demo.renamed_columns))
    orders.to_excel(target_dir / "orders.xlsx", index=False)
    executions.to_excel(target_dir / "executions.xlsx", index=False)


def generate(demo: DemoEventLog, target_dir: Path):
    """Simulate one demo Event Log and write it as OCEL.

    Args:
        demo: The parameters.
        target_dir: New folder of ``orders.xlsx`` and ``executions.xlsx``.

    Returns:
        The simulated StateModel.
    """
    random.seed(demo.seed)
    np.random.seed(demo.seed)
    with tempfile.TemporaryDirectory() as folder:
        state_model = deserialize_state_model(
            _factory_copy(demo, Path(folder)),
            persistence_format="xlsx",
            state_model_generation_settings={
                "order_generation_from_excel": False,
                "customer_generation_from_excel": True,
                "customer_amount": 5,
                "order_amount": demo.order_amount,
                "order_type": OrderType.PRODUCT_CONFIGURATOR,
            },
            deserialization_required=True,
        )
    adaption = StateModelAdaption(state_model)
    for template, new_name in demo.duplicate:
        adaption.duplicate_resource(template, new_name)
    _add_failures(state_model, demo.failures)
    orders = sorted(state_model.get_orders(), key=lambda order: order.identification)
    for index, order in enumerate(orders):
        # release_date_planned stays unset: the v2 planned-start gate compares it
        # in ticks, the StateModel holds dates (E-023 F12)
        order.order_date = demo.start
        order.delivery_date_planned = (
            demo.start + demo.lead_time + index * demo.due_interval
        )

    config = derive_scenario_config(
        state_model, demo.name, f"../state/{demo.factory}.xlsx", start=demo.start
    )
    # ConWIP release (as main_v2.py); the time limit (span of the due dates + run_on)
    # keeps a stalled Order from blocking the run
    end = ScenarioEnd(time_limit=demo.order_amount * demo.due_interval + demo.run_on)
    config = dataclasses.replace(
        config,
        scenario=dataclasses.replace(config.scenario, end=end),
        release=dataclasses.replace(
            config.release, criterion=ConWipConfig(target_con_wip=demo.con_wip)
        ),
        failures=FailureSettings(enabled=bool(demo.failures), seed=demo.seed),
    )
    run = ScenarioSimulation(config, state_model).run()
    for warning in run.warnings:
        print(f"WARNING: {warning}")
    write_event_log(state_model, target_dir)
    if demo.export_cut or demo.test_orders or demo.renamed_columns:
        write_raw(demo, Path(target_dir))
    return state_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", choices=sorted(DEMO_EVENT_LOGS))
    parser.add_argument("--target", type=Path, default=None)
    arguments = parser.parse_args()
    demo = DEMO_EVENT_LOGS[arguments.name]
    target = arguments.target or Path(PROJECT_PATH) / "data" / "ocel" / demo.name
    generate(demo, target)
    print(f"OCEL written to {target}")
