# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the main resource selection of the ObjectsCollection phase (ADR 0033).

A mapped main resource column decides the main resource of an execution; without
it the first resource in alphabetical order that may perform the process stays
the fallback.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_main_resource_selection.py
"""

from ofact.env.data_integration.generation_and_integration.object_collection import (
    ObjectLevelPhase,
)
from ofact.twin.state_model import entities as ent


def _resources():
    agv_type, printer_type = ent.EntityType("agv_et"), ent.EntityType("printer_et")
    agv = ent.StationaryResource("main_part_agv3_nsr", agv_type)
    printer = ent.StationaryResource("screen_printer_ws", printer_type)
    return agv, printer, [(None, [(agv, None), (printer, None)])]


def test_mapped_main_resource_is_taken():
    agv, printer, parts_resources = _resources()
    assert (
        ObjectLevelPhase._select_main_resource(None, None, parts_resources, printer)
        is printer
    )


def test_without_mapped_main_resource_the_alphabetical_fallback_stays():
    agv, printer, parts_resources = _resources()
    assert ObjectLevelPhase._select_main_resource(None, None, parts_resources) is agv
