# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is a characterisation test of the deterministic column proposals.

It pins the class / attribute the rule-based mapping proposes per column for
the integration assistant fixtures and the t_shirt "initial" executions, so a
change of the pattern selection shows exactly which columns it moves.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_deterministic_column_proposals.py
"""

from pathlib import Path

import pytest

from ofact.env.data_integration.integration_assistant.capabilities.deterministic_handler import (
    DeterministicMappingHandler,
)
from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
    KnowledgeSourceAdapterRegistry,
)
from ofact.env.data_integration.tests.integration_assistant import fixtures

_T_SHIRT_INITIAL = (
    Path(__file__).parents[4] / "projects/t_shirt/data/ocel/initial/executions.xlsx"
)
_EXECUTION = "ProcessExecution'"
_RESOURCE = "StationaryResource'"
_PROCESS = "ValueAddedProcess'"

_EXPECTED = {
    "event_log": {
        "Order ID": ("Order'", None),
        "Part_ID": ("Part'", None),
        "Assembly": ("Part'", None),
        "Start Time": (_EXECUTION, "executed_start_time"),
        "End Time": (_EXECUTION, "executed_end_time"),
        "Machine": (_RESOURCE, None),
    },
    "bom": {
        "Material No.": ("Part'", None),
        "Material Group": ("Part'", None),
        "Quantity": ("Part'", None),
    },
    "layout": {
        "Machine": (_RESOURCE, None),
        "Machine Type": (_RESOURCE, None),
        "Workstation": (_RESOURCE, None),
    },
    "t_shirt_initial": {
        "Process Execution ID": (_PROCESS, None),
        "Operation": (_PROCESS, None),
        "Start Time": (_EXECUTION, "executed_start_time"),
        "End Time": (_EXECUTION, "executed_end_time"),
        "Order Identifier": ("Order'", None),
        "Feature": ("Feature'", None),
        "Main Resource": (_RESOURCE, None),
        "Origin Resource": (_RESOURCE, None),
        "Destination Resource": (_RESOURCE, None),
        "Resulting Quality": (_EXECUTION, "resulting_quality"),
        "Machine A": (_RESOURCE, None),
        "Machine B": (_RESOURCE, None),
        "Resource Type 0": (_RESOURCE, None),
        "Resource Type 1": (_RESOURCE, None),
        "Part 0": ("Part'", None),
    },
}


def _summary(name):
    if name == "t_shirt_initial":
        path = str(_T_SHIRT_INITIAL)
        return KnowledgeSourceAdapterRegistry.default().get_adapter(path).extract(path)
    return getattr(fixtures, f"{name}_summary")()


@pytest.mark.parametrize("name", sorted(_EXPECTED))
def test_deterministic_proposal_per_column(name):
    proposal = DeterministicMappingHandler().match(_summary(name))

    assert {
        c.external_column: (c.state_model_class, c.state_model_attribute)
        for c in proposal.column_proposals
    } == _EXPECTED[name]
