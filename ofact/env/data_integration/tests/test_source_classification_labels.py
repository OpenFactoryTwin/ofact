# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is a test module for the OCEL source classification vocabulary.

The business labels come from pipeline_building_blocks.yaml; "Event Log" and
the commercial master-data labels are gone, replaced by the two OCEL splits
which inherit their detection profiles and the column-mapping gate.

Usage: pytest ofact/env/data_integration/tests/test_source_classification_labels.py
"""

from pathlib import Path

from ofact.env.data_integration.integration_assistant.core.column_mapping import (
    SUPPORTED_CLASSIFICATIONS,
    propose_columns,
)
from ofact.env.data_integration.integration_assistant.core.source_classification import (
    PROFILES,
    SourceEvidence,
    classify,
    load_source_classifications,
)

_REMOVED = ("Event Log", "Order Data", "Product Master", "Quality Data")
_OCEL = ("OCEL - Order", "OCEL - Executions")


def test_yaml_vocabulary_uses_the_ocel_splits() -> None:
    labels = load_source_classifications()

    assert all(label in labels for label in _OCEL)
    assert not any(label in labels for label in _REMOVED)


def test_ocel_labels_have_real_profiles() -> None:
    assert all(label in PROFILES for label in _OCEL)
    assert not any(label in PROFILES for label in _REMOVED)


def test_execution_evidence_classifies_as_ocel_executions() -> None:
    evidence = SourceEvidence(
        path="data/executions.xlsx",
        columns=("Case ID", "Activity", "Start Time", "Resource"),
    )

    assert classify(evidence).label == "OCEL - Executions"


def test_order_evidence_classifies_as_ocel_order() -> None:
    evidence = SourceEvidence(
        path="data/orders.xlsx",
        columns=("Order ID", "Customer", "Order Date", "Quantity", "Price"),
    )

    assert classify(evidence).label == "OCEL - Order"


def test_xes_format_hint_points_to_ocel_executions() -> None:
    proposal = classify(SourceEvidence(path="data/process.xes"))

    assert proposal.label == "OCEL - Executions"


def test_column_mapping_gate_accepts_ocel_and_rejects_event_log() -> None:
    assert SUPPORTED_CLASSIFICATIONS == frozenset(_OCEL)

    suggestion = propose_columns(Path("data/executions.xlsx"), source="executions",
                                  classification="Event Log")

    assert suggestion.rows == []
    assert "OCEL" in suggestion.reason
