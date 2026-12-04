# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file holds the short explanations of the Scenario Creation parameters.

Each text is the tooltip of the info icon next to its parameter; written for
non-technical users — no file formats, code names or design documents.

Usage example:
    PARAMETER_INFO["stop-criterion"]
"""

PARAMETER_INFO: dict[str, str] = {
    "factory-file": (
        "The factory model the scenario starts from: resources, processes and orders."
    ),
    "agents-file": (
        "How the factory is controlled: the agents and their rules. A saved "
        "scenario brings its own settings."
    ),
    "order-source": (
        "Where the orders come from. State Model: the orders stored in the "
        "factory model are produced; an empty Order Count produces all of them, "
        "a number limits how many are released. Generator: new orders are "
        "created for the run. Existing data: the orders of the factory model, "
        "documented by an order notifications file."
    ),
    "reset-orders": (
        "Orders that were already produced in the factory model start again "
        "from the beginning, so the run produces them anew. This changes the "
        "model of the scenario and is saved with it."
    ),
    "availability-plan": (
        "Working times of the resources, e.g. shifts and breaks. They belong to "
        "the factory model of the scenario and are saved with it. The simulation "
        "starts work only within these times."
    ),
    "start-datetime": "Date and time at which the simulated production starts.",
    "stop-criterion": (
        "When the run ends. Time Limit: after the given time. Order Count: when "
        "the given number of orders is finished. Time Limit or Order Count: "
        "at most the given number of orders is released; the run ends when "
        "they are finished or after the given time, whichever comes first."
    ),
    "time-limit": "Length of the simulated period.",
    "time-limit-unit": "Unit of the time limit.",
    "order-amount": (
        "Number of orders: at most this many are released when the run ends by "
        "Order Count or by Time Limit or Order Count; with the generator, how "
        "many are created."
    ),
    "resource-duplication": (
        "Add a resource to the factory, e.g. a second printer, as a copy of an "
        "existing one or as a new resource."
    ),
    "resource-failures": (
        "Let a resource fail now and then: time to failure (MTTF) and repair "
        "time (MTTR) in minutes. With 'Failures on' the run uses them."
    ),
    "process-model": (
        "Change the processes: which process follows which, and on which "
        "resources a process may also run."
    ),
    "agent-control": (
        "Rules of the control: when orders are released, which come first and "
        "how resources are chosen."
    ),
}
