# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the package of the Factotum's Assistant Tools (ADR 0044, ADR 0046).

Thin adapters that describe planning-service functions as Assistant Tools and register
them with the tool registry of ``ofact.cross_cutting.llm``; the domain logic stays in
``scenario_analytics`` and ``scenario_generation``.

Usage example:
    from ofact.planning_services.assistant.facts import register_fact_tools
"""
