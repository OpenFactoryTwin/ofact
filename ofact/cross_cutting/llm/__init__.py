# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the package of the LLM and Assistant core (ADR 0044, ADR 0046).

LLM client, LLM / tool model, tool registry, Assistant Loop and documentation knowledge;
domain-free — Assistant Tools of the domains register with the registry.

Usage example:
    from ofact.cross_cutting.llm.model import ScriptedLLM, Tool
    from ofact.cross_cutting.llm.loop import run_assistant
"""
