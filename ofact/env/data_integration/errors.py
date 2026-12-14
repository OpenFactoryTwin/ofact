# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the error type for data and spec mismatches of the pipeline (ADR 0059).

A ``PipelineDataError`` is raised where the event data or the pipeline spec make
a step fail. Its message names what is wrong, where, and what to do, so the user
sees the cause instead of a stack trace from the domain core.

Usage example:
    from ofact.env.data_integration.errors import PipelineDataError
    raise PipelineDataError(
        what="Process Execution 910 has no Process",
        where="source 'executions'",
        fix="map the column with the process names in the pipeline spec",
    )
"""


class PipelineDataError(Exception):
    """A step failed because of the event data or the pipeline spec.

    Args:
        what: What is wrong.
        where: Where it was found (source, column, Process Execution ID).
        fix: What the user can do about it.
    """

    def __init__(self, what: str, where: str, fix: str) -> None:
        self.what = what
        self.where = where
        self.fix = fix
        super().__init__(f"{what} ({where}) — {fix}.")
