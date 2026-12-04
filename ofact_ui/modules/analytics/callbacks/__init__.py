# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Analytics callback modules (ADR 0007).

Each submodule registers its callbacks via a ``register(ctx)`` function
that takes the shared ``Ctx`` produced by ``CallbackFactory``.
"""
