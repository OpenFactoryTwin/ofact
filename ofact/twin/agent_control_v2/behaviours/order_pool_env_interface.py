# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is a deprecation stub for the former Order Pool Agent env-interface shim.

The cyclic polling shim ``OrderPoolEnvInterfaceBehaviour`` was removed in
T-0056 (ADR 0011): its trigger role is replaced by the WAIT state's
periodic-tick fallback in ``OrderPoolReleaseFSMBehaviour``
(``behaviours/order_pool.py``), and its intake/dispatch role by the
INITIALISE state plus the 10-state release FSM. No class is defined here and
``agents/order_pool.py`` no longer imports this module -- it is kept only as a
marker so stale references surface as an empty module rather than an import
error. Remove this file once the last external reference is gone.
"""

# Intentionally empty: the polling shim was removed in T-0056 (ADR 0011).
