# This file was developed with AI assistance.
"""
Server-side simulation state — shared across callbacks and worker threads.

Lives in module scope: Dash runs single-process, the poll callback needs to
read what a background thread wrote. simulation.py writes PHYSICAL_RESOURCES,
physical_model.py reads it.

Example: SIMULATION_RESULTS['s1'] = results  →  poll callback picks it up
"""

import threading
from typing import Any, Dict

SIMULATION_RESULTS: dict = {}  # prefix → results dict when done
SIMULATION_ERRORS: dict = {}  # prefix → error message if failed
SIMULATION_RUNNING: dict = {}  # prefix → True while a thread is active
SIMULATION_QUEUE: list = []  # param dicts waiting to run
QUEUE_LOCK = threading.Lock()
STATE_MODELS: Dict[str, Any] = {}
PHYSICAL_RESOURCES: Dict[str, Dict[str, list]] = {}  # prefix → stationary/moving
SIMULATION_PROGRESS: Dict[str, Any] = {}  # prefix → running v2 simulation (T-0208)
# prefix → {"label", "mode", "schedule_name"} of a started or queued column (T-0218)
COLUMN_INFO: Dict[str, Dict[str, Any]] = {}
