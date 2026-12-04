# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the engine-level standalone entry of scenario_analytics.

Thin alias over ``run_standalone`` so Port 8051 has exactly one entry
point: SM layout + AN callbacks + factory_visualization callbacks backing
the shared physical-model modal (ADR 0007/0016).

Usage example:
    python ofact_ui/modules/scenario_analytics/app.py
"""

import os
import sys

import nest_asyncio

nest_asyncio.apply()  # noqa: E402

_sa_dir = os.path.dirname(os.path.abspath(__file__))
_ofact_ui_dir = os.path.normpath(os.path.join(_sa_dir, "..", ".."))
_repo_root = os.path.dirname(_ofact_ui_dir)

for _path in (_repo_root, _ofact_ui_dir):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from ofact_ui.modules.scenario_analytics.run_standalone import app  # noqa: E402

if __name__ == "__main__":
    app.run(debug=True, port=8051)
