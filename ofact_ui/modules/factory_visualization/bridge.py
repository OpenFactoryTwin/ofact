# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the StateModel→view-model extraction (bridge) for factory_visualization.

``extract_resources`` turns a ``StateModel`` into the ``state:init`` snapshot
shape consumed by the React microfrontend: stationary resources with grid
fallback positions and moving resources with staggered route offsets. Moved
from the legacy ``physical_model`` package (ADR 0016); logic and
``[bridge]`` console output are kept verbatim.

Usage example:
    from ofact_ui.modules.factory_visualization.bridge import extract_resources

    snapshot = extract_resources(state_model)  # {"stationary": [...], "moving": [...]}
"""

from __future__ import annotations

from ofact.twin.state_model.model import StateModel

DEFAULT_DIMS: dict[str, dict] = {
    "Warehouse": {"w": 2.5, "h": 2.0},
    "Storage": {"w": 2.0, "h": 2.0},
    "WorkStation": {"w": 2.0, "h": 2.0},
    "ConveyorBelt": {"w": 3.0, "h": 1.0},
    "ActiveMovingResource": {"w": 0.8, "h": 0.8},
    "PassiveMovingResource": {"w": 0.8, "h": 0.8},
}

_GRID_COLS = 4
_GRID_X_STEP = 4.0
_GRID_Y_STEP = 3.5
_GRID_OFFSET = (1.0, 1.0)


# ── Helper functions ──────────────────────────────────────────────────────────


def _auto_grid_position(idx: int) -> tuple[float, float]:
    """Return the idx-th auto-grid slot for resources without a position."""
    col = idx % _GRID_COLS
    row = idx // _GRID_COLS
    return (
        _GRID_OFFSET[0] + col * _GRID_X_STEP,
        _GRID_OFFSET[1] + row * _GRID_Y_STEP,
    )


def _extract_position(resource) -> tuple[float, float] | None:
    """Extract (x, y) from a resource object, or None when unset.

    Call chain:
        1. resource.get_position()  →  tuple[int, int]  (via PhysicalBody._position)
        2. resource.position        →  tuple[int, int]  (property fallback)

    (0, 0) is the PhysicalBody default and is ignored.
    """
    pos = None

    get_pos_fn = getattr(resource, "get_position", None)
    if callable(get_pos_fn):
        try:
            pos = get_pos_fn()
        except Exception:
            pass

    if pos is None:
        pos = getattr(resource, "position", None)

    if isinstance(pos, (tuple, list)) and len(pos) >= 2:
        try:
            x, y = float(pos[0]), float(pos[1])
            if x != 0.0 or y != 0.0:  # (0, 0) = uninitialized default
                return x, y
        except (TypeError, ValueError):
            pass

    return None


# ── Editor view ────────────────────────────────────────────────────────────────


def extract_resources(state_model: StateModel | None) -> dict[str, list]:
    """Extract stationary and moving resources for the layout view.

    StateModel API:
        state_model.get_stationary_resources()      → list[StationaryResource]
        state_model.get_non_stationary_resources()  → list[NonStationaryResource]

    Resource attributes (from DigitalTwinObject / Entity):
        res.identification  → int
        res.name            → str
        res.get_position()  → tuple[int, int]
    """
    stationary: list[dict] = []
    moving: list[dict] = []

    if state_model is None:
        return {"stationary": stationary, "moving": moving}

    # ── stationary resources ──────────────────────────────────────────────────
    stat_idx = 0
    for res in state_model.get_stationary_resources():
        class_name = type(res).__name__
        dims = DEFAULT_DIMS.get(class_name, {"w": 2.0, "h": 2.0})

        pos = _extract_position(res)
        if pos:
            x, y = pos
        else:
            x, y = _auto_grid_position(stat_idx)
            stat_idx += 1

        stationary.append(
            {
                "id": str(res.identification),
                "label": str(res.name),
                "type": class_name,
                "x": round(x, 2),
                "y": round(y, 2),
                "w": dims["w"],
                "h": dims["h"],
            }
        )

    # ── moving resources ──────────────────────────────────────────────────────
    for res in state_model.get_non_stationary_resources():
        moving.append(
            {
                "id": str(res.identification),
                "label": str(res.name),
                "type": type(res).__name__,
                "route_offset": round(len(moving) * 0.33 % 1.0, 2),
            }
        )

    print(f"[bridge] Editor: {len(stationary)} stationär + {len(moving)} beweglich")
    for resource in stationary:
        print(resource["label"], ":", resource["x"], resource["y"])
    return {"stationary": stationary, "moving": moving}
