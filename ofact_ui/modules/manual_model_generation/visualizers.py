# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
Pure visualizer functions – zero Dash/callback dependencies.
Input:  state_model  (available after ProcessModelUpdate)
Output: plotly.graph_objects.Figure
"""

from __future__ import annotations

from collections import defaultdict

import plotly.graph_objects as go

from styles import (
    ANTHRACITE,
    BG_PLOT,
    BG_TBL_EVEN,
    BG_TBL_HDR_COL,
    COL_ARROW,
    COL_NODE,
    GREY_LIGHT,
    WHITE,
)

from .process_editing import predecessor_group_summary


# ── Helpers ────────────────────────────────────────────────────────────────────


def _name(obj) -> str:
    return getattr(obj, "name", None) or str(obj)


def _empty(msg: str = "No data available") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=msg,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=13, color=GREY_LIGHT),
    )
    fig.update_layout(
        height=220,
        plot_bgcolor=BG_PLOT,
        paper_bgcolor=WHITE,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


def _vap_processes(state_model) -> list:
    from ofact.twin.state_model.processes import ValueAddedProcess

    return [
        p for p in state_model.get_all_processes() if isinstance(p, ValueAddedProcess)
    ]


def _fmt_list(items: list[str], limit: int = 4) -> str:
    if not items:
        return "–"
    shown = items[:limit]
    rest = len(items) - limit
    return ", ".join(shown) + (f" (+{rest})" if rest > 0 else "")


# ── Sugiyama Layout (barycentric crossing minimisation) ────────────────────────


def _sugiyama_layout(processes: list) -> dict[str, tuple[float, float]]:
    """
    Layered graph layout with edge-crossing minimisation.

    Steps:
      1. Layer assignment  – longest-path BFS from roots
      2. Crossing reduction – 10 forward/backward barycentric sweeps
      3. Coordinate assignment

    Returns: dict[node_name -> (x, y)]
    """
    name_to_proc = {_name(p): p for p in processes}
    all_names = [_name(p) for p in processes]

    # ── 1. Layer assignment ───────────────────────────────────────────────────
    is_successor: set[str] = set()
    for p in processes:
        for s in getattr(p, "successors", []) or []:
            if s is not None:
                is_successor.add(_name(s))

    roots = [n for n in all_names if n not in is_successor] or [all_names[0]]

    layer: dict[str, int] = {}
    queue = [(r, 0) for r in roots]
    while queue:
        node, lvl = queue.pop(0)
        layer[node] = max(layer.get(node, 0), lvl)
        proc = name_to_proc.get(node)
        for s in (getattr(proc, "successors", []) or []) if proc else []:
            if s is not None:
                queue.append((_name(s), lvl + 1))
    for n in all_names:
        layer.setdefault(n, 0)

    per_layer: dict[int, list[str]] = defaultdict(list)
    for n, lvl in layer.items():
        per_layer[lvl].append(n)
    for lvl in per_layer:
        per_layer[lvl].sort()  # deterministic initial order

    max_lvl = max(per_layer) if per_layer else 0

    # ── 2. Edge list ──────────────────────────────────────────────────────────
    edges: list[tuple[str, str]] = [
        (_name(p), _name(s))
        for p in processes
        for s in (getattr(p, "successors", []) or [])
        if s is not None
    ]

    # ── 3. Barycentric crossing minimisation (10 forward + backward sweeps) ──
    for _ in range(10):
        # forward: order each layer by avg. position of predecessors
        for lvl in range(1, max_lvl + 1):
            prev_pos = {n: i for i, n in enumerate(per_layer[lvl - 1])}
            bary: dict[str, float] = {}
            for node in per_layer[lvl]:
                preds = [src for src, dst in edges if dst == node and src in prev_pos]
                bary[node] = (
                    sum(prev_pos[p] for p in preds) / len(preds)
                    if preds
                    else float(per_layer[lvl].index(node))
                )
            per_layer[lvl].sort(key=lambda n: bary[n])

        # backward: order each layer by avg. position of successors
        for lvl in range(max_lvl - 1, -1, -1):
            if (lvl + 1) not in per_layer:
                continue
            next_pos = {n: i for i, n in enumerate(per_layer[lvl + 1])}
            bary = {}
            for node in per_layer[lvl]:
                succs = [dst for src, dst in edges if src == node and dst in next_pos]
                bary[node] = (
                    sum(next_pos[s] for s in succs) / len(succs)
                    if succs
                    else float(per_layer[lvl].index(node))
                )
            per_layer[lvl].sort(key=lambda n: bary[n])

    # ── 4. Coordinate assignment ──────────────────────────────────────────────
    pos: dict[str, tuple[float, float]] = {}
    for lvl, nodes in per_layer.items():
        n = len(nodes)
        for i, node in enumerate(nodes):
            pos[node] = (lvl * 3.5, -(i - (n - 1) / 2) * 2.2)

    return pos


# ── 1. Priority Chart ────────────────────────────────────────────────────


def get_process_network_figure(state_model) -> go.Figure:
    """Directed graph with Sugiyama layout (crossing-minimised)."""
    processes = _vap_processes(state_model)
    if not processes:
        return _empty("No ValueAddedProcess objects found.")

    pos = _sugiyama_layout(processes)

    fig = go.Figure()

    for p in processes:
        pn = _name(p)
        if pn not in pos:
            continue
        x0, y0 = pos[pn]
        for s in getattr(p, "successors", []) or []:
            if s is None:
                continue
            sn = _name(s)
            if sn not in pos:
                continue
            x1, y1 = pos[sn]
            fig.add_annotation(
                ax=x0,
                ay=y0,
                x=x1,
                y=y1,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                arrowhead=2,
                arrowsize=1.0,
                arrowwidth=1.8,
                arrowcolor=COL_ARROW,
                showarrow=True,
                text="",
            )

    node_names = list(pos.keys())
    node_x = [pos[n][0] for n in node_names]
    node_y = [pos[n][1] for n in node_names]

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_names,
            # Stable node key for clickData and right-click payloads; text is display-only
            customdata=node_names,
            textposition="top center",
            textfont=dict(size=10),
            marker=dict(size=26, color=COL_NODE, line=dict(color=WHITE, width=2.5)),
            hovertemplate="<b>%{text}</b><extra></extra>",
            showlegend=False,
        )
    )

    y_vals = [v[1] for v in pos.values()]
    x_vals = [v[0] for v in pos.values()]

    fig.update_layout(
        title=dict(text="Priority Chart", font=dict(size=14)),
        height=max(300, int((max(y_vals) - min(y_vals) + 4) * 70)),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[min(x_vals) - 1.5, max(x_vals) + 2.5],
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[min(y_vals) - 2, max(y_vals) + 2.5],
        ),
        plot_bgcolor=BG_PLOT,
        paper_bgcolor=WHITE,
        margin=dict(l=10, r=10, t=45, b=10),
    )
    return fig


# ── 2. Process Overview Table ──────────────────────────────────────────────────


def get_process_overview_table(state_model) -> go.Figure:
    """
    Rows = ValueAddedProcesses
    Columns: Process | Predecessors | Successors. Predecessors keep their
    CNF group semantics: one line per alternative group (see
    ``predecessor_group_summary``).
    """
    processes = _vap_processes(state_model)
    if not processes:
        return _empty("No ValueAddedProcess objects found.")

    proc_col, pred_col, succ_col = [], [], []

    for p in processes:
        proc_col.append(f"<b>{_name(p)}</b>")

        # ── Predecessors (CNF: one line per alternative group) ──────────────
        group_lines = predecessor_group_summary(p)
        pred_col.append("<br>".join(group_lines) if group_lines else "–")

        # ── Successors ──────────────────────────────────────────────────────
        succ_col.append(
            _fmt_list(
                [
                    _name(s)
                    for s in (getattr(p, "successors", []) or [])
                    if s is not None
                ]
            )
        )

    n_rows = len(processes)
    columns = ["Process", "Predecessors", "Successors"]
    col_values = [proc_col, pred_col, succ_col]

    row_colors = [BG_TBL_EVEN if i % 2 == 0 else WHITE for i in range(n_rows)]
    fill_colors = [[BG_TBL_HDR_COL] * n_rows] + [row_colors] * (len(columns) - 1)

    fig = go.Figure(
        go.Table(
            columnwidth=[160, 240, 240],
            header=dict(
                values=[f"<b>{c}</b>" for c in columns],
                fill_color=ANTHRACITE,
                font=dict(color=WHITE, size=11),
                align="center",
                height=36,
            ),
            cells=dict(
                values=col_values,
                fill_color=fill_colors,
                align=["left"] + ["left"] * (len(columns) - 1),
                font=dict(size=10),
                height=64,
            ),
        )
    )

    fig.update_layout(
        height=max(280, n_rows * 64 + 70),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return fig
