"""DAG figure builder for the pipeline overview."""

from __future__ import annotations

import plotly.graph_objects as go

from ofact.env.data_integration.config import META_PIPELINE_CONFIG

_DAG_LABEL_MAP: dict[str, str] = {
    **{
        n["key"]: n["label"]
        for n in META_PIPELINE_CONFIG.get("general_nodes", [])
        if n.get("label")
    },
    **META_PIPELINE_CONFIG.get("source_stage_labels", {}),
}

GEN_NODE_TO_COL: dict[str, str] = {
    n["key"]: n["col"] for n in META_PIPELINE_CONFIG.get("general_nodes", [])
}

# ── Status → fill colour (None = use node default) ────────────────────────────
_STATUS_COLORS: dict[str, str | None] = {
    "idle": None,
    "running": "#d4a017",
    "done": "#1e8449",
    "error": "#c0392b",
    "skipped": "#7f8c8d",  # neutral grey — module not configured / not implemented
    "review-pending": "#8e44ad",  # purple — waiting for the subtype review (ADR 0041)
}

_NODE_PREREQ: dict[str, str] = {
    "RawPreprocessing": "Adapter",
    "Standardization": "RawPreprocessing",
    "Preprocessing": "Standardization",
    "Aggregation": "Preprocessing",
    "ObjectsCollection": "Aggregation",
    "StateModelCreation": "ObjectsCollection",
    "StateModelUpdate": "ObjectsCollection",
    "ProcessModelUpdate": "StateModelCreation",
    "StateModelRefinement": "StateModelCreation",
    "ControlModelCreation": "StateModelRefinement",
    "ControlModelUpdate": "StateModelRefinement",
    "ValidationAndVerification": "StateModelRefinement",
}


def _is_locked(key: str, exec_state: dict) -> bool:
    """True when the prerequisite step has not yet finished (or been skipped)."""
    prereq = _NODE_PREREQ.get(key)
    if prereq is None:
        return False
    # "skipped" counts as satisfied — the step ran but had nothing to do
    return exec_state.get(prereq, "idle") not in ("done", "skipped")


def dag_label(s: str) -> str:
    """Public display label for a node key."""
    return _DAG_LABEL_MAP.get(s, s)


_dag_label = dag_label  # backward-compat alias


def _live_color(default: str, key: str, exec_state: dict) -> str:
    status = exec_state.get(key, "idle")
    c = _STATUS_COLORS.get(status)
    return c if c else default


# ── Status legend definition ──────────────────────────────────────────────────

_LEGEND_ITEMS: list[tuple[str | None, str]] = [
    (None, "Idle"),
    ("#d4a017", "Running"),
    ("#1e8449", "Done"),
    ("#c0392b", "Error"),
    ("#7f8c8d", "Skipped"),
]


def _add_legend(shapes: list, annots: list, plot_h: int, margin_b: int) -> None:
    LY = -(margin_b * 0.50) / plot_h
    BH = (margin_b * 0.18) / plot_h
    BW = 0.011
    GAP = 0.004
    PAD = 0.005

    shapes.append(
        dict(
            type="rect",
            xref="paper",
            yref="paper",
            x0=0.0,
            y0=LY - BH - PAD,
            x1=1.0,
            y1=LY + BH + PAD,
            fillcolor="rgba(240,243,247,0.96)",
            line=dict(color="#dce1e7", width=1),
            layer="above",
        )
    )

    annots.append(
        dict(
            xref="paper",
            yref="paper",
            x=0.01,
            y=LY,
            text="<b>Node Status</b>",
            showarrow=False,
            font=dict(size=11, color="#555", family="Segoe UI, Arial, sans-serif"),
            xanchor="left",
            yanchor="middle",
        )
    )

    x_start = 0.13
    x_step = 0.095

    for i, (color, label) in enumerate(_LEGEND_ITEMS):
        xb = x_start + i * x_step
        fc = color if color else "#d5d8dc"
        shapes.append(
            dict(
                type="rect",
                xref="paper",
                yref="paper",
                x0=xb,
                y0=LY - BH,
                x1=xb + BW,
                y1=LY + BH,
                fillcolor=fc,
                opacity=0.90,
                line=dict(color="rgba(0,0,0,0.12)", width=0.5),
                layer="above",
            )
        )
        annots.append(
            dict(
                xref="paper",
                yref="paper",
                x=xb + BW + GAP,
                y=LY,
                text=label,
                showarrow=False,
                font=dict(
                    size=11, color="#2c3e50", family="Segoe UI, Arial, sans-serif"
                ),
                xanchor="left",
                yanchor="middle",
            )
        )

    xb_lock = x_start + len(_LEGEND_ITEMS) * x_step
    annots.append(
        dict(
            xref="paper",
            yref="paper",
            x=xb_lock + BW / 2,
            y=LY,
            text="🔒",
            showarrow=False,
            font=dict(size=12),
            xanchor="center",
            yanchor="middle",
        )
    )
    annots.append(
        dict(
            xref="paper",
            yref="paper",
            x=xb_lock + BW + GAP,
            y=LY,
            text="Locked",
            showarrow=False,
            font=dict(size=11, color="#2c3e50", family="Segoe UI, Arial, sans-serif"),
            xanchor="left",
            yanchor="middle",
        )
    )


# ── Main figure builder ───────────────────────────────────────────────────────


def build_dag_figure(src_records: list, exec_state: dict | None = None) -> go.Figure:  # noqa: C901
    """Build the DAG: source label boxes + Edit/Run split zones on actionable nodes."""
    exec_state = exec_state or {}

    layout = META_PIPELINE_CONFIG
    SRC_STAGES = layout.get("source_stages", [])
    gen_nodes = layout.get("general_nodes", [])
    gen_edges_cfg = layout.get("general_edges", [])

    sources = [
        r
        for r in (src_records or [])
        if r.get("source")
        and str(r.get("source", "")).strip() not in ("", "nan", "None")
    ]

    if not sources:
        fig = go.Figure()
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="<i>No data sources defined yet.</i>",
            showarrow=False,
            font=dict(size=13, color="#888"),
        )
        fig.update_layout(
            height=100,
            margin=dict(l=10, r=10, t=8, b=8),
            plot_bgcolor="#f0f3f7",
            paper_bgcolor="#f0f3f7",
            xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        )
        return fig

    N, NW, NH = len(sources), 2.75, 0.82
    VGAP, XSTEP = 1.00, 2.75 + 0.45
    SRC_NW = 1.8
    HGAP = 0.45
    n_stage_cols = len(SRC_STAGES)

    src_col_x = [0.0]
    for j in range(n_stage_cols):
        src_col_x.append(SRC_NW / 2 + HGAP + NW / 2 + j * XSTEP)

    src_row_y = [-(i * (NH + VGAP)) for i in range(N)]
    cy = sum(src_row_y) / N

    gx0, gxd = src_col_x[n_stage_cols] + XSTEP + 1.2, XSTEP + 0.25
    POFF = NH + 0.65

    GEN: dict[str, tuple[float, float]] = {
        n["key"]: (gx0 + n.get("x_col", 0) * gxd, cy + n.get("y_row", 0) * POFF)
        for n in gen_nodes
    }

    entry_nodes = [n for n in gen_nodes if n.get("source_entry", False)] or [
        min(gen_nodes, key=lambda n: (n.get("x_col", 0), abs(n.get("y_row", 0))))
    ]
    oc_x, oc_y = GEN[entry_nodes[0]["key"]]

    C_SRC, C_STAGE, C_GEN = "#34495e", "#1a6fa8", "#6c3483"

    source_labels: list[tuple] = []  # (cx, cy, name, color)
    action_nodes: list[tuple] = []  # (cx, cy, label, sublabel, color, ntype, src_name)

    for i, src in enumerate(sources):
        y = src_row_y[i]
        src_name = str(src.get("source", ""))
        source_labels.append((src_col_x[0], y, src_name, C_SRC))

        for j, st in enumerate(SRC_STAGES):
            val = str(src.get(st, "") or "").strip()
            val = "" if val in ("nan", "None", "NaN") else val[:18]
            stage_color = _live_color(C_STAGE, "Preprocessing", exec_state)
            action_nodes.append(
                (src_col_x[j + 1], y, st, val, stage_color, "stage", src_name)
            )

    for node in gen_nodes:
        gx, gy = GEN[node["key"]]
        action_nodes.append(
            (
                gx,
                gy,
                node["key"],
                "",
                _live_color(C_GEN, node["key"], exec_state),
                "general",
                "",
            )
        )

    # ── Edges ─────────────────────────────────────────────────────────────────
    edges: list[tuple[float, float, float, float]] = []
    for i in range(N):
        y = src_row_y[i]
        edges.append((src_col_x[0] + SRC_NW / 2, y, src_col_x[1] - NW / 2, y))
        for j in range(1, n_stage_cols):
            edges.append((src_col_x[j] + NW / 2, y, src_col_x[j + 1] - NW / 2, y))
        edges.append((src_col_x[n_stage_cols] + NW / 2, y, oc_x - NW / 2, oc_y))
    for edge in gen_edges_cfg:
        x0, y0 = GEN[str(edge[0])]
        x1, y1 = GEN[str(edge[1])]
        edges.append((x0 + NW / 2, y0, x1 - NW / 2, y1))

    # ── Shapes + annotations ──────────────────────────────────────────────────
    shapes, annots = [], []

    for cx, cy_n, name, color in source_labels:
        shapes.append(
            dict(
                type="rect",
                x0=cx - SRC_NW / 2,
                y0=cy_n - NH / 2,
                x1=cx + SRC_NW / 2,
                y1=cy_n + NH / 2,
                fillcolor=color,
                opacity=0.85,
                line=dict(color="#2c3e50", width=1.5),
                layer="below",
            )
        )
        annots.append(
            dict(
                x=cx,
                y=cy_n,
                text=f"<b>{name}</b>",
                showarrow=False,
                font=dict(color="white", size=11, family="Segoe UI, Arial, sans-serif"),
                align="center",
                xanchor="center",
                yanchor="middle",
            )
        )

    for cx, cy_n, label, sublabel, color, *_ in action_nodes:
        locked = _is_locked(label, exec_state)
        opacity = 0.28 if locked else 0.90

        shapes.append(
            dict(
                type="rect",
                x0=cx - NW / 2,
                y0=cy_n - NH / 2,
                x1=cx + NW / 2,
                y1=cy_n + NH / 2,
                fillcolor=color,
                opacity=opacity,
                line=dict(color="white", width=1.2),
                layer="below",
            )
        )

        split_x = cx - NW / 2 + NW * 0.75
        shapes.append(
            dict(
                type="line",
                x0=split_x,
                y0=cy_n - NH / 2 + 0.04,
                x1=split_x,
                y1=cy_n + NH / 2 - 0.04,
                line=dict(color="rgba(255,255,255,0.5)", width=1, dash="dot"),
                layer="below",
            )
        )

        lx = cx - NW * 0.10
        annots.append(
            dict(
                x=lx,
                y=cy_n + (0.12 if sublabel else 0),
                text=f"<b>{dag_label(label)}</b>",
                showarrow=False,
                font=dict(color="white", size=11, family="Segoe UI, Arial, sans-serif"),
                align="center",
                xanchor="center",
                yanchor="middle",
            )
        )
        if sublabel:
            annots.append(
                dict(
                    x=lx,
                    y=cy_n - 0.20,
                    text=f"<i>{sublabel}</i>",
                    showarrow=False,
                    font=dict(
                        color="rgba(255,255,255,0.78)",
                        size=8,
                        family="Segoe UI, Arial, sans-serif",
                    ),
                    align="center",
                    xanchor="center",
                    yanchor="middle",
                )
            )

        if locked:
            prereq_label = dag_label(_NODE_PREREQ.get(label, ""))
            annots.append(
                dict(
                    x=cx + NW / 2 - NW * 0.11,
                    y=cy_n,
                    text="🔒",
                    showarrow=False,
                    font=dict(size=11),
                    align="center",
                    xanchor="center",
                    yanchor="middle",
                    hovertext=f"Run '{prereq_label}' first",
                )
            )
        else:
            annots.append(
                dict(
                    x=cx + NW / 2 - NW * 0.11,
                    y=cy_n,
                    text="▶",
                    showarrow=False,
                    font=dict(color="rgba(255,255,255,0.9)", size=12),
                    align="center",
                    xanchor="center",
                    yanchor="middle",
                )
            )

    for x0, y0, x1, y1 in edges:
        annots.append(
            dict(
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
                arrowwidth=1.6,
                arrowcolor="#8fa8c0",
                showarrow=True,
                text="",
            )
        )

    # ── Figure dimensions & legend ────────────────────────────────────────────
    all_y = [s[1] for s in source_labels] + [n[1] for n in action_nodes]
    all_x = [s[0] for s in source_labels] + [n[0] for n in action_nodes]
    y_min, y_max = min(all_y) - NH * 1.9, max(all_y) + NH * 1.9
    x_min, x_max = min(all_x) - SRC_NW, max(all_x) + NW

    plot_h = max(int((y_max - y_min) * 63), 240)
    margin_b = max(58, int(plot_h * 0.13))

    # Legend is added to shapes/annots BEFORE fig.update_layout
    _add_legend(shapes, annots, plot_h, margin_b)

    # ── Figure & click-zone traces ────────────────────────────────────────────
    fig = go.Figure()

    # Source label → full-width click zone (edit)
    for cx, cy_n, name, color in source_labels:
        cd = [["source", name, name, "edit"]] * 5
        fig.add_trace(
            go.Scatter(
                x=[
                    cx - SRC_NW / 2,
                    cx + SRC_NW / 2,
                    cx + SRC_NW / 2,
                    cx - SRC_NW / 2,
                    cx - SRC_NW / 2,
                ],
                y=[
                    cy_n - NH / 2,
                    cy_n - NH / 2,
                    cy_n + NH / 2,
                    cy_n + NH / 2,
                    cy_n - NH / 2,
                ],
                fill="toself",
                fillcolor="rgba(0,0,0,0.001)",
                line=dict(color="rgba(0,0,0,0)", width=1),
                mode="lines",
                customdata=cd,
                hovertemplate=(
                    f"<b>{name}</b><br>✏️ Click to edit source<extra></extra>"
                ),
                hoveron="fills",
                showlegend=False,
                name=f"src_{name}",
            )
        )

    # Action nodes → LEFT zone (edit) + RIGHT zone (run)
    for cx, cy_n, label, sublabel, color, ntype, src_name in action_nodes:
        x0_ = cx - NW / 2
        x1_ = cx + NW / 2
        y0_ = cy_n - NH / 2
        y1_ = cy_n + NH / 2
        sx = x0_ + NW * 0.75

        cd_edit = [[ntype, label, src_name, "edit"]] * 5
        fig.add_trace(
            go.Scatter(
                x=[x0_, sx, sx, x0_, x0_],
                y=[y0_, y0_, y1_, y1_, y0_],
                fill="toself",
                fillcolor="rgba(0,0,0,0.001)",
                line=dict(color="rgba(0,0,0,0)", width=1),
                mode="lines",
                customdata=cd_edit,
                hovertemplate=(
                    f"<b>{dag_label(label)}</b><br>✏️ Click to edit<extra></extra>"
                ),
                hoveron="fills",
                showlegend=False,
                name=f"{label}_edit",
            )
        )

        cd_run = [[ntype, label, src_name, "run"]] * 5
        fig.add_trace(
            go.Scatter(
                x=[sx, x1_, x1_, sx, sx],
                y=[y0_, y0_, y1_, y1_, y0_],
                fill="toself",
                fillcolor="rgba(0,0,0,0.001)",
                line=dict(color="rgba(0,0,0,0)", width=1),
                mode="lines",
                customdata=cd_run,
                hovertemplate=(
                    f"<b>{dag_label(label)}</b><br>▶ Click to run<extra></extra>"
                ),
                hoveron="fills",
                showlegend=False,
                name=f"{label}_run",
            )
        )

    fig.update_layout(
        shapes=shapes,
        annotations=annots,
        height=plot_h + margin_b,
        margin=dict(l=10, r=10, t=6, b=margin_b),
        dragmode=False,
        clickmode="event",
        xaxis=dict(
            range=[x_min, x_max],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            fixedrange=True,
        ),
        yaxis=dict(
            range=[y_min, y_max],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            fixedrange=True,
        ),
        plot_bgcolor="#f0f3f7",
        paper_bgcolor="#f0f3f7",
    )

    # ── Source label centre markers ───────────────────────────────────────────
    for cx, cy_n, name, color in source_labels:
        fig.add_trace(
            go.Scatter(
                x=[cx],
                y=[cy_n],
                mode="markers",
                marker=dict(
                    size=50,
                    color="rgba(0,0,0,0.001)",
                    symbol="square",
                    line=dict(width=0),
                ),
                customdata=[["source", name, name, "edit"]],
                hovertemplate=(
                    f"<b>{name}</b><br>✏️ Click to edit source<extra></extra>"
                ),
                showlegend=False,
                name=f"src_{name}_c",
            )
        )

    # ── Action-node centre markers (edit left · run right) ────────────────────
    for cx, cy_n, label, sublabel, color, ntype, src_name in action_nodes:
        x0_ = cx - NW / 2
        x1_ = cx + NW / 2
        y0_ = cy_n - NH / 2
        y1_ = cy_n + NH / 2
        sx = x0_ + NW * 0.75
        cy_m = (y0_ + y1_) / 2
        cx_e = (x0_ + sx) / 2
        cx_r = (sx + x1_) / 2

        fig.add_trace(
            go.Scatter(
                x=[cx_e],
                y=[cy_m],
                mode="markers",
                marker=dict(
                    size=40,
                    color="rgba(0,0,0,0.001)",
                    symbol="square",
                    line=dict(width=0),
                ),
                customdata=[[ntype, label, src_name, "edit"]],
                hovertemplate=(
                    f"<b>{dag_label(label)}</b><br>✏️ Click to edit<extra></extra>"
                ),
                showlegend=False,
                name=f"{label}_edit_c",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[cx_r],
                y=[cy_m],
                mode="markers",
                marker=dict(
                    size=20,
                    color="rgba(0,0,0,0.001)",
                    symbol="square",
                    line=dict(width=0),
                ),
                customdata=[[ntype, label, src_name, "run"]],
                hovertemplate=(
                    f"<b>{dag_label(label)}</b><br>▶ Click to run<extra></extra>"
                ),
                showlegend=False,
                name=f"{label}_run_c",
            )
        )

    return fig
