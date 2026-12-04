"""order_pool — order pool upload, viewer modal and card/table builders."""

import base64
import io

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, State, dash_table, dcc, html, no_update
from dash.exceptions import PreventUpdate

from modules.scenario_analytics.utils.colors import hex_to_rgba
from modules.shared.context import Ctx
from modules.shared.helpers import get_scenario_path


def register(ctx: Ctx):
    for prefix in ctx.prefixes:
        _register_order_pool_upload(ctx, prefix)
    _register_order_pool_viewer_callbacks(ctx)


# ── Upload ────────────────────────────────────────────────────────────────────


def _register_order_pool_upload(ctx: Ctx, prefix: str):
    # The order notifications dropdown lives in the Scenario Creation
    # Sales Area; the upload-order-pool section no longer exists.
    _GREEN = {"border": "2px solid #198754", "borderRadius": "6px"}
    _DEFAULT = {}

    @ctx.app.callback(
        Output(f"upload-{prefix}-avisierungen-status", "children"),
        Output(f"{prefix}-order-pool-store", "data"),
        Output(f"{prefix}-view-order-pool-btn", "disabled"),
        Output(f"{prefix}-avisierungen-wrapper", "style"),
        Input(f"{prefix}-avisierungen-dropdown", "value"),
        State("sa-settings-state-store", "data"),
        prevent_initial_call=True,
    )
    def on_avisierungen_select(filename, settings_state, _pfx=prefix, _ctx=ctx):
        if not filename:
            raise PreventUpdate

        scenario_path = get_scenario_path(_ctx.projects_base, settings_state)
        if scenario_path is None:
            _ctx.logger.warning(f"[{_pfx}] No project selected")
            return no_update, None, True, _DEFAULT

        file_path = scenario_path / "models" / "state" / "order" / filename
        if not file_path.exists():
            return no_update, None, True, _DEFAULT

        try:
            with open(file_path, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
            contents = (
                "data:application/vnd.openxmlformats-officedocument"
                f".spreadsheetml.sheet;base64,{encoded}"
            )
            data = _parse_avisierungen(contents, filename)
            if data.get("error"):
                return no_update, None, True, _DEFAULT
            _ctx.logger.info(f"[{_pfx}] ✅ Avisierungen loaded: {filename}")
            return no_update, data, False, _GREEN
        except Exception:
            _ctx.logger.exception(f"Avisierungen read error [{_pfx}]")
            return no_update, None, True, _DEFAULT


# ── Viewer modal ──────────────────────────────────────────────────────────────


def _register_order_pool_viewer_callbacks(ctx: Ctx):
    prefixes = ctx.prefixes

    @ctx.app.callback(
        Output("sa-order-pool-viewer-modal", "is_open"),
        Output("sa-order-pool-viewer-current-prefix", "data"),
        [
            Input(f"{p}-view-order-pool-btn", "n_clicks", allow_optional=True)
            for p in prefixes
        ]
        + [Input("sa-order-pool-modal-close", "n_clicks")],
        State("sa-order-pool-viewer-modal", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_modal(*args):
        """Open the modal only on a real click (E-003 guard).

        The renderer fires ``n_clicks=0`` once per dynamically mounted
        button (initial value, not a click — ``prevent_initial_call``
        covers app load only); that mount dispatch is filtered out.
        """
        from dash import ctx as dash_ctx

        triggered = dash_ctx.triggered_id
        if triggered == "sa-order-pool-modal-close":
            return False, no_update
        clicks = next((t["value"] for t in dash_ctx.triggered), None)
        if not isinstance(clicks, int) or clicks < 1:
            raise PreventUpdate
        for p in prefixes:
            if triggered == f"{p}-view-order-pool-btn":
                return True, p
        raise PreventUpdate

    @ctx.app.callback(
        Output("sa-order-pool-modal-title", "children"),
        Output("sa-op-modal-summary", "children"),
        Output("sa-op-modal-table-container", "children"),
        Input("sa-order-pool-viewer-current-prefix", "data"),
        [State(f"{p}-order-pool-store", "data") for p in prefixes],
        State("sa-scenarios-state-store", "data"),
        prevent_initial_call=True,
    )
    def populate_modal(current_prefix, *args):
        if not current_prefix:
            raise PreventUpdate

        pool_data_list = list(args[: len(prefixes)])
        scenarios_state = args[len(prefixes)] or {}
        idx = prefixes.index(current_prefix) if current_prefix in prefixes else 0
        data = pool_data_list[idx]
        created = scenarios_state.get("created", {})
        info = created.get(current_prefix, {})
        label = info.get("label", current_prefix)
        color_hex = info.get("color", "#0d6efd")

        title = [html.I(className="fas fa-boxes me-2"), f"Order Pool Data — 🕐 {label}"]
        empty_msg = html.Div(
            [
                html.I(className="fas fa-inbox me-2 text-muted"),
                html.Span("No order pool data uploaded yet.", className="text-muted"),
            ],
            className="text-center py-4",
        )

        if not data:
            return title, html.Div(), empty_msg

        summary = _build_order_pool_summary_ui(data.get("summary", {}))
        s1 = data.get("section1", [])
        if not s1:
            return title, summary, empty_msg

        df = pd.DataFrame(s1)
        display_cols = {
            "vorgangsnummer": "Vorgang-Nr.",
            "bestellnummer": "Bestellnummer",
            "typ": "Typ",
            "datum": "Datum",
            "uhrzeit": "Uhrzeit",
            "containernummer": "Container-Nr.",
            "spediteur": "Spediteur",
            "artikel_nr": "Artikel-Nr.",
            "artikel": "Artikel",
            "menge_stueck": "Menge (Stück)",
            "palettenanzahl": "Paletten",
            "abladestelle": "Abladestelle",
            "bemerkungen": "Bemerkungen",
        }
        available = {k: v for k, v in display_cols.items() if k in df.columns}
        df_display = df[list(available.keys())].rename(columns=available)
        records = df_display.to_dict("records")

        title_count = [
            html.I(className="fas fa-boxes me-2"),
            f"Order Pool Data — 🕐 {label}",
            html.Span(
                f"  {len(df_display)} rows × {len(df_display.columns)} columns",
                className="text-muted small ms-2 fw-normal",
            ),
        ]
        return title_count, summary, _build_pool_table(records, df_display, color_hex)

    @ctx.app.callback(
        Output("sa-op-modal-download", "data"),
        Input("sa-op-modal-export-btn", "n_clicks"),
        State("sa-order-pool-viewer-current-prefix", "data"),
        [State(f"{p}-order-pool-store", "data") for p in prefixes],
        State("sa-scenarios-state-store", "data"),
        prevent_initial_call=True,
    )
    def export_csv(n_clicks, current_prefix, *args):
        if not current_prefix:
            raise PreventUpdate
        pool_data_list = list(args[: len(prefixes)])
        scenarios_state = args[len(prefixes)] or {}
        idx = prefixes.index(current_prefix) if current_prefix in prefixes else 0
        data = pool_data_list[idx]
        if not data or not data.get("section1"):
            raise PreventUpdate
        created = scenarios_state.get("created", {})
        label = (
            created.get(current_prefix, {})
            .get("label", current_prefix)
            .replace(":", "-")
        )
        df = pd.DataFrame(data["section1"])
        return dcc.send_data_frame(
            df.to_csv, filename=f"order_pool_{label}.csv", index=False
        )


# ── Builders (pure) ────────────────────────────────────────────────────────────


def _build_pool_table(records: list, df: pd.DataFrame, color_hex: str):
    return dash_table.DataTable(
        id="sa-op-modal-datatable",
        data=records,
        columns=[{"name": col, "id": col, "deletable": False} for col in df.columns],
        page_size=10,
        page_action="native",
        filter_action="native",
        sort_action="native",
        sort_mode="multi",
        style_table={"overflowX": "auto", "minWidth": "100%"},
        style_cell={
            "textAlign": "left",
            "padding": "8px 14px",
            "fontSize": "13px",
            "fontFamily": "inherit",
            "minWidth": "80px",
            "maxWidth": "220px",
            "overflow": "hidden",
            "textOverflow": "ellipsis",
            "border": "1px solid #dee2e6",
        },
        style_header={
            "backgroundColor": hex_to_rgba(color_hex, 0.10),
            "fontWeight": "700",
            "fontSize": "12px",
            "textTransform": "uppercase",
            "letterSpacing": "0.5px",
            "borderBottom": f"2px solid {color_hex}",
            "color": "#212529",
        },
        style_filter={
            "backgroundColor": hex_to_rgba(color_hex, 0.04),
            "fontSize": "12px",
        },
        style_data_conditional=[
            {
                "if": {"row_index": "odd"},
                "backgroundColor": hex_to_rgba(color_hex, 0.03),
            },
            {
                "if": {"filter_query": '{Typ} = "LKW"'},
                "backgroundColor": hex_to_rgba("#198754", 0.05),
            },
            {
                "if": {"state": "selected"},
                "backgroundColor": hex_to_rgba(color_hex, 0.12),
                "border": f"1px solid {color_hex}",
            },
        ],
        tooltip_data=[
            {
                col: {"value": str(row.get(col, "")), "type": "markdown"}
                for col in df.columns
            }
            for row in records
        ],
        tooltip_duration=None,
    )


def _build_order_pool_summary_ui(s: dict) -> html.Div:
    stats = [
        ("Aufträge", s.get("total_orders", 0), "fas fa-clipboard-list text-primary"),
        ("Container", s.get("total_container", 0), "fas fa-ship text-info"),
        ("LKW", s.get("total_lkw", 0), "fas fa-truck text-success"),
        ("Paletten", s.get("total_paletten", 0), "fas fa-pallet text-warning"),
    ]
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.I(className=f"{icon} mb-1"),
                            html.Div(str(val), className="fw-bold"),
                            html.Div(
                                label,
                                className="text-muted",
                                style={"fontSize": "10px"},
                            ),
                        ],
                        className="text-center px-3 border-end"
                        if i < len(stats) - 1
                        else "text-center px-3",
                    )
                    for i, (label, val, icon) in enumerate(stats)
                ],
                className="d-flex justify-content-center py-2",
            ),
            html.Div(
                [
                    html.I(className="fas fa-file-excel me-1 text-success"),
                    s.get("filename", ""),
                ],
                className="text-center text-muted pb-1",
                style={"fontSize": "11px"},
            ),
        ]
    )


def _build_order_card(bestellnr: str, items: list) -> html.Div:
    typ = items[0].get("typ", "Container")
    spediteur = items[0].get("spediteur", "")
    datum = items[0].get("datum") or items[0].get("datum_avisierung", "")
    uhrzeit = items[0].get("uhrzeit", "")
    container = items[0].get("containernummer", "")
    abladestelle = items[0].get("abladestelle", "")
    badge_color = "primary" if typ == "Container" else "success"
    typ_icon = "🚢" if typ == "Container" else "🚛"

    if datum:
        datum_str = str(datum).strip()
        datum = datum_str[:10] if ("T" in datum_str or " " in datum_str) else datum_str

    rows = [
        html.Tr(
            [
                html.Td(str(it.get("artikel_nr", "")), className="small py-0"),
                html.Td(
                    str(it.get("artikel", "")),
                    className="small py-0",
                    style={
                        "maxWidth": "180px",
                        "overflow": "hidden",
                        "textOverflow": "ellipsis",
                        "whiteSpace": "nowrap",
                    },
                ),
                html.Td(
                    str(it.get("menge_stueck", "")), className="small py-0 text-end"
                ),
                html.Td(
                    str(
                        it.get("palettenanzahl", "") or it.get("anzahl_lademittel", "")
                    ),
                    className="small py-0 text-end",
                ),
            ]
        )
        for it in items
    ]

    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            dbc.Badge(
                                f"{typ_icon} {typ}", color=badge_color, className="me-2"
                            ),
                            html.Span(bestellnr, className="fw-bold small me-2"),
                            html.Span(spediteur, className="text-muted small"),
                        ]
                    ),
                    html.Div(
                        [
                            html.Span(
                                f"{datum} {uhrzeit}".strip(),
                                className="text-muted small me-2",
                            ),
                            html.Span(
                                container or abladestelle, className="text-muted small"
                            ),
                        ]
                    ),
                ],
                className="d-flex justify-content-between align-items-center "
                "px-2 py-1 border-bottom bg-light rounded-top",
            ),
            html.Div(
                html.Table(
                    [
                        html.Thead(
                            html.Tr(
                                [
                                    html.Th("Art.-Nr.", className="small py-0"),
                                    html.Th("Artikel", className="small py-0"),
                                    html.Th("Menge", className="small py-0 text-end"),
                                    html.Th("Pal./LM", className="small py-0 text-end"),
                                ]
                            )
                        ),
                        html.Tbody(rows),
                    ],
                    className="table table-sm table-borderless mb-0",
                ),
                className="px-2",
            ),
            html.Div(
                [
                    html.Span(f"{len(items)} Artikel", className="text-muted small"),
                    html.Span(
                        f"Paletten: {sum(it.get('palettenanzahl', 0) for it in items)}",
                        className="text-muted small",
                    ),
                ],
                className="d-flex justify-content-between px-2 pb-1",
            ),
        ],
        className="border rounded mb-2",
    )


def _build_einlagerung_table(records: list) -> html.Div:
    rows = []
    for r in records:
        deviation = float(r.get("ueber_unterlieferung", 0) or 0)
        status = str(r.get("status", "")).strip()
        row_cls = (
            "table-danger"
            if deviation < 0
            else "table-warning"
            if deviation > 0
            else ""
        )
        diff_cls = (
            "text-danger fw-bold"
            if deviation < 0
            else "text-warning fw-bold"
            if deviation > 0
            else "text-success"
        )
        badge = (
            dbc.Badge("in Klärung", color="warning", text_color="dark")
            if status == "in Klärung"
            else dbc.Badge("erledigt", color="success")
            if status == "erledigt"
            else dbc.Badge(status, color="secondary")
            if status
            else ""
        )
        rows.append(
            html.Tr(
                [
                    html.Td(str(r.get("vorgangsnummer", "")), className="small"),
                    html.Td(str(r.get("artikel_nr", "")), className="small"),
                    html.Td(
                        str(r.get("artikelbezeichnung", "")),
                        className="small",
                        style={
                            "maxWidth": "160px",
                            "overflow": "hidden",
                            "textOverflow": "ellipsis",
                            "whiteSpace": "nowrap",
                        },
                    ),
                    html.Td(
                        str(int(float(r.get("menge_soll", 0) or 0))),
                        className="small text-end",
                    ),
                    html.Td(
                        str(int(float(r.get("menge_ist", 0) or 0))),
                        className="small text-end",
                    ),
                    html.Td(
                        f"{deviation:+.0f}", className=f"small text-end {diff_cls}"
                    ),
                    html.Td(badge, className="small"),
                ],
                className=row_cls,
            )
        )

    return html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th(h, className="small sticky-top bg-white")
                        for h in [
                            "Vorg.-Nr.",
                            "Art.-Nr.",
                            "Artikel",
                            "SOLL",
                            "IST",
                            "Diff.",
                            "Status",
                        ]
                    ]
                )
            ),
            html.Tbody(rows),
        ],
        className="table table-sm table-hover mb-0",
    )


def _parse_avisierungen(contents: str, filename: str) -> dict:
    """Parse the two-section Avisierungen Excel format."""
    EMPTY = {
        "section1": [],
        "section2": [],
        "summary": {
            "total_orders": 0,
            "total_lkw": 0,
            "total_container": 0,
            "total_paletten": 0,
            "filename": filename,
        },
    }
    try:
        _, content_string = contents.split(",", 1)
        decoded = base64.b64decode(content_string)
    except Exception as e:
        return {**EMPTY, "error": f"Could not decode file: {e}"}

    try:
        df_raw = pd.read_excel(io.BytesIO(decoded), header=None, dtype=str).fillna("")
    except Exception as e:
        return {**EMPTY, "error": f"Could not read Excel: {e}"}

    if df_raw.empty or len(df_raw) < 2:
        return {**EMPTY, "error": "File is empty or has too few rows"}

    sep_idx = next(
        (
            i
            for i, row in df_raw.iterrows()
            if any("Vorgangs-Nr." in str(v) for v in row.values)
        ),
        None,
    )

    s1_header = df_raw.iloc[0]
    s1_end = sep_idx if sep_idx is not None else len(df_raw)
    s1_data = df_raw.iloc[1:s1_end].copy()

    s1_col_map = {
        "Vorgangsnummer": "vorgangsnummer",
        "Bestellnummer": "bestellnummer",
        "Datum Avisierung": "datum_avisierung",
        "Datum": "datum",
        "Uhrzeit": "uhrzeit",
        "Ankunft": "ankunft",
        "Start-Zeit": "start_zeit",
        "End-Zeit": "end_zeit",
        "Abfahrt": "abfahrt",
        "Containernummer": "containernummer",
        "Spediteur": "spediteur",
        "20'": "ft20",
        "40'HC": "hc40",
        "Artikel Nr.": "artikel_nr",
        "Artikel": "artikel",
        "Menge in Stück": "menge_stueck",
        "Kartonanzahl": "kartonanzahl",
        "Palettenanzahl": "palettenanzahl",
        "Anzahl Lademittel": "anzahl_lademittel",
        "Lademittel-Typ": "lademittel_typ",
        "Abladestelle": "abladestelle",
        "Verzollung": "verzollung",
        "Einlagerung taggleich": "einlagerung_taggleich",
        "Bemerkungen": "bemerkungen",
    }
    pos_to_name = {
        pos: s1_col_map[str(val).strip()]
        for pos, val in enumerate(s1_header.values)
        if str(val).strip() in s1_col_map
    }
    s1_data = s1_data.rename(columns=pos_to_name)

    if "bestellnummer" not in s1_data.columns:
        return {**EMPTY, "error": 'Column "Bestellnummer" not found'}

    df1 = s1_data[
        s1_data["bestellnummer"].astype(str).str.strip().ne("")
        & s1_data["bestellnummer"].astype(str).str.strip().ne("nan")
    ].copy()

    def detect_typ(r):
        bem = str(r.get("bemerkungen", "")).strip().upper()
        dat = str(r.get("datum", "")).strip()
        if bem == "LKW" or dat == "" or dat.upper() == "NAN":
            return "LKW"
        return "Container"

    df1["typ"] = df1.apply(detect_typ, axis=1)
    for col in ["palettenanzahl", "anzahl_lademittel", "kartonanzahl"]:
        if col in df1.columns:
            df1[col] = pd.to_numeric(df1[col], errors="coerce").fillna(0).astype(int)
    section1 = df1.fillna("").to_dict("records")

    section2 = []
    if sep_idx is not None:
        try:
            data_start = next(
                (
                    i
                    for i in range(sep_idx + 1, len(df_raw))
                    if str(df_raw.iloc[i, 2]).strip().lower() in ("ja", "nein")
                ),
                None,
            )
            if data_start is not None:
                df2 = df_raw.iloc[data_start:].copy()
                s2_names = [
                    "col0",
                    "vorgangsnummer",
                    "rechtzeitige_avisierung",
                    "datum_einlagerung",
                    "bemerkung",
                    "artikel_nr",
                    "artikelbezeichnung",
                    "menge_soll",
                    "menge_ist",
                    "menge_bware",
                    "ueber_unterlieferung",
                    "anzahl_lademittel",
                    "lademittel_typ",
                    "bestellnummer",
                    "palette_180",
                    "palette_120",
                    "meldung_an",
                    "hz",
                    "col18",
                    "col19",
                    "datum_meldung",
                    "bearbeitungs_nr",
                    "status",
                    "datum_freigabe",
                ]
                n_cols = len(df2.columns)
                col_names = (
                    s2_names + [f"extra_{i}" for i in range(len(s2_names), n_cols)]
                )[:n_cols]
                df2.columns = col_names
                df2 = df2[
                    df2["rechtzeitige_avisierung"]
                    .str.strip()
                    .str.lower()
                    .isin(["ja", "nein"])
                ].copy()
                for col in [
                    "menge_soll",
                    "menge_ist",
                    "menge_bware",
                    "ueber_unterlieferung",
                ]:
                    if col in df2.columns:
                        df2[col] = pd.to_numeric(df2[col], errors="coerce").fillna(0)
                section2 = df2.fillna("").to_dict("records")
        except Exception:
            section2 = []

    if df1.empty:
        summary = {**EMPTY["summary"], "filename": filename}
    else:
        order_types = df1.groupby("bestellnummer")["typ"].first()
        total_paletten = (
            int(df1["palettenanzahl"].sum()) if "palettenanzahl" in df1.columns else 0
        )
        summary = {
            "total_orders": int(df1["bestellnummer"].nunique()),
            "total_lkw": int((order_types == "LKW").sum()),
            "total_container": int((order_types == "Container").sum()),
            "total_paletten": total_paletten,
            "filename": filename,
        }

    return {"section1": section1, "section2": section2, "summary": summary}
