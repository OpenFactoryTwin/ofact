# styles.py
"""All shared CSS-in-Python style dictionaries.

Corporate-Design colours
-------------------------
Only Fraunhofer-Grün (#179C7D) is used as an officially documented value.
All lighter/darker variants are DERIVED tints/shades.
HSBI values and the extended Fraunhofer accent palette must be taken from the
official CD manuals -> see TODO markers.
"""

# --- Brand palette ---------------------------------------------------------
FHG_GREEN = "#179C7D"  # Fraunhofer-Grün (official)
FHG_GREEN_DARK = "#0F7A62"  # derived shade  (hover / confirm)
FHG_GREEN_TINT = "#E3F1ED"  # derived tint   (row / selection highlight)

HSBI_PRIMARY = "#FDA621"  # Tree Poppy (official HSBI primary)
HSBI_ACCENT = "#070304"  # Night Rider (official HSBI accent)
HSBI_TINT = "#F7C67B"  # Rajah (row / selection highlight)

# --- Neutrals --------------------------------------------------------------
ANTHRACITE = "#2E3A3F"  # headers / active tab
TITLE_COLOR = "#2c3e50"  # titles / headings across all apps
GREY_DARK = "#5d6d7e"
GREY = "#7f8c8d"
GREY_LIGHT = "#888888"  # secondary text / subtle labels
GREY_HINT = "#aaaaaa"  # placeholder / not-yet-available text
GREY_MID = "#555555"  # mid-grey labels (e.g. Speed slider)
GREY_PALE = "#ecf0f1"  # inactive toggle bg / grid lines
BORDER = "#dce1e7"
BORDER_LIGHT = "#cccccc"  # input / light borders
BORDER_DARK = "#4a5568"  # darker button borders (e.g. BTN_OPEN)
BORDER_MUTED = "#bdc3c7"  # toggle-button / muted button border
ROW_ALT = "#f4f6f8"  # alternating DataTable rows
BG_PLOT = "#f8f9fa"  # plot / figure canvas background
BG_CARD = "#f0f3f7"  # inactive tabs / card backgrounds
BG_ERROR = "#fff8f8"  # error-figure background
WHITE = "#ffffff"

# --- Sidebar (ofact_ui shell) -----------------------------------------
SIDEBAR_BG = "#ffffff"  # sidebar panel background
SIDEBAR_DARK = "#f8fafc"  # main content background behind iframes
SIDEBAR_ACTIVE = "#f1f5f9"  # active nav-item background
SIDEBAR_ACCENT = "#28ddbf"  # active nav-item left-border accent
SIDEBAR_BORDER = "#e2e8f0"  # sidebar / shell borders
SIDEBAR_TEXT = "#1e293b"  # primary text in sidebar
SIDEBAR_TEXT_NAV = "#475569"  # nav-item label text
SIDEBAR_TEXT_DIM = "#94a3b8"  # collapsed / dimmed label text
SIDEBAR_MUTED = "#64748b"  # muted helper text
SIDEBAR_EXPANDED = "220px"
SIDEBAR_COLLAPSED = "60px"

# --- Semantic (status) colours --------------------------------------------
COL_DANGER = "#C0392B"  # delete / error (verify against CD)
COL_SUCCESS = "#27ae60"  # start / success action
COL_INFO = HSBI_ACCENT  # info / detail action

# --- Visualisation-specific colours ---------------------------------------
COL_ARROW = "#95a5a6"  # edge / arrow colour in network graphs
COL_NODE = "#1a6fa8"  # node fill in process-network graph
BG_TBL_EVEN = "#eaf4fb"  # even rows in overview tables
BG_TBL_HDR_COL = "#d6e8f5"  # first-column header tint in tables

# --- Factory / Physical-model resource colours ----------------------------
COL_FACTORY_DEFAULT = "#636e72"  # fallback machine / resource fill
COL_STORAGE = "#16a085"  # Storage type
COL_WORKSTATION = "#8e44ad"  # WorkStation type
COL_CONVEYOR = "#d35400"  # ConveyorBelt type
COL_VEHICLE_ACTIVE = "#e74c3c"  # ActiveMovingResource
COL_VEHICLE_PASSIVE = "#e67e22"  # PassiveMovingResource
COL_ROUTE_ARROW = "rgba(150,150,150,0.4)"  # route arrows in 2D layout

# ---------------------------------------------------------------------------

BTN_ADD: dict = {
    "backgroundColor": FHG_GREEN,
    "color": WHITE,
    "border": "none",
    "borderRadius": "4px",
    "padding": "6px 16px",
    "cursor": "pointer",
    "fontSize": "14px",
}
BTN_SAVE: dict = {
    "backgroundColor": FHG_GREEN_DARK,
    "color": WHITE,
    "border": "none",
    "borderRadius": "4px",
    "padding": "6px 16px",
    "cursor": "pointer",
    "fontSize": "14px",
}
BTN_DEL: dict = {
    "backgroundColor": COL_DANGER,
    "color": WHITE,
    "border": "none",
    "borderRadius": "4px",
    "padding": "6px 16px",
    "cursor": "pointer",
    "fontSize": "14px",
}
BTN_INFO: dict = {
    "backgroundColor": COL_INFO,
    "color": WHITE,
    "border": "none",
    "borderRadius": "4px",
    "padding": "6px 14px",
    "cursor": "pointer",
    "fontSize": "14px",
}
BTN_OPEN: dict = {
    "backgroundColor": GREY_DARK,
    "color": WHITE,
    "border": f"1px solid {BORDER_DARK}",
    "borderRadius": "4px",
    "padding": "7px 16px",
    "cursor": "pointer",
    "fontSize": "14px",
    "display": "inline-flex",
    "alignItems": "center",
    "gap": "6px",
    "userSelect": "none",
}
BTN_NEW: dict = {
    "backgroundColor": FHG_GREEN,
    "color": WHITE,
    "border": "none",
    "borderRadius": "4px",
    "padding": "7px 14px",
    "cursor": "pointer",
    "fontSize": "14px",
    "display": "inline-flex",
    "alignItems": "center",
    "gap": "5px",
    "userSelect": "none",
}
BTN_BACK: dict = {
    "backgroundColor": GREY,
    "color": WHITE,
    "border": "none",
    "borderRadius": "4px",
    "padding": "7px 16px",
    "cursor": "pointer",
    "fontSize": "14px",
    "display": "inline-flex",
    "alignItems": "center",
    "gap": "6px",
}
INPUT_STYLE: dict = {
    "height": "34px",
    "padding": "0 10px",
    "borderRadius": "4px",
    "border": f"1px solid {BORDER_LIGHT}",
    "fontSize": "14px",
    "width": "160px",
}
LABEL_STYLE: dict = {
    "fontSize": "11px",
    "color": GREY_LIGHT,
    "marginBottom": "3px",
    "display": "block",
    "fontWeight": "500",
}
DD_STYLE: dict = {"fontSize": "14px"}
SECTION_DIVIDER: dict = {"borderTop": f"2px solid {BORDER}", "margin": "32px 0 24px 0"}

BASE_COND: list[dict] = [
    {"if": {"row_index": "odd"}, "backgroundColor": ROW_ALT},
    {
        "if": {"state": "selected"},
        "backgroundColor": FHG_GREEN_TINT,
        "border": f"1px solid {FHG_GREEN}",
    },
]
TBL: dict = dict(
    editable=True,
    row_deletable=True,
    filter_action="native",
    sort_action="native",
    page_size=20,
    style_table={"overflowX": "auto"},
    style_cell={
        "textAlign": "left",
        "padding": "4px 10px",
        # "minWidth": "80px", "maxWidth": "260px", "whiteSpace": "nowrap", "textOverflow": "ellipsis",
        "overflow": "hidden",
        "fontSize": "13px",
        "minWidth": "120px",
        "width": "150px",
        "maxWidth": "240px",
        "whiteSpace": "normal",
        "textOverflow": "ellipsis",
    },
    style_header={
        "backgroundColor": ANTHRACITE,
        "color": WHITE,
        "fontWeight": "bold",
        "fontSize": "13px",
    },
    style_data_conditional=BASE_COND,
)
BTN_TAB_ACTIVE: dict = {
    "backgroundColor": ANTHRACITE,
    "color": WHITE,
    "border": f"1px solid {ANTHRACITE}",
    "borderRadius": "6px 6px 0 0",
    "padding": "9px 22px",
    "cursor": "pointer",
    "fontSize": "14px",
    "fontWeight": "600",
    "marginBottom": "-2px",
}
BTN_TAB_INACTIVE: dict = {
    "backgroundColor": BG_CARD,
    "color": GREY,
    "border": f"1px solid {BORDER}",
    "borderRadius": "6px 6px 0 0",
    "padding": "9px 22px",
    "cursor": "pointer",
    "fontSize": "14px",
    "fontWeight": "400",
}
BTN_SUBTAB_ACTIVE: dict = {
    "backgroundColor": "transparent",
    "color": FHG_GREEN,
    "border": "none",
    "borderBottom": f"2px solid {FHG_GREEN}",
    "padding": "7px 18px",
    "cursor": "pointer",
    "fontSize": "13px",
    "fontWeight": "600",
}
BTN_SUBTAB_INACTIVE: dict = {
    "backgroundColor": "transparent",
    "color": GREY,
    "border": "none",
    "borderBottom": "2px solid transparent",
    "padding": "7px 18px",
    "cursor": "pointer",
    "fontSize": "13px",
    "fontWeight": "400",
}
CARD: dict = {
    "backgroundColor": WHITE,
    "border": f"1px solid {BORDER}",
    "borderRadius": "6px",
    "padding": "8px",
    "marginBottom": "16px",
}

# --- Modals (shared by all pop-ups) ------------------------------------------
MODAL_BACKDROP: dict = {
    "position": "fixed",
    "top": 0,
    "left": 0,
    "width": "100vw",
    "height": "100vh",
    "backgroundColor": "rgba(0,0,0,0.45)",
    "zIndex": 1000,
    "display": "flex",
    "alignItems": "center",
    "justifyContent": "center",
}
MODAL_DIALOG: dict = {
    **CARD,
    "borderRadius": "10px",
    "padding": "24px",
    "marginBottom": "0",
    "boxShadow": "0 8px 30px rgba(0,0,0,0.25)",
}
