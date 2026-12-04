"""
Pydantic models for dashboard_config.yaml validation.

Each class maps directly to a section of the YAML file.
If something is wrong in the config, Pydantic will catch it
before the app starts and give a clear error message.
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any, Union


class DashboardConfig(BaseModel):
    """Top-level dashboard settings — title, theme, port, debug mode."""

    title: str
    subtitle: Optional[str] = ""
    theme: str = "BOOTSTRAP"
    icons: str = "FONT_AWESOME"
    port: int = Field(default=8050, ge=1024, le=65535)
    debug: bool = False

    class Config:
        extra = "allow"


class ProjectConfig(BaseModel):
    """
    Tells the dashboard which Python module to load and which functions to call.
    Functions are loaded dynamically at startup using importlib.
    """

    base_module: str
    functions: Dict[str, str]

    class Config:
        extra = "allow"


class ComponentConfig(BaseModel):
    """
    A single UI element inside a dashboard section.
    Could be a file upload, text input, number input, button, chart, or KPI card.
    Most fields are optional because different component types use different settings.
    """

    type: str
    id: str
    label: Optional[str] = None

    # File upload settings
    button_text: Optional[str] = None
    accept: Optional[str] = None
    save_path: Optional[str] = None
    sheet_name: Optional[str] = None

    # Input field settings
    default: Optional[Any] = None
    width: Optional[int] = None
    min: Optional[int] = None
    max: Optional[int] = None
    disabled: Optional[bool] = None

    # Button settings
    icon: Optional[str] = None
    size: Optional[str] = None

    # Chart settings
    data_source: Optional[str] = None
    x_start: Optional[str] = None
    x_end: Optional[str] = None
    x: Optional[str] = None
    y: Optional[str] = None
    x_column: Optional[str] = None
    y_columns: Optional[List[str]] = None
    color: Optional[str] = None
    aggregation: Optional[str] = None
    height: Optional[int] = None

    # Table settings
    page_size: Optional[int] = None
    sortable: Optional[bool] = None
    filterable: Optional[bool] = None

    # KPI card settings
    kpis: Optional[List[Dict]] = None
    format: Optional[str] = None
    calculation: Optional[str] = None
    subtitle_template: Optional[str] = None

    # Tab component (if a section uses tabs)
    tabs: Optional[List[Dict]] = None
    component: Optional[Dict] = None

    class Config:
        extra = "allow"


class SectionConfig(BaseModel):
    """
    A card/panel on the dashboard.

    shared=True    → rendered once, full width (e.g. a global order upload)
    per_scenario=True → one copy per scenario column
    show_condition → hidden until simulation completes
    """

    id: str
    order: int = 999
    title: str
    icon: str
    components: List[ComponentConfig]
    show_condition: Optional[str] = None
    shared: Optional[bool] = False
    per_scenario: Optional[bool] = False

    class Config:
        extra = "allow"


class StoreConfig(BaseModel):
    """A single dcc.Store — client-side browser storage for one piece of data."""

    id: str
    data: Optional[Any] = None

    class Config:
        extra = "allow"


class StoresConfig(BaseModel):
    """
    Two categories of stores:
    - shared:       one instance for the whole app (e.g. scenarios-state-store)
    - per_scenario: one instance per scenario × MAX_SCENARIOS (e.g. s1-schedule-data-store)
    """

    shared: Optional[List[StoreConfig]] = []
    per_scenario: Optional[List[StoreConfig]] = []

    class Config:
        extra = "allow"


class ScenariosConfig(BaseModel):
    """
    Scenario system settings.

    color_pool: hex colors to choose from when creating a new scenario.
    Scenario names and max count are NOT configured here —
    names are timestamps and the max is in colors.py (MAX_SCENARIOS).
    """

    color_pool: Optional[List[str]] = [
        "#0d6efd",  # blue
        "#198754",  # green
        "#fd7e14",  # orange
        "#6f42c1",  # purple
        "#20c997",  # teal
        "#e83e8c",  # pink
        "#0dcaf0",  # cyan
        "#ffc107",  # amber
    ]

    class Config:
        extra = "allow"


class Config(BaseModel):
    """Root config — ties all sections of dashboard_config.yaml together."""

    dashboard: DashboardConfig
    project: ProjectConfig
    sections: List[SectionConfig]
    stores: Optional[Union[StoresConfig, List[StoreConfig]]] = None
    scenarios: Optional[ScenariosConfig] = ScenariosConfig()

    class Config:
        extra = "allow"
