from dash import html
import dash_bootstrap_components as dbc


class InputComponent:
    def __init__(self, config: dict):
        self.config = config
        self.component_id = config["id"]

    def render(self):
        """Render input component based on type"""
        input_type = self.config["type"].replace("_input", "")

        if input_type == "datetime":
            input_elem = dbc.Input(
                id=self.component_id,
                type="datetime-local",
                value=self.config.get("default"),
                disabled=self.config.get("disabled", False),
            )
        elif input_type == "number":
            input_elem = dbc.Input(
                id=self.component_id,
                type="number",
                value=self.config.get("default"),
                min=self.config.get("min"),
                max=self.config.get("max"),
                disabled=self.config.get("disabled", False),
            )
        else:  # text
            input_elem = dbc.Input(
                id=self.component_id,
                type="text",
                value=self.config.get("default"),
                disabled=self.config.get("disabled", False),
            )

        return html.Div([html.Label(self.config["label"]), input_elem])


class ActionButton:
    def __init__(self, config: dict):
        self.config = config
        self.component_id = config["id"]

    def render(self):
        """Render action button"""
        return html.Div(
            [
                dbc.Button(
                    [
                        html.I(className=f"{self.config['icon']} me-2"),
                        self.config["label"],
                    ],
                    id=f"{self.component_id}-btn",
                    color=self.config.get("color", "primary"),
                    size=self.config.get("size", "md"),
                    className="w-100",
                ),
                dbc.Progress(
                    id=f"{self.component_id}-progress",
                    className="mt-3",
                    style={"display": "none"},
                ),
                html.Div(id=f"{self.component_id}-status", className="mt-3"),
            ]
        )
