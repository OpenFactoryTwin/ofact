from dash import dcc, html
import dash_bootstrap_components as dbc


class FileUploadComponent:
    def __init__(self, config: dict):
        self.config = config
        self.component_id = config["id"]

    def render(self):
        """Render file upload component"""
        return html.Div(
            [
                html.Label(self.config["label"]),
                dcc.Upload(
                    id=f"upload-{self.component_id}",
                    children=dbc.Button(
                        [
                            html.I(className="fas fa-file-excel me-2"),
                            self.config["button_text"],
                        ],
                        color="primary",
                        outline=True,
                        className="w-100",
                    ),
                    multiple=False,
                    accept=self.config.get("accept", ".xlsx"),
                ),
                html.Div(id=f"upload-{self.component_id}-status", className="mt-2"),
            ]
        )
