# data_integration/pipeline/module.py
"""Abstract pipeline node.

Example: module.add_change_handler(handler) -> propagates to all sub modules
"""


class PipelineModule:
    def __init__(self, sub_modules: list | None = None):
        self._sub_modules = sub_modules or []  # FIX: was None → iteration crashed

    def add_change_handler(self, change_handler):
        if hasattr(self, "change_handler"):
            self.change_handler = change_handler
        elif hasattr(self, "_change_handler"):
            self._change_handler = change_handler

        for sub_module in self._sub_modules:
            if hasattr(sub_module, "change_handler"):
                sub_module.change_handler = change_handler
            elif hasattr(sub_module, "_change_handler"):
                sub_module._change_handler = change_handler
