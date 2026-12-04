# data_integration/interim/fingerprint.py
"""Stable hash over all DataEntryMappings of a pipeline configuration.

Interim column names embed `identification`, which is auto-incremented from a
class-level counter. A changed fingerprint means stored interim results are NOT
compatible with the current configuration.

Duck-typed on `source_name` / `data_entry_mapper` — no project imports.
TODO(stage 4): move to data_integration/mapping/fingerprint.py

Example: mapper_fingerprint(source_modules) -> "3f9c1ab27de4"
"""

from __future__ import annotations

import hashlib


def mapper_fingerprint(source_modules) -> str:
    parts: list[str] = []
    for module in sorted(source_modules, key=lambda m: str(m.source_name)):
        for mapping in getattr(module, "data_entry_mapper", None) or []:
            parts.append(
                "|".join(
                    str(value)
                    for value in (
                        module.source_name,
                        mapping.external_name,
                        mapping.get_new_column_name(),
                        mapping.identification,
                        mapping.reference_identification,
                        mapping.state_model_class,
                        mapping.state_model_attribute,
                        mapping.handling,
                    )
                )
            )
    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()[:12]
