# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file builds the t_shirt factory with the football jersey as new product (E-030).

The jersey (Feature ``jersey_print_f``) is a white t-shirt with a combined print:
label attaching → produce jersey (DTG printer) → screen printing of the team colours
(screen printer) → DTG printing of name and number (DTG printer) → unloading. It uses
only existing stations and loads both printers; two main part transports between the
printers are added. The copy is written beside the
original Static State Model, which stays unchanged.

Usage example:
    python -m projects.t_shirt.jersey_factory
"""

from __future__ import annotations

import ast
from pathlib import Path

import openpyxl
from openpyxl.worksheet.worksheet import Worksheet

from projects.t_shirt.settings import PROJECT_PATH

SOURCE = "t_shirt_factory_depth_of_value_creation"
TARGET = "t_shirt_factory_jersey"
JERSEY = "jersey_print_f"

# process times in seconds (user, 2026-12-04)
JERSEY_SCREEN_PRINTING_S = 360
JERSEY_DTG_PRINTING_S = 300


def _row_of(sheet: Worksheet, identifier: str) -> int:
    """The row whose identifier (second column) is the given one."""
    for row in sheet.iter_rows(min_row=3):
        if row[1].value == identifier:
            return row[0].row
    raise KeyError(f"{sheet.title}: {identifier}")


def _insert_after(sheet: Worksheet, anchor: str, rows: list[dict[int, object]]) -> None:
    """Insert rows (column index → value) directly after the anchor row.

    The rows belong to the anchor's block, so their first column stays empty.
    """
    position = _row_of(sheet, anchor) + 1
    sheet.insert_rows(position, amount=len(rows))
    for offset, values in enumerate(rows):
        for column, value in values.items():
            sheet.cell(row=position + offset, column=column + 1).value = value


def _copy_row(
    sheet: Worksheet, identifier: str, **changes: object
) -> dict[int, object]:
    """Values of a row as column index → value, without the class column.

    Changes are given by header name (row 2) and replace the copied values.
    """
    header = [cell.value for cell in sheet[2]]
    values = {
        index: cell.value
        for index, cell in enumerate(sheet[_row_of(sheet, identifier)])
        if index > 0
    }
    for name, value in changes.items():
        # the identifier stands in the unnamed second column, "identification" stays empty
        values[1 if name == "identification" else header.index(name)] = value
    return values


def _static(identifier: str) -> str:
    return str({"static_model": [f"_{identifier}"]})


def _node_tree(sheet: Worksheet, transformation_model: str) -> list[str]:
    """All nodes of a TransformationModel (root nodes and their parents / children)."""
    header = [cell.value for cell in sheet[2]]
    columns = {
        name: header.index(name) for name in ("root_nodes", "parents", "children")
    }

    def references(identifier: str, column: str) -> list[str]:
        value = sheet.cell(
            row=_row_of(sheet, identifier), column=columns[column] + 1
        ).value
        return list(ast.literal_eval(value)) if value else []

    found: list[str] = []
    pending = references(transformation_model, "root_nodes")
    while pending:
        node = pending.pop()
        if node in found:
            continue
        found.append(node)
        pending += references(node, "parents") + references(node, "children")
    return found


def _copy_transformation(
    sheet: Worksheet, transformation_model: str, new_model: str, suffix: str
) -> None:
    """Copy a TransformationModel and its nodes under new identifiers."""
    nodes = _node_tree(sheet, transformation_model)
    renamed = {node: f"{node}{suffix}" for node in nodes}

    def rename(value: object) -> object:
        if not isinstance(value, str) or not value.startswith("["):
            return value
        return str([renamed.get(item, item) for item in ast.literal_eval(value)])

    header = [cell.value for cell in sheet[2]]
    node_rows = []
    for node in nodes:
        row = _copy_row(
            sheet,
            node,
            identification=renamed[node],
            external_identifications=_static(renamed[node]),
        )
        for name in ("parents", "children"):
            index = header.index(name)
            row[index] = rename(row.get(index))
        node_rows.append(row)
    model_row = _copy_row(
        sheet,
        transformation_model,
        identification=new_model,
        external_identifications=_static(new_model),
    )
    model_row[header.index("root_nodes")] = rename(
        model_row[header.index("root_nodes")]
    )
    last_node = _last_of_block(sheet, "EntityTransformationNode")
    _insert_after(sheet, last_node, node_rows)
    _insert_after(sheet, _last_of_block(sheet, "TransformationModel"), [model_row])


def _last_of_block(sheet: Worksheet, class_name: str) -> str:
    """Identifier of the last row of a class block (class name in the first column)."""
    inside, last = False, None
    for row in sheet.iter_rows(min_row=3):
        if row[0].value is not None:
            inside = row[0].value == class_name
        if inside and row[1].value is not None:
            last = row[1].value
    if last is None:
        raise KeyError(f"{sheet.title}: block {class_name}")
    return last


# the jersey moves between the printers, which no t-shirt did before
PRINTER_TRANSPORTS = (
    ("ds", "d_s", "dtg_printer_ws", "screen_printer_ws"),
    ("sd", "s_d", "screen_printer_ws", "dtg_printer_ws"),
)


def _add_printer_transports(workbook: openpyxl.Workbook) -> None:
    """Main part transports between the DTG printer and the screen printer."""
    transitions = workbook["TransitionModel"]
    _insert_after(
        transitions,
        "main_part_transport_dw_tsm",
        [
            _copy_row(
                transitions,
                "main_part_transport_ls_tsm",
                identification=f"main_part_transport_{short}_tsm",
                possible_origins=str([origin]),
                possible_destinations=str([destination]),
            )
            for short, _, origin, destination in PRINTER_TRANSPORTS
        ],
    )
    controllers = workbook["ProcessController"]
    _insert_after(
        controllers,
        "main_part_transport_dw_tsc",
        [
            _copy_row(
                controllers,
                "main_part_transport_ls_tsc",
                identification=f"main_part_transport_{short}_tsc",
                transition_model=f"main_part_transport_{short}_tsm",
            )
            for short, _, _, _ in PRINTER_TRANSPORTS
        ],
    )
    processes = workbook["Process"]
    _insert_after(
        processes,
        "main_part_transport_d_w_p",
        [
            _copy_row(
                processes,
                "main_part_transport_l_s_p",
                identification=f"main_part_transport_{long}_p",
                name=f"main part transport {short}",
                transition_controller=f"main_part_transport_{short}_tsc",
            )
            for short, long, _, _ in PRINTER_TRANSPORTS
        ],
    )


def build(target_dir: Path | None = None) -> Path:
    """Write the jersey factory model.

    Args:
        target_dir: Folder of the copy; the project's ``models/state`` by default.

    Returns:
        Path of the written xlsx.
    """
    state_dir = Path(PROJECT_PATH) / "models" / "state"
    workbook = openpyxl.load_workbook(state_dir / f"{SOURCE}.xlsx")

    sales = workbook["Sales"]
    _insert_after(
        sales,
        "detailed_print_f",
        [
            _copy_row(
                sales,
                "detailed_print_f",
                identification=JERSEY,
                external_identifications=_static(JERSEY),
                name="football jersey (combined print)",
            )
        ],
    )

    times = workbook["ProcessTimeModel"]
    header = [cell.value for cell in times[2]]
    value_column = next(
        name
        for name in ("value", "mue")
        if times.cell(
            row=_row_of(times, "dtg_printing_tm"), column=header.index(name) + 1
        ).value
        is not None
    )
    _insert_after(
        times,
        "dtg_printing_tm",
        [
            _copy_row(
                times,
                "screen_printing_tm",
                identification=name,
                external_identifications=_static(name),
                **{value_column: seconds},
            )
            for name, seconds in (
                ("jersey_screen_printing_tm", JERSEY_SCREEN_PRINTING_S),
                ("jersey_dtg_printing_tm", JERSEY_DTG_PRINTING_S),
            )
        ],
    )

    controllers = workbook["ProcessController"]
    _insert_after(
        controllers,
        "dtg_printing_ptc",
        [
            _copy_row(
                controllers,
                "dtg_printing_ptc",
                identification=f"{name}_ptc",
                external_identifications=_static(f"{name}_ptc"),
                process_time_model=f"{name}_tm",
            )
            for name in ("jersey_screen_printing", "jersey_dtg_printing")
        ],
    )
    _insert_after(
        controllers,
        "label_attaching_white_tfc",
        [
            _copy_row(
                controllers,
                "label_attaching_white_tfc",
                identification=f"{name}_tfc",
                external_identifications=_static(f"{name}_tfc"),
                transformation_model=f"{name}_tfm",
            )
            for name in (
                "label_attaching_jersey",
                "jersey",
                "jersey_screen_printing",
                "jersey_dtg_printing",
            )
        ],
    )

    transformations = workbook["TransformationModel"]
    for source, name, suffix in (
        ("label_attaching_white_tfm", "label_attaching_jersey_tfm", "_jl"),
        ("white_t_shirt_tfm", "jersey_tfm", "_jp"),
        ("white_t_shirt_tfm", "jersey_screen_printing_tfm", "_js"),
        ("detailed_printing_tfm", "jersey_dtg_printing_tfm", "_jd"),
    ):
        _copy_transformation(transformations, source, name, suffix)

    processes = workbook["Process"]
    chain = [
        (
            "label_attaching_white_vap",
            "label_attaching_jersey_vap",
            "label attaching jersey",
            {},
            "[]",
            "['jersey_vap']",
        ),
        (
            "white_t_shirt_vap",
            "jersey_vap",
            "produce jersey",
            {},
            "[('label_attaching_jersey_vap',)]",
            "['jersey_screen_printing_vap']",
        ),
        (
            "screen_printing_vap",
            "jersey_screen_printing_vap",
            "screen printing (jersey)",
            {"lead_time_controller": "jersey_screen_printing_ptc"},
            "[('jersey_vap',)]",
            "['jersey_dtg_printing_vap']",
        ),
        (
            "dtg_printing_vap",
            "jersey_dtg_printing_vap",
            "direct to garment printing (jersey)",
            {"lead_time_controller": "jersey_dtg_printing_ptc"},
            "[('jersey_screen_printing_vap',)]",
            "['main_part_unloading_vap']",
        ),
    ]
    rows = []
    for source, name, label, extra, predecessors, successors in chain:
        rows.append(
            _copy_row(
                processes,
                source,
                identification=name,
                external_identifications=_static(name),
                name=label,
                transformation_controller=f"{name.removesuffix('_vap')}_tfc",
                feature=JERSEY,
                predecessors=predecessors,
                successors=successors,
                **extra,
            )
        )
    _insert_after(processes, "dtg_printing_vap", rows)
    header = [cell.value for cell in processes[2]]
    unloading = processes.cell(
        row=_row_of(processes, "main_part_unloading_vap"),
        column=header.index("predecessors") + 1,
    )
    unloading.value = (
        "[('screen_printing_vap', 'dtg_printing_vap', 'jersey_dtg_printing_vap')]"
    )

    _add_printer_transports(workbook)

    target = (target_dir or state_dir) / f"{TARGET}.xlsx"
    workbook.save(target)
    return target


if __name__ == "__main__":
    print(build())
