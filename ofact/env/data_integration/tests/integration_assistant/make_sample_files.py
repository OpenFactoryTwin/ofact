"""Generate small XLSX/CSV sample files for an end-to-end run of the Data Integration Assistant."""

from pathlib import Path

import pandas as pd


def write_samples(out_dir: str = "data") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # BOM — dimension (part master data)
    pd.DataFrame(
        {
            "Material No.": ["A100", "A200", "A300", "A400"],
            "Material Group": ["GEAR", "SHAFT", "GEAR", "BOLT"],
            "Quantity": [2, 1, 4, 8],
        }
    ).to_excel(out / "bom.xlsx", index=False, sheet_name="BOM")

    # EventLog — fact (Part_ID overlaps BOM; Assembly does not)
    pd.DataFrame(
        {
            "Order ID": ["O1", "O2", "O3"],
            "Part_ID": ["A100", "A200", "A300"],
            "Assembly": ["X1", "X2", "X1"],
            "Start Time": pd.to_datetime(
                ["2026-01-01 08:00", "2026-01-01 09:00", "2026-01-01 10:00"]
            ),
            "End Time": pd.to_datetime(
                ["2026-01-01 08:30", "2026-01-01 09:45", "2026-01-01 10:20"]
            ),
            "Machine": ["M1", "M2", "M1"],
        }
    ).to_excel(out / "event_log.xlsx", index=False, sheet_name="Events")

    # Layout — second dimension (resource master data)
    pd.DataFrame(
        {
            "Machine": ["M1", "M2"],
            "Machine Type": ["CNC", "LATHE"],
            "Workstation": ["WS1", "WS2"],
        }
    ).to_csv(out / "layout.csv", index=False)

    print(f"Sample files written to '{out.resolve()}'")


if __name__ == "__main__":
    write_samples()
