"""
Convert ploy_reports.xlsx to structured JSON case reports.

Reads the two-sheet Excel file (Summary + Details) and produces a single
nested JSON file where each case holds its summary plus a list of per-polyp
detail records.

Usage:
    python xlsx_to_json.py
    python xlsx_to_json.py --input ploy_reports.xlsx --output case_reports.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import openpyxl


def read_sheet(ws):
    """Yield dict rows from a worksheet using the first row as headers."""
    rows = ws.iter_rows(values_only=True)
    headers = [str(h).strip() if h is not None else f"col_{i}"
               for i, h in enumerate(next(rows))]
    for row in rows:
        if all(v is None for v in row):
            continue
        yield {h: v for h, v in zip(headers, row)}


def to_native(value):
    """Convert numpy/openpyxl types to JSON-serializable Python natives."""
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    # numpy scalars etc.
    try:
        if hasattr(value, "item"):
            return value.item()
    except Exception:
        pass
    return str(value)


def convert(input_path: Path, output_path: Path, indent: int = 2):
    wb = openpyxl.load_workbook(input_path, data_only=True)

    # Fields to exclude (texture-related features removed from the pipeline)
    EXCLUDE_FIELDS = {"texture_solidity", "texture_indicator"}

    summary_rows = []
    if "Summary" in wb.sheetnames:
        summary_rows = list(read_sheet(wb["Summary"]))

    # Group detail rows by case_id for nested structure
    details_by_case = defaultdict(list)
    if "Details" in wb.sheetnames:
        for row in read_sheet(wb["Details"]):
            case_id = row.get("case_id")
            if case_id is None:
                continue
            details_by_case[case_id].append(
                {k: to_native(v) for k, v in row.items()
                 if k not in EXCLUDE_FIELDS})

    # Build merged structure: one entry per case
    merged = []
    for s in summary_rows:
        case_id = s.get("case_id")
        entry = {
            "case_id": case_id,
            "polyp_count": to_native(s.get("polyp_count")),
            "summary": s.get("summary"),
            "polyps": details_by_case.get(case_id, []),
        }
        merged.append(entry)

    # Also keep flat versions for convenience
    output = {
        "meta": {
            "source_file": str(input_path.name),
            "num_cases": len(merged),
            "num_polyps": sum(len(d) for d in details_by_case.values()),
            "sheets": wb.sheetnames,
        },
        "cases": merged,
        "summary_flat": [
            {k: to_native(v) for k, v in s.items()} for s in summary_rows
        ],
        "details_flat": [
            row for rows in details_by_case.values() for row in rows
        ],
    }

    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=indent),
                           encoding="utf-8")
    print(f"[OK] Wrote {output_path}")
    print(f"     cases : {output['meta']['num_cases']}")
    print(f"     polyps: {output['meta']['num_polyps']}")


def main():
    parser = argparse.ArgumentParser(description="Convert ploy_reports.xlsx to JSON")
    parser.add_argument("--input", "-i", default="ploy_reports.xlsx",
                        help="Input xlsx file (default: ploy_reports.xlsx)")
    parser.add_argument("--output", "-o", default="case_reports.json",
                        help="Output json file (default: case_reports.json)")
    parser.add_argument("--indent", type=int, default=2,
                        help="JSON indent (default: 2)")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    convert(input_path, output_path, args.indent)


if __name__ == "__main__":
    main()
