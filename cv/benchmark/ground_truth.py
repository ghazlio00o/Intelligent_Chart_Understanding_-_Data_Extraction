"""Read ChartQA CSV tables into a normalized long-form reference schema."""
from __future__ import annotations

import csv
import re
from pathlib import Path


def _numeric(raw):
    text = str(raw or "").strip().replace("−", "-").replace(",", "")
    match = re.fullmatch(r"([$€£]?)([-+]?(?:\d+(?:\.\d*)?|\.\d+))(%?)", text)
    if not match:
        return raw, None, None
    currency, number, percent = match.groups()
    unit = "percent" if percent else ({"$": "USD", "€": "EUR", "£": "GBP"}.get(currency) if currency else None)
    return raw, float(number), unit


def infer_unit(annotation_path: Path | None):
    """Infer units only from explicit official axis tick labels."""
    if annotation_path is None or not Path(annotation_path).is_file():
        return None, None
    import json
    try:
        data = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    general = data.get("general_figure_info", {})
    evidence = []
    for axis_name in ("x_axis", "y_axis"):
        values = general.get(axis_name, {}).get("major_labels", {}).get("values", [])
        evidence.extend(str(value) for value in values)
    numeric_ticks = [value for value in evidence if re.search(r"\d", value)]
    text = " ".join(numeric_ticks)
    if re.search(r"[-+]?\d[\d,.]*\s*%", text):
        return "percent", "official axis tick labels"
    for symbol, unit in (("$", "USD"), ("€", "EUR"), ("£", "GBP")):
        if re.search(re.escape(symbol) + r"\s*[-+]?\d", text):
            return unit, "official axis tick labels"
    return None, None


def read_reference(csv_path: Path, chart_id: str, annotation_path: Path | None = None):
    """Convert first column to category and remaining columns to series cells."""
    rows = []
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as handle:
        table = list(csv.reader(handle))
    if not table:
        return rows
    header = table[0]
    if len(header) < 2:
        return rows
    chart_unit, unit_source = infer_unit(annotation_path)
    for raw_row in table[1:]:
        if not raw_row or not any(str(c).strip() for c in raw_row):
            continue
        category = raw_row[0].strip() if raw_row[0].strip() else None
        for col, series_name in enumerate(header[1:], start=1):
            if col >= len(raw_row) or not raw_row[col].strip():
                continue
            raw, value, unit = _numeric(raw_row[col])
            cell_unit_source = "CSV value suffix" if unit is not None else None
            if unit is None and "%" in series_name:
                unit, cell_unit_source = "percent", "CSV series header"
            if unit is None:
                unit = chart_unit
                cell_unit_source = unit_source
            rows.append({"chart_id": chart_id, "category": category,
                         "series": series_name.strip() or None, "value": value,
                         "unit": unit, "unit_source": cell_unit_source if value is not None else None,
                         "raw_value": raw, "source": str(csv_path)})
    return rows
