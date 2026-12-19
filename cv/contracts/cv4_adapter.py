"""Adapt a saved CV4 export using only its contents."""
import json
from pathlib import Path

from .normalization import EXPLICIT_UNITS, label, normalize_value, unit_evidence
from .validation import validate_chart

TYPES = {"v_bar", "h_bar", "line", "pie"}
STATUSES = {"success", "partial", "failed", "unsupported"}


def adapt_cv4(export, *, source):
    chart_id = export.get("chart_id") or Path(export["image"]).stem
    raw_type = export.get("chart_type")
    cells = []
    transport = export.get("unit_transport")
    for index, row in enumerate(export.get("rows", [])):
        stored_unit = row.get("unit")
        proofs = []
        if stored_unit:
            canonical = EXPLICIT_UNITS.get(stored_unit.casefold())
            proofs.append(unit_evidence("cv4_export.rows.unit", stored_unit, unit=canonical))
        if transport is not None:
            proofs = transport["contract_evidence"]
        value = normalize_value(row.get("value"),
                                input_basis=transport["contract_input_basis"] if transport else "base",
                                evidence=proofs)
        extracted = value["value"] is not None
        bbox = row.get("bar_bbox")
        cells.append({
            "category": label(row.get("category")), "series": label(row.get("series")),
            "series_id": row.get("series_id"), "value": value,
            "provenance": {"source": source, "source_index": index, "source_sha256": export.get("source_sha256")},
            "method": "cv4", "confidence": None,
            "status": "extracted" if extracted else "abstained",
            "abstention_reason": None if extracted else row.get("error") or (
                value["value_status"] if row.get("value") is not None else "legacy_reason_unavailable"),
            "geometry": {"coordinate_system": "image_pixels_xyxy", "bbox": list(bbox)} if bbox is not None else None,
        })
    chart = {
        "schema_version": "1.0.0", "chart_id": chart_id,
        "chart_type": raw_type if raw_type in TYPES or raw_type is None else "other",
        "status": export["status"] if export.get("status") in STATUSES else "unknown",
        "cells": cells,
    }
    validate_chart(chart)
    return chart


def read_cv4(path):
    path = Path(path)
    return adapt_cv4(json.loads(path.read_bytes()), source=path.as_posix())
