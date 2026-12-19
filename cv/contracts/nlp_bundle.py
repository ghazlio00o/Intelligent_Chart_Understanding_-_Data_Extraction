"""Read a CV4 export as an evidence bundle for an NLP caller."""
from collections import Counter
from pathlib import Path

from .cv4_adapter import adapt_cv4


def build_bundle(export, *, source, export_sha256=None):
    chart = adapt_cv4(export, source=source)
    rows = export["rows"]
    keys = [(cell["category"]["normalized"], cell["series"]["normalized"] or cell["series_id"])
            for cell in chart["cells"]]
    counts = Counter(keys)
    ids = {row.get("series_id") for row in rows if row.get("series_id")}
    names = {row.get("series") for row in rows if row.get("series")}
    ambiguous_series = len(ids)>1 or len(names)>1
    evidence = []
    for index, (cell, raw) in enumerate(zip(chart["cells"], rows)):
        reasons = []
        if not cell["category"]["normalized"]:
            reasons.append("category_unresolved")
        if ambiguous_series and not cell["series"]["normalized"]:
            reasons.append("series_unresolved")
        if counts[keys[index]] > 1:
            reasons.append("duplicate_identity")
        if raw.get("error") == "ambiguous_multiple_bars_for_cell":
            reasons.append("ambiguous_geometry_for_identity")
        value = cell["value"]
        evidence.append({"cell_index":index,"identity_ambiguity":reasons,
                         "raw_export_value":raw.get("value"),"endpoint_pixel":raw.get("endpoint_pixel"),
                         "pixel_value_uncertainty":raw.get("pixel_value_uncertainty"),
                         "numeric_lookup_eligible":cell["status"]=="extracted" and not reasons and
                         value.get("unit_status")=="explicit" and value.get("unit") is not None and
                         chart["status"] in ("success","partial")})
    return {"bundle_schema_version":"1.0.0","chart_data":chart,
            "cv_evidence":{"source_export":str(source),"source_export_sha256":export_sha256,
                           "source_image":export.get("source") or export.get("image"),
                           "source_image_sha256":export.get("source_sha256"),
                           "orientation":{"h_bar":"horizontal","v_bar":"vertical"}.get(export.get("chart_type")),
                           "title":export.get("title"),
                           "ocr_texts":export.get("ocr_texts",[]),"categories":export.get("categories",[]),
                           "series":export.get("series",{}),"calibration":export.get("calibration"),
                           "calibration_trace":export.get("calibration_trace"),
                           "geometry_diagnostics":export.get("geometry_diagnostics"),
                           "errors":export.get("errors",[]),"cells":evidence}}


def read_bundle(path):
    import hashlib
    import json
    path = Path(path)
    raw = path.read_bytes()
    return build_bundle(json.loads(raw), source=path.as_posix(), export_sha256=hashlib.sha256(raw).hexdigest())
