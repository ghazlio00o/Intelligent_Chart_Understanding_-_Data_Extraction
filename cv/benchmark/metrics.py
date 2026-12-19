"""Metrics for comparing normalized chart-table rows."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict


def normalize_label(value):
    text = unicodedata.normalize("NFKC", "" if value is None else str(value))
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return text[:-1].rstrip() if text.endswith("*") else text


def _cell_key(row):
    return (normalize_label(row.get("category")), normalize_label(row.get("series")))


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(str(value).replace(",", "").replace("%", "").replace("$", "").replace("£", "").replace("€", ""))
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def evaluate_chart(chart_id, reference_rows, prediction_rows, *, unit_compatibility=None):
    """Exact normalized one-to-one key matching; ambiguous keys are never guessed.

    Rows use chart_id/category/series/value/unit. Missing labels can be matched only
    when the corresponding side has exactly one distinct label for that dimension.
    Numeric errors are reported only for matched numeric cells with compatible units.
    """
    unit_compatibility = unit_compatibility or {}
    refs = [dict(row) for row in reference_rows]
    preds = [dict(row) for row in prediction_rows]
    for row in refs + preds:
        row.setdefault("category", None)
        row.setdefault("series", None)
        row.setdefault("unit", None)

    ref_cats = {normalize_label(r["category"]) for r in refs if normalize_label(r["category"])}
    pred_cats = {normalize_label(r["category"]) for r in preds if normalize_label(r["category"])}
    ref_series = {normalize_label(r["series"]) for r in refs if normalize_label(r["series"])}
    pred_series = {normalize_label(r["series"]) for r in preds if normalize_label(r["series"])}
    allow_missing_category = len(ref_cats) <= 1 and len(pred_cats) <= 1
    allow_missing_series = len(ref_series) <= 1 and len(pred_series) <= 1

    def key(row, is_prediction=False):
        cat, series = _cell_key(row)
        if not cat and allow_missing_category:
            cat = next(iter(ref_cats or pred_cats), "")
        if is_prediction and len(ref_series) == 1 and len(pred_series) == 1 and re.fullmatch(r"series_\d+", series):
            series = next(iter(ref_series))
        if not series and allow_missing_series:
            series = next(iter(ref_series or pred_series), "")
        return (cat, series) if cat and series else None

    ref_by_key, pred_by_key = defaultdict(list), defaultdict(list)
    ambiguous_refs, ambiguous_preds = [], []
    for index, row in enumerate(refs):
        k = key(row)
        if k is None:
            ambiguous_refs.append(index)
        else:
            ref_by_key[k].append(index)
    for index, row in enumerate(preds):
        k = key(row, is_prediction=True)
        if k is None:
            ambiguous_preds.append(index)
        else:
            pred_by_key[k].append(index)

    ambiguous_keys = []
    for k in ref_by_key.keys() | pred_by_key.keys():
        ref_indices, pred_indices = ref_by_key.get(k, []), pred_by_key.get(k, [])
        if len(ref_indices) > 1 or len(pred_indices) > 1:
            ambiguous_refs.extend(ref_indices)
            ambiguous_preds.extend(pred_indices)
            ambiguous_keys.append({"category": k[0], "series": k[1],
                                   "reference_rows": ref_indices, "prediction_rows": pred_indices})

    matches, used_pred, matched_cats, matched_series = [], set(), 0, 0
    numeric_errors = defaultdict(list)
    for k, ref_indices in ref_by_key.items():
        pred_indices = pred_by_key.get(k, [])
        if len(ref_indices) != 1 or len(pred_indices) != 1:
            continue
        ri, pi = ref_indices[0], pred_indices[0]
        ref, pred = refs[ri], preds[pi]
        used_pred.add(pi)
        ref_value, pred_value = _number(ref.get("value")), _number(pred.get("value"))
        ref_unit, pred_unit = ref.get("unit"), pred.get("unit")
        units_ok = ref_unit == pred_unit or unit_compatibility.get((pred_unit, ref_unit), False)
        delta = pred_value - ref_value if ref_value is not None and pred_value is not None and units_ok else None
        if delta is not None:
            numeric_errors[str(ref_unit or "unspecified")].append((delta, ref_value, pred_value))
        matches.append({"reference_index": ri, "prediction_index": pi, "category": ref.get("category"),
                        "series": ref.get("series"), "reference": ref.get("value"),
                        "prediction": pred.get("value"), "unit": ref_unit,
                        "unit_compatible": bool(units_ok), "error": delta})

    # Label accuracy is distinct-label accuracy; full-cell matching above also
    # verifies that category and series are associated with the same value.
    mapped_pred_series = set(pred_series)
    if len(ref_series) == 1 and len(pred_series) == 1 and any(re.fullmatch(r"series_\d+", s) for s in pred_series):
        mapped_pred_series = set(ref_series)
    matched_cats = len(ref_cats & pred_cats)
    matched_series = len(ref_series & mapped_pred_series)
    unit_mismatches = sum(not match["unit_compatible"] for match in matches)

    missing = len(refs) - len(matches)
    extra = len(preds) - len(used_pred)
    per_unit = {}
    reference_scales = defaultdict(list)
    for row in refs:
        value = _number(row.get("value"))
        if value is not None:
            reference_scales[str(row.get("unit") or "unspecified")].append(value)
    for unit, pairs in sorted(numeric_errors.items()):
        errors = [p[0] for p in pairs]
        nonzero = [(e, ref) for e, ref, _ in pairs if ref != 0]
        ref_values = reference_scales[unit]
        scale = max(ref_values) - min(ref_values) if ref_values else 0
        rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
        per_unit[unit] = {
            "numeric_pairs": len(pairs), "MAE": sum(abs(e) for e in errors) / len(errors),
            "RMSE": rmse,
            "MAPE_percent": (sum(abs(e / ref) for e, ref in nonzero) / len(nonzero) * 100) if nonzero else None,
            "MAPE_pairs": len(nonzero), "NRMSE_range": rmse / scale if scale else None,
            "reference_range": scale or None,
        }

    return {
        "chart_id": chart_id, "reference_cells": len(refs), "prediction_cells": len(preds),
        "matched_cells": len(matches), "missing_values": missing, "extra_values": extra,
        "unit_mismatches": unit_mismatches,
        "value_precision": len(matches) / len(preds) if preds else (1.0 if not refs else 0.0),
        "value_recall_coverage": len(matches) / len(refs) if refs else (1.0 if not preds else 0.0),
        "reference_categories": len(ref_cats), "matched_categories": matched_cats,
        "reference_series": len(ref_series), "matched_series": matched_series,
        "category_accuracy": matched_cats / len(ref_cats) if ref_cats else None,
        "series_accuracy": matched_series / len(ref_series) if ref_series else None,
        "fully_reconstructed": bool(refs) and len(matches) == len(refs) and not extra,
        "ambiguous_reference_rows": sorted(set(ambiguous_refs)),
        "ambiguous_prediction_rows": sorted(set(ambiguous_preds)), "ambiguous_keys": ambiguous_keys,
        "matches": matches, "numeric_metrics_by_unit": per_unit,
        "pooled_numeric_metrics": None,
        "numeric_error_note": "No pooled error across units; inspect numeric_metrics_by_unit.",
    }
