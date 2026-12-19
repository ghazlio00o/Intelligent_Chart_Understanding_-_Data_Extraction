"""Versioned, value-independent P2.3 matching and numeric scoring."""
from collections import defaultdict
from math import isfinite, sqrt
import re

from .metrics import normalize_label

VERSION = "2.0.0"
ABSOLUTE_TOLERANCE = 1e-9
RELATIVE_TOLERANCE = .05


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def number(row):
    value = row.get("value")
    return value if type(value) in (float, int) and isfinite(value) else None


def series_fallback(refs, preds, reference_series_columns):
    ref_names = {normalize_label(row.get("series")) for row in refs}
    ids = {normalize_label(row.get("series_id")) for row in preds}
    if reference_series_columns != 1 or len(ref_names) != 1 or len(ids) != 1:
        return None
    name, technical_id = next(iter(ref_names)), next(iter(ids))
    if not name or not re.fullmatch(r"series_\d+", technical_id):
        return None
    if any(normalize_label(row.get("series")) not in ("", technical_id, name) for row in preds):
        return None
    return name


def match_cells(chart_id, refs, preds, *, reference_series_columns=None):
    """Return key events with disjoint input indices. No values enter this routine."""
    fallback = series_fallback(refs, preds, reference_series_columns)
    by_key = [defaultdict(list), defaultdict(list)]
    categories, series = [set(), set()], [set(), set()]
    details = []
    for side, rows in enumerate((refs, preds)):
        for index, row in enumerate(rows):
            if row.get("chart_id", chart_id) != chart_id:
                raise ValueError("Input row is from a different chart")
            category = normalize_label(row.get("category"))
            name = normalize_label(row.get("series"))
            if side == 1 and fallback:
                name = fallback
            if category:
                categories[side].add(category)
            if name:
                series[side].add(name)
            if category and name:
                by_key[side][(chart_id, category, name)].append(index)
            else:
                details.append({
                    "key": (chart_id, category, name), "status": "ambiguous_missing_label",
                    "reference_indices": [index] if not side else [],
                    "prediction_indices": [index] if side else [],
                })
    references, predictions = by_key
    for key in sorted(references.keys() | predictions.keys()):
        ri, pi = references.get(key, []), predictions.get(key, [])
        if len(ri) > 1 or len(pi) > 1:
            status = "ambiguous_duplicate_key"
        elif ri and pi:
            status = "matched"
        else:
            status = "missing" if ri else "extra"
        details.append({"key": key, "status": status, "reference_indices": ri, "prediction_indices": pi})
    return {
        "details": details, "fallback_series": fallback,
        "reference_categories": len(categories[0]), "matched_categories": len(categories[0] & categories[1]),
        "reference_series": len(series[0]), "matched_series": len(series[0] & series[1]),
    }


def score_pair(ref, pred):
    value, estimate = number(ref), number(pred)
    unit, pred_unit = ref.get("unit"), pred.get("unit")
    score = {"reference_value": value, "prediction_value": estimate, "reference_unit": unit,
             "prediction_unit": pred_unit, "error": None, "exact": None, "within_tolerance": None}
    if value is None or estimate is None:
        score["numeric_status"] = "missing_value"
    elif not unit or not pred_unit:
        score["numeric_status"] = "unknown_unit"
    elif unit != pred_unit:
        score["numeric_status"] = "incompatible_units"
    else:
        delta = estimate - value
        score.update(numeric_status="comparable", error=delta,
                     exact=abs(delta) <= ABSOLUTE_TOLERANCE,
                     within_tolerance=abs(delta) <= max(ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE * abs(value)))
    return score


def match_rates(matched, references, predictions):
    return {"coverage": rate(matched, references), "precision": rate(matched, predictions),
            "f1": rate(2 * matched, references + predictions)}


def summarize_numeric(pairs):
    by_unit = defaultdict(list)
    for pair in pairs:
        if pair["numeric_status"] == "comparable":
            by_unit[pair["reference_unit"]].append(pair)
    result = {}
    for unit, rows in sorted(by_unit.items()):
        errors = [row["error"] for row in rows]
        percentage_errors = [abs(row["error"] / row["reference_value"]) for row in rows if row["reference_value"] != 0]
        result[unit] = {
            "pairs": len(rows), "exact": sum(row["exact"] for row in rows),
            "within_tolerance": sum(row["within_tolerance"] for row in rows),
            "MAE": sum(map(abs, errors)) / len(rows), "RMSE": sqrt(sum(error ** 2 for error in errors) / len(rows)),
            "MAPE_percent": (100 * sum(percentage_errors) / len(percentage_errors)) if percentage_errors else None,
            "MAPE_nonzero_pairs": len(percentage_errors),
        }
    return result


def evaluate_chart(chart_id, refs, preds, *, reference_series_columns=None):
    identity = match_cells(chart_id, refs, preds, reference_series_columns=reference_series_columns)
    counts = defaultdict(int)
    scored_pairs = []
    for detail in identity["details"]:
        ri, pi, status = detail["reference_indices"], detail["prediction_indices"], detail["status"]
        if status == "matched":
            numeric = score_pair(refs[ri[0]], preds[pi[0]])
            detail.update(numeric)
            scored_pairs.append(numeric)
        elif status.startswith("ambiguous"):
            counts["ambiguous_references"] += len(ri)
            counts["ambiguous_predictions"] += len(pi)
            counts["ambiguous_events"] += 1
        else:
            counts[status] += 1
    valued = sum(number(row) is not None for row in preds)
    matched = len(scored_pairs)
    with_value = sum(pair["prediction_value"] is not None for pair in scored_pairs)
    return {
        **identity, "references": len(refs), "predictions": len(preds), "valued_predictions": valued,
        "matched": matched, "matched_with_value": with_value,
        "missing": counts["missing"], "extra": counts["extra"],
        "ambiguous_references": counts["ambiguous_references"], "ambiguous_predictions": counts["ambiguous_predictions"],
        "ambiguous_events": counts["ambiguous_events"],
        "abstentions": len(preds) - valued, "zero_value_chart": int(valued == 0),
        "comparable": sum(pair["numeric_status"] == "comparable" for pair in scored_pairs),
        "unknown_unit": sum(pair["numeric_status"] == "unknown_unit" for pair in scored_pairs),
        "incompatible_units": sum(pair["numeric_status"] == "incompatible_units" for pair in scored_pairs),
        "matched_without_value": matched - with_value,
        "identity_rates": match_rates(matched, len(refs), len(preds)),
        "valued_rates": match_rates(with_value, len(refs), valued),
        "numeric_by_unit": summarize_numeric(scored_pairs),
    }
