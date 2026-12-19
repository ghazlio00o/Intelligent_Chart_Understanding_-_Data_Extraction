"""CV4 experimental policies. All evidence is local to the image."""
from dataclasses import dataclass
from itertools import combinations
import re
import unicodedata

try:
    from .contracts.normalization import normalize_value, unit_evidence
except ImportError:
    from contracts.normalization import normalize_value, unit_evidence


@dataclass(frozen=True)
class Options:
    units: bool = False
    calibration: bool = False
    geometry: bool = False
    trace: bool = False


CURRENCIES = {
    "EUR": r"\beuros?\b|\bEUR\b|€",
    "USD": r"\bU\.?\s*S\.?\s+dollars?\b|\bUSD\b",
    "CAD": r"\bCanadian dollars?\b|\bCAD\b",
    "AUD": r"\bAustralian dollars?\b|\bAUD\b",
    "GBP": r"\bGBP\b|\bBritish pounds?\b",
}
SCALES = {"thousand": 1000, "million": 1000000, "billion": 1000000000}


def evidence_from_text(text, source, role, bbox, confidence=None):
    text = str(text)
    rate = bool(re.search(r"\b(per|par)\b", text, re.I))
    units = [unit for unit, pattern in CURRENCIES.items() if re.search(pattern, text, re.I)]
    if re.search(r"\bpercentage points?\b", text, re.I):
        units.append("percentage_point")
    elif re.search(r"%|\bpercent(?:age)?\b", text, re.I):
        units.append("percent")
    elif re.search(r"\bnumber of\b", text, re.I):
        units.append("count")
    scales = sorted({factor for word, factor in SCALES.items() if re.search(rf"\b{word}s?\b", text, re.I)})
    if role == "tick" and re.fullmatch(r"\s*[+-]?\d[\d., ]*[kK]\s*", text):
        scales = [1000]  # existing numeric parser applies this explicit tick suffix
    if rate:
        units, scales = [], []
    if not units and not scales:
        units = [None]
    return [{"source": source, "role": role, "text": text, "bbox": bbox, "confidence": confidence,
             "unit": unit, "multiplier": factor, "unresolved_rate": rate}
            for unit in (units or [None]) for factor in (scales or [None])]


def unit_transport(texts, calibration, orientation, frame):
    """Collect axis-local evidence and separate historic magnitude from contract magnitude."""
    left, top, right, bottom = frame
    proofs = []
    for tick in calibration["ticks"]:
        proofs.extend(evidence_from_text(tick["text"], "calibration", "tick", tick["bbox"], tick.get("confidence")))
    tick_factors = {e["multiplier"] for e in proofs if e["multiplier"] is not None}
    tick_count_with_scale = sum(any(e["multiplier"] for e in evidence_from_text(t["text"], "", "tick", t["bbox"]))
                                for t in calibration["ticks"])
    if calibration.get("unit"):
        proofs.extend(evidence_from_text(calibration["unit"], "calibration", "fit_unit", None))
    for text in texts:
        x1, y1, x2, y2 = text["bbox"]
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        # Axis-side title, separated from bar interiors and aligned with the plot.
        if orientation == "v_bar":
            in_scope = (x2 <= left - 2 and left - x2 <= 150
                        and top - 10 <= center_y <= bottom + 10)
        else:
            in_scope = (bottom + 2 <= y1 <= bottom + 95 and left <= center_x <= right)
        raw = text["text"]
        axis_words = re.search(r"[A-Za-z]{3}", raw) and re.search(
            r"\b(in|per|number|percentage|percent|proportion|share)\b", raw, re.I)
        chart_title = (text.get("role") == "title" and y2 <= top and
                       re.search(r"\b(?:all (?:values|amounts) (?:are )?(?:given )?in)\b", raw, re.I))
        if (in_scope and axis_words) or chart_title:
            proofs.extend(evidence_from_text(raw, "ocr", "chart_title" if chart_title else "quantity_axis_title",
                                             text["bbox"], text.get("confidence")))
    contract = []
    for proof in proofs:
        if proof["unit"] or proof["multiplier"] or proof["unresolved_rate"]:
            contract.append(unit_evidence(proof["source"] + "." + proof["role"], proof["text"],
                                          unit=proof["unit"], multiplier=proof["multiplier"]))
        elif "$" in proof["text"] or "£" in proof["text"]:
            contract.append(unit_evidence(proof["source"] + "." + proof["role"], "$" if "$" in proof["text"] else "£"))
    resolution = normalize_value(None, evidence=contract)
    scaled_ticks = tick_count_with_scale == len(calibration["ticks"]) and len(tick_factors) == 1
    partial_scaled_ticks = tick_count_with_scale > 0 and not scaled_ticks
    unresolved_rate = any(e["unresolved_rate"] for e in proofs)
    conflicting_scale = len({p["multiplier"] for p in contract if p["multiplier"] is not None}) > 1
    # Old CSV keeps chart-native values. Never expose a new unit there when it
    # would mask a different magnitude (millions vs base) or an unresolved rate.
    legacy_unit = resolution["unit"] if not any(
        (resolution["multiplier"], unresolved_rate, partial_scaled_ticks, conflicting_scale)) else None
    if calibration.get("unit") and resolution["unit_status"] == "unknown" and not unresolved_rate:
        legacy_unit = calibration["unit"]
    basis = "base" if scaled_ticks or partial_scaled_ticks or unresolved_rate else "display"
    if partial_scaled_ticks or unresolved_rate:
        contract = [dict(item, multiplier=None, unit=None) for item in contract]
    return {
        "evidence": proofs, "contract_evidence": contract, "legacy_unit": legacy_unit,
        "contract_input_basis": basis, "unit_status": resolution["unit_status"],
        "unresolved_rate": unresolved_rate, "mixed_tick_magnitude": partial_scaled_ticks,
        "conflicting_scale": conflicting_scale,
    }


def apply_unit_transport(result, texts, orientation):
    """Apply E1 to a CV4 result in place, independently of calibration policy."""
    bars, calibration = result["bars"], result.get("calibration")
    if not bars or not calibration:
        return
    boxes = [bar["bbox"] for bar in bars]
    frame = (min(box[0] for box in boxes), min(box[1] for box in boxes),
             max(box[2] for box in boxes), max(box[3] for box in boxes))
    transport = unit_transport(texts, calibration, orientation, frame)
    result["unit_transport"] = transport
    for row in result["rows"]:
        row["unit"] = transport["legacy_unit"]


def geometry_class(rectangles, orientation, baseline):
    category = 0 if orientation == "v_bar" else 1
    axis = 1 - category
    pairs = []
    for u, v in combinations(rectangles, 2):
        a, b = sorted((u["bbox"], v["bbox"]), key=lambda box: box[axis])
        overlap = min(a[category + 2], b[category + 2]) - max(a[category], b[category])
        smallest = min(a[category + 2] - a[category], b[category + 2] - b[category])
        if overlap <= .8 * max(1, smallest) or abs(a[axis + 2] - b[axis]) > 3:
            continue
        at_base = (abs(a[axis + 2] - baseline) <= 3 and abs(b[axis] - baseline) <= 3
                   and a[axis] < baseline - 3 and b[axis + 2] > baseline + 3)
        pairs.append({"boxes": [a, b], "at_common_baseline": at_base})
    if not pairs:
        return {"class": "unstacked", "pairs": []}
    diverging = [pair for pair in pairs if pair["at_common_baseline"]]
    centers = [(p["boxes"][0][category] + p["boxes"][0][category + 2]) / 2 for p in diverging]
    distinct = centers and max(centers) - min(centers) > 8
    if len(diverging) == len(pairs) and distinct:
        kind = "diverging_unresolved"
    elif len(diverging) == len(pairs):
        kind = "ambiguous_geometry"
    else:
        kind = "stacked"
    return {"class": kind, "baseline": baseline, "pairs": pairs}


def calibration_trace(name, texts, candidates, fit, reason, orientation, frame, parser):
    axis = 1 if orientation == "v_bar" else 0
    left, top, right, bottom = frame
    retained = {tuple(tick["bbox"]) for tick in (fit or {}).get("ticks", [])}
    eligible = {tuple(tick["bbox"]) for tick in candidates}
    output = []
    for item in texts:
        raw, box = item["text"], item["bbox"]
        parsed = parser(raw)
        coord = (box[axis] + box[axis + 2]) / 2
        key = tuple(box)
        status = ("retained" if key in retained else "fit_rejected" if key in eligible else
                  "parse_failed" if parsed is None else "low_confidence" if item.get("confidence", 0) < .35
                  else "geometry_or_axis_cluster")
        residual = parsed["value"] - (fit["slope"] * coord + fit["intercept"]) if parsed and fit and key in eligible else None
        output.append({"raw": raw, "normalized": unicodedata.normalize("NFKC", raw).strip(), "bbox": box,
                       "position": coord, "parsed_value": parsed["value"] if parsed else None,
                       "unit": parsed["unit"] if parsed else None, "confidence": item.get("confidence"),
                       "status": status, "residual": residual})
    return {"attempt": name, "count": len(output), "valid_count": len(candidates), "consensus": len(retained),
            "slope": fit["slope"] if fit else None, "intercept": fit["intercept"] if fit else None,
            "calibrated_range": ([min(t["position"] for t in fit["ticks"]), max(t["position"] for t in fit["ticks"])]
                                 if fit else None),
            "geometric_range": [top, bottom] if axis else [left, right],
            "abstention_reason": reason, "candidates": output}


def spatial_ticks(candidates, orientation, frame, *, percent_only=False):
    """Restrict candidates to the plot's value span and immediate axis margin."""
    left, top, right, bottom = frame
    if orientation == "v_bar":
        near = lambda tick: 0 <= left - tick["bbox"][2] <= 54 and top - 12 <= tick["position"] <= bottom + 12
    else:
        near = lambda tick: 0 <= tick["bbox"][1] - bottom <= 34 and left - 12 <= tick["position"] <= right + 12
    return [tick for tick in candidates if near(tick) and (not percent_only or tick["unit"] == "percent")]


def fit_span(fit, orientation, frame):
    if not fit:
        return 0
    left, top, right, bottom = frame
    length = bottom - top if orientation == "v_bar" else right - left
    return (max(t["position"] for t in fit["ticks"]) - min(t["position"] for t in fit["ticks"])) / max(1, length)
