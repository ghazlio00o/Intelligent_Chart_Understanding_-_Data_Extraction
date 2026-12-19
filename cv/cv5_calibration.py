"""Opt-in Day 5 value-axis OCR and conservative calibration experiments."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
import math
import re
from time import perf_counter
import unicodedata

import cv2
import numpy as np

try:
    from .cv4_experiments import apply_unit_transport
except ImportError:
    from cv4_experiments import apply_unit_transport

VARIANTS = {
    "C1": (True, False, False), "C2": (False, True, False),
    "C3": (False, False, True), "C4": (True, True, True),
}
PROFILES = (("raw", 1), ("gray", 2), ("contrast", 3), ("binary", 4))
NUMBER = re.compile(r"^([+-]?(?:[0-9]{1,3}(?: [0-9]{3})+|[0-9]+)(?:[.,][0-9]+)?) ?([%€$£])?$")


def numeric_text(raw):
    """Parse an observed token, without suffix repair or locale guesses."""
    token = " ".join(unicodedata.normalize("NFKC", raw).replace("−", "-").split())
    match = NUMBER.fullmatch(token)
    if not match:
        return None
    digits, symbol = match.groups()
    if re.fullmatch(r"[1-9][0-9]{0,2}[.,][0-9]{3}", digits.lstrip("+-")):
        return None
    value = float(digits.replace(" ", "").replace(",", "."))
    if not math.isfinite(value):
        return None
    return value, {"%": "percent", "€": "EUR"}.get(symbol), symbol


def frame_of(bars):
    return [min(bar["bbox"][0] for bar in bars), min(bar["bbox"][1] for bar in bars),
            max(bar["bbox"][2] for bar in bars), max(bar["bbox"][3] for bar in bars)]


def candidate_axis(box, orientation, frame):
    left, top, right, bottom = frame
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if orientation == "v_bar":
        return (1 <= left - x2 <= max(28, .065 * (right - left))
                and top - max(35, .55 * (bottom - top)) <= cy <= bottom + 16
                and y2 - y1 <= 1.3 * max(1, x2 - x1))
    return (1 <= y1 - bottom <= max(24, .05 * (bottom - top))
            and left - 15 <= cx <= right + max(38, .35 * (right - left))
            and y2 - y1 <= 1.3 * max(1, x2 - x1))


def axis_tokens(attempts, orientation, frame, *, filter_titles=False):
    tokens, rejected = [], []
    for attempt in attempts:
        name = attempt["attempt"]
        if name not in ("global", "targeted"):
            continue
        for item in attempt["candidates"]:
            parsed = numeric_text(item["raw"])
            positional = candidate_axis(item["bbox"], orientation, frame)
            raw = item["raw"]
            if not parsed:
                reason = ("title_or_annotation" if re.search(r"[A-Za-z]{2,}", raw)
                          else "unit_only" if raw.strip() in "%€$£" and raw.strip() else "invalid_number")
            elif filter_titles and not positional:
                reason = "outside_tick_band_or_vertical_fragment"
            elif not filter_titles and item["status"] not in ("retained", "fit_rejected"):
                reason = "legacy_candidate_filter"
            elif (item["confidence"] or 0) < .35:
                reason = "low_confidence"
            else:
                reason = None
            if reason:
                rejected.append({"source": name, "raw": raw, "bbox": item["bbox"], "reason": reason})
                continue
            value, unit, symbol = parsed
            tokens.append({"text": raw, "bbox": item["bbox"], "position": item["position"],
                           "confidence": item["confidence"], "value": value, "unit": unit, "symbol": symbol,
                           "source": name})
    return tokens, rejected


def crop_specs(attempts, orientation, frame, image_shape):
    """Deduplicate spatially plausible line proposals. No actual label is assumed."""
    proposals = []
    axis = 1 if orientation == "v_bar" else 0
    for attempt in attempts:
        if attempt["attempt"] not in ("global", "targeted"):
            continue
        for item in attempt["candidates"]:
            box = item["bbox"]
            if (candidate_axis(box, orientation, frame) and
                    re.search(r"[0-9]", item["raw"]) and (item["confidence"] or 0) >= .15):
                proposals.append((box, item["raw"]))
    leads = []
    for box, raw in sorted(proposals, key=lambda x: -(x[0][2] - x[0][0])):
        pos = (box[axis] + box[axis + 2]) / 2
        if any(abs(pos - old) <= 6 for old, _, _ in leads):
            continue
        leads.append((pos, box, raw))
    left, _, _, _ = frame
    height, width = image_shape[:2]
    crops = []
    for pos, box, raw in sorted(leads)[:24]:
        x1, y1, x2, y2 = box
        if orientation == "v_bar":
            crop = (max(0, int(x1) - 8), max(0, int(y1) - 3),
                    min(width, left - 2, math.ceil(x2) + 9), min(height, math.ceil(y2) + 3))
        else:
            crop = (max(0, int(x1) - 6), max(0, int(y1) - 3),
                    min(width, math.ceil(x2) + 8), min(height, math.ceil(y2) + 3))
        if crop[2] - crop[0] >= 5 and crop[3] - crop[1] >= 5:
            crops.append({"position": pos, "proposal_bbox": box, "crop_bbox": list(map(int, crop)), "before": raw})
    return crops


def digit_symbol(raw):
    return "".join(ch for ch in raw if ch.isdigit() or ch in ".,+-"), "".join(ch for ch in raw if ch in "%€$£")


def local_ocr(rgb, specs, reader, *, emit_image=None):
    accepted, trace = [], []
    elapsed = 0
    for i, spec in enumerate(specs):
        x1, y1, x2, y2 = spec["crop_bbox"]
        raw_crop = cv2.cvtColor(rgb[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
        attempts, votes = [], Counter()
        for mode, factor in PROFILES:
            prepared = cv2.resize(raw_crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
            if mode == "contrast":
                prepared = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(prepared)
            elif mode == "binary":
                _, prepared = cv2.threshold(prepared, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if emit_image:
                emit_image(i, mode, prepared)
            py, px = prepared.shape
            start = perf_counter()
            found = reader.recognize(prepared, horizontal_list=[[0, px, 0, py]], free_list=[],
                                     allowlist="0123456789.,%$€£-+ ", detail=1, workers=0,
                                     reformat=False)
            elapsed += perf_counter() - start
            for polygon, raw, confidence in found:
                digits, symbol = digit_symbol(raw)
                parsed = numeric_text(raw)
                original = [[x1 + float(x) / factor, y1 + float(y) / factor] for x, y in polygon]
                attempts.append({"mode": mode, "scale": factor, "text": raw, "digits": digits, "symbols": symbol,
                                 "confidence": float(confidence), "polygon_original": original,
                                 "bbox_original": [min(j[0] for j in original), min(j[1] for j in original),
                                                   max(j[0] for j in original), max(j[1] for j in original)]})
                if mode != "raw" and parsed and confidence >= .32:
                    votes[parsed] += 1
        chosen = [token for token, count in votes.items() if count >= 2]
        if len(chosen) == 1:
            value, unit, symbol = chosen[0]
            supporting = [a for a in attempts if numeric_text(a["text"]) == chosen[0]]
            representative = max(supporting, key=lambda a: a["confidence"])
            accepted.append({"value": value, "unit": unit, "symbol": symbol, "position": spec["position"],
                             "text": representative["text"], "confidence": representative["confidence"],
                             "bbox": spec["proposal_bbox"], "source": "local_ocr_agreement"})
        trace.append({**spec, "input_digits_symbols": digit_symbol(spec["before"]), "attempts": attempts,
                      "accepted": len(chosen) == 1})
    return accepted, trace, elapsed


def consensus(ticks, orientation, *, robust=False):
    """Score affine hypotheses on original pixels with a strict monotone domain."""
    by_position = []
    for tick in sorted(ticks, key=lambda t: t["position"]):
        if by_position and abs(tick["position"] - by_position[-1][0]["position"]) <= 6:
            by_position[-1].append(tick)
        else:
            by_position.append([tick])
    # Conflicting OCR reads at the same tick do not become independent votes.
    points = [max(group, key=lambda t: t["confidence"]) for group in by_position
              if len({(t["value"], t["unit"], t["symbol"]) for t in group}) == 1]
    if len(points) < 3:
        return None, "fewer_than_three_unambiguous_ticks"
    x = np.asarray([p["position"] for p in points], dtype=float)
    y = np.asarray([p["value"] for p in points], dtype=float)
    direction = -1 if orientation == "v_bar" else 1
    hypotheses = []
    for i, j in combinations(range(len(points)), 2):
        if x[j] - x[i] < 15:
            continue
        slope = (y[j] - y[i]) / (x[j] - x[i])
        if slope * direction <= 0:
            continue
        intercept = y[i] - slope * x[i]
        residual = np.abs(y - (slope * x + intercept))
        tolerance = abs(slope) * (3 if robust else 4)
        mask = residual <= tolerance
        if mask.sum() < max(3, math.ceil(len(points) * .75)):
            continue
        if np.ptp(x[mask]) < .60 * np.ptp(x) or np.any(np.diff(y[mask]) * direction <= 0):
            continue
        hypotheses.append((int(mask.sum()), float(np.mean(residual[mask])), slope, mask))
    if not hypotheses:
        return None, "no_sufficient_monotone_consensus"
    support, _, _, mask = min(hypotheses, key=lambda h: (-h[0], h[1]))
    slope, intercept = map(float, np.polyfit(x[mask], y[mask], 1))
    if any(h[0] == support and abs(h[2] - slope) > .10 * abs(slope) for h in hypotheses):
        return None, "competing_slopes"
    chosen = [p for p, keep in zip(points, mask) if keep]
    units = {p["unit"] for p in chosen if p["unit"]}
    symbols = {p["symbol"] for p in chosen if p["symbol"]}
    if len(units) > 1 or len(symbols) > 1 or (symbols and any(not p["symbol"] for p in chosen)):
        return None, "conflicting_or_unconfirmed_units"
    residuals = y - (slope * x + intercept)
    return {"slope": slope, "intercept": intercept, "unit": next(iter(units), None),
            "ticks": chosen, "rejected_ticks": [p for p, keep in zip(points, mask) if not keep],
            "residuals": residuals.tolist(), "domain": [float(x[mask][0]), float(x[mask][-1])],
            "rmse_ticks": float(np.sqrt(np.mean(residuals[mask] ** 2))), "scale": "linear"}, None


def supported_fit(result, fit, frame):
    orientation = result["chart_type"]
    left, top, right, bottom = frame
    lo, hi = fit["domain"]
    extent = bottom - top if orientation == "v_bar" else right - left
    if hi - lo < .45 * extent:
        return "insufficient_plot_span"
    if any("Symboles %" in e for e in result["errors"] if e) and fit["unit"] != "percent":
        return "percent_guard_requires_visible_symbols"
    if any("contradiction" in e for e in result["errors"] if e):
        return "historical_bar_label_contradiction"
    return None


def has_unresolved_rows(result):
    # Recovery does not alter any chart on which the accepted profile emitted a value.
    return bool(result["rows"]) and all(row["value"] is None for row in result["rows"])


def recover(result, variant, attempts, local_ticks, texts):
    """Recover only bounded values from already unambiguous CV4 identities."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    output = deepcopy(result)
    if not has_unresolved_rows(result):
        return output, {"reason": "baseline_accepted_or_geometry_abstention", "seconds": 0}
    use_ocr, filter_titles, robust = VARIANTS[variant]
    start = perf_counter()
    orientation = result["chart_type"]
    frame = frame_of(result["bars"])
    saved, rejected = axis_tokens(attempts, orientation, frame, filter_titles=filter_titles)
    # New OCR replaces conflicting earlier readings at the same position;
    # its high-agreement measurements stay separate from historical candidates.
    tokens = list(local_ticks) if use_ocr else saved
    if use_ocr and filter_titles:
        provisional, _ = consensus(tokens, orientation, robust=True)
        if provisional:
            symbols = {tick["symbol"] for tick in provisional["ticks"]}
            for tick in saved:
                expected = provisional["slope"] * tick["position"] + provisional["intercept"]
                if (tick["symbol"] in symbols
                        and abs(tick["value"] - expected) <= 3 * abs(provisional["slope"])
                        and all(abs(tick["position"] - local["position"]) > 6 for local in tokens)):
                    tokens.append(tick)
    fit, reason = consensus(tokens, orientation, robust=robust)
    if fit:
        reason = supported_fit(result, fit, frame)
    selected_source = "local_ocr" if use_ocr else "saved_ocr"
    primary_reason = reason
    if use_ocr and filter_titles and (not fit or reason):
        # A failed recrop must not erase independently sufficient saved ticks.
        fallback, rejection = consensus(saved, orientation, robust=robust)
        if fallback:
            rejection = supported_fit(result, fallback, frame)
        if fallback and not rejection:
            fit, reason, tokens = fallback, None, saved
            selected_source = "filtered_saved_ocr_fallback"
    if not fit or reason:
        return output, {"reason": reason, "candidates": tokens, "rejected": rejected,
                        "fit": fit, "source": selected_source, "seconds": perf_counter() - start}
    low, high = fit["domain"]
    recovered = 0
    for row in output["rows"]:
        endpoint = row.get("endpoint_pixel")
        if (not row.get("category") or row.get("error") == "ambiguous_multiple_bars_for_cell"
                or endpoint is None or not low <= endpoint <= high):
            continue
        row["value"] = fit["slope"] * endpoint + fit["intercept"]
        row["error"] = None
        row["unit"] = fit["unit"]
        row["pixel_value_uncertainty"] = abs(fit["slope"])
        recovered += 1
    if recovered:
        output["calibration"] = fit
        output["errors"] = []
        output["status"] = "success" if recovered == len(output["rows"]) else "partial"
        apply_unit_transport(output, texts, orientation)
    return output, {"reason": None if recovered else "all_rows_ambiguous_or_outside_observed_domain",
                    "candidates": tokens, "rejected": rejected, "fit": fit, "recovered": recovered,
                    "source": selected_source, "primary_reason": primary_reason,
                    "seconds": perf_counter() - start}
