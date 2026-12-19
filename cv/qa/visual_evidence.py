"""Read-only checks on numeric CV evidence before the CLI publishes an answer."""
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
import re
from statistics import linear_regression

from cv.contracts.normalization import label, normalize_value


def finite(value):
    return type(value) in (int, float) and isfinite(value)


def valid_box(box, size):
    return (isinstance(box, (tuple, list)) and len(box) == 4 and all(map(finite, box))
            and 0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1])


def center(box, axis):
    return (box[axis] + box[axis + 2]) / 2


def calibration_issue(fit, endpoint, bars, axis, size):
    """Check retained tick geometry and sensitivity in units of image pixels."""
    slope, intercept = fit.get("slope"), fit.get("intercept")
    if not finite(slope) or not finite(intercept) or (slope if axis == 0 else -slope) <= 0:
        return "invalid_calibration"
    ticks = fit.get("ticks", [])
    cross = 1 - axis
    positions, values, cross_positions = [], [], []
    for tick in ticks:
        box, pos, value = tick.get("bbox"), tick.get("position"), tick.get("value")
        if not valid_box(box, size) or not finite(pos) or not finite(value):
            return "invalid_tick_evidence"
        text = tick.get("text")
        if not isinstance(text, str) or normalize_value(text)["value"] != value:
            return "tick_transcription_mismatch"
        if abs(pos - center(box, axis)) > 1:
            return "tick_position_mismatch"
        outside = (box[1] >= max(b[3] for b in bars) if axis == 0
                   else box[2] <= min(b[0] for b in bars))
        if not outside:
            return "tick_overlaps_plot"
        positions.append(pos)
        values.append(value)
        cross_positions.append(box[1] if axis == 0 else box[2])
    ordered = sorted(zip(positions, values))
    if (len(ordered) < 3 or any(p2-p1 < 4 or (v2-v1)*slope <= 0
                               for (p1,v1),(p2,v2) in zip(ordered, ordered[1:]))):
        return "ticks_not_distinct_or_monotonic"
    # Two pixels accommodate integer box quantization. Evaluate this provisional
    # budget separately from the historical benchmark's accuracy tolerance.
    pixel_budget = 2
    if max(cross_positions)-min(cross_positions) > max(
            tick["bbox"][cross+2]-tick["bbox"][cross] for tick in ticks):
        return "ticks_not_on_common_axis"
    if max(abs(slope*p+intercept-v)/abs(slope) for p,v in ordered) > pixel_budget:
        return "calibration_residual_exceeds_pixel_budget"
    predicted = slope*endpoint+intercept
    for i in range(len(ordered)):
        support = ordered[:i]+ordered[i+1:]
        if len(support) < 3:
            break
        alternative, offset = linear_regression(*zip(*support))
        if abs(alternative*endpoint+offset-predicted)/abs(slope) > pixel_budget:
            return "calibration_sensitive_to_single_tick"
    return None


def cell_issue(source, evidence, size, bars):
    box = (source.get("geometry") or {}).get("bbox")
    if not valid_box(box, size) or tuple(box) not in bars:
        return "bar_box_missing_or_invalid"
    axis = 0 if evidence["orientation"] == "horizontal" else 1
    cross = 1-axis
    endpoint = source["cv_proof"]["endpoint_pixel"]
    baseline = evidence["baseline_pixel"]
    if not finite(baseline) or not finite(endpoint):
        return "bar_endpoint_or_baseline_missing"
    near, far = (box[axis], box[axis+2]) if axis == 0 else (box[axis+2], box[axis])
    if abs(far-endpoint) > 1 or abs(near-baseline) > 3:
        return "bar_endpoint_or_baseline_mismatch"
    associated = []
    for item in evidence["categories"]:
        region = item.get("bbox")
        if not valid_box(region, size):
            continue
        outside = region[2] <= box[0] if axis == 0 else region[1] >= box[3]
        if outside:
            associated.append((abs(center(region, cross)-center(box, cross)), label(item["text"])["normalized"]))
    associated.sort(key=lambda item:item[0])
    thickness = box[cross+2]-box[cross]
    if (not associated or associated[0][0] > thickness or associated[0][1] != source["category"]["normalized"]
            or len(associated)>1 and associated[1][0]-associated[0][0] < 1):
        return "category_geometry_unconfirmed"
    fit = evidence["calibration"]
    issue = calibration_issue(fit, endpoint, bars, axis, size)
    if issue:
        return issue
    # Plain integers beside the tip on count charts only. Reuse the historical
    # label-side confidence floor. Multiple plausible tokens trigger abstention.
    if source["value"]["unit"] == "count" and source["value"]["multiplier"] is None:
        numbers = []
        for token in evidence["ocr_texts"]:
            region = token.get("bbox")
            text = token.get("text", "").strip()
            confidence = token.get("confidence")
            if (not valid_box(region, size) or not finite(confidence) or confidence < .55
                    or not re.fullmatch(r"[0-9]{1,12}", text)):
                continue
            gap = region[0]-endpoint if axis == 0 else endpoint-region[3]
            if 0 <= gap <= thickness and box[cross] <= center(region, cross) < box[cross+2]:
                numbers.append(int(text))
        if len(numbers) > 1 or numbers and abs(numbers[0]-source["value"]["raw"]) > .5:
            return "printed_value_conflict"
    return None


def image_size(image_path, expected_hash):
    if image_path is None:
        return None
    from PIL import Image
    try:
        raw = Path(image_path).read_bytes()
        if sha256(raw).hexdigest() != expected_hash:
            return None
        with Image.open(BytesIO(raw)) as image:
            size = image.size
            image.verify()
        return size
    except (OSError, SyntaxError, Image.DecompressionBombError):
        return None


def enforce_visual_evidence(payload, export, review, image_path):
    response = payload["answer"]
    sources = response["sources"]
    if not sources or response["plan"]["intent"] == "summary":
        return payload
    evidence = {**payload["bundle"]["cv_evidence"], "baseline_pixel": export.get("baseline_pixel")}
    issue = None
    size = image_size(image_path, evidence["source_image_sha256"])
    note = (review or {}).get("evidence")
    if size is None:
        issue = "source_image_unverified"
    elif not isinstance(note, str) or not note.strip():
        issue = "structure_evidence_missing"
    elif (evidence.get("geometry_diagnostics") or {}).get("class") != "unstacked":
        issue = "structure_not_corroborated"
    elif review["structure"] == "grouped":
        # The historical export cannot establish visual symbol-to-series linkage.
        issue = "series_visual_evidence_unavailable"
    else:
        bars = {tuple(bar["bbox"]) for bar in export.get("bars", []) if valid_box(bar.get("bbox"), size)}
        for source in sources:
            issue = cell_issue(source, evidence, size, bars)
            if issue:
                break
    if issue:
        response.update(status="insufficient_data", reason=issue, text="Abstention — "+issue,
                        result=None, unit=None, comparison=None, sources=[], limits=[])
    return payload
