"""Opt-in, reference-free geometry experiments on frozen CV4 evidence."""
from collections import defaultdict
from copy import deepcopy
from time import perf_counter
from types import FunctionType

import cv2
import numpy as np

from .bar_extractor import detect_rectangles, group_baseline
from .cv4_identity import center

ARMS = {"G0": (), "G1": ("small",), "G2": ("fragments",),
        "G3": ("legend",), "G4": ("small", "fragments", "legend")}


class ObserveComponents:
    def __init__(self, mask_sink=None):
        self.components = []
        self.before_close = []
        self.mask_sink = mask_sink

    def __getattr__(self, key):
        return getattr(cv2, key)

    def connectedComponentsWithStats(self, mask, *args):
        result = cv2.connectedComponentsWithStats(mask, *args)
        band = len(self.components)
        if self.mask_sink:
            self.mask_sink(band, mask)
        components = []
        for x, y, w, h, area in map(lambda row: map(int, row), result[2][1:]):
            components.append({"bbox": [x, y, x+w, y+h], "area": area, "mask": band})
        self.components.append(components)
        return result

    def morphologyEx(self, mask, operation, kernel):
        band = len(self.before_close)
        if self.mask_sink:
            self.mask_sink(f"{band:02d}_before_close", mask)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        self.before_close.append([
            {"bbox": [x, y, x+w, y+h], "area": area, "mask": band}
            for x, y, w, h, area in map(lambda row: map(int, row), stats[1:])
            if w >= 2 and h >= 2
        ])
        return cv2.morphologyEx(mask, operation, kernel)


def observe(rgb, orientation, mask_sink=None):
    observer = ObserveComponents(mask_sink)
    detector = FunctionType(detect_rectangles.__code__, {**detect_rectangles.__globals__, "cv2": observer})
    accepted = detector(rgb)
    retained, baseline = group_baseline(accepted, orientation)
    a = {tuple(r["bbox"]) for r in accepted}
    k = {tuple(r["bbox"]) for r in retained}
    height, width = rgb.shape[:2]
    minimum = min(height, width)
    result = []
    for components in observer.components:
        for component in components:
            x, y, r, b = component["bbox"]
            w, h = r-x, b-y
            area = component["area"]
            reasons = [name for name, failed in (
                ("minimum_side", min(w,h) < max(3, round(minimum*.005))),
                ("minimum_length", max(w,h) < max(12, round(minimum*.03))),
                ("minimum_area", area < max(30, round(width*height*.00015))),
                ("fill_ratio", area/(w*h) < .82),
                ("maximum_extent", w > width*.8 or h > height*.88),
                ("image_border", x < width*.025 or r > width*.96 or y < height*.02 or b > height*.90))
                if failed]
            box = tuple(component["bbox"])
            # Use the replayed detector as authority for stage membership.
            stage = "retained" if box in k else "baseline_filtered" if box in a else "rectangle_filtered"
            result.append({**component, "stage": stage, "reasons": reasons if stage == "rectangle_filtered"
                           else ["baseline_alignment"] if stage == "baseline_filtered" else []})
    return {"components": result, "before_close": observer.before_close,
            "accepted": accepted, "retained": retained, "baseline": baseline}


def overlap(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1]))


def color_at(rgb, box):
    x,y,r,b = box
    return np.median(rgb[y:b, x:r], axis=(0,1))


def bar_context(export):
    rows = export["rows"]
    if (len(rows) < 2 or export["chart_type"] not in ("v_bar","h_bar") or
            export.get("geometry_diagnostics", {}).get("class") != "unstacked" or
            export.get("baseline_pixel") is None or export.get("errors") and export.get("calibration") is None):
        return None
    axis = int(export["chart_type"] == "h_bar")
    baseline = export["baseline_pixel"]
    value_axis = 1-axis
    # Guard mixed value directions independently of the curvature of any candidate.
    directions = {int(row["bar_bbox"][value_axis + 2] > baseline+3) -
                  int(row["bar_bbox"][value_axis] < baseline-3) for row in rows}
    if len(directions) != 1 or 0 in directions:
        return None
    width = float(np.median([row["bar_bbox"][axis+2]-row["bar_bbox"][axis] for row in rows]))
    return axis, value_axis, baseline, directions.pop(), width


def axis_gap(a, b, axis):
    return max(a[axis]-b[axis+2], b[axis]-a[axis+2])


def fragment_candidates(rgb, components, context):
    """Join only coplanar lateral fragments with a narrow seam and identical color."""
    axis, value_axis, baseline, _, width = context
    buckets = defaultdict(list)
    for item in components:
        box = item["bbox"]
        if (width*.15 <= box[axis+2]-box[axis] <= width*.72 and
                min(abs(box[v]-baseline) for v in (value_axis,value_axis+2)) <= 2):
            buckets[item["mask"]].append(item)
    proposals = []
    for fragments in buckets.values():
        valid = defaultdict(list)
        for i, a in enumerate(fragments):
            aa = a["bbox"]
            for j in range(i+1,len(fragments)):
                bb = fragments[j]["bbox"]
                if (0 < axis_gap(aa,bb,axis) <= 2 and
                        max(abs(aa[v]-bb[v]) for v in (value_axis,value_axis+2)) <= 1 and
                        np.linalg.norm(color_at(rgb,aa)-color_at(rgb,bb)) <= 5):
                    valid[i].append(j)
                    valid[j].append(i)
        for i, partners in valid.items():
            if len(partners) != 1:
                continue
            j = partners[0]
            if j <= i or len(valid[j]) != 1:
                continue
            aa, bb = fragments[i]["bbox"], fragments[j]["bbox"]
            box = [min(aa[0],bb[0]),min(aa[1],bb[1]),max(aa[2],bb[2]),max(aa[3],bb[3])]
            proposals.append({"bbox":box,"fragments":[aa,bb],"area":fragments[i]["area"]+fragments[j]["area"]})
    return proposals


def legacy_value(export, box, value_axis, baseline, category):
    fit = export.get("calibration")
    endpoint = float(max((box[value_axis],box[value_axis+2]), key=lambda v: abs(v-baseline)))
    legacy_unit = export["unit_transport"]["legacy_unit"] if export.get("unit_transport") else (
        fit["unit"] if fit else None)
    result = {"endpoint_pixel": endpoint, "unit": legacy_unit,
              "pixel_value_uncertainty": abs(fit["slope"]) if fit else None, "value": None}
    if not fit or not category:
        return {**result,"error":"calibration_failed" if not fit else "category_missing"}
    bounds = [tick["position"] for tick in fit["ticks"]]
    low, high = min(bounds), max(bounds)
    if not low-max(8,(high-low)*.12) <= endpoint <= high+max(8,(high-low)*.12):
        return {**result,"error":"endpoint_outside_validated_scale"}
    value = float(fit["slope"]*endpoint+fit["intercept"])
    return {**result,"value":value,"error":None}


def propose(rgb, export, item, context):
    axis, value_axis, baseline, direction, width = context
    box = item["bbox"]
    rows = export["rows"]
    thickness = box[axis+2]-box[axis]
    if not width*.65 <= thickness <= width*1.35:
        return None, "thickness_inconsistent"
    baseline_edge = box[value_axis] if direction > 0 else box[value_axis+2]
    if abs(baseline_edge-baseline) > 2:
        return None, "baseline_or_direction_inconsistent"
    extent = box[value_axis+2]-box[value_axis]
    if extent < 2 or item["area"]/(extent*thickness) < (.70 if "fragments" in item else .85):
        return None, "extent_or_fill_insufficient"
    if any(overlap(box,row["bar_bbox"]) for row in rows):
        return None, "overlaps_historical_bar"
    labels = sorted(((abs(center(box,axis)-label["position"]), label)
                     for label in export.get("categories", [])), key=lambda p:p[0])
    if (not labels or labels[0][0] > max(5,width*.55) or labels[0][1]["confidence"] < .55 or
            len(labels)>1 and labels[1][0]-labels[0][0] < max(5,width*.25)):
        return None, "category_not_isolated"
    category = labels[0][1]["text"]
    candidate_color = color_at(rgb,box)
    series = {}
    for row in rows:
        distance = float(np.linalg.norm(candidate_color-np.asarray(row["color"])))
        key = (row["series_id"],row["series"])
        series[key] = min(distance,series.get(key,float("inf")))
    ranked = sorted(series,key=series.get)
    key = ranked[0]
    if series[key] > 18 or len(ranked)>1 and series[ranked[1]]-series[key]<12:
        return None, "color_not_isolated"
    if any(row["category"] == category and row["series_id"] == key[0] for row in rows):
        return None, "historical_identity_exists"
    fields = legacy_value(export,box,value_axis,baseline,category)
    return {"bar_bbox":box,"color":candidate_color.astype(int).tolist(),"category":category,
            "series_id":key[0],"series":key[1],**fields}, "local_geometry_support"


def legend_shapes(export, texts, components, context):
    """Flag small same-row swatches with OCR to their right, inside or outside the plot."""
    _, value_axis, baseline, _, width = context
    bars = [row["bar_bbox"] for row in export["rows"]]
    frame = [min(box[0] for box in bars), min(box[1] for box in bars),
             max(box[2] for box in bars), max(box[3] for box in bars)]
    ticks = [tick["position"] for tick in (export.get("calibration") or {}).get("ticks",[])]
    if ticks:
        frame[value_axis] = min(frame[value_axis],min(ticks))
        frame[value_axis+2] = max(frame[value_axis+2],max(ticks))
    boxes = []
    for item in components:
        x,y,r,b = item["bbox"]
        w,h = r-x,b-y
        if not (5 <= min(w,h) and max(w,h) <= min(45,1.6*width) and
                .45 <= w/h <= 4 and item["area"] >= .66*w*h):
            continue
        nearby = [token for token in texts if token.get("confidence",0) >= .6 and
                  any(c.isalpha() for c in token["text"]) and
                  0 <= token["bbox"][0]-r <= 1.7*h and abs(center(token["bbox"],1)-(y+b)/2) <= .6*h]
        if len(nearby)==1:
            boxes.append((item,nearby[0]))
    return [{"bbox": item["bbox"],"text": token,"intersects_plot_envelope": bool(
                overlap(item["bbox"],frame)),
             "reason":"aligned_symbol_and_ocr_with_distinct_peer","baseline_pixel":baseline}
            for item,token in boxes if any(
                other["bbox"] != item["bbox"] and peer["text"] != token["text"] and
                not overlap(other["bbox"],item["bbox"]) and
                (abs(center(other["bbox"],1)-center(item["bbox"],1)) <= 3 or
                 abs(other["bbox"][0]-item["bbox"][0]) <= 3)
                for other,peer in boxes)]


def refine_geometry(export, rgb, texts, observation, arm):
    result = deepcopy(export)
    context = bar_context(export)
    trace = {"times":{},"decisions":[],"added":[],"removed":[]}
    if not context or arm == "G0":
        return result, trace
    components = observation["components"]
    candidates = []
    if "small" in ARMS[arm]:
        clock = perf_counter()
        axis,value_axis,baseline,direction,width = context
        for item in components:
            box = item["bbox"]
            edge = box[value_axis if direction > 0 else value_axis+2]
            if (item["stage"] == "rectangle_filtered" and item["reasons"] and
                    set(item["reasons"]) <= {"minimum_side","minimum_length","minimum_area"} and
                    width*.65 <= box[axis+2]-box[axis] <= width*1.35 and abs(edge-baseline)<=2):
                candidates.append(("small",item))
        trace["times"]["small"] = perf_counter()-clock
    if "fragments" in ARMS[arm]:
        clock = perf_counter()
        raw = [item for band in observation.get("before_close",[]) for item in band]
        candidates.extend(("fragments",item) for item in fragment_candidates(rgb,raw,context))
        trace["times"]["fragments"] = perf_counter()-clock
    flags = []
    if "legend" in ARMS[arm]:
        clock = perf_counter()
        flags = legend_shapes(export,texts,components,context)
        trace["legend_shapes"] = flags
        trace["times"]["legend"] = perf_counter()-clock
    viable = []
    for source,item in candidates:
        clock = perf_counter()
        row,reason = propose(rgb,export,item,context)
        if row and any(overlap(flag["bbox"],row["bar_bbox"]) for flag in flags):
            row,reason = None,"legend_like_with_ocr_peer"
        trace["decisions"].append({"source":source,"candidate":item,"reason":reason})
        if row:
            viable.append(row)
        trace["times"][source] += perf_counter()-clock
    unique = {tuple(row["bar_bbox"]):row for row in viable}
    viable = list(unique.values())
    for row in viable:
        if any(other is not row and (overlap(other["bar_bbox"],row["bar_bbox"]) or
                (other["category"],other["series_id"]) == (row["category"],row["series_id"])) for other in viable):
            trace["decisions"].append({"candidate":{"bbox":row["bar_bbox"]},"reason":"competing_candidate"})
            continue
        result["rows"].append(row)
        result["bars"].append({"bbox":row["bar_bbox"],"color":row["color"],"series_id":row["series_id"]})
        trace["added"].append(row)
    if flags:
        rejected = {tuple(flag["bbox"]) for flag in flags}
        # A retained shape requires corroboration and must already lack category and value.
        trace["removed"] = [row for row in export["rows"]
                            if row["value"] is None and not row["category"] and
                            tuple(row["bar_bbox"]) in rejected]
        if trace["removed"]:
            result["rows"] = [row for row in result["rows"] if row not in trace["removed"]]
            removed_boxes = {tuple(row["bar_bbox"]) for row in trace["removed"]}
            result["bars"] = [bar for bar in result["bars"] if tuple(bar["bbox"]) not in removed_boxes]
    if trace["added"] or trace["removed"]:
        from .benchmark.run_day4_ablation import finalize_status
        finalize_status(result)
    return result,trace
