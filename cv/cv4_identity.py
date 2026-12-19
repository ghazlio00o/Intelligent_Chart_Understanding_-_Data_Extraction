"""Experimental, reference-free identity refinement of frozen CV4 rows."""
from collections import Counter, defaultdict
from copy import deepcopy
from time import perf_counter
import unicodedata

import cv2
import numpy as np

from .bar_extractor import roi_ocr

VARIANTS = {"I0": (), "I1": ("category_ocr",), "I2": ("legend",),
            "I3": ("spatial",), "I4": ("category_ocr", "legend", "spatial")}


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def center(box, axis):
    return (box[axis] + box[axis + 2]) / 2


def category_ocr(rgb, export, reader):
    """Re-read isolated category boxes and retain all readings on conflict."""
    proposals = {}
    trace = []
    if reader is None:
        return proposals, trace
    categories = export.get("categories", [])
    axis = int(export["chart_type"] == "h_bar")
    for item in categories:
        if item.get("confidence", 0) >= .92:
            continue
        x1, y1, x2, y2 = item["bbox"]
        crop = [max(0, int(x1)-3), max(0, int(y1)-3),
                min(rgb.shape[1], int(np.ceil(x2))+3), min(rgb.shape[0], int(np.ceil(y2))+3)]
        if any(other is not item and
               max(crop[0], other["bbox"][0]) < min(crop[2], other["bbox"][2]) and
               max(crop[1], other["bbox"][1]) < min(crop[3], other["bbox"][3])
               for other in categories):
            trace.append({"original": item, "crop": crop, "reason": "neighbor_overlap"})
            continue
        l, t, r, b = crop
        tile = rgb[t:b, l:r]
        if min(tile.shape[:2]) < 8:
            continue
        gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
        contrast = cv2.cvtColor(cv2.createCLAHE(2.0, (4, 4)).apply(gray), cv2.COLOR_GRAY2RGB)
        passes = [("upscaled", tile), ("contrast", contrast)]
        if axis == 0 and tile.shape[0] > 1.4 * tile.shape[1]:
            passes.extend((("clockwise", np.rot90(tile, -1)), ("counterclockwise", np.rot90(tile))))
        reads = []
        for mode, patch in passes:
            h, w = patch.shape[:2]
            tokens = roi_ocr(reader, patch, (0, 0, w, h), upscale=2)
            for token in tokens:
                a, c, d, e = token["bbox"]
                if mode == "clockwise":
                    a, c, d, e = c, w-d, e, w-a
                elif mode == "counterclockwise":
                    a, c, d, e = h-e, a, h-c, d
                token["bbox"] = [a+l, c+t, d+l, e+t]
            ordered = sorted(tokens, key=lambda token: (round(center(token["bbox"], 1)/8), token["bbox"][0])
                             if not mode.endswith("clockwise") else (token["bbox"][1], token["bbox"][0]))
            label = clean(" ".join(token["text"] for token in ordered))
            reads.append({"mode": mode, "tokens": tokens, "text": label,
                          "confidence": min((token["confidence"] for token in tokens), default=0)})
        trusted = [read["text"] for read in reads if read["confidence"] >= .75 and read["text"]]
        old = clean(item["text"])
        accepted = (len(trusted) >= 2 and len(set(trusted)) == 1 and
                    (old == trusted[0] or item["confidence"] < .55))
        if accepted:
            proposals[item["text"]] = trusted[0]
        trace.append({"original": item, "crop": crop, "reads": reads,
                      "reason": "local_consensus" if accepted else "insufficient_or_conflicting_evidence"})
    # Repeated original text cannot identify a unique physical category.
    counts = Counter(item["text"] for item in categories)
    return {key: value for key, value in proposals.items() if counts[key] == 1}, trace


def lab(rgb):
    pixels = np.asarray(rgb, dtype=np.float32).reshape(-1, 1, 3) / 255
    return cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB).reshape(-1, 3)


def interior(rgb, box):
    x, y, r, b = map(int, box)
    dx, dy = (r-x)//5, (b-y)//5
    return np.median(rgb[y+dy:b-dy, x+dx:r-dx], axis=(0, 1))


def legend(rgb, export, texts, reader):
    """Find swatches and require independently separated geometry and color."""
    rows = export["rows"]
    color_groups = defaultdict(list)
    for row in rows:
        color_groups[row["series_id"]].append(interior(rgb, row["bar_bbox"]))
    if len(color_groups) < 2:
        return {}, []
    ids = list(color_groups)
    rgb_colors = np.asarray([np.median(color_groups[key], axis=0) for key in ids])
    descriptors = lab(rgb_colors)
    lab_image = lab(rgb).reshape(rgb.shape)
    bars = [row["bar_bbox"] for row in rows]
    swatches = set()
    for color in descriptors:
        mask = (np.linalg.norm(lab_image-color, axis=2) <= 6).astype("uint8")
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for x, y, w, h, area in stats[1:]:
            if not (5 <= w <= 60 and 5 <= h <= 26 and .4 <= w/h <= 5 and area >= .8*w*h):
                continue
            if any(x < b[2]+3 and x+w > b[0]-3 and y < b[3]+3 and y+h > b[1]-3 for b in bars):
                continue
            swatches.add(tuple(map(int, (x, y, x+w, y+h))))
    trace = []
    names = defaultdict(set)
    for box in sorted(swatches):
        x, y, r, b = box
        h = b-y
        color = interior(rgb, box)
        distances = np.linalg.norm(descriptors-lab(color)[0], axis=1)
        first, second = np.argsort(distances)[:2]
        event = {"swatch_bbox": box, "rgb": color.tolist(), "lab": lab(color)[0].tolist(),
                 "series_id": ids[first], "distances": dict(zip(ids, distances.tolist())),
                 "margin": float(distances[second]-distances[first])}
        trace.append(event)
        if distances[first] > 8 or event["margin"] < 8:
            event["reason"] = "ambiguous_color"
            continue
        right = min([rgb.shape[1], r+14*h] + [other[0]-2 for other in swatches
                    if other[0] > r and abs(center(other, 1)-center(box, 1)) <= h])
        ranked = []
        for item in texts:
            bb = item["bbox"]
            gap = bb[0]-r
            dy = abs(center(bb, 1)-center(box, 1))
            if -2 <= gap <= 2*h and dy <= .65*h and bb[2] <= right and item.get("confidence", 0) >= .55:
                ranked.append((abs(gap)+dy, item))
        ranked.sort(key=lambda pair: pair[0])
        tokens = [item for cost, item in ranked if cost <= ranked[0][0]+4]
        observations = {clean(item["text"]) for item in tokens if clean(item["text"])}
        # An isolated, wide crop prevents global detection from truncating a legend.
        crop = [r+1, max(0, y-h//2), int(right), min(rgb.shape[0], b+h//2+1)]
        event.update(text_candidates=tokens, text_crop=crop)
        if reader is not None and not any(item["confidence"] >= .95 and clean(item["text"]).isalnum()
                                          for item in tokens):
            local = roi_ocr(reader, rgb, crop, upscale=2)
            local = sorted((item for item in local if item["confidence"] >= .55), key=lambda item: item["bbox"][0])
            event["local_reads"] = local
            if local and local[0]["bbox"][0]-r <= 2*h:
                local_text = clean(" ".join(item["text"] for item in local))
                observations = {name for name in observations if any(char.isalnum() for char in name)}
                observations.add(local_text)
                tokens += local
        observations = {name for name in observations if any(char.isalnum() for char in name)}
        if len(observations) != 1:
            event["reason"] = "ambiguous_or_missing_text"
            continue
        name = next(iter(observations))
        names[ids[first]].add(name)
        event.update(reason="candidate_pair", text=name,
                     text_confidence=max(item["confidence"] for item in tokens if clean(item["text"])))
    unique = {key: next(iter(values)) for key, values in names.items() if len(values) == 1}
    counts = Counter(unique.values())
    return {key: name for key, name in unique.items() if counts[name] == 1}, trace


def spatial(export):
    """Associate coherent physical groups to isolated OCR centers."""
    rows = export["rows"]
    labels = export.get("categories", [])
    axis = int(export["chart_type"] == "h_bar")
    order = sorted(range(len(rows)), key=lambda i: rows[i]["bar_bbox"][axis])
    groups = []
    for i in order:
        box = rows[i]["bar_bbox"]
        if groups:
            previous = rows[groups[-1][-1]]["bar_bbox"]
            gap = box[axis]-previous[axis+2]
            width = min(box[axis+2]-box[axis], previous[axis+2]-previous[axis])
            if 0 <= gap <= .32*width and rows[i]["series_id"] not in {
                    rows[j]["series_id"] for j in groups[-1]}:
                groups[-1].append(i)
                continue
        groups.append([i])
    proposals, events = {}, []
    for group in groups:
        start = rows[group[0]]["bar_bbox"][axis]
        end = rows[group[-1]]["bar_bbox"][axis+2]
        midpoint = (start+end)/2
        ranked = sorted(((abs(center(item["bbox"], axis)-midpoint), item) for item in labels),
                        key=lambda pair: pair[0])
        event = {"rows": group, "center": midpoint,
                 "candidates": [{"distance": d, "label": item} for d, item in ranked[:2]]}
        events.append(event)
        if (not ranked or ranked[0][0] > max(8, .4*(end-start)) or
                (len(ranked) > 1 and ranked[1][0]-ranked[0][0] < max(8, .2*(end-start)))):
            event["reason"] = "spatial_abstention"
            continue
        name = ranked[0][1]["text"]
        existing = {rows[i]["category"] for i in group if rows[i]["category"] is not None}
        if existing - {name}:
            event["reason"] = "existing_categories_conflict_with_group"
            continue
        proposals.update((i, name) for i in group)
        event["reason"] = "isolated_group_label"
    return proposals, events


def refine(export, rgb, texts=(), reader=None, *, variant="I4", cache=None):
    result = deepcopy(export)
    trace = {}
    if (not result["rows"] or export.get("geometry_diagnostics", {}).get("class") != "unstacked"
            or export["chart_type"] not in ("v_bar", "h_bar")):
        return result, {"guard": "unchanged"}
    cache = {} if cache is None else cache
    candidates = {}
    for component in VARIANTS[variant]:
        start = perf_counter()
        if component not in cache:
            if component == "category_ocr":
                evidence = category_ocr(rgb, export, reader)
            elif component == "legend":
                evidence = legend(rgb, export, texts, reader)
            else:
                evidence = spatial(export)
            cache[component] = (*evidence, perf_counter()-start)
        proposals, events, seconds = cache[component]
        candidates[component] = proposals
        trace[component] = {"events": events, "seconds": seconds}
    before_keys = [(row["category"], row["series"] or row["series_id"]) for row in export["rows"]]
    before = Counter(before_keys)
    for i, row in enumerate(result["rows"]):
        category = candidates.get("spatial", {}).get(i, row["category"])
        row["category"] = candidates.get("category_ocr", {}).get(category, category)
        row["series"] = row["series"] or candidates.get("legend", {}).get(row["series_id"])
    after = Counter((row["category"], row["series"] or row["series_id"]) for row in result["rows"])
    for i, row in enumerate(result["rows"]):
        key = (row["category"], row["series"] or row["series_id"])
        if before[before_keys[i]] > 1 or (after[key] > 1 and key != before_keys[i]):
            result["rows"][i] = deepcopy(export["rows"][i])
    # Reverting a proposal can restore a key targeted by another proposal.
    keys = [(row["category"], row["series"] or row["series_id"]) for row in result["rows"]]
    counts = Counter(keys)
    if any(count > max(1, before[key]) for key, count in counts.items()):
        result["rows"] = deepcopy(export["rows"])
    trace["changes"] = [{"row": i, "bbox": row["bar_bbox"],
                         "before": [old["category"], old["series"]],
                         "after": [row["category"], row["series"]]}
                        for i, (row, old) in enumerate(zip(result["rows"], export["rows"]))
                        if (row["category"], row["series"]) != (old["category"], old["series"])]
    return result, trace
