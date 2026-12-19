"""Render Day 6 identity cases alongside Day 7 proposals and detection stages."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import FunctionType

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cv.bar_extractor import detect_rectangles, group_baseline
from .day6_identity_audit import iou
from .run_day4_ablation import read, read_csv, verify, write, write_csv
from .run_day7_ablation import DAY6

DETECTION = {"bar_not_detected_or_retained", "segmentation_or_geometry_unresolved"}
PRIORITIES = DETECTION | {
    "category_ocr_mismatch", "legend_or_series_unresolved", "duplicate_composite_key",
}


class ComponentObserver:
    """Record connected-component boxes while calling the historical detector unchanged."""

    def __init__(self):
        self.boxes = []

    def __getattr__(self, name):
        return getattr(cv2, name)

    def connectedComponentsWithStats(self, mask, *args):
        outcome = cv2.connectedComponentsWithStats(mask, *args)
        self.boxes.extend(([x, y, x+w, y+h], area) for x, y, w, h, area in
                          (map(int, component) for component in outcome[2][1:])
                          if w >= 2 and h >= 2)
        return outcome


def detection(rgb, orientation, historical):
    observer = ComponentObserver()
    detector = FunctionType(detect_rectangles.__code__, {**detect_rectangles.__globals__, "cv2": observer})
    rectangles = detector(rgb)
    aligned, baseline = group_baseline(rectangles, orientation)
    accepted = {tuple(rect["bbox"]) for rect in rectangles}
    kept = {tuple(rect["bbox"]) for rect in aligned}
    saved = {tuple(rect["bbox"]) for rect in historical.get("bars", [])}
    return {"baseline": baseline, "historical_boxes_match_replay": kept == saved,
            "observation_scope": "top_30_color_bins_after_morphological_close_components_at_least_2x2",
            "components": [{"bbox": bbox, "pixel_area": area,
                            "stage": "baseline_retained" if tuple(bbox) in kept else
                            "baseline_filtered" if tuple(bbox) in accepted else "rectangle_filtered"}
                           for bbox, area in observer.boxes]}


def locate(row, trace):
    box = json.loads(row["annotation_bbox"]) or json.loads(row["prediction_bbox"])
    if not box:
        return "annotation_or_geometry_insufficient", None
    pieces = [(iou(box, item["bbox"]), item) for item in trace["components"]]
    overlaps = sorted((item for item in pieces if item[0] > 0), key=lambda pair: -pair[0])
    if not overlaps:
        return "no_observed_component", None
    overlap, component = overlaps[0]
    if overlap >= .5:
        return component["stage"], overlap
    return "partial_overlap_segmentation_review", overlap


def overlay(image, cases, baseline, tokens, trace):
    layer = image.copy()
    draw = ImageDraw.Draw(layer)
    for item in tokens:
        draw.rectangle(item["bbox"], outline="#436ce8", width=1)
    for item in baseline.get("categories", []):
        draw.rectangle(item["bbox"], outline="#109346", width=2)
    for index, row in enumerate(baseline["rows"]):
        box = row["bar_bbox"]
        draw.rectangle(box, outline="#14975b", width=2)
        label = f"{index} {row['category'] or '?'} / {row['series'] or '?'}"
        draw.text((box[0]+2, box[1]+2), label, fill="white", stroke_width=2, stroke_fill="#142616")
    for event in trace.get("legend", {}).get("events", []):
        box = event["swatch_bbox"]
        draw.rectangle(box, outline="#ea8500", width=3)
        if event.get("text"):
            draw.text((box[0], max(0, box[1]-11)), event["text"], fill="#ad5500")
        for token in event.get("text_candidates", []):
            draw.rectangle(token["bbox"], outline="#ea8500", width=2)
            draw.line((box[2], (box[1]+box[3])/2, token["bbox"][0],
                       (token["bbox"][1]+token["bbox"][3])/2), fill="#ea8500", width=1)
    for row in cases:
        box = json.loads(row["annotation_bbox"]) or json.loads(row["prediction_bbox"])
        if box:
            draw.rectangle(box, outline="#d12791", width=2)
    for change in trace.get("changes", []):
        box = change["bbox"]
        draw.text((box[0], max(0, box[1]-13)), " / ".join(value or "?" for value in change["after"]),
                  fill="white", stroke_width=2, stroke_fill="#bf5100")
    canvas = Image.new("RGB", (image.width*2, image.height+40), "#fcfcfc")
    canvas.paste(image, (0, 40))
    canvas.paste(layer, (image.width, 40))
    labels = ImageDraw.Draw(canvas)
    labels.text((8, 9), "Original", fill="#242424")
    labels.text((image.width+8, 9), "D4 verts | OCR bleu | Legende orange | Cas Jour 6 magenta",
                fill="#242424")
    return canvas


def audit(out):
    verify(read(out / "predictions_sha256.json"))
    manifest = read(out / "variant_manifest.json")
    cases = defaultdict(list)
    for row in read_csv(DAY6 / "identity_cases.csv"):
        if row["primary_cause"] in PRIORITIES:
            cases[row["chart_id"]].append(row)
    for case in manifest["cases"]:
        if case["corpus"] == "day6_synthetic" and case["stratum"] == "grouped":
            cases[case["chart_id"]]
    folder = out / "visual_audit"
    folder.mkdir()
    review, detector_review = [], []
    for chart, rows in cases.items():
        case = next(item for item in manifest["cases"] if item["chart_id"] == chart)
        verify({case["image"]: case["image_sha256"]})
        with Image.open(case["image"]) as source:
            image = source.convert("RGB")
        baseline = read(out / "predictions/I0" / chart / "extraction.json")
        tokens = read(Path(case["ocr"]))["texts"] if "ocr" in case else baseline["ocr_texts"]
        trace = read(out / "predictions/I4" / chart / "associations.json")
        diagnosis = None
        if any(row["primary_cause"] in DETECTION for row in rows):
            diagnosis = detection(np.asarray(image), baseline["chart_type"], baseline)
            write(folder / f"{chart}_detection.json", diagnosis)
        path = folder / f"{chart}.png"
        with path.open("xb") as stream:
            overlay(image, rows, baseline, tokens, trace).save(stream, format="PNG")
        for row in rows:
            review.append({**row, "overlay": path.as_posix(), "human_confirmation": "pending",
                           "human_cause": "", "reviewer": ""})
            if row["primary_cause"] in DETECTION:
                cause, overlap = locate(row, diagnosis)
                detector_review.append({"chart_id": chart, "row_index": row["row_index"],
                                        "initial_cause": row["primary_cause"], "diagnosis": cause,
                                        "best_iou": overlap,
                                        "replay_agrees": diagnosis["historical_boxes_match_replay"]})
    write_csv(folder / "human_review.csv", review)
    write_csv(folder / "detection_review.csv", detector_review)
    write(folder / "summary.json", {"charts": len(cases),
                                    "review_cases_by_universe_and_cause": dict(Counter(
                                        f"{r['universe']}/{r['primary_cause']}" for r in review)),
                                    "detection_hypotheses": dict(Counter(r["diagnosis"] for r in detector_review)),
                                    "human_confirmations": 0})
