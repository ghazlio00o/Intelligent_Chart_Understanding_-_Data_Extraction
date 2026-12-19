"""Read-only, evidence-scoped audit of P2.3 identity failures."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from .evaluator import sha256
from .metrics import normalize_label as norm
from .run_day4_ablation import BASE, V2, read, write, write_csv
from .run_p23_matcher_v2 import load_legacy

DAY5 = Path("results/benchmark/day5_ablation_refined_20261209T184249443Z")
ANN = Path("annotations_cv2/af8b6f5c08c95085271561c2a3f9d15f2b5a9031/val")


def box(raw):
    if not isinstance(raw, dict) or not all(k in raw for k in ("x","y","w","h")):
        return None
    x,y,w,h = (raw[k] for k in ("x","y","w","h"))
    if not all(isinstance(v,(int,float)) for v in (x,y,w,h)) or w <= 0 or h <= 0:
        return None
    return [x,y,x+w,y+h]


def iou(a,b):
    if not a or not b:
        return 0.
    section = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - section
    return section/union if union > 0 else 0.


def labelled_boxes(annotation, refs):
    """Use source ordering only when aligned category and box lists are demonstrable."""
    models = annotation.get("models", [])
    series = {norm(row["series"]) for row in refs}
    by_key = defaultdict(list)
    for entry in models:
        names, boxes = entry.get("x") or [], entry.get("bboxes") or []
        # If the annotation has both x and labels, require agreement.
        repeated = entry.get("labels")
        if len(names) != len(boxes) or (repeated and [norm(x) for x in repeated] != [norm(x) for x in names]):
            continue
        label = entry.get("name")
        name = norm(label) if isinstance(label, str) else ""
        if not name and len(models) == 1 and len(series) == 1:
            name = next(iter(series))
        if name not in series:
            continue
        for cat, raw_bbox in zip(names, boxes):
            bbox = box(raw_bbox)
            if bbox:
                by_key[norm(cat), name].append(bbox)
    return {k: b[0] for k,b in by_key.items() if len(b)==1}


def unique_best(overlap):
    ordered = sorted(enumerate(overlap), key=lambda p:-p[1])
    if not ordered:
        return None, 0.
    index, score = ordered[0]
    if score < .5 or (len(ordered) > 1 and score-ordered[1][1] < .10):
        return None, score
    return index, score


def local_category_ocr(annotation, category, texts):
    info = annotation.get("general_figure_info", {})
    regions = []
    for axis in ("x_axis", "y_axis"):
        ticks = info.get(axis, {}).get("major_labels", {})
        values, boxes = ticks.get("values") or [], ticks.get("bboxes") or []
        if len(values) == len(boxes):
            regions.extend(box(b) for label,b in zip(values,boxes) if norm(label)==category and box(b))
    if len(regions)!=1:
        return None
    region = regions[0]
    found = []
    for t in texts:
        bbox=t.get("bbox")
        if not bbox:
            continue
        x,y=(bbox[0]+bbox[2])/2,(bbox[1]+bbox[3])/2
        if region[0]-3 <= x <= region[2]+3 and region[1]-3 <= y <= region[3]+3:
            found.append(t["text"])
    return found


def decide(kind, chart_status, original_error, reference_key, pred, overlap, localized, lexicon, warnings):
    if any(word in original_error for word in ("empilées","divergentes","non activée","non prise","Géométrie ambiguë")) or chart_status == "unsupported":
        return "unsupported_or_guard", "confirmed_runtime"
    if kind == "ambiguous_duplicate_key":
        return "duplicate_composite_key", "confirmed_matcher"
    if reference_key is None:
        if kind == "ambiguous_missing_label":
            if pred and not pred.get("category"):
                return "category_label_missing", "confirmed_output_cause_unverified"
            if warnings:
                return "legend_or_series_unresolved", "confirmed_output_cause_unverified"
            return "series_label_missing", "confirmed_output_cause_unverified"
        return "indeterminate_extra_identity", "insufficient_geometry"
    if pred is None:
        return ("bar_not_detected_or_retained", "annotation_based") if overlap is not None and overlap < .10 else (
              ("segmentation_or_geometry_unresolved", "annotation_based") if overlap is not None else ("indeterminate", "no_unique_annotation"))
    category, series = reference_key
    if norm(pred.get("category")) != category:
        if localized is not None:
            observed = {norm(t) for t in localized}
            if category in observed:
                return "wrong_bar_category_association", "ocr_plus_geometry_indication"
            if observed:
                return "category_ocr_mismatch", "ocr_plus_geometry_indication"
            return "category_ocr_region_empty", "ocr_plus_annotation_indication"
        return "category_label_missing" if not pred.get("category") else "category_unresolved", "confirmed_output_cause_unverified"
    if norm(pred.get("series")) != series:
        if series in lexicon and pred.get("series"):
            return "wrong_bar_series_association", "ocr_plus_geometry_indication"
        if not pred.get("series") and warnings:
            return "legend_or_series_unresolved", "confirmed_output_cause_unverified"
        return "series_unresolved", "confirmed_output_cause_unverified"
    return "matching_or_annotation_unresolved", "indeterminate_do_not_rematch"


def audit(out):
    legacy, parse = load_legacy()
    manifest = {r["image_id"]:r for r in read(BASE/"run_manifest.json")["records"]}
    annotation_hashes, rows = {}, []
    with (V2/"matching_details.csv").open(encoding="utf-8-sig",newline="") as file:
        events = [item for item in csv.DictReader(file) if item["status"] != "matched"]
    per_chart = defaultdict(list)
    for e in events:
        per_chart[e["chart_id"]].append(e)
    for chart, record in manifest.items():
        base = DAY5/"predictions"/"C4"/chart/"extraction.json"
        p = read(base)
        refs, _ = legacy.load_reference(Path(record["reference_path"]), chart, parse)
        ann_path = ANN/(chart+".json")
        annotation = read(ann_path)
        annotation_hashes[ann_path.as_posix()]=sha256(ann_path)
        annotated = labelled_boxes(annotation, refs)
        keys = list(annotated)
        observations = read(BASE/"predictions"/chart/"ocr_raw.json")["texts"]+p.get("refined_ocr",[])
        lexicon = {norm(t["text"]) for t in observations}
        warnings = [w for w in p.get("uncertainties",[]) if "série" in w or "légende" in w]
        preds = p["rows"]
        boxes = [r.get("bar_bbox") for r in preds]
        matrix = [[iou(annotated[k],g) for g in boxes] for k in keys]
        kb = {k:i for i,k in enumerate(keys)}
        for e in per_chart[chart]:
            status = e["status"]
            reference_indices, prediction_indices = (json.loads(e[k]) for k in ("reference_indices","prediction_indices"))
            if status == "missing":
                choices = [("missing_reference", index) for index in reference_indices]
            elif status == "extra":
                choices = [("certain_extra", index) for index in prediction_indices]
            else:
                choices = [("ambiguous_prediction", index) for index in prediction_indices]
            for universe,index in choices:
                reference_key, pred, overlap = None,None,None
                if universe=="missing_reference":
                    ref=refs[index]
                    reference_key=norm(ref["category"]),norm(ref["series"])
                    if reference_key in kb:
                        ri=kb[reference_key]
                        j,overlap=unique_best(matrix[ri])
                        if j is not None and unique_best([r[j] for r in matrix])[0]==ri:
                            pred=preds[j]
                else:
                    pred=preds[index]
                    ri,overlap=unique_best([r[index] for r in matrix])
                    if ri is not None and unique_best(matrix[ri])[0]==index:
                        reference_key=keys[ri]
                localized = local_category_ocr(annotation, reference_key[0], observations) if reference_key and pred else None
                cause, confidence = decide(status,p["status"], " | ".join(x for x in p["errors"] if x),
                                          reference_key,pred,overlap,localized,lexicon,warnings)
                rows.append({"universe": universe,"chart_id": chart,"orientation": record["official_chart_type"],
                             "row_index": index,"status_matcher": status,"primary_cause": cause,"evidence_level":confidence,
                             "category_matcher":e["category"],"series_matcher":e["series"],
                             "annotated_key":json.dumps(reference_key,ensure_ascii=False),
                             "annotation_bbox":json.dumps(annotated.get(reference_key)),
                             "prediction_category":pred.get("category") if pred else None,
                             "prediction_series":pred.get("series") if pred else None,
                             "prediction_bbox":json.dumps(pred.get("bar_bbox") if pred else None),
                             "max_iou":overlap,"ocr_in_category_region":json.dumps(localized,ensure_ascii=False),
                             "legend_warnings":json.dumps(warnings,ensure_ascii=False),
                             "runtime_errors": " | ".join(x for x in p["errors"] if x),
                             "prediction":base.as_posix(),"annotation":ann_path.as_posix()})
    expected={"missing_reference":284,"ambiguous_prediction":61,"certain_extra":43}
    actual=Counter(row["universe"] for row in rows)
    if actual!=expected:
        raise ValueError(f"Unexpected P2.3 totals: {actual}")
    matrix = [{"universe": u,"cause": c,"count": n} for (u,c),n in sorted(
              Counter((row["universe"],row["primary_cause"]) for row in rows).items())]
    write_csv(out/"identity_cases.csv",rows)
    write_csv(out/"identity_cause_matrix.csv",matrix)
    write(out/"identity_summary.json",{"universes":actual,"causes":matrix,"annotation_sha256":annotation_hashes,
       "matching_unchanged":True,
       "scope":"P2.3 diagnostics only. Causes from annotation and OCR are indications, not validated labels.",
       "geometry_rule":"unique composite annotation, mutual best IoU >=.50 with margin >=.10; IoU <.10 indicates no retained box correspondence."})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    audit(parser.parse_args().output)


if __name__=="__main__":
    main()
