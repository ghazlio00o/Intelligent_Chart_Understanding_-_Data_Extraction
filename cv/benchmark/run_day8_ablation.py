"""Day 8 frozen geometry ablation with a separate scoring and audit pass."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from cv.contracts.cv4_adapter import adapt_cv4
from cv.contracts.nlp_bundle import read_bundle
from cv.cv4_geometry import ARMS, observe, overlap, refine_geometry
from .day6_identity_audit import ANN, iou, labelled_boxes
from .day6_synthetic import semantic_pair
from .evaluator import sha256
from .matcher_v2 import evaluate_chart
from .run_day4_ablation import read, read_csv, verify, write, write_csv
from .run_day5_ablation import DAY4, normalized_details
from .run_day7_ablation import DAY6, duplicate_rows, histories
from .run_p23_matcher_v2 import load_legacy, per_chart_row, summarize

DAY7 = Path("results/benchmark/day7_identity_20261209_reviewed")
INITIAL = Path("results/benchmark/day7_identity_20261209")
CODE = ("cv/cv4_geometry.py","cv/contracts/nlp_bundle.py","cv/benchmark/run_day8_ablation.py",
        "cv/benchmark/matcher_v2.py","cv/bar_extractor.py","cv/cv4_identity.py")


def historical_check():
    check = histories()
    hashes = {}
    for root in (DAY7,INITIAL):
        batch = read(root/"predictions_sha256.json")
        verify(batch)
        hashes.update(batch)
    verify(read(DAY7/"variant_manifest.json")["code_sha256"])
    return {**check,"day7_prediction_paths_verified":len(hashes)}


def predict(out):
    frozen = historical_check()
    day7 = read(DAY7/"variant_manifest.json")
    cases = day7["cases"]
    out.mkdir(parents=True,exist_ok=False)
    manifest = {"arms":ARMS,"base":"D4 frozen from Day 7 I0 for each corpus",
                "candidates":"reference-free replay of detector on source images",
                "calibration":"frozen D4 fit and units","cases":cases,"historical_preflight":frozen,
                "code_sha256":{p:sha256(Path(p)) for p in CODE},"matcher":"2.0.0",
                "reference_manifest_sha256":day7["reference_seal_sha256"]}
    write(out/"variant_manifest.json",manifest)
    paths = [out/"variant_manifest.json"]
    for case in cases:
        chart = case["chart_id"]
        start = perf_counter()
        verify({case["image"]:case["image_sha256"]})
        with Image.open(case["image"]) as source:
            rgb = np.asarray(source.convert("RGB"))
        base = read(DAY7/"predictions/I0"/chart/"extraction.json")
        if base["source_sha256"] != case["image_sha256"]:
            raise ValueError("Historical prediction image mismatch")
        texts = read(Path(case["ocr"]))["texts"] if "ocr" in case else base.get("ocr_texts",[])
        setup = perf_counter()-start
        clock = perf_counter()
        orientation = base.get("chart_type")
        observation = observe(rgb,orientation) if orientation in ("v_bar","h_bar") else {
            "accepted":[],"retained":[],"components":[],"baseline":None}
        replay_seconds = perf_counter()-clock
        observed = out/"observations"/(chart+".json")
        write(observed,observation)
        paths.append(observed)
        for arm in ARMS:
            clock = perf_counter()
            result,trace = refine_geometry(base,rgb,texts,observation,arm)
            incremental = perf_counter()-clock
            trace.update(decode_load_verify_seconds=setup,replay_seconds=replay_seconds if arm!="G0" else 0,
                         refinement_seconds=incremental,
                         frozen_replay_total_seconds=setup+incremental+(replay_seconds if arm!="G0" else 0))
            root=out/"predictions"/arm/chart
            for name,payload in (("extraction.json",result),("geometry.json",trace)):
                path=root/name
                write(path,payload)
                paths.append(path)
        print(chart,len(observation["components"]),flush=True)
    write(out/"predictions_sha256.json",{p.as_posix():sha256(p) for p in paths})


def cases_with_references(manifest):
    seal = DAY7/"reference_seal.json"
    verify({seal.as_posix():manifest["reference_manifest_sha256"]})
    verify(read(seal))
    synthetic = read(DAY6/"sealed/reference.json")+read(DAY7/"sealed/fixtures.json")
    p23 = {r["image_id"]:r for r in read(DAY4/"run_manifest.json")["records"]}
    legacy, parse = load_legacy()
    for case in manifest["cases"]:
        chart=case["chart_id"]
        if chart in p23:
            refs, meta=legacy.load_reference(Path(p23[chart]["reference_path"]),chart,parse)
            yield case,refs,len(meta["headers"])-1,labelled_boxes(read(ANN/(chart+".json")),refs)
        else:
            yield case,[row for row in synthetic if row["chart_id"]==chart],case["series_count"],{}


def reciprocal_coverage(boxes, retained):
    if not boxes or not retained:
        return 0
    matrix=np.array([[iou(a,b) for b in retained] for a in boxes])
    count=0
    for i,row in enumerate(matrix):
        j=int(np.argmax(row))
        row_rival=max(np.delete(row,j),default=0)
        col_rival=max(np.delete(matrix[:,j],i),default=0)
        if row[j]>=.5 and row[j]-max(row_rival,col_rival)>=.1:
            count+=1
    return count


def score(out):
    hashes = read(out/"predictions_sha256.json")
    verify(hashes)
    manifest=read(out/"variant_manifest.json")
    verify(manifest["code_sha256"])
    records,details,changes=[],{},[]
    d7_rows={r["chart_id"]:r for r in read_csv(DAY7/"per_chart_metrics.csv") if r["arm"]=="I0"}
    for case,refs,nseries,boxes in cases_with_references(manifest):
        chart=case["chart_id"]
        obs=read(out/"observations"/(chart+".json"))
        original=read(out/"predictions/G0"/chart/"extraction.json")
        original_keys={tuple(row["bar_bbox"]):row for row in original["rows"]}
        for arm in ARMS:
            root=out/"predictions"/arm/chart
            source=root/"extraction.json"
            data=read(source)
            trace=read(root/"geometry.json")
            after={tuple(row["bar_bbox"]):row for row in data["rows"]}
            changed=[bbox for bbox in original_keys.keys()&after.keys() if original_keys[bbox]!=after[bbox]]
            if changed or any(original[k]!=data[k] for k in original if k not in ("bars","rows","status")):
                raise ValueError(f"Historical state changed: {arm} {chart}")
            if any(row["value"] is not None for row in trace["removed"]):
                raise ValueError("Historical valued row removed")
            guarded = d7_rows[chart]["structure"] in ("stacked","diverging") and (
                case["corpus"]!="p23_development" or not original["rows"])
            if guarded and data!=original:
                raise ValueError(f"Abstention guard modified: {chart}")
            ev=evaluate_chart(chart,refs,data["rows"],reference_series_columns=nseries)
            record=per_chart_row({"image_id":chart,"official_chart_type":case["orientation"]},data,ev)
            if arm=="G0":
                assert all(record[key]==int(d7_rows[chart][key]) for key in
                           ("matched","matched_with_value","references","ambiguous_predictions","extra"))
            common=adapt_cv4(data,source=source.as_posix())
            pairs=normalized_details(ev,refs,common) if case["corpus"]=="p23_development" else [
                semantic_pair(refs[e["reference_indices"][0]],common["cells"][e["prediction_indices"][0]]["value"])
                for e in ev["details"] if e["status"]=="matched"]
            candidate_count=len(obs["accepted"])+sum(e["reason"]!="competing_candidate" for e in trace["decisions"])
            details[arm,chart]=ev["details"]
            fields={"candidates":candidate_count,"retained_bars":len(data["bars"]),
                    "annotated_boxes":len(boxes),"covered_geometry":reciprocal_coverage(list(boxes.values()),
                                                [b["bbox"] for b in data["bars"]]),
                    "fully_reconstructed":int(record["references"]>0 and record["references"]==
                                              record["matched_with_value"]==record["valued_predictions"]),
                    "historical_values_modified":0,"added":len(trace["added"]),"removed":len(trace["removed"]),
                    "duplicate_rows":duplicate_rows(data["rows"]),
                    "normalized_comparable":sum(p["numeric_status"]=="comparable" for p in pairs)}
            records.append({**record,**fields,"arm":arm,"corpus":case["corpus"],"structure":d7_rows[chart]["structure"],
                            **{k:v for k,v in trace.items() if k.endswith("_seconds")},
                            **{k+"_seconds":trace["times"].get(k,0) for k in ("small","fragments","legend")}})
            for kind in ("added","removed"):
                for row in trace[kind]:
                    matching=[e for e in ev["details"] if e["status"]=="matched" and kind=="added" and
                              data["rows"][e["prediction_indices"][0]]==row]
                    best=max((iou(box,row["bar_bbox"]) for box in boxes.values()),default=None)
                    changes.append({"arm":arm,"chart":chart,"change":kind,"category":row["category"],
                                    "series":row["series"],"bbox":json.dumps(row["bar_bbox"]),"value":row["value"],
                                    "best_annotation_iou":best,"matcher_matched":bool(matching)})
    write_csv(out/"per_chart_metrics.csv",records)
    if changes:
        write_csv(out/"geometry_changes.csv",changes)
    metrics=[]
    sums=("candidates","retained_bars","annotated_boxes","covered_geometry","fully_reconstructed",
          "historical_values_modified","added","removed","duplicate_rows","normalized_comparable")
    for corpus in sorted({r["corpus"] for r in records}):
        for arm in ARMS:
            charts=[r for r in records if r["arm"]==arm and r["corpus"]==corpus]
            for axis in ("all","orientation","structure"):
                for group in sorted({r[axis] for r in charts} if axis!="all" else {"all"}):
                    subset=[r for r in charts if axis=="all" or r[axis]==group]
                    metrics.append({"corpus":corpus,"arm":arm,"stratification":axis,"group":group,
                                    **summarize(subset,[e for r in subset for e in details[arm,r["chart_id"]]]),
                                    **{k:sum(r[k] for r in subset) for k in sums},
                                    **{k:mean(r[k] for r in subset) for k in subset[0] if k.endswith("_seconds")}})
    write(out/"metrics.json",metrics)
    write_csv(out/"metrics.csv",[{k:json.dumps(v) if isinstance(v,dict) else v for k,v in row.items()} for row in metrics])
    verify(hashes)
    write(out/"regression_checks.json",{"historical_postflight":historical_check(),
          "row_invariance_and_guard_checks":len(records),"changed_geometry_rows":changes})


def save_image(path,image):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as file:
        image.save(file,format="PNG")


def audit(out):
    verify(read(out/"predictions_sha256.json"))
    manifest=read(out/"variant_manifest.json")
    cases={c["chart_id"]:c for c in manifest["cases"]}
    historical=read_csv(DAY7/"visual_audit/detection_review.csv")
    source={(r["chart_id"],r["row_index"],r["primary_cause"]):r for r in read_csv(
        DAY7/"visual_audit/human_review.csv") if r["universe"]=="missing_reference"}
    by_chart=defaultdict(list)
    for target in historical:
        by_chart[target["chart_id"]].append(target)
    for arm in ARMS:
        for chart in cases:
            trace=read(out/"predictions"/arm/chart/"geometry.json")
            if trace["added"] or trace["removed"]:
                by_chart[chart]
    review=[]
    for chart, targets in by_chart.items():
        case=cases[chart]
        root=out/"audit"/chart
        with Image.open(case["image"]) as original:
            image=original.convert("RGB")
        save_image(root/"original.png",image)
        base=read(out/"predictions/G0"/chart/"extraction.json")
        def sink(index,mask):
            name=f"{index:02d}_after_close" if isinstance(index,int) else index
            save_image(root/"masks"/f"{name}.png",Image.fromarray(mask))
        trace=observe(np.asarray(image),base["chart_type"],sink)
        write(root/"components.json",trace)
        after=read(out/"predictions/G4"/chart/"extraction.json")
        panel=Image.new("RGB",(image.width*3,image.height+25),"white")
        for i,(title,boxes,color) in enumerate((
              ("Original",[ ],"#222222"),("D4 retained / rejected",base["bars"],"#168344"),
              ("G4 retained",after["bars"],"#168344"))):
            layer=image.copy()
            draw=ImageDraw.Draw(layer)
            if i==1:
                for candidate in trace["components"]:
                    if candidate["stage"]!="retained" and candidate["area"]>=8:
                        draw.rectangle(candidate["bbox"],outline="#ce8500",width=1)
            for box in boxes:
                draw.rectangle(box["bbox"],outline=color,width=2)
            if i==2:
                delta=read(out/"predictions/G4"/chart/"geometry.json")
                for row in delta["added"]:
                    draw.rectangle(row["bar_bbox"],outline="#0066ff",width=2)
                for row in delta["removed"]:
                    draw.rectangle(row["bar_bbox"],outline="#ff3311",width=2)
            for target in targets if i else ():
                row=source[chart,target["row_index"],target["initial_cause"]]
                box=json.loads(row["annotation_bbox"])
                if box:
                    draw.rectangle(box,outline="#d0189a")
            panel.paste(layer,(i*image.width,25))
            ImageDraw.Draw(panel).text((i*image.width+5,5),title,fill="#262626")
        save_image(root/"comparison.png",panel)
        for target in targets:
            row=source[chart,target["row_index"],target["initial_cause"]]
            box=json.loads(row["annotation_bbox"])
            observed=[(iou(box,c["bbox"]),c) for c in trace["components"]
                      if c["area"]>=4 and box and overlap(box,c["bbox"])]
            observed.sort(key=lambda x:-x[0])
            best,candidate=observed[0] if observed else (0,{})
            reasons=candidate.get("reasons",[])
            if best>=.5 and set(reasons)&{"minimum_side","minimum_length","minimum_area"}:
                hypothesis="size_filter_evidence"
            elif best>=.5 and reasons:
                hypothesis="other_filter_evidence"
            elif best>0:
                hypothesis="partial_overlap_fragment_merge_or_annotation"
            else:
                hypothesis="no_observed_component_or_annotation"
            review.append({**target,"annotation_bbox":row["annotation_bbox"],"annotation_source":row["annotation"],
                           "best_component":json.dumps(candidate),"local_best_iou":best,"hypothesis":hypothesis,
                           "evidence":"annotation_overlap_and_detector_trace" if observed else "limited",
                           "human_review":"pending","comparison":(root/"comparison.png").as_posix()})
    write_csv(out/"audit"/"case_review.csv",review)
    write(out/"audit"/"summary.json",{"cases":len(review),"charts":len(by_chart),"human_confirmed":0,
                                    "hypotheses":dict(Counter(r["hypothesis"] for r in review))})


def examples(out):
    examples={
        "fully_extracted":DAY6/"predictions/D4/synthetic_simple_horizontal_1/extraction.json",
        "partial":DAY7/"predictions/I0/day7_horizontal_key/extraction.json",
        "unknown_unit":DAY6/"predictions/D4/synthetic_simple_vertical_1/extraction.json",
        "ambiguous_series":DAY6/"predictions/D4/synthetic_grouped_1/extraction.json",
    }
    examples["unsupported"]=Path("results/cv4/extraction_20261117_020946_751205/two_col_4223/extraction.json")
    for name,path in examples.items():
        write(out/"nlp_examples"/(name+".json"),read_bundle(path))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("stage",choices=("predict","score","audit","examples"))
    args=parser.parse_args()
    globals()[args.stage](args.output)


if __name__=="__main__":
    main()
