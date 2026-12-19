"""Frozen Day 7 ablation. Run prepare, predict, score and audit in order."""
import argparse
from collections import Counter
from hashlib import sha256 as digest
import json
import os
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from PIL import Image

from cv.contracts.cv4_adapter import adapt_cv4
from cv.cv4_identity import VARIANTS, refine
from cv.cv4_layout import describe_unstacked
from .day6_identity_audit import DAY5, iou, labelled_boxes
from .day6_synthetic import semantic_pair
from .evaluator import sha256
from .matcher_v2 import evaluate_chart
from .run_day4_ablation import BASE, DAY3, read, read_csv, verify, write, write_csv
from .run_day5_ablation import DAY4, normalized_details
from .run_p23_matcher_v2 import load_legacy, per_chart_row, summarize

DAY6 = Path("results/benchmark/day6_validation_20261209T190855051Z")
ARMS = (*VARIANTS, "I4+C4")
CODE = (Path("cv/cv4_identity.py"), Path(__file__).relative_to(Path.cwd()),
        Path("cv/benchmark/matcher_v2.py"))


def histories():
    preflight = read(DAY6 / "preflight.json")
    groups = [preflight["files"], preflight["references"], *[
        read(root / "predictions_sha256.json") for root in (DAY4, DAY5, DAY6)]]
    hashes = {}
    for group in groups:
        verify(group)
        hashes.update(group)
    index = digest(Path(".git/index").read_bytes()).hexdigest()
    if index != preflight["index_sha256"]:
        raise ValueError("Historical Git index fingerprint differs")
    synthetic = read(DAY6 / "run_manifest.json")
    files = {"sealed/reference.json": "reference_sha256", "corpus_manifest.json": "corpus_manifest_sha256"}
    verify({(DAY6 / path).as_posix(): synthetic[key] for path, key in files.items()})
    return {"verified_historical_paths": len(hashes), "git_index_sha256": index}


def generate(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases, references = [], []
    for name, horizontal, colors, placement, categories in (
        ("vertical_key", False, ["#286b9e", "#cb602f", "#40864a"], "column",
         ["Spring", "Summer", "Autumn", "Winter"]),
        ("horizontal_key", True, ["#99476d", "#318c87"], "row",
         ["North\nregion", "South\nregion", "East\nregion", "West\nregion"]),
        ("close_colors", False, ["#39719a", "#46709d"], "row",
         ["Atlas", "Birch", "Cedar", "Delta"]),
        ("missing_key", False, ["#753995", "#1b947d"], None,
         ["Gold", "Silver", "Copper", "Bronze"]),
        ("rotated_labels", False, ["#337c9e", "#bf6b43"], "row",
         ["North region", "South region", "East region", "West region"]),
    ):
        chart = "day7_" + name
        fig, ax = plt.subplots(figsize=(8, 5.5), dpi=115)
        indices = np.arange(4)
        names = ["Retail", "Wholesale", "Direct"][:len(colors)]
        for i, (series, color) in enumerate(zip(names, colors)):
            values = np.roll([23, 44, 65, 38], i)
            shifted = indices + .24*(i-(len(names)-1)/2)
            if horizontal:
                ax.barh(shifted, values, height=.22, color=color, label=series)
            else:
                ax.bar(shifted, values, width=.22, color=color, label=series)
            for category, value in zip(categories, values):
                references.append({"chart_id": chart, "category": " ".join(category.split()),
                                   "series": series, "value": int(value), "normalized_value": int(value),
                                   "canonical_unit": "count", "annotation_status": "verified_generator"})
        if horizontal:
            ax.set_yticks(indices, categories)
            ax.set_xlim(0, 80)
            ax.set_xlabel("Count")
        else:
            ax.set_xticks(indices, categories, rotation=70 if name == "rotated_labels" else 0)
            ax.set_ylim(0, 80)
            ax.set_ylabel("Count")
        if placement:
            ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), frameon=False,
                      ncol=1 if placement == "column" else len(colors))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        path = out / "fixtures" / (chart + ".png")
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as handle:
            fig.savefig(handle, format="png")
        plt.close(fig)
        cases.append({"chart_id": chart, "image": path.as_posix(), "image_sha256": sha256(path),
                      "stratum": name, "orientation": "h_bar" if horizontal else "v_bar",
                      "series_count": len(names), "corpus": "day7_fixtures"})
    sealed = out / "sealed" / "fixtures.json"
    write(sealed, references)
    return cases, sha256(sealed)


def prepare(out):
    check = histories()
    out.mkdir(parents=True, exist_ok=False)
    fixtures, seal = generate(out)
    cases, seals = [], {(out / "sealed/fixtures.json").as_posix(): seal}
    geometry = {r["chart_id"]: r["visual_class"] for r in read_csv(DAY3 / "stacked_bar_diagnostic.csv")}
    historical = {}
    for row in read(DAY4 / "run_manifest.json")["records"]:
        chart = row["image_id"]
        seals[row["reference_path"]] = row["reference_sha256"]
        ocr = BASE / "predictions" / chart / "ocr_raw.json"
        cases.append({"chart_id": chart, "image": row["image_path"], "image_sha256": row["image_sha256"],
                      "orientation": row["official_chart_type"], "stratum": geometry.get(chart, "other"),
                      "corpus": "p23_development", "ocr": ocr.as_posix()})
        historical[str(ocr)] = sha256(ocr)
    for row in read(DAY6 / "corpus_manifest.json")["synthetic"]["charts"]:
        cases.append({**row, "corpus": "day6_synthetic"})
    for case in cases:
        root = DAY5 if case["corpus"] == "p23_development" else DAY6
        case["bases"] = {base: (root / "predictions" / base / case["chart_id"] / "extraction.json").as_posix()
                         for base in ("D4", "C4")}
        historical.update({path: sha256(Path(path)) for path in case["bases"].values()})
    path = DAY6 / "sealed/reference.json"
    seals[path.as_posix()] = sha256(path)
    write(out / "reference_seal.json", seals)
    write(out / "variant_manifest.json", {
        "arms": {**VARIANTS, "I4+C4": VARIANTS["I4"]}, "primary_calibration": "frozen D4",
        "secondary_calibration": "frozen C4", "matcher": "2.0.0", "cases": cases + fixtures,
        "reference_seal_sha256": sha256(out / "reference_seal.json"),
        "sources_sha256": historical, "code_sha256": {p.as_posix(): sha256(p) for p in CODE},
        "historical_preflight": check,
    })


def predict(out):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(Path("cv").resolve()))
    from chart_data_extractor import ChartDataExtractor, Options
    from ocr_extraction import create_reader

    manifest = read(out / "variant_manifest.json")
    verify({**manifest["sources_sha256"], **manifest["code_sha256"]})
    reader = create_reader(download=False)
    engine = None
    hashes = {(out / "variant_manifest.json").as_posix(): sha256(out / "variant_manifest.json")}
    for case in manifest["cases"]:
        verify({case["image"]: case["image_sha256"]})
        chart = case["chart_id"]
        with Image.open(case["image"]) as image:
            rgb = np.asarray(image.convert("RGB"))
        if case["corpus"] == "day7_fixtures":
            if engine is None:
                engine = ChartDataExtractor(horizontal=True, options=Options(units=True, geometry=True, trace=True))
            frozen, _ = engine.extract(Path(case["image"]))
            bases = {"D4": frozen}
        else:
            bases = {key: read(Path(path)) for key, path in case["bases"].items()}
        if any(base["source_sha256"] != case["image_sha256"] for base in bases.values()):
            raise ValueError(f"Prediction image mismatch for {chart}")
        texts = read(Path(case["ocr"]))["texts"] if "ocr" in case else bases["D4"]["ocr_texts"]
        cache = {}
        for arm in ARMS if "C4" in bases else VARIANTS:
            base = bases["C4" if arm == "I4+C4" else "D4"]
            result, trace = refine(base, rgb, texts, reader, variant="I4" if arm == "I4+C4" else arm,
                                   cache=None if arm == "I4+C4" else cache)
            target = out / "predictions" / arm / chart
            for filename, data in (("extraction.json", result), ("associations.json", trace),
                                   ("chart_data_v1.json", adapt_cv4(result, source=str(target)))):
                path = target / filename
                write(path, data)
                hashes[path.as_posix()] = sha256(path)
        print(case["corpus"], chart, {k: round(v[2], 3) for k, v in cache.items()}, flush=True)
    write(out / "predictions_sha256.json", hashes)


def duplicate_rows(rows):
    keys = [(row["category"], row["series"] or row["series_id"]) for row in rows]
    counts = Counter(key for key in keys if key[0] is not None and key[1] is not None)
    return sum(count for count in counts.values() if count > 1)


def score(out):
    hashes = read(out / "predictions_sha256.json")
    verify(hashes)
    manifest = read(out / "variant_manifest.json")
    verify(manifest["code_sha256"])
    seal = out / "reference_seal.json"
    verify({seal.as_posix(): manifest["reference_seal_sha256"]})
    verify(read(seal))
    legacy, parse_number = load_legacy()
    p23 = {r["image_id"]: r for r in read(DAY4 / "run_manifest.json")["records"]}
    synthetic = read(DAY6 / "sealed/reference.json") + read(out / "sealed/fixtures.json")
    chart_rows, all_events, review = [], {}, []
    for case in manifest["cases"]:
        chart = case["chart_id"]
        if chart in p23:
            record = p23[chart]
            refs, meta = legacy.load_reference(Path(record["reference_path"]), chart, parse_number)
            nseries = len(meta["headers"])-1
            from .day6_identity_audit import ANN
            annotation = ANN / (chart + ".json")
            boxes = labelled_boxes(read(annotation), refs) if annotation.exists() else {}
        else:
            refs = [row for row in synthetic if row["chart_id"] == chart]
            nseries = case["series_count"]
            boxes = {}
        old = read(out / "predictions/I0" / chart / "extraction.json")
        structure = (case["stratum"] if case["corpus"] != "p23_development" or case["stratum"] != "other"
                     else describe_unstacked(old["rows"], old["chart_type"], old.get("baseline_pixel")))
        baseline_matches = set()
        for arm in ARMS if "bases" in case else VARIANTS:
            target = out / "predictions" / arm / chart
            data = read(target / "extraction.json")
            source = read(Path(case["bases"]["C4"])) if arm == "I4+C4" else old
            stripped = [{k: value for k, value in row.items() if k not in ("series", "category")}
                        for row in data["rows"]]
            frozen = [{k: value for k, value in row.items() if k not in ("series", "category")}
                      for row in source["rows"]]
            if stripped != frozen or any(data[k] != source[k] for k in source if k != "rows"):
                raise ValueError(f"Frozen non-identity state changed for {chart} {arm}")
            ev = evaluate_chart(chart, refs, data["rows"], reference_series_columns=nseries)
            common = read(target / "chart_data_v1.json")
            if chart in p23:
                pairs = normalized_details(ev, refs, common)
            else:
                pairs = [semantic_pair(refs[e["reference_indices"][0]], common["cells"][e["prediction_indices"][0]]["value"])
                         for e in ev["details"] if e["status"] == "matched"]
            all_events[arm, chart] = ev["details"]
            changes = read(target / "associations.json")
            row = per_chart_row({"image_id": chart, "official_chart_type": case["orientation"]}, data, ev)
            row.update(arm=arm, corpus=case["corpus"], structure=structure,
                       duplicate_rows=duplicate_rows(data["rows"]),
                       grouped_rebuilt=int(nseries > 1 and row["matched_with_value"] == row["references"] ==
                                           row["valued_predictions"]),
                       normalized_comparable=sum(p["numeric_status"] == "comparable" for p in pairs),
                       values_modified_vs_calibration_base=0,
                       values_modified_vs_I0=sum(a["value"] != b["value"] for a,b in zip(data["rows"], old["rows"]))
                       + abs(len(data["rows"])-len(old["rows"])),
                       identity_changes=len(changes.get("changes", [])),
                       **{f"{c}_seconds": changes.get(c, {}).get("seconds", 0) for c in
                          ("category_ocr", "legend", "spatial")})
            chart_rows.append(row)
            for event in ev["details"]:
                if event["status"] != "matched":
                    continue
                i, j = event["reference_indices"][0], event["prediction_indices"][0]
                if arm == "I0":
                    baseline_matches.add((i, j))
                    continue
                if (i, j) in baseline_matches:
                    continue
                from .metrics import normalize_label as norm
                bbox = boxes.get((norm(refs[i]["category"]), norm(refs[i]["series"])))
                pred = data["rows"][j]
                overlap = iou(bbox, pred["bar_bbox"]) if bbox else None
                rival = max((iou(bbox, other["bar_bbox"]) for idx, other in enumerate(data["rows"])
                             if idx != j), default=0)
                reverse_rival = max((iou(other, pred["bar_bbox"]) for other in boxes.values()
                                     if other != bbox), default=0)
                review.append({"chart_id": chart, "arm": arm, "reference_index": i,
                               "prediction_index": j, "category": pred["category"], "series": pred["series"],
                               "bbox": json.dumps(pred["bar_bbox"]), "annotation_bbox": json.dumps(bbox),
                               "iou": overlap, "evidence": "annotation_geometry_supports" if overlap is not None
                               and overlap >= .5 and overlap-max(rival, reverse_rival) >= .1 else "review_required"})
    write_csv(out / "per_chart_metrics.csv", chart_rows)
    if review:
        write_csv(out / "recovered_identity_review.csv", review)
    metrics = []
    for corpus in ("p23_development", "day6_synthetic", "day7_fixtures"):
        for arm in ARMS:
            universe = [r for r in chart_rows if r["corpus"] == corpus and r["arm"] == arm]
            if not universe:
                continue
            for axis in ("all", "orientation", "structure"):
                for key in sorted({r[axis] for r in universe} if axis != "all" else {"all"}):
                    group = [r for r in universe if axis == "all" or r[axis] == key]
                    result = summarize(group, [e for r in group for e in all_events[arm, r["chart_id"]]])
                    for field in ("duplicate_rows", "grouped_rebuilt", "normalized_comparable",
                                  "values_modified_vs_calibration_base", "values_modified_vs_I0", "identity_changes"):
                        result[field] = sum(r[field] for r in group)
                    for field in ("category_ocr_seconds", "legend_seconds", "spatial_seconds"):
                        result[field] = mean(r[field] for r in group)
                    metrics.append({"corpus": corpus, "arm": arm, "stratification": axis, "group": key, **result})
    write(out / "metrics.json", metrics)
    write_csv(out / "metrics.csv", [{k: json.dumps(v) if isinstance(v, dict) else v
                                     for k, v in row.items()} for row in metrics])
    verify(hashes)
    write(out / "regression_checks.json", {"historical_postflight": histories(),
          "non_identity_state_unchanged_relative_to_each_arm_base": True,
          "charts_checked_across_arms": len(chart_rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("stage", choices=("prepare", "predict", "score", "audit"))
    args = parser.parse_args()
    if args.stage == "audit":
        from .day7_audit import audit
        audit(args.output)
    else:
        globals()[args.stage](args.output)


if __name__ == "__main__":
    main()
