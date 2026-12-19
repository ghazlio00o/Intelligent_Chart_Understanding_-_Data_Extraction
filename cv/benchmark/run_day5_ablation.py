"""Two-phase Day 5 ablation on frozen P2.3 image evidence."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .evaluator import sha256
from .matcher_v2 import evaluate_chart, summarize_numeric
from .run_day4_ablation import BASE, DAY3, read, verify, write, write_csv
from .run_p23_matcher_v2 import load_legacy, per_chart_row, summarize
from cv.contracts.cv4_adapter import adapt_cv4
from cv.contracts.normalization import normalize_value, unit_evidence
from cv.cv4_experiments import evidence_from_text
from cv.cv5_calibration import (PROFILES, VARIANTS, crop_specs, frame_of, has_unresolved_rows,
                                local_ocr, recover)

DAY4 = Path("results/benchmark/day4_ablation_20261209T182009318Z")
CODE = tuple(Path(p) for p in ("cv/cv5_calibration.py", "cv/benchmark/run_day5_ablation.py",
                               "cv/chart_data_extractor.py",
                               "cv/contracts/normalization.py", "cv/contracts/cv4_adapter.py",
                               "cv/benchmark/matcher_v2.py", "cv/cv4_experiments.py",
                               "docs/DAY5_NUMERIC_EVALUATION.md"))


def baseline_profile(chart):
    p = DAY4 / "predictions"
    unit = read(p / "E1" / chart / "extraction.json")
    geometry = read(p / "E3" / chart / "extraction.json")
    unit["errors"] = geometry["errors"]
    unit["geometry_diagnostics"] = geometry["geometry_diagnostics"]
    # Day 4 E2 did not change historical rows. Reuse its pre-fallback attempts
    # only, never the E2 fallback decision or adjusted calibration.
    trace = read(DAY4 / "calibration_traces" / "E2" / (chart + ".json"))
    unit["calibration_trace"] = {**trace, "attempts": [a for a in trace["attempts"]
                                if a["attempt"] in ("global", "targeted", "baseline_zero")]}
    return unit


def save_overlay(rgb, crops, folder):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for i, crop in enumerate(crops):
        box = crop["crop_bbox"]
        draw.rectangle(box, outline="green" if crop["accepted"] else "red", width=2)
        draw.text((box[0], max(0, box[1] - 10)), str(i), fill="blue")
    with (folder / "overlay.png").open("xb") as handle:
        image.save(handle, format="PNG")


def predict(out, records):
    from .run_p23_matcher_v2 import ROOT
    import sys
    sys.path.insert(0, str(ROOT / "cv"))
    import torch
    from ocr_extraction import create_reader

    torch.set_num_threads(4)
    if torch.cuda.is_available():
        raise RuntimeError("Frozen Day 5 experiment requires CPU")
    reader = create_reader(download=False)
    timings, hashes = [], {}
    for ordinal, record in enumerate(records, 1):
        chart = record["image_id"]
        baseline = baseline_profile(chart)
        historic = BASE / "predictions" / chart / "ocr_raw.json"
        ocr = read(historic)
        if ocr["source_sha256"] != record["image_sha256"] or baseline["source_sha256"] != record["image_sha256"]:
            raise ValueError("Image provenance mismatch")
        attempts = baseline["calibration_trace"]["attempts"]
        ticks, ocr_time = [], 0
        if has_unresolved_rows(baseline):
            path = out / "ocr_traces" / chart
            path.mkdir(parents=True, exist_ok=False)
            with Image.open(record["image_path"]) as image:
                rgb = np.asarray(image.convert("RGB"))
            specs = crop_specs(attempts, baseline["chart_type"], frame_of(baseline["bars"]), rgb.shape)
            def emit(i, mode, crop):
                ok, raw = cv2.imencode(".png", crop)
                if not ok:
                    raise RuntimeError("OCR evidence image could not be encoded")
                with (path / f"{i:02d}_{mode}.png").open("xb") as handle:
                    handle.write(raw.tobytes())
            start = perf_counter()
            ticks, crops, recognizer_seconds = local_ocr(rgb, specs, reader, emit_image=emit)
            ocr_time = perf_counter() - start
            write(path / "trace.json", {"source": record["image_path"], "crops": crops,
                                        "recognizer_seconds": recognizer_seconds,
                                        "wall_seconds_including_image_export": ocr_time})
            save_overlay(rgb, crops, path)
        for variant in ("D4", *VARIANTS):
            if variant == "D4":
                result, diag = baseline, {"seconds": 0, "reason": "frozen_day4_profile"}
            else:
                result, diag = recover(baseline, variant, attempts, ticks, ocr["texts"])
            sub = out / "predictions" / variant / chart
            write(sub / "extraction.json", result)
            start = perf_counter()
            common = adapt_cv4(result, source=(sub / "extraction.json").as_posix())
            contract_seconds = perf_counter() - start
            write(sub / "chart_data_v1.json", common)
            write(sub / "decision.json", diag)
            for name in ("extraction.json", "chart_data_v1.json", "decision.json"):
                file = sub / name
                hashes[file.as_posix()] = sha256(file)
            timings.append({"variant": variant, "chart_id": chart, "orientation": record["official_chart_type"],
                            "shared_recrop_seconds_including_image_export": ocr_time if variant in ("C1", "C4") else 0,
                            "filter_fit_and_transport_seconds": diag["seconds"], "contract_seconds": contract_seconds})
        print(f"{ordinal}/40 {chart} local_ocr_ticks={len(ticks)}", flush=True)
    write(out / "predictions_sha256.json", hashes)
    write_csv(out / "cpu_components.csv", timings)


def normalized_reference(row):
    raw, header = row["raw_value"], row["series"]
    # Only legacy parser-proven explicit scalar units and explicit numeric
    # suffixes. Header-only scales and rate denominators are not comparable.
    known = row["unit"]
    value = normalize_value(raw)
    markers = evidence_from_text(header, "reference_header", "title", None)
    if (known and known.startswith("scale:")) or any(p["unresolved_rate"] or p["multiplier"] for p in markers):
        return {**row, "unit": None}, "reference_scale_or_rate_unresolved"
    if known in ("USD", "CAD", "AUD", "NZD", "GBP", "EUR", "percent"):
        # '$' alone never proves USD, even when the legacy reader mapped it.
        if known in ("USD", "GBP") and not any(p["unit"] == known for p in markers) and value["unit"] != known:
            return {**row, "unit": None}, "ambiguous_reference_currency"
        v = normalize_value(raw, evidence=[unit_evidence("reference_csv", header or raw, unit=known)])
        return {**row, "value": v["value"], "unit": v["unit"]}, v["value_status"]
    return {**row, "value": value["value"], "unit": value["unit"]}, value["value_status"]


def normalized_details(evaluation, references, common):
    """Reuse frozen V2 identities; compare only independently normalized pairs."""
    from .matcher_v2 import score_pair
    details = []
    for event in evaluation["details"]:
        if event["status"] != "matched":
            continue
        i, j = event["reference_indices"][0], event["prediction_indices"][0]
        ref, provenance = normalized_reference(references[i])
        pred = common["cells"][j]["value"]
        score = score_pair(ref, pred)
        details.append({"reference_index": i, "prediction_index": j, "category": event["key"][1],
                        "series": event["key"][2], "reference_raw": references[i]["raw_value"],
                        "prediction_raw": pred["raw"], "prediction_multiplier": pred["multiplier"],
                        "prediction_evidence": json.dumps(pred["evidence"], ensure_ascii=False),
                        "reference_conversion_status": provenance,
                        "reference_multiplier_applied": None, **score})
    return details


def score(out, records):
    legacy, parse_number = load_legacy()
    timing = {(r["variant"], r["chart_id"]): r for r in _read_csv(out / "cpu_components.csv")}
    old = read(DAY4 / "metrics.json")["by_variant"]["B1"]
    results, events, numeric = [], {}, []
    geometries = {r["chart_id"]: r["visual_class"] for r in _read_csv(DAY3 / "stacked_bar_diagnostic.csv")}
    for record in records:
        chart = record["image_id"]
        verify({record["reference_path"]: record["reference_sha256"]})
        reference, meta = legacy.load_reference(Path(record["reference_path"]), chart, parse_number)
        for variant in ("D4", *VARIANTS):
            sub = out / "predictions" / variant / chart
            data = read(sub / "extraction.json")
            ev = evaluate_chart(chart, reference, data["rows"], reference_series_columns=len(meta["headers"]) - 1)
            row = per_chart_row(record, data, ev)
            stack = any("empilées" in e for e in data["errors"] if e)
            row.update(variant=variant, false_stack=int(stack and geometries.get(chart) == "diverging"),
                       true_stack_refused=int(stack and geometries.get(chart) == "stacked"),
                       decision=read(sub / "decision.json").get("reason"),
                       **{k: float(v) for k, v in timing[variant, chart].items() if k.endswith("seconds") or k.endswith("export")})
            results.append(row)
            events[variant, chart] = ev["details"]
            for detail in normalized_details(ev, reference, read(sub / "chart_data_v1.json")):
                numeric.append({"variant": variant, "chart_id": chart, "orientation": row["orientation"], **detail})
    metrics, flat = {}, []
    for variant in ("D4", *VARIANTS):
        metrics[variant] = {}
        for orientation in ("all", "h_bar", "v_bar"):
            group = [r for r in results if r["variant"] == variant and (orientation == "all" or r["orientation"] == orientation)]
            metric = summarize(group, [d for row in group for d in events[variant, row["chart_id"]]])
            if variant == "D4" and any(metric[k] != old[orientation][k] for k in
                                       ("references", "matched", "matched_with_value", "comparable", "zero_value_chart")):
                raise ValueError("Frozen Day 4 denominator or score changed")
            for field in ("false_stack", "true_stack_refused"):
                metric[field] = sum(row[field] for row in group)
            for field in ("shared_recrop_seconds_including_image_export", "filter_fit_and_transport_seconds", "contract_seconds"):
                metric[field + "_mean"] = mean(row[field] for row in group)
            unit_pairs = [row for row in numeric if row["variant"] == variant and (orientation == "all" or row["orientation"] == orientation)]
            metric["normalized_v1_numeric_by_unit"] = summarize_numeric(unit_pairs)
            metric["normalized_v1_comparable"] = sum(x["numeric_status"] == "comparable" for x in unit_pairs)
            metrics[variant][orientation] = metric
            flat.append({"variant": variant, "orientation": orientation,
                         **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in metric.items()}})
    write_csv(out / "ablation_metrics.csv", flat)
    write_csv(out / "per_chart_metrics.csv", results)
    write_csv(out / "normalized_pairs.csv", numeric)
    write(out / "metrics.json", {"matcher": "2.0.0", "normalized_protocol": "day5-normalized-v1.0.0",
                                 "scope": "development", "by_variant": metrics})
    for variant, groups in metrics.items():
        m = groups["all"]
        print(variant, {k: m[k] for k in ("matched","matched_with_value","comparable","zero_value_chart","normalized_v1_comparable")})


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("stage", choices=("predict", "score"))
    args = parser.parse_args()
    out = args.output
    records = read(DAY4 / "run_manifest.json")["records"]
    historic = read(DAY4 / "predictions_sha256.json")
    verify(historic)
    if args.stage == "predict":
        write(out / "run_manifest.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(), "scope": "P2.3 development", "seed": 2303,
            "records": records, "baseline": "Day 4 E1+E3+trace, E2 disabled",
            "variants": {name: dict(zip(("local_ocr", "title_filter", "robust"), v)) for name, v in VARIANTS.items()},
            "profiles": PROFILES, "code_sha256": {p.as_posix(): sha256(p) for p in CODE},
            "policy": "Recover only when baseline has rows but no values. Never infer sign, extend fit domain or resolve duplicate identities.",
        })
        predict(out, records)
    else:
        verify(read(out / "run_manifest.json")["code_sha256"])
        hashes = read(out / "predictions_sha256.json")
        verify(hashes)
        score(out, records)
        verify(hashes)


if __name__ == "__main__":
    main()
