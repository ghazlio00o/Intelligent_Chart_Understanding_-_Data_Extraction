"""Frozen P2.3 development ablation using local weights and saved CV2/global OCR."""
import argparse
import copy
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from .evaluator import sha256
from .matcher_v2 import evaluate_chart
from .run_p23_matcher_v2 import load_legacy, per_chart_row, summarize
from cv.cv4_experiments import Options, apply_unit_transport, geometry_class

BASE = Path("results/benchmark/p23_baseline_20261209T173624905Z")
V2 = Path("results/benchmark/p23_matcher_v2_20261209T175831223Z")
DAY3 = Path("results/benchmark/day3_diagnostics_20261209T181039474Z")
VARIANTS = {
    "B0": Options(),
    "E1": Options(units=True),
    "E2": Options(calibration=True, trace=True),
    "E3": Options(geometry=True),
    "B1": Options(units=True, calibration=True, geometry=True, trace=True),
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(hashes):
    if any(sha256(Path(path)) != expected for path, expected in hashes.items()):
        raise ValueError("A frozen source did not match its SHA-256")


def apply_geometry(result, geometry):
    result["geometry_diagnostics"] = geometry
    if geometry["class"] == "diverging_unresolved" and any("empilées" in e for e in result["errors"] if e):
        result["errors"] = ["Barres divergentes : signe et calibration non établis, extraction refusée."]
    elif geometry["class"] == "ambiguous_geometry" and any("empilées" in e for e in result["errors"] if e):
        result["errors"] = ["Géométrie ambiguë au voisinage de la base : extraction refusée."]


def finalize_status(result):
    values = sum(row["value"] is not None for row in result["rows"])
    result["status"] = ("success" if values and values == len(result["rows"]) and not result["errors"]
                        else "partial" if values else "failed")


def infer(output, records):
    sys.path.insert(0, str(Path("cv").resolve()))
    import torch
    from bar_extractor import detect_rectangles, extract_bars, group_baseline
    from chart_data_extractor import save_extraction
    from ocr_extraction import create_reader

    torch.set_num_threads(4)
    if torch.cuda.is_available():
        raise ValueError("This experiment is frozen for CPU.")
    reader = create_reader(download=False)
    ledger = []
    for record in records:
        chart = record["image_id"]
        historical = BASE / "predictions" / chart
        frozen = read(historical / "extraction.json")
        raw_ocr = read(historical / "ocr_raw.json")
        if frozen["source_sha256"] != record["image_sha256"] or raw_ocr["source_sha256"] != record["image_sha256"]:
            raise ValueError("OCR or CV2 cache source does not match image")
        with Image.open(record["image_path"]) as image:
            rgb = np.asarray(image.convert("RGB"))
        orientation = frozen["chart_type"]
        texts = raw_ocr["texts"]
        # E1/E3 are independent final stages. Reuse the verified B0 core
        # outputs. B1 shares the E2 bar and targeted OCR computation.
        start = perf_counter()
        calibrated = extract_bars(rgb, texts, orientation, reader, options=VARIANTS["E2"])
        elapsed_e2 = perf_counter() - start
        start = perf_counter()
        rectangles = detect_rectangles(rgb)
        grouped, baseline = group_baseline(rectangles, orientation)
        geometry = geometry_class(rectangles, orientation, baseline) if grouped else {"class": "no_base", "pairs": []}
        elapsed_geometry = perf_counter() - start
        for variant in VARIANTS:
            if variant == "B0":
                continue
            options = VARIANTS[variant]
            result = copy.deepcopy(frozen)
            if options.calibration:
                result.update(copy.deepcopy(calibrated))
                finalize_status(result)
            time_unit = 0.
            if options.units:
                start = perf_counter()
                apply_unit_transport(result, texts, orientation)
                time_unit = perf_counter() - start
            if options.geometry:
                apply_geometry(result, geometry)
            prediction = save_extraction(result, rgb, output / "predictions" / variant)
            write(output / "geometry_diagnostics" / variant / (chart + ".json"),
                  {"chart_id": chart, "classified": geometry, "output_errors": result["errors"]})
            if options.trace:
                write(output / "calibration_traces" / variant / (chart + ".json"),
                      result.get("calibration_trace") or {"attempts": [], "final_abstention": result["errors"]})
            ledger.append({
                "variant": variant, "chart_id": chart,
                "extraction": (prediction / "extraction.json").as_posix(),
                "global_ocr": (historical / "ocr_raw.json").as_posix(),
                "core_cpu_seconds": elapsed_e2 if options.calibration else None,
                "unit_cpu_seconds": time_unit if options.units else None,
                "geometry_cpu_seconds": elapsed_geometry if options.geometry else None,
            })
        print(f"{len(ledger)//4}/{len(records)} {chart} E2={sum(r['value'] is not None for r in calibrated['rows'])}", flush=True)
    write(output / "prediction_index.json", ledger)


def score(output, records, preflight):
    legacy, parse_number = load_legacy()
    ledger = {(r["variant"], r["chart_id"]): r for r in read(output / "prediction_index.json")}
    history = {(r["image_id"]): r["inference_seconds"]
               for r in [json.loads(line) for line in (BASE / "latency.jsonl").read_text().splitlines()]}
    manual = {row["chart_id"]: row["visual_class"] for row in read_csv(DAY3 / "stacked_bar_diagnostic.csv")}
    cases = {row["chart_id"] for row in read_csv(DAY3 / "calibration_diagnostic.csv")}
    old = read(V2 / "metrics.json")["by_orientation"]
    rows, pair_details, unit_rows, regressions = [], {}, [], []
    for record in records:
        chart = record["image_id"]
        path = Path(record["reference_path"])
        verify({path.as_posix(): record["reference_sha256"]})
        reference, info = legacy.load_reference(path, chart, parse_number)
        baseline = None
        for variant in VARIANTS:
            timing = ledger.get((variant, chart), {})
            prediction_path = Path(timing["extraction"]) if timing else BASE / "predictions" / chart / "extraction.json"
            data = read(prediction_path)
            result = evaluate_chart(chart, reference, data["rows"], reference_series_columns=len(info["headers"]) - 1)
            row = per_chart_row(record, data, result)
            stack = any("empilées" in e for e in data["errors"] if e)
            diverging = any("divergentes" in e for e in data["errors"] if e)
            row.update(variant=variant, calibration_refusal=int(not data.get("calibration") and bool(data["rows"])),
                       calibration_diagnostic_case=int(chart in cases), stacked_guard=int(stack),
                       diverging_abstention=int(diverging), confirmed_stack=int(manual.get(chart) == "stacked"),
                       false_stack=int(stack and manual.get(chart) == "diverging"),
                       historical_end_to_end_seconds=history[chart] if variant == "B0" else None,
                       core_cpu_seconds=timing.get("core_cpu_seconds"), unit_cpu_seconds=timing.get("unit_cpu_seconds"),
                       geometry_cpu_seconds=timing.get("geometry_cpu_seconds"))
            rows.append(row)
            pair_details[variant, chart] = result["details"]
            if baseline is None:
                baseline = row
            else:
                regressions.append({
                    "variant": variant, "chart_id": chart, "orientation": row["orientation"],
                    "values_before": baseline["valued_predictions"], "values_after": row["valued_predictions"],
                    "identities_before": baseline["matched"], "identities_after": row["matched"],
                    "comparable_before": baseline["comparable"], "comparable_after": row["comparable"],
                    "historical_stack_guard": baseline["stacked_guard"], "variant_stack_guard": row["stacked_guard"],
                    "errors": " | ".join(e for e in data["errors"] if e),
                })
            transport = data.get("unit_transport") or {}
            unit_rows.append({"variant": variant, "chart_id": chart, "orientation": row["orientation"],
                              "evidence": json.dumps(transport.get("evidence", []), ensure_ascii=False),
                              "legacy_unit": transport.get("legacy_unit"), "unit_status": transport.get("unit_status"),
                              "contract_input_basis": transport.get("contract_input_basis"),
                              "conflicting_scale": transport.get("conflicting_scale"),
                              "unresolved_rate": transport.get("unresolved_rate")})
    groups, flat = {}, []
    for variant in VARIANTS:
        groups[variant] = {}
        for orientation in ("all", "v_bar", "h_bar"):
            group = [r for r in rows if r["variant"] == variant and (orientation == "all" or r["orientation"] == orientation)]
            metrics = summarize(group, [d for r in group for d in pair_details[variant, r["chart_id"]]])
            for field in ("calibration_refusal", "stacked_guard", "false_stack", "diverging_abstention"):
                metrics[field] = sum(row[field] for row in group)
            for field in ("historical_end_to_end_seconds", "core_cpu_seconds", "unit_cpu_seconds", "geometry_cpu_seconds"):
                times = [r[field] for r in group if r[field] is not None]
                metrics[field + "_mean"] = sum(times) / len(times) if times else None
            if variant == "B0" and any(metrics[k] != old[orientation][k] for k in
                                                  ("references", "matched", "matched_with_value", "comparable")):
                raise ValueError("B0 metrics do not reproduce Matcher V2")
            groups[variant][orientation] = metrics
            flat.append({"variant": variant, "orientation": orientation,
                         **{k: v for k, v in metrics.items() if not isinstance(v, dict)},
                         **{family + "_" + k: v for family in ("identity_rates", "valued_rates")
                            for k, v in metrics[family].items()},
                         "numeric_by_unit": json.dumps(metrics["numeric_by_unit"], ensure_ascii=False)})
    for file, contents in (("ablation_metrics.csv", flat), ("per_chart_metrics.csv", rows),
                           ("regression_analysis.csv", regressions), ("unit_evidence_audit.csv", unit_rows)):
        write_csv(output / file, contents)
    write(output / "metrics.json", {"scope": "development", "matcher": "2.0.0", "by_variant": groups,
                                   "latency_note": "B0 historical end-to-end; E2/B1 measured shared bar-core with fresh local targeted OCR; E1/E3 component timings only. Not directly comparable."})
    for variant in VARIANTS:
        m = groups[variant]["all"]
        print(f"{variant}: {m['matched']}/{m['references']} identites, {m['matched_with_value']} avec valeur, "
              f"{m['comparable']} comparables, {m['zero_value_chart']} graphiques sans valeur, {m['false_stack']} faux empilements.")
    verify({**preflight["historical_files"], **preflight["v2_files"], **preflight["images"], **preflight["weights"]})
    git_index = subprocess.check_output(["git","--no-optional-locks","rev-parse","--git-path","index"], text=True).strip()
    if sha256(Path(git_index)) != preflight["index_sha256"]:
        raise ValueError("Index changed")


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--output", type=Path, required=True)
    arg.add_argument("stage", choices=("predict", "score"))
    args = arg.parse_args()
    output = args.output
    preflight = read(output / "preflight.json")
    manifest = read(BASE / "run_manifest.json")
    records = manifest["records"]
    if (len(records) != 40 or manifest["protocol"]["seed"] != 2303 or
            sorted(r["official_chart_type"] for r in records) != ["h_bar"] * 20 + ["v_bar"] * 20):
        raise ValueError("Unexpected P2.3 manifest")
    code = [Path(__file__), *[Path("cv") / n for n in ("bar_extractor.py", "chart_data_extractor.py", "cv4_experiments.py")],
            *Path("cv/contracts").glob("*.py"), Path("cv/contracts/chart_data_schema.json"),
            Path("cv/benchmark/matcher_v2.py")]
    if args.stage == "predict":
        verify({**preflight["historical_files"], **preflight["v2_files"], **preflight["images"], **preflight["weights"]})
        write(output / "run_manifest.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(), "seed": 2303, "scope": "development",
            "variants": {name: asdict(options) for name, options in VARIANTS.items()},
            "records": records, "exclusions": manifest["protocol"]["exclusions"], "preflight": "preflight.json",
            "code_sha256": {p.relative_to(Path.cwd()).as_posix() if p.is_absolute() else p.as_posix(): sha256(p) for p in code},
            "baseline": BASE.as_posix(), "matcher": "2.0.0",
            "inference": "Frozen CV2 orientation and global OCR from same image; E2 reruns original local ROI OCR and spatial retry. E1 is independent transport; E3 independently reclassifies guard; B1 composes E2 with E1/E3.",
            "acceptance": "Keep guarded stacks and no unsupported divergent values. Improve calibration only with independently aligned visible axis evidence; no reference-dependent selection.",
        })
        infer(output, records)
        generated = {p.as_posix(): sha256(p) for p in (output / "predictions").rglob("*") if p.is_file()}
        write(output / "predictions_sha256.json", generated)
    else:
        verify(read(output / "run_manifest.json")["code_sha256"])
        predicted = read(output / "predictions_sha256.json")
        verify(predicted)
        score(output, records, preflight)
        verify(predicted)


if __name__ == "__main__":
    main()
