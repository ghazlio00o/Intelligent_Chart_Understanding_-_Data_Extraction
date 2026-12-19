"""Re-evaluate the frozen P2.3 exports with Matcher V2, without inference."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
import json
import sys
from pathlib import Path
from subprocess import check_output

from . import matcher_v2 as matcher
from .evaluator import sha256

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path("results/benchmark/p23_baseline_20261209T173624905Z")
LEGACY = Path("results/benchmark/development_p23_seed2303_20261130/development_benchmark.py")
CODE = (
    Path("cv/benchmark/matcher_v2.py"), Path("cv/benchmark/run_p23_matcher_v2.py"),
    Path("cv/benchmark/metrics.py"), Path("cv/benchmark/test_matcher_v2.py"),
    Path("cv/bar_extractor.py"), LEGACY, Path("docs/MATCHER_V2_PROTOCOL.md"),
)
COUNTS = (
    "references", "predictions", "valued_predictions", "matched", "matched_with_value",
    "missing", "extra", "ambiguous_references", "ambiguous_predictions", "ambiguous_events",
    "abstentions", "zero_value_chart", "comparable", "matched_without_value",
    "unknown_unit", "incompatible_units", "reference_categories", "matched_categories",
    "reference_series", "matched_series",
)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def git(*args):
    return check_output(["git", "--no-optional-locks", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def verify(paths):
    measured = {path.as_posix(): sha256(ROOT / path) for path in paths}
    if measured != {path.as_posix(): digest for path, digest in paths.items()}:
        raise ValueError("Frozen inputs changed")
    return measured


def load_legacy():
    spec = spec_from_file_location("p23_legacy", ROOT / LEGACY)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    from bar_extractor import parse_number
    return module, parse_number


def summarize(rows, details):
    totals = {key: sum(row[key] for row in rows) for key in COUNTS}
    totals["charts"] = len(rows)
    totals["identity_rates"] = matcher.match_rates(totals["matched"], totals["references"], totals["predictions"])
    totals["valued_rates"] = matcher.match_rates(totals["matched_with_value"], totals["references"], totals["valued_predictions"])
    totals["category_rate"] = matcher.rate(totals["matched_categories"], totals["reference_categories"])
    totals["series_rate"] = matcher.rate(totals["matched_series"], totals["reference_series"])
    totals["abstention_rate"] = matcher.rate(totals["abstentions"], totals["predictions"])
    totals["chart_abstention_rate"] = matcher.rate(totals["zero_value_chart"], totals["charts"])
    totals["comparable_coverage"] = matcher.rate(totals["comparable"], totals["references"])
    totals["unmatched_references"] = totals["references"] - totals["matched"]
    totals["unmatched_predictions"] = totals["predictions"] - totals["matched"]
    totals["numeric_by_unit"] = matcher.summarize_numeric(
        [d for d in details if d["status"] == "matched"]
    )
    return totals


def per_chart_row(record, prediction, result):
    counts = {key: result[key] for key in COUNTS}
    return {
        "chart_id": record["image_id"], "orientation": record["official_chart_type"],
        "status_cv4": prediction["status"], "mono_series_fallback": result["fallback_series"], **counts,
        **{"identity_" + key: value for key, value in result["identity_rates"].items()},
        **{"valued_" + key: value for key, value in result["valued_rates"].items()},
        "numeric_by_unit": json.dumps(result["numeric_by_unit"], ensure_ascii=False),
    }


def failure_rows(row, prediction, earlier, detailed):
    issues = []
    key = {"chart_id": row["chart_id"], "orientation": row["orientation"]}
    def add(family, evidence, status="observé"):
        issues.append({**key, "family": family, "evidence_status": status, "evidence": evidence})
    if row["missing"] or row["extra"] or row["ambiguous_events"]:
        add("Identité catégorie–série",
            f"Manquantes certaines={row['missing']}, supplémentaires certaines={row['extra']}, "
            f"références ambiguës={row['ambiguous_references']}, prédictions ambiguës={row['ambiguous_predictions']}.")
    if row["matched_categories"] != row["reference_categories"] or row["matched_series"] != row["reference_series"]:
        add("Libellés",
            f"Catégories {row['matched_categories']}/{row['reference_categories']}, "
            f"séries {row['matched_series']}/{row['reference_series']}. L’origine OCR, spatiale ou structurelle exige une revue.",
            "écart confirmé, origine non vérifiée")
    if row["matched_without_value"]:
        add("Abstention sur identité reconnue", f"{row['matched_without_value']} lignes appariées sans valeur.")
    if row["unknown_unit"] or row["incompatible_units"]:
        add("Unités", f"Paires exclues du score numérique, inconnues={row['unknown_unit']}, incompatibles={row['incompatible_units']}.")
    outside = sum(d.get("within_tolerance") is False for d in detailed)
    if outside:
        add("Erreur numérique", f"{outside} paires comparables hors tolérance diagnostique. Voir les écarts signés.")
    errors = [str(value) for value in prediction["errors"] if value]
    if row["zero_value_chart"] and "Calibration des axes" in earlier:
        add("Refus de calibration sans valeur", " | ".join(errors))
        if any("Symboles %" in message for message in errors):
            add("Garde-fou glyphes %", "Le garde-fou a refusé la calibration. Présence réelle des glyphes et faux rejet non vérifiés.")
    if "Graphiques non pris en charge" in earlier and any("empilées" in error for error in errors):
        add("Garde-fou empilements", "Le moteur a arrêté CV4 après signalement d’un empilement. Typologie visuelle non confirmée.")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    baseline = ROOT / BASELINE
    frozen = read(baseline / "run_manifest.json")
    historic = read(baseline / "metrics.json")
    records = frozen["records"]
    ids = {row["image_id"] for row in records}
    if (len(records) != 40 or len(ids) != 40 or frozen["protocol"]["seed"] != 2303 or
            Counter(row["official_chart_type"] for row in records) != {"v_bar": 20, "h_bar": 20} or
            ids != set(historic["prediction_file_sha256"])):
        raise ValueError("Historical scope mismatch")
    if any(Path(row["image_path"]).name in frozen["protocol"]["exclusions"] for row in records):
        raise ValueError("Historical exclusion found")
    predictions = {
        BASELINE / "predictions" / chart_id / name: digest
        for chart_id, artifacts in historic["prediction_file_sha256"].items()
        for name, digest in artifacts.items()
    }
    refs = {Path(row["reference_path"]): row["reference_sha256"] for row in records}
    images = {Path(row["image_path"]): row["image_sha256"] for row in records}
    inputs = {Path(frozen["input_manifest"]): frozen["input_manifest_sha256"],
              BASELINE / "input_manifest.json": frozen["input_manifest_sha256"],
              BASELINE / "evaluation/evaluation.json": historic["evaluation_sha256"]}
    code = {path: sha256(ROOT / path) for path in CODE}
    extraction_code = {Path(p): digest for p, digest in frozen["code_sha256"].items() if p.startswith("cv/")}
    index = ROOT / git("rev-parse", "--git-path", "index")
    index_hash = sha256(index)
    before = verify(predictions)
    verify({**refs, **images, **inputs, **extraction_code})
    output.mkdir(parents=True, exist_ok=False)
    run_manifest = {
        "matcher_version": matcher.VERSION, "scope": "development_only",
        "created_utc": datetime.now(timezone.utc).isoformat(), "git_head": git("rev-parse", "HEAD"),
        "git_branch": git("branch", "--show-current"), "git_index_sha256_before": index_hash,
        "python": sys.version, "baseline": BASELINE.as_posix(), "protocol": frozen["protocol"],
        "records": records, "code_sha256": verify(code), "predictions_sha256_before": before,
        "references_sha256": verify(refs), "images_sha256": verify(images),
        "legacy_inputs_sha256": verify(inputs),
        "tolerance": {"absolute": matcher.ABSOLUTE_TOLERANCE, "relative": matcher.RELATIVE_TOLERANCE},
        "freeze": "Written before loading tables or scoring prediction rows.",
    }
    write(output / "run_manifest.json", run_manifest)
    earlier = {}
    with (baseline / "failure_analysis.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            earlier.setdefault(row["image_id"], set()).add(row["family"])
    legacy, parse_number = load_legacy()
    rows, details, failures = [], [], []
    for record in records:
        chart_id = record["image_id"]
        path = baseline / "predictions" / chart_id / "extraction.json"
        prediction = read(path)
        if Path(prediction["image"]).stem != chart_id or prediction["source_sha256"] != record["image_sha256"]:
            raise ValueError("Prediction provenance mismatch")
        references, meta = legacy.load_reference(ROOT / record["reference_path"], chart_id, parse_number)
        predicted = prediction["rows"]
        evaluation = matcher.evaluate_chart(chart_id, references, predicted,
                                            reference_series_columns=max(0, len(meta["headers"]) - 1))
        chart = per_chart_row(record, prediction, evaluation)
        rows.append(chart)
        failures.extend(failure_rows(chart, prediction, earlier.get(chart_id, set()), evaluation["details"]))
        for event in evaluation["details"]:
            _, category, series = event["key"]
            ri, pi = event["reference_indices"], event["prediction_indices"]
            details.append({
                "chart_id": chart_id, "orientation": chart["orientation"], "category": category,
                "series": series, "status": event["status"], "reference_indices": json.dumps(ri),
                "prediction_indices": json.dumps(pi),
                "reference_rows": json.dumps([references[i] for i in ri], ensure_ascii=False),
                "prediction_rows": json.dumps([predicted[i] for i in pi], ensure_ascii=False),
                **{key: event.get(key) for key in ("numeric_status", "reference_value", "prediction_value",
                                                   "reference_unit", "prediction_unit", "error", "exact", "within_tolerance")},
            })
    groups = {}
    old = historic["by_orientation"]
    for stratum in ("all", "v_bar", "h_bar"):
        selected = [row for row in rows if stratum == "all" or row["orientation"] == stratum]
        group_details = [row for row in details if stratum == "all" or row["orientation"] == stratum]
        groups[stratum] = summarize(selected, group_details)
        group = groups[stratum]
        if (group["references"], group["valued_predictions"]) != (old[stratum]["references"], old[stratum]["valued_predictions"]):
            raise ValueError("V1 denominators changed")
        if (group["matched"] + group["missing"] + group["ambiguous_references"] != group["references"]
                or group["matched"] + group["extra"] + group["ambiguous_predictions"] != group["predictions"]):
            raise ValueError("Non-partitioned identity counts")
    after = verify(predictions)
    verify({**refs, **images, **inputs, **code, **extraction_code})
    if sha256(index) != index_hash:
        raise ValueError("Git index changed")
    counts = Counter(item["family"] for item in failures)
    write_csv(output / "per_chart_metrics.csv", rows)
    write_csv(output / "matching_details.csv", details)
    write_csv(output / "failure_analysis.csv", failures)
    write(output / "metrics.json", {
        "matcher_version": matcher.VERSION, "scope": "development_only", "by_orientation": groups,
        "v1_common_denominators": {key: {k: group[k] for k in ("references", "valued_predictions", "matched", "comparable", "coverage", "precision", "f1")
                                         if k in group} | {"comparable": group["numeric_comparable"]} for key, group in old.items()},
        "failure_chart_counts": counts, "legacy_predictions_sha256_after": after,
        "git_index_sha256_after": index_hash, "prediction_integrity_verified": before == after,
    })
    print(output.relative_to(ROOT).as_posix())
    print(json.dumps({"by_orientation": groups, "failure_chart_counts": counts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
