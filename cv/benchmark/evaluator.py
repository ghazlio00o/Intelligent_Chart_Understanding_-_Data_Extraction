"""Standalone evaluator. It imports neither CV4 extractor nor bar_extractor."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

try:  # script invocation and package import are both supported
    from .ground_truth import read_reference
    from .metrics import evaluate_chart
except ImportError:
    from ground_truth import read_reference
    from metrics import evaluate_chart


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_prediction(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data.get("rows", [])
    return data, [dict(row, chart_id=Path(data.get("image", path.stem)).stem) for row in rows]


def evaluate_run(root, predictions_dir, output_dir, *, checkpoint=None, parameter_set=None,
                 ocr_cache_version=None, partition="historical", confirm_final_test=False):
    root, predictions_dir, output_dir = map(Path, (root, predictions_dir, output_dir))
    allowed_ids = None
    if partition in {"development", "validation", "final_test"}:
        manifest_path = root / "cv" / "benchmark" / "partitions.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Partition manifest must be generated first: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        allowed_ids = {row["chart_id"] for row in manifest["records"] if row["partition"] == partition}
        if partition == "final_test" and not confirm_final_test:
            raise ValueError("Final test is sealed; pass --confirm-final-test only after freezing code and parameters.")
    reports = []
    for prediction_path in sorted(predictions_dir.glob("*/extraction.json")):
        prediction, pred_rows = read_prediction(prediction_path)
        chart_id = Path(prediction["image"]).stem
        if allowed_ids is not None and chart_id not in allowed_ids:
            continue
        relative = Path(prediction.get("source", "")).as_posix()
        split = next((s for s in ("train", "val", "test") if f"/{s}/png/" in relative), None)
        if split is None:
            split = next((s for s in ("train", "val", "test") if (root / "ChartQA Dataset" / s / "tables" / f"{chart_id}.csv").is_file()), None)
        if split is None:
            raise ValueError(f"Split introuvable pour {chart_id}")
        reference_path = root / "ChartQA Dataset" / split / "tables" / f"{chart_id}.csv"
        image_path = root / "ChartQA Dataset" / split / "png" / f"{chart_id}.png"
        annotation_path = root / "annotations_cv2" / "af8b6f5c08c95085271561c2a3f9d15f2b5a9031" / split / f"{chart_id}.json"
        if not reference_path.is_file() or not image_path.is_file():
            raise FileNotFoundError(f"Image/table manquante pour {chart_id}: {image_path} / {reference_path}")
        references = read_reference(reference_path, chart_id, annotation_path)
        metric = evaluate_chart(chart_id, references, pred_rows)
        used_checkpoint = checkpoint or prediction.get("checkpoint")
        resolved_checkpoint = Path(used_checkpoint) if used_checkpoint else None
        if resolved_checkpoint and not resolved_checkpoint.is_file():
            local_candidate = root / "models_cv2" / resolved_checkpoint.name
            resolved_checkpoint = local_candidate if local_candidate.is_file() else resolved_checkpoint
        reports.append({"dataset_id": f"ChartQA:{split}:{chart_id}", "annotation_revision": "af8b6f5c08c95085271561c2a3f9d15f2b5a9031",
                        "image": chart_id, "split": split, "image_sha256": sha256(image_path),
                        "image_sha256_kind": "PNG file bytes",
                        "prediction_sha256": sha256(prediction_path), "reference_sha256": sha256(reference_path),
                        "prediction_type": prediction.get("chart_type"), "cv2_type": prediction.get("cv2_chart_type"),
                        "checkpoint": used_checkpoint,
                        "checkpoint_resolved_path": str(resolved_checkpoint) if resolved_checkpoint else None,
                        "checkpoint_sha256": sha256(resolved_checkpoint) if resolved_checkpoint and resolved_checkpoint.is_file() else None,
                        "ocr_cache": prediction.get("ocr_cache"),
                        "ocr_cache_version": ocr_cache_version, "parameters": parameter_set,
                        "metrics": metric})
    if not reports:
        raise ValueError(f"Aucun */extraction.json dans {predictions_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    code_paths = [root / "cv" / name for name in ("chart_classifier.py", "ocr_extraction.py", "bar_extractor.py", "chart_data_extractor.py")]
    code_paths += [Path(__file__).resolve().parent / name for name in ("dataset_builder.py", "ground_truth.py", "metrics.py", "evaluator.py")]
    checkpoint_hashes = sorted({r["checkpoint_sha256"] for r in reports if r["checkpoint_sha256"]})
    result = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "benchmark_partition": partition,
              "python": sys.version, "code_revision": _git_revision(root),
              "code_sha256": {p.name: sha256(p) for p in code_paths if p.is_file()},
              "checkpoint_sha256": checkpoint_hashes,
              "predictions_directory": str(predictions_dir.resolve()),
              "aggregate": _aggregate(reports), "per_chart": reports}
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return result


def _git_revision(root):
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _aggregate(reports):
    by_type = {}
    for chart_type in sorted({r["prediction_type"] for r in reports}, key=lambda value: str(value)):
        items = [r for r in reports if r["prediction_type"] == chart_type]
        refs = sum(r["metrics"]["reference_cells"] for r in items)
        preds = sum(r["metrics"]["prediction_cells"] for r in items)
        matched = sum(r["metrics"]["matched_cells"] for r in items)
        ref_cats = sum(r["metrics"]["reference_categories"] for r in items)
        matched_cats = sum(r["metrics"]["matched_categories"] for r in items)
        ref_series = sum(r["metrics"]["reference_series"] for r in items)
        matched_series = sum(r["metrics"]["matched_series"] for r in items)
        by_type[chart_type] = {"charts": len(items), "reference_cells": refs, "prediction_cells": preds,
                               "reference_categories": ref_cats, "matched_categories": matched_cats,
                               "reference_series": ref_series, "matched_series": matched_series,
                               "matched_cells": matched, "missing_values": sum(r["metrics"]["missing_values"] for r in items),
                               "extra_values": sum(r["metrics"]["extra_values"] for r in items),
                               "coverage_recall": matched / refs if refs else None,
                               "precision": matched / preds if preds else (1.0 if refs == 0 else 0.0),
                               "category_accuracy": matched_cats / ref_cats if ref_cats else None,
                               "series_accuracy": matched_series / ref_series if ref_series else None,
                               "unit_mismatches": sum(r["metrics"]["unit_mismatches"] for r in items),
                               "numeric_metrics_by_unit": _numeric_aggregate(items),
                               "fully_reconstructed_charts": sum(r["metrics"]["fully_reconstructed"] for r in items)}
    refs = sum(v["reference_cells"] for v in by_type.values())
    preds = sum(v["prediction_cells"] for v in by_type.values())
    matched = sum(v["matched_cells"] for v in by_type.values())
    ref_cats = sum(v["reference_categories"] for v in by_type.values())
    matched_cats = sum(v["matched_categories"] for v in by_type.values())
    ref_series = sum(v["reference_series"] for v in by_type.values())
    matched_series = sum(v["matched_series"] for v in by_type.values())
    numeric_by_unit = _numeric_aggregate(reports)
    return {"charts": len(reports), "reference_cells": refs, "prediction_cells": preds,
            "matched_cells": matched, "missing_values": sum(v["missing_values"] for v in by_type.values()),
            "extra_values": sum(v["extra_values"] for v in by_type.values()),
            "coverage_recall": matched / refs if refs else None,
            "precision": matched / preds if preds else (1.0 if refs == 0 else 0.0),
            "reference_categories": ref_cats, "matched_categories": matched_cats,
            "category_accuracy": matched_cats / ref_cats if ref_cats else None,
            "reference_series": ref_series, "matched_series": matched_series,
            "series_accuracy": matched_series / ref_series if ref_series else None,
            "unit_mismatches": sum(v["unit_mismatches"] for v in by_type.values()),
            "fully_reconstructed_charts": sum(v["fully_reconstructed_charts"] for v in by_type.values()),
            "numeric_metrics_by_unit": numeric_by_unit,
            "by_chart_type": by_type,
            "numeric_errors": "Per-chart and per-type, by-unit only; pooled across incompatible units is intentionally omitted."}


def _numeric_aggregate(reports):
    error_pairs = {}
    for report in reports:
        for pair in report["metrics"]["matches"]:
            if pair["error"] is not None:
                error_pairs.setdefault(str(pair["unit"] or "unspecified"), []).append(pair)
    numeric_by_unit = {}
    for unit, pairs in sorted(error_pairs.items()):
        errors = [float(pair["error"]) for pair in pairs]
        refs_for_unit = [float(pair["reference"]) for pair in pairs]
        nonzero = [(e, ref) for e, ref in zip(errors, refs_for_unit) if ref != 0]
        rmse = (sum(e * e for e in errors) / len(errors)) ** 0.5
        numeric_by_unit[unit] = {"numeric_pairs": len(pairs),
                                 "MAE": sum(abs(e) for e in errors) / len(errors), "RMSE": rmse,
                                 "MAPE_percent": sum(abs(e / ref) for e, ref in nonzero) / len(nonzero) * 100 if nonzero else None,
                                 "MAPE_pairs": len(nonzero), "NRMSE_range": None,
                                 "nrmse_note": "Reported per chart in per_chart metrics because chart ranges differ."}
    return numeric_by_unit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--predictions", type=Path, required=True, help="Dossier d'exports existants contenant */extraction.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--ocr-cache-version")
    parser.add_argument("--parameters-json", type=Path, help="Extraction parameter metadata JSON, captured with the run")
    parser.add_argument("--partition", choices=("historical", "development", "validation", "final_test"), default="historical")
    parser.add_argument("--confirm-final-test", action="store_true", help="Confirm code/parameters are frozen before opening final references")
    args = parser.parse_args()
    parameters = json.loads(args.parameters_json.read_text(encoding="utf-8")) if args.parameters_json else None
    report = evaluate_run(args.root, args.predictions, args.output, checkpoint=args.checkpoint,
                          ocr_cache_version=args.ocr_cache_version, parameter_set=parameters,
                          partition=args.partition, confirm_final_test=args.confirm_final_test)
    print(json.dumps(report["aggregate"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
