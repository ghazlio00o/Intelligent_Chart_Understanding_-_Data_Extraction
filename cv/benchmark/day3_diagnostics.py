"""Read-only Day 3 diagnostic of the frozen P2.3 predictions and reference evidence."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import subprocess

from cv.contracts.cv4_adapter import read_cv4
from cv.benchmark.evaluator import sha256
from cv.bar_extractor import axis_candidates

BASE = Path("results/benchmark/p23_baseline_20261209T173624905Z")
V2 = Path("results/benchmark/p23_matcher_v2_20261209T175831223Z")
ANN = Path("annotations_cv2/af8b6f5c08c95085271561c2a3f9d15f2b5a9031/val")
# Manual observations from the original PNGs. Tick labels below are transcriptions,
# not data supplied to the extractor or to the matcher.
CAL = {
    "12442699004228": ("0 t, 200 000 t, …, 1 million t, 1.4 million t", False, "linear",
                      "Graduations suffixées t et million t. Une partie du texte sort de la grammaire numérique CV4."),
    "multi_col_60779": ("0 %, 10 %, …, 60 %", True, "linear",
                       "L’OCR ciblé retourne 035, 1075, 2036, 3070, 4075, 5036, 603 pour l’axe."),
    "multi_col_80501": ("0 %, 20 %, …, 120 %", True, "linear",
                       "Barres groupées, axe lisible. Revoir les boîtes et les trois graduations minimales."),
    "two_col_43717": ("0 %, 10 %, …, 100 %", True, "linear",
                      "Pourcentages visibles sur les graduations et les étiquettes des barres."),
    "two_col_82485": ("0, 500, 1 000, …, 3 500", False, "linear",
                      "Nombre d’établissements, petits libellés et petits rectangles."),
    "multi_col_100631": ("0 %, 20 %, …, 80 %", True, "linear",
                        "Graduations en pourcentage, séries groupées."),
    "multi_col_20199": ("0, 500, 1 000, …, 2 500", False, "linear",
                        "Titre d’axe dollars américains par kilogramme. Tokens ciblés fragmentés comme 2 00o."),
    "multi_col_80630": ("0 %, 5 %, …, 30 %", True, "linear",
                        "Le titre d’axe mentionne aussi le pourcentage."),
    "two_col_100411": ("0, 20 000, …, 100 000", False, "linear",
                       "Nombre de ménages, séparateurs de milliers visibles."),
    "two_col_103571": ("0 %, 0.25 %, …, 1.5 %", True, "linear",
                       "Pas fractionnaire explicite en points de pourcentage. Cinq lignes partagent la clé group."),
    "two_col_24400": ("0, 2 000, …, 12 000", False, "linear",
                      "Titre d’axe en millions de dollars américains. Jetons 10 00o et 8 00o dans l’OCR ciblé."),
    "two_col_2975": ("0 %, 0.5 %, …, 4 %", True, "linear",
                     "Axe linéaire en pourcentage malgré le refus pour graduations incompatibles."),
    "two_col_40436": ("0, 50 000, …, 250 000", False, "linear",
                      "Ajustement stocké aux jetons 8, 5 et 1 près du titre d’axe. Les dix extrémités sont hors plage validée."),
    "two_col_42056": ("0 %, 20 %, …, 100 %", True, "linear",
                      "L’OCR ciblé retourne notamment 8025, 6075, 4025 et 2025. Deux lignes partagent la clé 8."),
    "two_col_42286": ("0 %, 2.5 %, …, 17.5 %", True, "linear",
                      "La contrainte du consensus échoue malgré une progression visuelle régulière."),
}
STACK = {
    "5249": ("diverging", "Deux réponses partent de côtés opposés d’un trait central commun."),
    "7705": ("diverging", "Deux réponses à gauche et à droite d’une ligne centrale. Les segments se touchent au centre."),
    "multi_col_60132": ("stacked", "Trois segments contigus par catégorie sur l’axe horizontal des parts."),
    "multi_col_101221": ("stacked", "Cinq segments de part de marché empilés jusqu’à 100 %."),
    "multi_col_20034": ("stacked", "Trois secteurs colorés additionnés dans chaque colonne annuelle."),
    "multi_col_20446": ("stacked", "Cinq réponses de sondage empilées par âge."),
    "multi_col_60050": ("stacked", "Segments importé et domestique dans la même colonne annuelle."),
}
UNIT_PATTERNS = {
    "percent": r"%|\bpercent(?:age)?\b", "percentage_point": r"\bpercentage points?\b|\bpp\b",
    "proportion": r"\bproportion\b", "EUR": r"€|\bEUR\b|\beuros?\b",
    "USD": r"\bUSD\b|\bU\.?\s*S\.?\s+dollars?\b",
    "CAD": r"\bCAD\b|\bCanadian dollars?\b", "AUD": r"\bAUD\b|\bAustralian dollars?\b",
    "GBP": r"\bGBP\b|\bBritish pounds?\b", "count": r"\bnumber of\b",
    "tonne_CO2e": r"\btonnes? of carbon dioxide equivalents?\b|CO₂e|CO2e",
}
SCALE = re.compile(r"\b(thousand|million|billion)s?\b", re.I)
FACTORS = {"thousand": 1000, "million": 1000000, "billion": 1000000000}


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_csv(path, data):
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def evidence(source, text, bbox=None):
    if not isinstance(text, str) or not text.strip():
        return None
    tokens = {unit for unit, pattern in UNIT_PATTERNS.items() if re.search(pattern, text, re.I)}
    if "percentage_point" in tokens:
        tokens.discard("percent")
    if "$" in text and not tokens.intersection({"USD", "CAD", "AUD"}):
        tokens.add("unqualified_dollar")
    if "£" in text and "GBP" not in tokens:
        tokens.add("unqualified_pound")
    # Denominators describe a rate, not a multiplier of the exported value.
    numerator = re.split(r"\bper\b", text, maxsplit=1, flags=re.I)[0]
    factors = sorted({FACTORS[match.casefold()] for match in SCALE.findall(numerator)})
    return {"source": source, "text": text, "bbox": bbox, "unit_tokens": sorted(tokens),
            "explicit_multipliers": factors, "rate_context": bool(re.search(r"\bper\b", text, re.I))}


def indicators(proofs):
    applicable = [e for e in proofs if e and not e["rate_context"]]
    units = {unit for e in applicable for unit in e["unit_tokens"] if not unit.startswith("unqualified_")}
    factors = {value for e in applicable for value in e["explicit_multipliers"]}
    return units, factors


def axis_evidence(p, ocr, ann):
    general = ann.get("general_figure_info", {})
    title = general.get("title", {})
    title_text = title.get("text") if isinstance(title, dict) else title
    title_proof = evidence("annotation.chart_title", title_text)
    labels, ann_ticks = [], []
    for name in ("x_axis", "y_axis"):
        axis = general.get(name, {})
        label = axis.get("label", {})
        label_text = label.get("text") if isinstance(label, dict) else label
        label_box = label.get("bbox") if isinstance(label, dict) else None
        proof = evidence("annotation." + name + ".title", label_text, label_box)
        if proof:
            labels.append(proof)
        ticks = axis.get("major_labels", {})
        for index, value in enumerate(ticks.get("values") or []):
            boxes = ticks.get("bboxes") or []
            proof = evidence("annotation." + name + ".tick", str(value), boxes[index] if index < len(boxes) else None)
            if proof:
                ann_ticks.append(proof)
    calibration = p.get("calibration") or {}
    accepted = [evidence("prediction.calibration.tick", t["text"], t["bbox"]) for t in calibration.get("ticks", [])]
    # Keep OCR evidence only as observed. Geometry/role selection is for audit
    # and never feeds the normalizer or the matcher.
    bars = p.get("bars", [])
    anchored = []
    if bars:
        left = min(bar["bbox"][0] for bar in bars)
        bottom = max(bar["bbox"][3] for bar in bars)
        for item in ocr["texts"]:
            box = item["bbox"]
            axis_side = box[2] < left if p["chart_type"] == "v_bar" else box[1] > bottom
            role = item.get("role")
            proof = evidence("prediction.ocr.axis_side", item["text"], box)
            if axis_side and proof and (proof["unit_tokens"] or proof["explicit_multipliers"] or proof["rate_context"]):
                proof.update(role=role, confidence=item.get("confidence"))
                anchored.append(proof)
    other = []
    for item in ocr["texts"]:
        proof = evidence("prediction.ocr.text", item["text"], item["bbox"])
        if proof and (proof["unit_tokens"] or proof["explicit_multipliers"] or proof["rate_context"]):
            proof.update(role=item.get("role"), confidence=item.get("confidence"))
            other.append(proof)
    legend = []
    items = general.get("legend", {}).get("items") or []
    for item in items:
        label = item.get("label") or {}
        proof = evidence("annotation.legend", label.get("text"), label.get("bbox"))
        if proof and (proof["unit_tokens"] or proof["explicit_multipliers"]):
            legend.append(proof)
    return accepted, anchored, other, labels, ann_ticks, title_proof, legend


def input_hashes(manifest, metrics):
    paths = {BASE / "predictions" / chart / name: digest
             for chart, files in metrics["prediction_file_sha256"].items() for name, digest in files.items()}
    for row in manifest["records"]:
        for kind in ("image", "reference"):
            paths[Path(row[kind + "_path"])] = row[kind + "_sha256"]
    v2 = read(V2 / "run_manifest.json")
    paths.update({Path(path): digest for path, digest in v2["code_sha256"].items()})
    for name in ("run_manifest.json", "metrics.json", "matching_details.csv", "failure_analysis.csv"):
        path = V2 / name
        paths[path] = sha256(path)
    return paths


def verify(paths):
    for path, expected in paths.items():
        if sha256(path) != expected:
            raise ValueError(f"Source integrity failure: {path.as_posix()}")


def audit_unit(detail, bundle, context):
    prediction = json.loads(detail["prediction_rows"])[0]
    ref = json.loads(detail["reference_rows"])[0]
    pu, ru = detail["prediction_unit"], detail["reference_unit"]
    if not pu or not ru:
        primary = "unknown_both" if not pu and not ru else "unknown_prediction_only" if not pu else "unknown_reference_only"
    else:
        primary = "explicit_compatible" if pu == ru else "explicit_incompatible"
    ticks, axis_ocr, all_ocr, titles, ann_ticks, title, legend = context
    ref_cell = evidence("reference.csv.cell", ref["raw_value"])
    ref_header = evidence("reference.csv.series_header", ref["series"])
    # Filter the other axis's categorical ticks out of unit-resolution evidence.
    numeric_ticks = [item for item in ann_ticks if re.match(r"^\s*[+-]?\d", item["text"]) and item["unit_tokens"]]
    pred_units, pred_scales = indicators(ticks + axis_ocr)
    reference_units, reference_scales = indicators([ref_cell, ref_header] + titles + numeric_ticks)
    contextual_units = pred_units | reference_units
    # Evidence disagreement is reviewed separately from historical unit fields.
    # Plain counts are semantic evidence, so do not call them a hard conflict.
    contextual_units.discard("count")
    conflict = len(contextual_units) > 1 or len(pred_scales | reference_scales) > 1
    pred_lost = not pu and bool(pred_units)
    ref_lost = not ru and bool(reference_units)
    diagnostic = ("possible_evidence_conflict" if conflict else "explicit_context_not_propagated"
                  if pred_lost or ref_lost else "no_confirmed_transport_loss")
    return {
        "chart_id": detail["chart_id"], "orientation": detail["orientation"],
        "category": detail["category"], "series": detail["series"],
        "prediction_index": json.loads(detail["prediction_indices"])[0],
        "reference_index": json.loads(detail["reference_indices"])[0],
        "prediction_raw_export_value": prediction["value"], "reference_raw_csv_value": ref["raw_value"],
        "prediction_unit_v2": pu, "reference_unit_v2": ru, "primary": primary,
        "diagnostic_exclusive": diagnostic, "prediction_unpropagated_explicit_context": pred_lost,
        "reference_unpropagated_explicit_context": ref_lost, "possible_evidence_conflict": conflict,
        "prediction_observed_unit_tokens": compact(sorted(pred_units)),
        "reference_observed_unit_tokens": compact(sorted(reference_units)),
        "prediction_multiplier_candidates": compact(sorted(pred_scales)),
        "reference_multiplier_candidates": compact(sorted(reference_scales)),
        "prediction_accepted_ticks": compact(ticks),
        "prediction_ocr_axis_side": compact(axis_ocr), "prediction_textual_evidence": compact(all_ocr),
        "reference_csv_cell_and_header": compact([ref_cell, ref_header]),
        "annotation_axis_titles": compact(titles), "annotation_chart_title": compact(title),
        "annotation_major_ticks": compact(ann_ticks), "annotation_legend_evidence": compact(legend),
        "annotation_source": (ANN / (detail["chart_id"] + ".json")).as_posix(),
        "image": bundle["record"]["image_path"], "prediction_file": bundle["path"].as_posix(),
    }


def box_pairs(bars, orientation):
    from itertools import combinations
    dimension = 0 if orientation == "v_bar" else 1
    value_axis = 1 - dimension
    found = []
    for a, b in combinations([bar["bbox"] for bar in bars], 2):
        overlap = max(0, min(a[dimension + 2], b[dimension + 2]) - max(a[dimension], b[dimension]))
        fraction = overlap / max(1, min(a[dimension + 2] - a[dimension], b[dimension + 2] - b[dimension]))
        gap = min(abs(a[value_axis + 2] - b[value_axis]), abs(b[value_axis + 2] - a[value_axis]))
        if fraction > .8 and gap <= 3:
            found.append({"boxes": [a, b], "category_overlap_fraction": fraction, "end_gap_px": gap})
    return found


def ambiguity_rows(detail, bundle):
    p, ocr = bundle["prediction"], bundle["ocr"]
    source_labels = {str(t["text"]).casefold().strip() for t in ocr["texts"] + p.get("refined_ocr", [])}
    prediction_rows = json.loads(detail["prediction_rows"])
    indices = json.loads(detail["prediction_indices"])
    result = []
    for index, row in zip(indices, prediction_rows):
        raw_cat, raw_series = row.get("category"), row.get("series")
        if detail["status"] == "ambiguous_duplicate_key":
            cause = "duplicate_extraction_composite"
            review = "Clé dupliquée confirmée. Examiner les boîtes et l’association spatiale; collision OCR ou barres distinctes à départager."
        else:
            missing_category, missing_series = not detail["category"], not detail["series"]
            cause = ("missing_category_and_series" if missing_category and missing_series
                     else "missing_category" if missing_category else "missing_series")
            review = ("Libellé absent confirmé. Une absence dans la ligne peut venir de l’OCR, de la légende "
                      "ou de l’association géométrique. Pas de correction automatique.")
        result.append({
            "chart_id": detail["chart_id"], "orientation": detail["orientation"], "prediction_index": index,
            "event": detail["status"], "classification": cause, "category": raw_cat, "series": raw_series,
            "series_id": row.get("series_id"), "value": row.get("value"), "cv4_row_error": row.get("error"),
            "bar_bbox": compact(row.get("bar_bbox")), "category_text_exact_in_saved_ocr":
                str(raw_cat).casefold().strip() in source_labels if raw_cat else None,
            "series_text_exact_in_saved_ocr": str(raw_series).casefold().strip() in source_labels if raw_series else None,
            "named_series_in_export": compact(p.get("series", {})), "ocr_text_count": len(ocr["texts"]),
            "legend_warnings": compact([w for w in p["uncertainties"] if "série" in w]),
            "duplicate_group_indices": compact(indices) if cause == "duplicate_extraction_composite" else None,
            "evidence_status": "export_confirmed_root_cause_unverified", "review": review,
            "image": bundle["record"]["image_path"], "prediction_file": bundle["path"].as_posix(),
            "ocr_file": bundle["ocr_path"].as_posix(),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    manifest = read(BASE / "run_manifest.json")
    historical = read(BASE / "metrics.json")
    paths = input_hashes(manifest, historical)
    index = Path(subprocess.check_output(["git", "--no-optional-locks", "rev-parse", "--git-path", "index"],
                                         text=True).strip())
    index_before = sha256(index)
    verify(paths)
    detail_rows = rows(V2 / "matching_details.csv")
    evidence_rows = rows(V2 / "failure_analysis.csv")
    families = defaultdict(set)
    for row in evidence_rows:
        families[row["family"]].add(row["chart_id"])
    if set(CAL) != families["Refus de calibration sans valeur"] or set(STACK) != families["Garde-fou empilements"]:
        raise ValueError("Visual review scope differs from V2 traces")
    bundles, contexts = {}, {}
    for record in manifest["records"]:
        chart = record["image_id"]
        path = BASE / "predictions" / chart / "extraction.json"
        ocr_path = path.with_name("ocr_raw.json")
        prediction, ocr = read(path), read(ocr_path)
        ann = read(ANN / (chart + ".json"))
        adapted = read_cv4(path)
        if [c["value"]["value"] for c in adapted["cells"]] != [r["value"] for r in prediction["rows"]]:
            raise ValueError("Legacy numeric values changed in contract adapter")
        bundles[chart] = dict(record=record, prediction=prediction, ocr=ocr, path=path, ocr_path=ocr_path)
        contexts[chart] = axis_evidence(prediction, ocr, ann)
    units, ambiguities = [], []
    for detail in detail_rows:
        chart = detail["chart_id"]
        if detail["status"] == "matched" and detail["prediction_value"] != "":
            units.append(audit_unit(detail, bundles[chart], contexts[chart]))
        if detail["status"].startswith("ambiguous"):
            ambiguities.extend(ambiguity_rows(detail, bundles[chart]))
    calibration, stacked, regression = [], [], []
    for chart, (visual_ticks, percent, scale, visual_evidence) in CAL.items():
        bundle = bundles[chart]
        p, ocr = bundle["prediction"], bundle["ocr"]
        bars, original = p["bars"], p.get("ocr_texts", [])
        ticks = axis_candidates(original, bars, p["chart_type"]) if bars else []
        refined = p.get("refined_ocr", [])
        calib = p.get("calibration")
        errors = [e for e in p["errors"] if e]
        row_errors = Counter(row.get("error") for row in p["rows"] if row.get("error"))
        glyph = any("Symboles %" in error for error in errors)
        status = "justified_on_saved_ocr_image_linear" if not calib else "undetermined_calibration_accepted_endpoints_rejected"
        calibration.append({
            "chart_id": chart, "orientation": p["chart_type"],
            "image": bundle["record"]["image_path"], "visual_axis": scale,
            "visual_axis_extent": "includes_visible_zero", "visual_percent_glyph": percent,
            "visual_ticks": visual_ticks, "visual_evidence": visual_evidence,
            "glyph_guard": glyph, "assessment": status,
            "pipeline_message": " | ".join(errors), "row_errors": compact(row_errors),
            "retained_calibration": compact(calib), "full_image_candidates_reconstructed": compact(ticks),
            "targeted_ocr_unsegmented": compact(refined), "ocr_raw_text_count": len(ocr["texts"]),
            "source_paths": compact([bundle["path"].as_posix(), bundle["ocr_path"].as_posix()]),
            "trace_limit": "Rejected calibration exact inlier set and glyph correlations not serialized." if not calib else "Calibration and validated ticks serialized.",
        })
        regression.append({"chart_id": chart, "family": "percent_glyph" if glyph else "calibration",
                           "image": bundle["record"]["image_path"], "expected_observation": visual_evidence,
                           "next_assertion": "Preserve abstention on corrupt OCR and recover the visible linear scale with reliable tick evidence."})
    for chart, (kind, visual) in STACK.items():
        bundle = bundles[chart]
        p = bundle["prediction"]
        hits = box_pairs(p["bars"], p["chart_type"])
        stacked.append({
            "chart_id": chart, "orientation": p["chart_type"], "image": bundle["record"]["image_path"],
            "visual_class": kind, "visual_evidence": visual, "saved_guard_message": " | ".join(p["errors"]),
            "saved_grouped_bar_count": len(p["bars"]), "qualifying_pairs_in_saved_subset": len(hits),
            "examples": compact(hits[:2]), "prediction_file": bundle["path"].as_posix(),
            "assessment": "true_stack_confirmed" if kind == "stacked" else "potential_guard_false_positive_for_diverging_layout",
            "trace_limit": "Guard scans all candidate rectangles; only the selected group was serialized.",
        })
        regression.append({"chart_id": chart, "family": kind, "image": bundle["record"]["image_path"],
                           "expected_observation": visual,
                           "next_assertion": "Preserve rejection of true stacks; distinguish opposite signs around a common baseline."})
    by_chart = defaultdict(list)
    for row in ambiguities:
        by_chart[row["chart_id"]].append(row)
    for chart, group in sorted(by_chart.items()):
        regression.append({"chart_id": chart, "family": "label_or_duplicate", "image": group[0]["image"],
                           "rows": [row["prediction_index"] for row in group],
                           "observations": dict(Counter(row["classification"] for row in group)),
                           "next_assertion": "Keep unresolved keys ambiguous until geometry and OCR support a unique association."})
    if (len(units), len(calibration), len(stacked), len(ambiguities)) != (117, 15, 7, 61):
        raise ValueError("Unexpected diagnostic scope")
    verify(paths)
    if sha256(index) != index_before:
        raise ValueError("Git index changed")
    output.mkdir(parents=True, exist_ok=False)
    for file, content in (("unit_audit.csv", units), ("calibration_diagnostic.csv", calibration),
                          ("stacked_bar_diagnostic.csv", stacked), ("ambiguity_diagnostic.csv", ambiguities)):
        write_csv(output / file, content)
    summary = {
        "scope": "read_only_diagnostic_not_rescoring",
        "pairs": len(units), "primary": dict(Counter(row["primary"] for row in units)),
        "orientation": {kind: dict(Counter(row["primary"] for row in units if row["orientation"] == kind))
                        for kind in ("v_bar", "h_bar")},
        "diagnostic_exclusive": dict(Counter(row["diagnostic_exclusive"] for row in units)),
        "unpropagated_explicit_context_prediction": sum(row["prediction_unpropagated_explicit_context"] for row in units),
        "unpropagated_explicit_context_reference": sum(row["reference_unpropagated_explicit_context"] for row in units),
        "ambiguous_rows": dict(Counter(row["classification"] for row in ambiguities)),
        "annotated_sources_sha256": {chart: sha256(ANN / (chart + ".json")) for chart in bundles},
        "historical_exports_verified": sum(path.is_relative_to(BASE / "predictions") for path in paths),
        "legacy_exports_adapted_and_values_verified": len(bundles), "git_index_sha256": index_before,
        "source_policy": "Annotation and CSV evidence used solely for audit. Axis-side OCR includes candidate noise. Evidence flags do not alter recorded units or values.",
    }
    for file, content in (("unit_summary.json", summary), ("regression_cases.json", regression)):
        with (output / file).open("x", encoding="utf-8") as handle:
            json.dump(content, handle, ensure_ascii=False, indent=2)
    print(output.as_posix())
    print(json.dumps({k: v for k, v in summary.items() if k != "annotated_sources_sha256"}, indent=2))


if __name__ == "__main__":
    main()
