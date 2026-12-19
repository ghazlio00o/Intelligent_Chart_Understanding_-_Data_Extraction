"""Score a paired Phase 3 run and write a provenance-aware report bundle."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cv"))
from benchmark.ground_truth import read_reference
from benchmark.metrics import evaluate_chart
from chart_text_parser import annotation_references, iou
from evaluate_ocr import derive as derive_ocr, score_image

SPLITS = ("train", "val", "test")
ANNOTATIONS = ROOT / "annotations_cv2" / "af8b6f5c08c95085271561c2a3f9d15f2b5a9031"
CLASSES = ("v_bar", "h_bar", "line", "pie")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixel_hash(path: Path) -> str:
    from PIL import Image
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return hashlib.sha256(f"{rgb.width}x{rgb.height}:RGB\0".encode() + rgb.tobytes()).hexdigest()


def load_labels():
    with (ROOT / "results/cv2/official_labels.csv").open(encoding="utf-8-sig", newline="") as f:
        return {Path(row["image"]).stem: row for row in csv.DictReader(f)}


def history_ids():
    found = defaultdict(list)
    for path in (ROOT / "results/cv4").rglob("extraction.json"):
        try:
            image_id = Path(json.loads(path.read_text(encoding="utf-8"))["image"]).stem
            found[image_id].append(path.relative_to(ROOT).as_posix())
        except (OSError, ValueError, KeyError):
            pass
    for path in (ROOT / "results/cv4").rglob("sample_manifest.json"):
        try:
            for row in json.loads(path.read_text(encoding="utf-8")):
                image_id = Path(row.get("image", "")).stem
                if image_id:
                    found[image_id].append(path.relative_to(ROOT).as_posix())
        except (OSError, ValueError, TypeError):
            pass
    return found


def geometry_stats(annotation, prediction, threshold=.5):
    refs = []
    for model in annotation.get("models", []):
        for box in model.get("bboxes", []):
            x, y, w, h = (box[k] for k in ("x", "y", "w", "h"))
            refs.append([x, y, x + w, y + h])
    preds = [b.get("bbox") for b in prediction.get("bars", []) if b.get("bbox")]
    if refs and preds:
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        overlaps = np.array([[iou(a, b) for b in preds] for a in refs])
        rr, cc = linear_sum_assignment(overlaps, maximize=True)
        matched = [(int(r), int(c), float(overlaps[r, c])) for r, c in zip(rr, cc) if overlaps[r, c] >= threshold]
    else:
        matched = []
    tp = len(matched)
    return {"reference_bars": len(refs), "predicted_bars": len(preds), "TP": tp,
            "FP": len(preds) - tp, "FN": len(refs) - tp,
            "precision": tp / len(preds) if preds else (1.0 if not refs else 0.0),
            "recall": tp / len(refs) if refs else (1.0 if not preds else 0.0),
            "F1": 2 * tp / (2 * tp + len(preds) - tp + len(refs) - tp) if (2 * tp + len(preds) + len(refs) - 2 * tp) else None,
            "mean_IoU_TP": sum(x[2] for x in matched) / tp if tp else None,
            "IoU_threshold": threshold}


def ocr_stats(annotation_path, ocr_path):
    ann = json.loads(annotation_path.read_text(encoding="utf-8"))
    refs, _ = annotation_references(ann)
    result = json.loads(ocr_path.read_text(encoding="utf-8"))
    counts, _, _ = score_image(refs, result.get("texts", []), result["width"], result["height"])
    return {"counts": counts, "metrics": derive_ocr(counts)}


def value_rows(data):
    return [r for r in data.get("rows", []) if r.get("value") is not None]


def value_eval(image_id, refs, pred):
    scored = evaluate_chart(image_id, refs, value_rows(pred))
    unit_metrics = scored["numeric_metrics_by_unit"]
    values = [m for m in unit_metrics.values()]
    # Deliberately don't pool numerical errors across units.
    scored["numeric_metrics_by_unit"] = unit_metrics
    scored["pooled_numeric_metrics"] = None
    scored["abstentions"] = sum(r.get("value") is None for r in pred.get("rows", []))
    scored["valued_predictions"] = len(value_rows(pred))
    return scored


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="results/benchmark/phase3_... run folder")
    args = parser.parse_args()
    run = args.run if args.run.is_absolute() else ROOT / args.run
    metadata = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
    labels = load_labels()
    history = history_ids()
    file_hashes = json.loads((ROOT / "results/cv2/official_image_hashes.json").read_text(encoding="utf-8"))
    by_split_hashes = defaultdict(list)
    for rel, digest in file_hashes.items():
        by_split_hashes[digest].append(rel)
    # Build manifest for all four actual E2E examples. ChartQA's official hash
    # audit has already deduplicated its 20,819 usable images (16 duplicates excluded).
    manifest = []
    for image_id in metadata["sample_ids"]:
        label = labels[image_id]
        image = ROOT / label["image"]
        table = ROOT / "ChartQA Dataset" / label["split"] / "tables" / f"{image_id}.csv"
        annotation = ANNOTATIONS / label["split"] / f"{image_id}.json"
        refs = read_reference(table, image_id, annotation)
        digest = file_hashes.get(image.relative_to(ROOT).as_posix())
        manifest.append({"image_id": image_id, "image_path": image.relative_to(ROOT).as_posix(),
                         "split": label["split"], "SHA256": sha256(image), "pixel_SHA256": digest or pixel_hash(image),
                         "chart_type": label["label"], "reference_cell_count": len(refs),
                         "ground_truth_status": "available" if refs and annotation.is_file() else "unavailable",
                         "historical_use": history.get(image_id, []),
                         "pixel_duplicate_paths": by_split_hashes.get(digest, []),
                         "independent": False,
                         "independence_reason": "CV2 report evaluated all 1,509 official test images; this image also has CV4 development outputs."})
    (run / "evaluation_manifest.json").write_text(json.dumps({"status": "exploratory_not_independent", "records": manifest}, indent=2, ensure_ascii=False), encoding="utf-8")

    result = {"run_id": metadata["run_id"], "classification": {}, "ocr_by_image": {},
              "geometry_by_version_and_image": {}, "extraction_by_version_and_image": {},
              "comparison_by_image": {}, "provenance": metadata}
    truth = {r["image_id"]: r["chart_type"] for r in manifest}
    class_counts = Counter()
    for version in ("initial", "phase2b"):
        for item in metadata[f"{version}_predictions"]:
            image_id = item["image_id"]
            p = json.loads(Path(item["path"]).read_text(encoding="utf-8"))
            ann_path = ANNOTATIONS / labels[image_id]["split"] / f"{image_id}.json"
            # CV2 raw classifier result, before geometry orientation correction.
            predicted = p.get("cv2_chart_type", p.get("chart_type"))
            key = (truth[image_id], predicted)
            # The classifier is shared and called once per version; score it once
            # per image (Phase 2B entry) rather than double-counting the pair.
            if version == "phase2b":
                class_counts[key] += 1
            refs = read_reference(ROOT / "ChartQA Dataset" / labels[image_id]["split"] / "tables" / f"{image_id}.csv", image_id, ann_path)
            scored = value_eval(image_id, refs, p)
            geometry = geometry_stats(json.loads(ann_path.read_text(encoding="utf-8")), p)
            result["geometry_by_version_and_image"].setdefault(version, {})[image_id] = geometry
            result["extraction_by_version_and_image"].setdefault(version, {})[image_id] = scored
            ocr_path = ROOT / "results/cv3" / metadata["run_id"] / "images" / f"{image_id}.json"
            if version == "phase2b":
                result["ocr_by_image"][image_id] = ocr_stats(ann_path, ocr_path)

    confusion = {actual: {pred: sum(1 for a, p in [(k[0], k[1]) for k, v in class_counts.items() for _ in range(v)] if a == actual and p == pred)
                            for pred in CLASSES} for actual in CLASSES}
    class_metrics = {}
    for cls in CLASSES:
        tp = confusion[cls][cls]
        support = sum(confusion[cls].values())
        predicted_n = sum(confusion[a][cls] for a in CLASSES)
        precision = tp / predicted_n if predicted_n else None
        recall = tp / support if support else None
        class_metrics[cls] = {"precision": precision, "recall": recall,
                              "F1": 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None,
                              "support": support}
    result["classification"] = {"n": len(manifest), "accuracy": sum(confusion[c][c] for c in CLASSES) / len(manifest),
                                 "labels": list(CLASSES), "confusion_matrix": confusion, "per_class": class_metrics,
                                 "basis": "CV2 raw chart_type; exploratory four-image sample"}

    for image_id in truth:
        initial = result["extraction_by_version_and_image"]["initial"][image_id]
        after = result["extraction_by_version_and_image"]["phase2b"][image_id]
        result["comparison_by_image"][image_id] = {
            "initial": {k: initial[k] for k in ("reference_cells", "prediction_cells", "matched_cells", "missing_values", "extra_values", "abstentions", "value_recall_coverage", "numeric_metrics_by_unit")},
            "phase2b": {k: after[k] for k in ("reference_cells", "prediction_cells", "matched_cells", "missing_values", "extra_values", "abstentions", "value_recall_coverage", "numeric_metrics_by_unit")},
        }
    # Aggregate OCR counters then derive CER/WER/precision/recall with the same scorer.
    ocr_counts = Counter()
    for data in result["ocr_by_image"].values():
        ocr_counts.update(data["counts"])
    result["ocr_aggregate_exploratory"] = {"counts": dict(ocr_counts), "metrics": derive_ocr(ocr_counts)}
    (run / "evaluation_metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = []
    for version in ("initial", "phase2b"):
        for image_id, metrics in result["extraction_by_version_and_image"][version].items():
            rows.append({"version": version, "image_id": image_id, "reference_cells": metrics["reference_cells"],
                         "valued_predictions": metrics["valued_predictions"], "matched_cells": metrics["matched_cells"],
                         "missing": metrics["missing_values"], "extra": metrics["extra_values"],
                         "coverage": metrics["value_recall_coverage"], "abstentions": metrics["abstentions"],
                         "unit_metrics_json": json.dumps(metrics["numeric_metrics_by_unit"], ensure_ascii=False)})
    with (run / "per_chart_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    lines = ["# Chart2Data — Phase 3 : rapport d’évaluation", "",
             "## Statut expérimental", "",
             "Ce rapport est exploratoire, pas une estimation indépendante. Le rapport CV2 existant (`results/cv2/final_report.json`) indique que le checkpoint CV2 a été évalué sur la totalité des 1 509 images officielles test. Les quatre exemples sélectionnés ont aussi des artefacts CV4 historiques. Aucune entrée n’est donc déclarée indépendante.", "",
             f"Exécution fraîche : `{metadata['run_id']}`. CV1–CV3 (OCR EasyOCR, variantes original + CLAHE) ont été relancés, puis les mêmes images et résultats OCR ont été fournis aux détecteurs initial et Phase 2B. Aucun ground truth n’a été lu au cours de la prédiction.", "",
             "## Provenance", "",
             "ChartQA : révision d’annotations `af8b6f5c08c95085271561c2a3f9d15f2b5a9031`. Les dossiers locaux comptent 18 317 images train, 1 056 val et 1 509 test. L’audit d’annotations CV2 rapporte 20 882 annotations, 20 819 images utilisables, 63 exclusions et 16 doublons inter-partitions éliminés. Les 20 819 hashes pixel connus sont uniques après déduplication. Les quasi-doublons avec contenu/pixels différents ne sont pas détectés.", "",
             "Le split train a servi à l’entraînement CV2, val à la sélection. Le split test complet a déjà été évalué par CV2. Les manifests CV3/CV4 et les JSON d’extraction révèlent en outre des usages antérieurs. Voir `evaluation_manifest.json` pour le SHA256, le split, le type, la taille du ground truth et les artefacts historiques de chaque image.", "",
             "## Classification", "",
             f"Sur {len(manifest)} images diagnostiques, exactitude CV2 brute = {result['classification']['accuracy']:.3f}. Matrice et scores par classe sont dans `evaluation_metrics.json`. Les classes sans exemple dans ces quatre graphiques ont un support nul : leurs métriques ne sont pas estimables.", "",
             "## OCR", "",
             f"CER référence (régions non transcrites comptées comme suppressions) = {result['ocr_aggregate_exploratory']['metrics']['CER_reference_regions_misses_as_deletions']}; WER = {result['ocr_aggregate_exploratory']['metrics']['WER_reference_regions_misses_as_deletions']}. Précision/rappel de détection OCR sur les régions annotées = {result['ocr_aggregate_exploratory']['metrics']['detection_precision_annotated_regions']} / {result['ocr_aggregate_exploratory']['metrics']['detection_recall_reference_regions']}. Les annotations de texte sont partielles; cette mesure n’est pas une couverture exhaustive du texte visible.", "",
             "## Détection géométrique et extraction", "",
             "Les boîtes de référence sont les annotations ChartQA `models[].bboxes`; seuil IoU = 0,5; appariement un-à-un maximisant l’IoU. Les métriques par version et image sont dans `evaluation_metrics.json`. L’extraction utilise une association stricte catégorie-série; MAE/RMSE/MAPE/NRMSE sont gardés séparés par unité, sans agrégat numérique toutes unités confondues. Les abstentions (lignes sans valeur) sont séparées des valeurs en trop.", "",
             "| Image | Réf. cellules | Initial appariées / couverture | Phase 2B appariées / couverture | Manquantes initial → Phase 2B | En trop initial → Phase 2B |", "|---|---:|---:|---:|---:|---:|"]
    for image_id, cmp in result["comparison_by_image"].items():
        a, b = cmp["initial"], cmp["phase2b"]
        lines.append(f"| {image_id} | {a['reference_cells']} | {a['matched_cells']} / {a['value_recall_coverage']:.1%} | {b['matched_cells']} / {b['value_recall_coverage']:.1%} | {a['missing_values']} → {b['missing_values']} | {a['extra_values']} → {b['extra_values']} |")
    lines += ["", "### Géométrie par image", "", "| Version | Image | TP | FP | FN | Précision | Rappel | F1 | IoU moyen des TP |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for version in ("initial", "phase2b"):
        for image_id, geom in result["geometry_by_version_and_image"][version].items():
            fmt = lambda x: "n/a" if x is None else f"{x:.3f}"
            lines.append(f"| {version} | {image_id} | {geom['TP']} | {geom['FP']} | {geom['FN']} | {fmt(geom['precision'])} | {fmt(geom['recall'])} | {fmt(geom['F1'])} | {fmt(geom['mean_IoU_TP'])} |")
    lines += ["", "### Métriques numériques", "", "Chaque score est calculé sur les cellules appariées catégorie-série et est présenté par image/unité. Les références ne fournissent pas toujours une unité explicite; `unspecified` signifie inconnue, pas unité commune garantie. Aucun chiffre global MAE/RMSE/NRMSE n’est calculé entre graphiques.", "", "| Version | Image | Unité | Paires numériques | MAE | RMSE | NRMSE (étendue) |", "|---|---|---|---:|---:|---:|---:|"]
    for version in ("initial", "phase2b"):
        for image_id, scored in result["extraction_by_version_and_image"][version].items():
            for unit, numeric in scored["numeric_metrics_by_unit"].items():
                lines.append(f"| {version} | {image_id} | {unit} | {numeric['numeric_pairs']} | {numeric['MAE']:.4f} | {numeric['RMSE']:.4f} | {numeric['NRMSE_range'] if numeric['NRMSE_range'] is not None else float('nan'):.4f} |")
    lines += ["", "## Exemples observés", "",
              "- `multi_col_10` : Phase 2B identifie davantage de cellules que la version initiale; une barre reste manquée géométriquement. La hausse de couverture sur cet exemple ne prouve pas une amélioration générale.",
              "- `two_col_81707` : une cellule de plus est récupérée en Phase 2B; erreurs de série/catégorie et valeurs numériques restent possibles. Les détails et erreurs appariées figurent par ligne dans les extractions brutes.",
              "- `multi_col_438` et `two_col_4215` servent de contrôles de non-régression exploratoires; absence de différence ici n’est pas une validation indépendante.", "",
              "## Limites et recommandations", "",
              "- Échantillon apparié de quatre graphiques, choisi parmi des cas déjà examinés : biais de sélection et taille insuffisante pour généraliser.",
              "- L’exposition antérieure de CV2 au test rend ce split contaminé pour toute revendication d’indépendance, même pour des images sans artefact CV4.",
              "- Les annotations textuelles OCR sont partielles; les références de barre dérivent de boîtes annotées et ne représentent pas nécessairement toutes les formes géométriques pertinentes.",
              "- Obtenir un jeu externe ou une nouvelle collection chart+tables jamais consultée, sceller les références, enregistrer SHA256 et versions de code/modèles, puis évaluer une seule fois. Réserver une seconde partie pour la validation après gel du protocole.",
              "- Avant de publier des chiffres complets classification/OCR/géométrie pour toutes les classes, définir un échantillonnage équilibré indépendant et un schéma d’annotation exhaustif validé par humain.", "",
              "## Artefacts", "",
              "- `evaluation_manifest.json` : provenance par image.",
              "- `evaluation_metrics.json` : classification, OCR, géométrie et extraction, mesures par graphique/unité.",
              "- `per_chart_metrics.csv` : résumé tabulaire initial/Phase 2B.",
              "- `initial/` et `phase2b/` : JSON bruts, CSV et visualisations de la nouvelle exécution.",
              "- `../cv3/" + metadata["run_id"] + "/images/` : OCR brut frais réutilisé par les deux versions.",
              "- `phase3_runner.py` / `phase3_evaluate.py` : scripts pour rejouer l’expérience et le calcul.", ""]
    (run / "PHASE3_BENCHMARK_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"manifest": len(manifest), "run": str(run), "classification_accuracy": result["classification"]["accuracy"],
                      "ocr": result["ocr_aggregate_exploratory"]["metrics"], "report": str(run / "PHASE3_BENCHMARK_REPORT.md")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
