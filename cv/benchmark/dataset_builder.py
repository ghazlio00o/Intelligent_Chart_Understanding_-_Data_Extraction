"""Build immutable manifests and normalized references from local ChartQA files.

Default behavior writes development/validation ground truth and a sealed final-test
manifest without copying final-test tables into the artifact. CV4-exposed examples
are excluded from all three sets. Images are SHA-256 deduplicated before assignment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image

try:
    from .ground_truth import read_reference
except ImportError:
    from ground_truth import read_reference


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pixel_digest(path):
    """Hash decoded RGB pixels so metadata/PNG encoding cannot hide duplicates."""
    h = hashlib.sha256()
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        h.update(f"{rgb.width}x{rgb.height}:RGB\0".encode("ascii"))
        h.update(rgb.tobytes())
    return h.hexdigest()


def _used_ids(root):
    used = set()
    folder = root / "results" / "cv4"
    for path in folder.rglob("extraction.json"):
        try:
            used.add(Path(json.loads(path.read_text(encoding="utf-8"))["image"]).stem)
        except (OSError, ValueError, KeyError):
            continue
    for path in folder.rglob("sample_manifest.json"):
        try:
            for row in json.loads(path.read_text(encoding="utf-8")):
                used.add(Path(row.get("image", "")).stem)
        except (OSError, ValueError, TypeError):
            continue
    return used


def _historical_pixel_hashes(root, used_ids):
    hashes = set()
    for split in ("train", "val", "test"):
        image_dir = root / "ChartQA Dataset" / split / "png"
        if not image_dir.is_dir():
            continue
        for chart_id in used_ids:
            image = image_dir / f"{chart_id}.png"
            if image.is_file():
                hashes.add(pixel_digest(image))
    return hashes


def _official_types(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return {Path(row["image"]).stem: row["label"] for row in csv.DictReader(handle)}


def build(root: Path, output: Path):
    root, output = Path(root).resolve(), Path(output).resolve()
    revision_dir = root / "annotations_cv2" / "af8b6f5c08c95085271561c2a3f9d15f2b5a9031"
    labels_path = root / "results" / "cv2" / "official_labels.csv"
    if not labels_path.is_file():
        raise FileNotFoundError(labels_path)
    labels = _official_types(labels_path)
    historically_used = _used_ids(root)
    historically_used_hashes = _historical_pixel_hashes(root, historically_used)
    seen_hashes, entries = {}, []
    duplicates, excluded_used = [], []

    # Test owns any identical pixels first, preventing a duplicate test chart from
    # leaking into development/validation through a different split filename.
    for split in ("test", "val", "train"):
        image_dir = root / "ChartQA Dataset" / split / "png"
        table_dir = root / "ChartQA Dataset" / split / "tables"
        annotation_dir = revision_dir / split
        if not image_dir.is_dir():
            continue
        for image in sorted(image_dir.glob("*.png")):
            chart_id = image.stem
            table = table_dir / f"{chart_id}.csv"
            annotation = annotation_dir / f"{chart_id}.json"
            if chart_id not in labels or not table.is_file() or not annotation.is_file():
                continue
            image_hash = pixel_digest(image)
            if chart_id in historically_used or image_hash in historically_used_hashes:
                excluded_used.append({"chart_id": chart_id, "split": split, "sha256": image_hash,
                                      "reason": "CV4 extraction artifact exists for this id or identical RGB pixels"})
                seen_hashes.setdefault(image_hash, {"chart_id": chart_id, "split": split, "historically_used": True})
                continue
            if image_hash in seen_hashes:
                duplicates.append({"chart_id": chart_id, "split": split, "duplicate_of": seen_hashes[image_hash], "sha256": image_hash})
                continue
            seen_hashes[image_hash] = {"chart_id": chart_id, "split": split}
            partition = {"train": "development", "val": "validation", "test": "final_test"}[split]
            item = {"chart_id": chart_id, "partition": partition, "source_split": split,
                    "image": image.relative_to(root).as_posix(), "image_sha256": image_hash,
                    "table": table.relative_to(root).as_posix(),
                    "annotation": annotation.relative_to(root).as_posix(),
                    "annotation_revision": revision_dir.name, "chart_type": labels[chart_id],
                    "final_test_sealed": partition == "final_test"}
            if partition != "final_test":
                item["reference_rows"] = read_reference(table, chart_id, annotation)
                item["table_sha256"] = digest(table)
            entries.append(item)

    counts = Counter((r["partition"], r["chart_type"]) for r in entries)
    code_files = [root / "cv" / "benchmark" / n for n in ("dataset_builder.py", "ground_truth.py", "metrics.py", "evaluator.py")]
    artifact = {
        "schema_version": 1, "dataset": "ChartQA", "annotation_repository": "ahmed-masry/ChartQA",
        "annotation_revision": revision_dir.name, "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": None, "partition_policy": {
            "development": "Official train split, excluding any chart with a historical CV4 extraction and exact pixel-hash duplicates.",
            "validation": "Official val split, excluding any chart with a historical CV4 extraction and exact pixel-hash duplicates.",
            "final_test": "Official test split, excluding exact pixel-hash duplicates. CV4 historical outputs are excluded by default.",
            "final_test_access": "Only image identity/hash and type metadata are in this manifest; numeric reference rows remain sealed.",
        },
        "known_contamination": [
            "CV2 final classifier was trained on official train and selected on official val; end-to-end benchmark on those partitions is not independent of CV2.",
            "CV2 classification report evaluated official test. CV4 extraction artifacts were excluded, but the frozen CV2 checkpoint has prior test-set evaluation exposure.",
        ],
        "provenance": {"labels_csv": str(labels_path.relative_to(root).as_posix()),
                       "builder_sha256": {p.name: digest(p) for p in code_files if p.is_file()}},
        "partition_counts": {f"{p}:{t}": n for (p, t), n in sorted(counts.items())},
        "historically_used_cv4_records_excluded": excluded_used,
        "duplicate_image_hashes_excluded": duplicates,
        "records": entries,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing manifest: {output}")
    output.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "partitions.json")
    args = parser.parse_args()
    artifact = build(args.root, args.output)
    print(json.dumps({"output": str(args.output), "partition_counts": artifact["partition_counts"],
                      "duplicates_excluded": len(artifact["duplicate_image_hashes_excluded"]),
                      "historically_used_excluded": len(artifact["historically_used_cv4_records_excluded"])}, indent=2))


if __name__ == "__main__":
    main()
