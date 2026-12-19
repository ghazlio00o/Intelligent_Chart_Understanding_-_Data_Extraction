"""Paired end-to-end diagnostic run for initial and Phase 2B CV4.

This runner deliberately labels the selected ChartQA examples exploratory. It
does not read reference tables during prediction and never tunes parameters.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IDS = ("multi_col_10", "multi_col_438", "two_col_81707", "two_col_4215")
INITIAL_BAR_REF = "0ba3618227f2076183de86bfac771c021352a3b3"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    sys.path.insert(0, str(ROOT / "cv"))
    import torch
    from ocr_extraction import OCRExtractor, create_reader, save_result

    run_id = datetime.now(timezone.utc).strftime("phase3_%Y%m%dT%H%M%SZ")
    image_dir = ROOT / "ChartQA Dataset" / "test" / "png"
    cv3_dir = ROOT / "results" / "cv3" / run_id / "images"
    cv3_dir.mkdir(parents=True, exist_ok=False)
    image_paths = [image_dir / f"{image_id}.png" for image_id in IDS]
    for path in image_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    # Fresh CV1-CV3 pass. Model loading is local-only; no download flag is used.
    ocr = OCRExtractor(reader=create_reader(download=False))
    for path in image_paths:
        result, original = ocr.extract(path, variants=("original", "clahe"))
        save_result(result, original, cv3_dir)
        if result["errors"]:
            raise RuntimeError(f"OCR failed for {path.name}: {result['errors']}")

    import bar_extractor as phase2b_bar
    source = subprocess.check_output(
        ["git", "show", f"{INITIAL_BAR_REF}:cv/bar_extractor.py"], cwd=ROOT, text=True
    )
    initial_bar = types.ModuleType("bar_extractor")
    initial_bar.__file__ = "git:HEAD:cv/bar_extractor.py"
    exec(compile(source, initial_bar.__file__, "exec"), initial_bar.__dict__)

    # Initial CV4 uses the committed pre-Phase-2B detector; all other components,
    # model checkpoint, source images, and freshly generated CV3 OCR are identical.
    sys.modules["bar_extractor"] = initial_bar
    import chart_data_extractor as extractor_module
    extractor_module = importlib.reload(extractor_module)
    initial_extractor = extractor_module.ChartDataExtractor(horizontal=True)
    initial_root = ROOT / "results" / "benchmark" / run_id / "initial"
    initial_root.mkdir(parents=True, exist_ok=False)
    initial_meta = []
    for path in image_paths:
        result, rgb = initial_extractor.extract(path)
        folder = extractor_module.save_extraction(result, rgb, initial_root)
        initial_meta.append({"image_id": path.stem, "path": str(folder / "extraction.json")})

    # Reload CV4 against the current Phase 2B detector without changing it.
    sys.modules["bar_extractor"] = phase2b_bar
    extractor_module = importlib.reload(extractor_module)
    phase2b_extractor = extractor_module.ChartDataExtractor(horizontal=True)
    phase2b_root = ROOT / "results" / "benchmark" / run_id / "phase2b"
    phase2b_root.mkdir(parents=True, exist_ok=False)
    phase2b_meta = []
    for path in image_paths:
        result, rgb = phase2b_extractor.extract(path)
        folder = extractor_module.save_extraction(result, rgb, phase2b_root)
        phase2b_meta.append({"image_id": path.stem, "path": str(folder / "extraction.json")})

    meta = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "initial_bar_extractor": f"git {INITIAL_BAR_REF}:cv/bar_extractor.py",
        "initial_bar_ref": INITIAL_BAR_REF,
        "phase2b_bar_extractor_sha256": sha256(ROOT / "cv" / "bar_extractor.py"),
        "checkpoint_sha256": sha256(ROOT / "models_cv2" / "resnet18_20261117_010609_069660.pt"),
        "sample_ids": list(IDS),
        "split": "test",
        "evaluation_status": "exploratory; ChartQA test was previously evaluated by CV2 and used during CV4 development",
        "reference_data_used_for_prediction": False,
        "ocr_fresh_run": str(cv3_dir),
        "ocr_variants": ["original", "clahe"],
        "initial_predictions": initial_meta,
        "phase2b_predictions": phase2b_meta,
    }
    out = ROOT / "results" / "benchmark" / run_id
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"run": str(out), "cv3": str(cv3_dir), "images": len(IDS),
                      "initial": initial_meta, "phase2b": phase2b_meta}, indent=2))


if __name__ == "__main__":
    main()
