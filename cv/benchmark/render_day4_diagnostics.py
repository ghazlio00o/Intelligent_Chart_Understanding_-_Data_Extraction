"""Visual evidence from frozen Day 4 traces, with no model execution."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from .run_day4_ablation import DAY3, read_csv, write_csv
from cv.cv4_layout import describe_unstacked


def read(path):
    return json.loads(path.read_bytes())


def annotated_axis(image, trace):
    result = Image.new("RGB", (image.width + 300, max(image.height, 190)), "white")
    result.paste(image, (0, 0))
    draw = ImageDraw.Draw(result)
    draw.text((image.width + 8, 8), "Saved ROI: cyan = fit input", fill="black")
    draw.text((image.width + 8, 22), "Magenta = retained by that fit", fill="black")
    draw.text((image.width + 8, 36), "No new calibration in this image", fill="black")
    attempt = next((item for item in trace["attempts"] if item["attempt"] == "targeted"), None)
    if attempt is None:
        return result
    candidates = [item for item in attempt["candidates"] if item["status"] in ("fit_rejected", "retained")]
    for index, item in enumerate(candidates):
        box = item["bbox"]
        color = "magenta" if item["status"] == "retained" else "cyan"
        draw.rectangle(box, outline=color, width=2)
        draw.text((box[0], max(0, box[1] - 10)), str(index + 1), fill="darkred")
        raw = item["raw"]
        draw.text((image.width + 8, 55 + index * 14), f"{index+1}: {raw} @ {item['position']:.1f}px", fill="black")
    return result


def annotated_geometry(image, geometry, orientation):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    for pair in geometry.get("pairs", []):
        for box in pair["boxes"]:
            draw.rectangle(box, outline="magenta" if pair["at_common_baseline"] else "orange", width=2)
    if "baseline" in geometry:
        base = geometry["baseline"]
        coords = (0, base, image.width, base) if orientation == "v_bar" else (base, 0, base, image.height)
        draw.line(coords, fill="cyan", width=2)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    run = parser.parse_args().run
    # Layout audit is separately callable after the overlays were written.
    layout_path = run / "geometry_diagnostics" / "layout_audit.csv"
    if not layout_path.exists():
        layouts = []
        for source in sorted((run / "predictions" / "B1").glob("*/extraction.json")):
            prediction = read(source)
            guard = prediction["geometry_diagnostics"]["class"]
            layout = (describe_unstacked(prediction["rows"], prediction["chart_type"],
                                         prediction.get("baseline_pixel"))
                      if guard == "unstacked" else guard)
            layouts.append({"chart_id": source.parent.name, "orientation": prediction["chart_type"],
                            "guard": guard, "layout": layout})
        write_csv(layout_path, layouts)
    for row in read_csv(DAY3 / "calibration_diagnostic.csv"):
        name = row["chart_id"]
        trace = read(run / "calibration_traces" / "E2" / (name + ".json"))
        with Image.open(row["image"]) as image:
            result = annotated_axis(image.convert("RGB"), trace)
        target = run / "calibration_traces" / (name + "_evidence.png")
        if target.exists():
            continue
        with target.open("xb") as handle:
            result.save(handle, format="PNG")
    for row in read_csv(DAY3 / "stacked_bar_diagnostic.csv"):
        name = row["chart_id"]
        diag = read(run / "geometry_diagnostics" / "B1" / (name + ".json"))
        with Image.open(row["image"]) as image:
            result = annotated_geometry(image.convert("RGB"), diag["classified"], row["orientation"])
        target = run / "geometry_diagnostics" / (name + "_evidence.png")
        if target.exists():
            continue
        with target.open("xb") as handle:
            result.save(handle, format="PNG")


if __name__ == "__main__":
    main()
