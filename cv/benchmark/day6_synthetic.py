"""Day 6 sealed synthetic validation. Never reads reference values during prediction."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256 as digest
import json
from pathlib import Path
import random
import sys
from time import perf_counter

from PIL import Image

from .evaluator import sha256
from .matcher_v2 import evaluate_chart, score_pair, summarize_numeric
from .run_day4_ablation import read, verify, write, write_csv
from .run_p23_matcher_v2 import summarize

STRATA = ("simple_vertical", "simple_horizontal", "grouped", "percentage", "diverging", "stacked")
CATEGORY = ("Atlas", "Birch", "Cedar", "Delta")
PROFILES = ("D4", "C4")
SEED = 6106
PAIRED_SEED = 610607
POLICY = "day6-normalized-v1.0.0"
CANONICAL_UNITS = frozenset(("count", "percent", "proportion", "percentage_point", "EUR", "USD", "GBP", "CAD"))
CODE = tuple(Path(p) for p in (
    "cv/benchmark/day6_synthetic.py", "cv/chart_data_extractor.py", "cv/bar_extractor.py",
    "cv/ocr_extraction.py", "cv/chart_classifier.py", "cv/cv4_experiments.py", "cv/cv5_calibration.py",
    "cv/contracts/cv4_adapter.py", "cv/contracts/normalization.py", "cv/benchmark/matcher_v2.py",
    "docs/DAY6_NUMERIC_VALIDATION.md",
))


def semantic_pair(reference, prediction):
    ref_unit, pred_unit = reference["canonical_unit"], prediction.get("unit")
    comparable = (ref_unit in CANONICAL_UNITS and pred_unit in CANONICAL_UNITS
                  and reference["annotation_status"] == "verified_generator")
    if not comparable:
        ref_unit = None
    return score_pair({"unit": ref_unit, "value": reference["normalized_value"]},
                      {"unit": pred_unit, "value": prediction.get("value")})


def dhash(image):
    sample = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(sample.getdata())
    return sum((pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
               for y in range(8) for x in range(8))


def annotate(chart, orientation, stratum, vals, names, unit):
    return [{
        "chart_id": chart, "chart_type": stratum, "orientation": orientation,
        "category": category, "series": series, "value": values[i],
        "raw_value": str(values[i]), "raw_unit": unit, "scale_factor": 1,
        "normalized_value": values[i], "canonical_unit": unit,
        "evidence": "Exact generator input to renderer, no post-inference transcription",
        "annotation_status": "verified_generator",
    } for values, series in zip(vals, names) for i, category in enumerate(CATEGORY)]


def generate(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    import numpy as np

    rng = random.Random(SEED)
    entries, refs = [], []
    images = out / "images"
    images.mkdir(exist_ok=False)
    for key in STRATA:
        for style in range(2):
            chart = f"synthetic_{key}_{style + 1}"
            horizontal = key == "simple_horizontal" or key == "diverging" or bool(style and key in ("percentage", "stacked"))
            orientation = "h_bar" if horizontal else "v_bar"
            names = ("North", "South") if key in ("grouped", "diverging", "stacked") else ("Total",)
            raw = [rng.sample(range(12, 72), 4) for _ in names]
            unit = "percent" if key in ("percentage", "diverging") else "count"
            refs.extend(annotate(chart, orientation, key, raw, names, unit))
            fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=120)
            ax.set_axisbelow(True)
            ax.grid(axis="x" if horizontal else "y", color="#d4dae1" if style else "#e5e7eb", linewidth=.8)
            ax.spines[["top", "right"]].set_visible(False)
            if style:
                ax.set_facecolor("#f7f8fa")
            colors = ("#297095", "#c36b46") if style else ("#2d65ab", "#654492")
            items = np.arange(4)
            vals = [np.array(r) for r in raw]
            if horizontal:
                if key == "diverging":
                    ax.barh(items, -vals[0], color=colors[0], label=names[0], height=.64)
                    ax.barh(items, vals[1], color=colors[1], label=names[1], height=.64)
                    ax.axvline(0, color="#364152", linewidth=1)
                    ax.set_xlim(-80, 80)
                elif key == "stacked":
                    ax.barh(items, vals[0], color=colors[0], label=names[0], height=.64)
                    ax.barh(items, vals[1], left=vals[0], color=colors[1], label=names[1], height=.64)
                else:
                    ax.barh(items, vals[0], color=colors[0], height=.62)
                    ax.set_xlim(0, 80)
                ax.set_yticks(items, CATEGORY, fontsize=11)
                ax.invert_yaxis()
                axis = ax.xaxis
            else:
                if key == "grouped":
                    ax.bar(items - .18, vals[0], width=.32, color=colors[0], label=names[0])
                    ax.bar(items + .18, vals[1], width=.32, color=colors[1], label=names[1])
                elif key == "stacked":
                    ax.bar(items, vals[0], width=.62, color=colors[0], label=names[0])
                    ax.bar(items, vals[1], bottom=vals[0], width=.62, color=colors[1], label=names[1])
                else:
                    ax.bar(items, vals[0], width=.62, color=colors[0])
                if key != "stacked":
                    ax.set_ylim(0, 80)
                ax.set_xticks(items, CATEGORY, fontsize=11)
                axis = ax.yaxis
            if unit == "percent":
                axis.set_major_formatter(FuncFormatter(lambda value, _: f"{abs(value):.0f}%"))
                axis.set_label_text("Percentage of responses", fontsize=11)
            else:
                axis.set_label_text("Number of items", fontsize=11)
            if len(names) > 1:
                ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.03), ncol=2, frameon=False)
            ax.set_title("Planning survey", loc="left", pad=22, fontsize=16, fontweight="semibold")
            fig.tight_layout(pad=2.2)
            f = images / (chart + ".png")
            with f.open("xb") as handle:
                fig.savefig(handle, format="png")
            plt.close(fig)
            entries.append({"chart_id": chart, "image": f.as_posix(), "image_sha256": sha256(f),
                            "stratum": key, "orientation": orientation, "series_count": len(names),
                            "unit": unit, "scale_factor": 1, "axis_title_location": "outside tick labels",
                            "style": style, "expected_abstention": key in ("stacked", "diverging")})
    sealed = out / "sealed" / "reference.json"
    write(sealed, refs)
    write(out / "corpus_manifest.json", {
        "scope": "new_synthetic_only_never_real_world_generalization", "generator_seed": SEED,
        "real_corpus": {"status": "blocked_provenance_unverified", "charts": []},
        "synthetic": {"charts": entries, "reference_sha256": sha256(sealed), "matplotlib": matplotlib.__version__},
    })
    write(out / "annotation_report.json", {"scope": "synthetic_only", "rows": len(refs),
          "status": "generated_ground_truth_no_independent_human_annotation", "units": ["count", "percent"],
          "diverging": "Unsigned underlying response proportions. Visual direction is not arithmetic sign.",
          "stacked": "Values exist in generator inputs but profiles are expected to abstain."})
    write(out / "run_manifest.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED,
        "definitions": {"D4": "E1 + E3, trace, E2 off", "C4": "Day 5 refined C4, E1 + E3, trace, E2 off"},
        "protocol": POLICY, "code_sha256": {p.as_posix(): sha256(p) for p in CODE},
        "corpus_manifest_sha256": sha256(out / "corpus_manifest.json"), "reference_sha256": sha256(sealed),
        "decision": "No promotion from synthetic results. Real criteria frozen in DAY6_NUMERIC_VALIDATION.md.",
    })


def dedup(out):
    corpus = read(out / "corpus_manifest.json")["synthetic"]["charts"]
    from collections import defaultdict
    signatures = {}
    exact, near = [], []
    for row in corpus:
        with Image.open(row["image"]) as image:
            signatures[row["chart_id"]] = dhash(image)
    seeds = defaultdict(list)
    for row in corpus:
        seeds[row["image_sha256"]].append(row["chart_id"])
    internal = []
    for i, a in enumerate(corpus):
        for b in corpus[i+1:]:
            hamming = (signatures[a["chart_id"]] ^ signatures[b["chart_id"]]).bit_count()
            if hamming <= 4:
                internal.append({"a": a["chart_id"], "b": b["chart_id"], "distance": hamming,
                                 "identical_bytes": a["image_sha256"] == b["image_sha256"]})
    count, unreadable = 0, []
    for path in sorted(Path("ChartQA Dataset").glob("*/png/*.png")):
        count += 1
        for name in seeds.get(sha256(path), []):
            exact.append({"synthetic": name, "local": path.as_posix()})
        try:
            with Image.open(path) as image:
                mark = dhash(image)
        except OSError:
            unreadable.append(path.as_posix())
            continue
        for name, signature in signatures.items():
            distance = (mark ^ signature).bit_count()
            if distance <= 4:
                near.append({"synthetic": name, "local": path.as_posix(), "distance": distance})
    write(out / "deduplication_report.json", {"local_images": count, "exact": exact, "perceptual_flagged": near,
           "internal_candidate_pairs": internal, "unreadable": unreadable, "algorithm": "SHA-256 bytes and 64-bit dHash <=4",
           "limitation": "Screen against local ChartQA PNG, not proof against all corpora or transformed duplicates."})


def predict(out):
    # This stage only reads the public image inventory, code hashes and PNGs.
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(Path("cv").resolve()))
    from chart_data_extractor import ChartDataExtractor, Options, save_extraction
    import torch

    frozen = read(out / "run_manifest.json")
    verify(frozen["code_sha256"])
    verify({(out / "corpus_manifest.json").as_posix(): frozen["corpus_manifest_sha256"]})
    entries = read(out / "corpus_manifest.json")["synthetic"]["charts"]
    verify({row["image"]: row["image_sha256"] for row in entries})
    if (out / "predictions").exists():
        raise FileExistsError(out / "predictions")
    if torch.cuda.is_available():
        raise RuntimeError("Synthetic validation is frozen for CPU")
    engines = {name: ChartDataExtractor(horizontal=True, options=Options(units=True, geometry=True, trace=True),
                                         day5_variant="C4" if name == "C4" else None) for name in PROFILES}
    ledger, hashes = [], {}
    for ordinal, row in enumerate(entries):
        for name in (PROFILES if ordinal % 2 == 0 else PROFILES[::-1]):
            model = engines[name]
            clock = perf_counter()
            prediction, image = model.extract(Path(row["image"]))
            seconds = perf_counter() - clock
            prediction["source"] = row["image"]
            target = save_extraction(prediction, image, out / "predictions" / name)
            ledger.append({"profile": name, "chart_id": row["chart_id"], "seconds_end_to_end_image_to_result": seconds})
            for file in target.iterdir():
                hashes[file.as_posix()] = sha256(file)
            print(name, row["chart_id"], prediction["status"], f"{seconds:.2f}s", flush=True)
    write_csv(out / "duration.csv", ledger)
    write(out / "predictions_sha256.json", hashes)


def bootstrapped_delta(d4, c4, *, draws=2000):
    import numpy as np
    rng = np.random.default_rng(PAIRED_SEED)
    if not d4:
        return None
    if [n for _, n in d4] != [n for _, n in c4]:
        raise ValueError("Paired charts must use identical denominators")
    counts = np.array([n for _, n in d4])
    deltas = np.array([b-a for (a,_), (b,_) in zip(d4,c4)])
    if counts.sum() == 0:
        return None
    inds = rng.integers(0, len(d4), size=(draws, len(d4)))
    n = counts[inds].sum(axis=1)
    ratios = deltas[inds].sum(axis=1)[n>0] / n[n>0]
    return list(map(float, np.quantile(ratios, [.025, .975]))) if len(ratios) else None


def score(out):
    artifacts = read(out / "predictions_sha256.json")
    verify(artifacts)
    run = read(out / "run_manifest.json")
    verify(run["code_sha256"])
    verify({(out/"sealed/reference.json").as_posix():run["reference_sha256"],
            (out/"corpus_manifest.json").as_posix():run["corpus_manifest_sha256"]})
    manifest = read(out / "corpus_manifest.json")["synthetic"]["charts"]
    reference = read(out / "sealed/reference.json")
    grouped, flat, pair_rows = {}, [], []
    for profile in PROFILES:
        grouped[profile] = {}
        chart_rows, events = [], {}
        for case in manifest:
            chart = case["chart_id"]
            target = out / "predictions" / profile / chart
            raw = read(target / "extraction.json")
            common = read(target / "chart_data_v1.json")
            if raw["source_sha256"] != case["image_sha256"]:
                raise ValueError("Prediction image mismatch")
            refs = [r for r in reference if r["chart_id"] == chart]
            rows = raw["rows"]
            ev = evaluate_chart(chart, refs, rows, reference_series_columns=case["series_count"])
            pairs = []
            for event in ev["details"]:
                if event["status"] == "matched":
                    i, j = event["reference_indices"][0], event["prediction_indices"][0]
                    pair = semantic_pair(refs[i], common["cells"][j]["value"])
                    pairs.append({"status": "matched", **pair})
                    relative = (abs(pair["error"] / pair["reference_value"])
                                if pair["error"] is not None and pair["reference_value"] else None)
                    pair_rows.append({"profile": profile, "chart_id": chart, "category": refs[i]["category"],
                                      "series": refs[i]["series"], **pair, "absolute_error": abs(pair["error"])
                                      if pair["error"] is not None else None, "relative_error": relative})
            events[chart] = pairs
            ev = {k:v for k,v in ev.items() if k not in ("details", "numeric_by_unit")}
            ev["comparable"] = sum(p["numeric_status"] == "comparable" for p in pairs)
            ev["unknown_unit"] = sum(p["numeric_status"] == "unknown_unit" for p in pairs)
            ev["incompatible_units"] = sum(p["numeric_status"] == "incompatible_units" for p in pairs)
            provided = ev["valued_predictions"] > 0
            abstain_expected = case["expected_abstention"]
            safe = not provided if abstain_expected else None
            chart_rows.append({"profile": profile, "chart_id": chart, "orientation": case["orientation"],
                               "stratum": case["stratum"], "expected_abstention": abstain_expected,
                               "correct_abstention": int(not provided and abstain_expected),
                               "incorrect_chart_abstention": int(not provided and not abstain_expected),
                               "unsafe_output": int(safe is False),
                               "fully_reconstructed_identity": int(ev["matched_with_value"] == ev["references"] and
                                                                   ev["valued_predictions"] == ev["references"]),
                               "partially_reconstructed_identity": int(0 < ev["matched_with_value"] < ev["references"]),
                               "fully_reconstructed_within_tolerance": int(sum(p["within_tolerance"] is True for p in pairs)
                                                                         == ev["references"] and ev["valued_predictions"] == ev["references"]),
                               "numeric_by_unit": summarize_numeric(pairs), **ev})
        for key in ("all", "h_bar", "v_bar", *STRATA):
            group = [r for r in chart_rows if key in ("all", r["orientation"], r["stratum"])]
            summary = summarize(group, [d for r in group for d in events[r["chart_id"]]])
            for field in ("correct_abstention", "incorrect_chart_abstention", "unsafe_output", "fully_reconstructed_identity",
                          "partially_reconstructed_identity", "fully_reconstructed_within_tolerance"):
                summary[field] = sum(r[field] for r in group)
            grouped[profile][key] = summary
        flat.extend(chart_rows)
    a,b = ([row for row in flat if row["profile"] == k] for k in PROFILES)
    if [r["chart_id"] for r in a] != [r["chart_id"] for r in b]:
        raise ValueError("Paired charts must be in the same order")
    interval = bootstrapped_delta([(r["matched_with_value"],r["references"]) for r in a],
                                 [(r["matched_with_value"],r["references"]) for r in b])
    write_csv(out / "synthetic_per_chart.csv", [{k: json.dumps(v, ensure_ascii=False) if isinstance(v,dict) else v
                                                 for k,v in row.items()} for row in flat])
    write_csv(out / "synthetic_pairs.csv", pair_rows)
    write(out / "synthetic_metrics.json", {"scope": "synthetic_only", "protocol": POLICY, "matcher": "2.0.0",
          "profiles": grouped, "coverage_with_value_delta_bootstrap_95": interval,
          "bootstrap_draws": 2000, "bootstrap_seed": PAIRED_SEED,
          "real_independent_validation": "not_accomplished", "promotion": "experimental_only"})
    verify(artifacts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("stage", choices=("generate", "dedup", "predict", "score"))
    args = parser.parse_args()
    globals()[args.stage](args.output)


if __name__ == "__main__":
    main()
