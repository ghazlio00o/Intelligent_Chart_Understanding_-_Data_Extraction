"""Synthetic regression coverage for the independent CV4 experiment flags."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cv.cv4_experiments import Options, apply_unit_transport, geometry_class, spatial_ticks, unit_transport
from cv.cv4_layout import describe_unstacked
from cv.contracts.cv4_adapter import adapt_cv4
from cv.contracts.validation import validate_chart
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bar_extractor
from chart_data_extractor import save_extraction


FRAME = (100, 40, 250, 160)


def text(raw, bbox, confidence=.95):
    return {"text": raw, "bbox": bbox, "confidence": confidence}


def tick(pos, value, unit=None, raw=None):
    return dict(position=pos, value=value, unit=unit, text=str(value) if raw is None else raw,
                bbox=[73, pos - 4, 94, pos + 4], confidence=.95)


def rect(x1, y1, x2, y2):
    return {"bbox": [x1, y1, x2, y2], "color": [0, 90, 180], "fill_ratio": 1.0}


def export(ticks, amount=2):
    return {
        "image": "synthetic.png", "chart_type": "v_bar", "status": "success",
        "rows": [{"category": "A", "series": "S", "series_id": "series_1",
                  "value": amount, "unit": None}],
        "bars": [rect(*FRAME)], "baseline_pixel": 160,
        "calibration": {"ticks": ticks, "unit": None},
    }


class CV4Day4Tests(unittest.TestCase):
    def test_axis_title_with_naked_ticks(self):
        fitted = {"ticks": [tick(40, 12), tick(100, 6), tick(160, 0)], "unit": None}
        trace = unit_transport([text("Revenue in euros", [37, 65, 56, 145])], fitted, "v_bar", FRAME)
        self.assertEqual(trace["legacy_unit"], "EUR")
        proof = next(p for p in trace["evidence"] if p["unit"] == "EUR")
        self.assertEqual((proof["role"], proof["bbox"], proof["text"]),
                         ("quantity_axis_title", [37, 65, 56, 145], "Revenue in euros"))

    def test_scaled_title_is_normalized_only_in_contract(self):
        result = export([tick(40, 10), tick(100, 5), tick(160, 0)])
        apply_unit_transport(result, [text("Revenue in billion euros", [37, 65, 56, 145])], "v_bar")
        common = adapt_cv4(result, source="extraction.json")
        self.assertEqual((result["rows"][0]["value"], result["rows"][0]["unit"]), (2, None))
        self.assertEqual((common["cells"][0]["value"]["value"], common["cells"][0]["value"]["unit"]),
                         (2_000_000_000, "EUR"))

    def test_visible_percent_tokens_required_for_retry(self):
        data = [tick(40, 8025), tick(100, 4025), tick(160, 0, "percent", "0%")]
        self.assertEqual(spatial_ticks(data, "v_bar", FRAME, percent_only=True), data[-1:])
        self.assertIsNone(bar_extractor.calibrate(data[-1:], "v_bar")[0])

    def test_contradictory_currencies(self):
        result = export([tick(40, 10), tick(100, 5), tick(160, 0)])
        texts = [text("Revenue in euros", [34, 65, 48, 145]), text("Revenue in USD", [55, 65, 68, 145])]
        apply_unit_transport(result, texts, "v_bar")
        self.assertIsNone(result["rows"][0]["unit"])
        self.assertEqual(adapt_cv4(result, source="extraction.json")["cells"][0]["value"]["unit_status"], "conflict")

    def test_per_million_is_not_a_display_multiplier(self):
        result = export([tick(40, 10), tick(100, 5), tick(160, 0)])
        apply_unit_transport(result, [text("Number of cases per million population", [37, 65, 56, 145])], "v_bar")
        value = adapt_cv4(result, source="extraction.json")["cells"][0]["value"]
        self.assertEqual((value["value"], value["unit"], value["multiplier"]), (2, None, None))
        self.assertTrue(result["unit_transport"]["unresolved_rate"])

    def test_unknown_dollar_without_country(self):
        data = unit_transport([text("Revenue in dollars $", [37, 65, 56, 145])],
                              {"ticks": [tick(40, 10), tick(100, 5), tick(160, 0)]}, "v_bar", FRAME)
        self.assertIsNone(data["legacy_unit"])

    def test_no_double_scaling_when_existing_tick_parser_expands(self):
        result = export([tick(40, 10_000_000, raw="10 million"), tick(100, 5_000_000, raw="5 million"),
                         tick(160, 0, raw="0 million")], amount=2_000_000)
        apply_unit_transport(result, [text("Revenue in million euros", [37, 65, 56, 145])], "v_bar")
        value = adapt_cv4(result, source="extraction.json")["cells"][0]["value"]
        self.assertEqual(value["value"], 2_000_000)
        self.assertFalse(value["scale_applied"])

    def test_parasite_axis_candidates_filtered(self):
        data = [tick(40, 100), tick(100, 50), tick(160, 0)]
        parasite = dict(tick(80, 2020), bbox=[39, 75, 44, 85])
        self.assertEqual(spatial_ticks([*data, parasite], "v_bar", FRAME), data)

    def test_robust_fit_outlier_and_minimum_consensus(self):
        data = [tick(40, 100), tick(80, 60), tick(100, 640), tick(120, 20), tick(140, 0)]
        fit, _ = bar_extractor.calibrate(data, "v_bar")
        self.assertAlmostEqual(fit["slope"], -1)
        self.assertEqual([item["value"] for item in fit["rejected_ticks"]], [640])
        self.assertIsNone(bar_extractor.calibrate(data[:2], "v_bar")[0])

    def test_truncated_axis_does_not_impute_zero_and_accepts_decreasing_vertical(self):
        fit, _ = bar_extractor.calibrate([tick(40, 40), tick(100, 30), tick(160, 20)], "v_bar")
        self.assertLess(fit["slope"], 0)
        self.assertNotIn(0, [item["value"] for item in fit["ticks"]])
        fit, _ = bar_extractor.calibrate([tick(40, 0), tick(100, 30), tick(160, 60)], "v_bar")
        self.assertIsNone(fit)

    def test_signed_ticks_keep_axis_direction(self):
        fit, _ = bar_extractor.calibrate([tick(40, -10), tick(100, 0), tick(160, 10)], "h_bar")
        self.assertGreater(fit["slope"], 0)
        self.assertAlmostEqual(fit["slope"] * 100 + fit["intercept"], 0, places=9)

    def test_no_unbounded_endpoint_extrapolation(self):
        rgb = np.zeros((220, 320, 3), dtype=np.uint8)
        bars = [rect(110, 40, 130, 160)]
        ticks = [tick(80, 6), tick(120, 3), tick(160, 0)]
        items = [text(row["text"], row["bbox"]) for row in ticks]
        label = {"text": "A", "bbox": [110, 165, 130, 180], "position": 120}
        with patch.object(bar_extractor, "detect_rectangles", return_value=bars), \
             patch.object(bar_extractor, "group_baseline", return_value=(bars, 160)), \
             patch.object(bar_extractor, "category_labels", return_value=[label]), \
             patch.object(bar_extractor, "confirmed_baseline_zero", return_value=None):
            result = bar_extractor.extract_bars(rgb, items, "v_bar", options=Options(calibration=True, trace=True))
        self.assertIsNone(result["rows"][0]["value"])
        self.assertEqual(result["rows"][0]["error"], "endpoint_outside_validated_scale")
        self.assertEqual(result["calibration_trace"]["attempts"][0]["consensus"], 3)

    def test_retry_recovers_consensus_after_off_axis_candidates(self):
        rgb = np.zeros((220, 320, 3), dtype=np.uint8)
        bars = [rect(110, 40, 130, 160)]
        clean = [tick(40, 12, "percent", "12%"), tick(100, 6, "percent", "6%"),
                 tick(160, 0, "percent", "0%")]
        off_axis = [dict(tick(y, n), bbox=[30, y - 4, 42, y + 4])
                    for y, n in ((55, 900), (125, 500))]
        items = [text(row["text"], row["bbox"]) for row in clean + off_axis]
        label = {"text": "A", "bbox": [110, 165, 130, 180], "position": 120}
        with patch.object(bar_extractor, "detect_rectangles", return_value=bars), \
             patch.object(bar_extractor, "group_baseline", return_value=(bars, 160)), \
             patch.object(bar_extractor, "axis_candidates", return_value=clean + off_axis), \
             patch.object(bar_extractor, "category_labels", return_value=[label]), \
             patch.object(bar_extractor, "confirmed_baseline_zero", return_value=None):
            old = bar_extractor.extract_bars(rgb, items, "v_bar")
            result = bar_extractor.extract_bars(rgb, items, "v_bar", options=Options(calibration=True))
        self.assertIsNone(old["rows"][0]["value"])
        self.assertAlmostEqual(result["rows"][0]["value"], 12)

    def test_divergence_is_detected_but_never_yields_signed_values(self):
        pairs = [rect(50, 20, 100, 30), rect(100, 20, 140, 30),
                 rect(70, 40, 100, 50), rect(100, 40, 150, 50)]
        self.assertEqual(geometry_class(pairs, "h_bar", 100)["class"], "diverging_unresolved")
        with patch.object(bar_extractor, "detect_rectangles", return_value=pairs), \
             patch.object(bar_extractor, "group_baseline", return_value=(pairs, 100)):
            result = bar_extractor.extract_bars(np.zeros((60, 180, 3), np.uint8), [], "h_bar",
                                                options=Options(geometry=True))
        self.assertEqual(result["rows"], [])
        self.assertIn("divergentes", result["errors"][0])

    def test_true_stack_and_ambiguous_geometry(self):
        self.assertEqual(geometry_class([rect(20, 20, 30, 60), rect(20, 60, 30, 100)],
                                        "v_bar", 100)["class"], "stacked")
        self.assertEqual(geometry_class([rect(40, 20, 100, 30), rect(100, 20, 150, 30)],
                                        "h_bar", 100)["class"], "ambiguous_geometry")
        self.assertEqual(geometry_class([rect(20, 20, 30, 100), rect(32, 40, 42, 100)],
                                        "v_bar", 100)["class"], "unstacked")

    def test_layout_labels_simple_grouped_or_ambiguous(self):
        first = {"category": "A", "series_id": "s1", "bar_bbox": [20, 20, 30, 100]}
        second = {"category": "A", "series_id": "s2", "bar_bbox": [32, 40, 42, 100]}
        self.assertEqual(describe_unstacked([first], "v_bar", 100), "simple")
        self.assertEqual(describe_unstacked([first, second], "v_bar", 100), "grouped")
        self.assertEqual(describe_unstacked([first, dict(second, category=None)], "v_bar", 100), "ambiguous")

    def test_common_export_schema_alongside_legacy_artifacts(self):
        data = export([tick(40, 10), tick(100, 5), tick(160, 0)])
        with TemporaryDirectory() as folder:
            out = save_extraction(data, np.zeros((220, 300, 3), dtype=np.uint8), Path(folder))
            validate_chart(json.loads((out / "chart_data_v1.json").read_bytes()))
            self.assertTrue({"extraction.json", "data.csv", "table.csv", "detected_elements.png"} <=
                            {path.name for path in out.iterdir()})
            self.assertEqual(json.loads((out / "extraction.json").read_bytes()), data)


if __name__ == "__main__":
    unittest.main()
