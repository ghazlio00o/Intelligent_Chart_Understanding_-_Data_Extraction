"""Tests of Day 5 abstentions, OCR provenance, fitting, and numerical policy."""
import unittest

import numpy as np

from cv.benchmark.matcher_v2 import score_pair
from cv.benchmark.run_day5_ablation import normalized_reference
from cv.cv5_calibration import (axis_tokens, candidate_axis, consensus, crop_specs, local_ocr,
                                numeric_text, recover)


FRAME = [100, 45, 250, 160]


def tick(position, value, symbol=None):
    return {"position": position, "value": value, "unit": "percent" if symbol == "%" else None,
            "symbol": symbol, "text": str(value) + (symbol or ""), "confidence": .95,
            "bbox": [70, position - 4, 94, position + 4]}


def trace(entries):
    return [{"attempt": "targeted", "candidates": [
        {"raw": e["text"], "bbox": e["bbox"], "position": e["position"],
         "confidence": .95, "status": "retained"} for e in entries]}]


def result(endpoints=(90,), *, errors=(), ambiguous=False):
    return {
        "image": "synthetic.png", "rows": [
            {"value": None, "unit": None, "category": chr(65 + i), "series": "test", "endpoint_pixel": position,
             "error": "ambiguous_multiple_bars_for_cell" if ambiguous else "calibration_failed"}
            for i, position in enumerate(endpoints)
        ], "bars": [{"bbox": FRAME}], "chart_type": "v_bar", "status": "failed",
        "errors": list(errors), "calibration": None,
    }


class Day5Tests(unittest.TestCase):
    def test_parsing_does_not_repair_glyphs_or_locally_ambiguous_number(self):
        self.assertEqual(numeric_text("4,25 %"), (4.25, "percent", "%"))
        self.assertEqual(numeric_text("40 000"), (40000, None, None))
        self.assertEqual(numeric_text("8025"), (8025, None, None))
        self.assertIsNone(numeric_text("1,234"))
        self.assertIsNone(numeric_text("Total income in GBP"))
        self.assertIsNone(numeric_text("%"))
        self.assertEqual(numeric_text("$20"), None)
        self.assertEqual(numeric_text("20$"), (20, None, "$"))

    def test_numeric_title_fragment_rejected_spatially(self):
        self.assertTrue(candidate_axis([70, 79, 93, 90], "v_bar", FRAME))
        self.assertFalse(candidate_axis([28, 79, 36, 111], "v_bar", FRAME))
        bogus = {**tick(80, 8), "bbox": [38, 68, 45, 101]}
        selected, rejected = axis_tokens(trace([tick(50, 10), bogus]), "v_bar", FRAME, filter_titles=True)
        self.assertEqual([item["value"] for item in selected], [10])
        self.assertEqual(rejected[0]["reason"], "outside_tick_band_or_vertical_fragment")

    def test_crop_keeps_coordinates_and_merges_overlapping_proposals(self):
        specs = crop_specs(trace([tick(60, 40, "%"), tick(62, 40, "%"), tick(120, 20, "%")]),
                           "v_bar", FRAME, (200, 300, 3))
        self.assertEqual(len(specs), 2)
        self.assertLess(specs[0]["crop_bbox"][2], 100)
        self.assertGreater(specs[0]["position"], 59)

    def test_local_ocr_requires_multiple_transforms_and_projects_polygon(self):
        class Reader:
            calls = 0
            def recognize(self, image, **kwargs):
                self.calls += 1
                height, width = image.shape
                polygon = [(0, 0), (width, 0), (width, height), (0, height)]
                return [(polygon, "8025" if self.calls == 1 else "80%", .95)]
        crop = {"position": 25, "proposal_bbox": [12, 20, 35, 30], "crop_bbox": [10, 18, 38, 32], "before": "8025"}
        values, attempts, _ = local_ocr(np.zeros((70, 70, 3), dtype=np.uint8), [crop], Reader())
        self.assertEqual(values[0]["value"], 80)
        self.assertEqual(values[0]["unit"], "percent")
        self.assertEqual(attempts[0]["attempts"][3]["bbox_original"], [10, 18, 38, 32])
        self.assertEqual(attempts[0]["attempts"][0]["symbols"], "")

    def test_monotone_robust_consensus_rejects_outlier(self):
        points = [tick(50, 110), tick(80, 80), tick(92, 990), tick(110, 50), tick(150, 10)]
        fit, _ = consensus(points, "v_bar", robust=True)
        self.assertAlmostEqual(fit["slope"], -1)
        self.assertEqual([p["value"] for p in fit["rejected_ticks"]], [990])
        self.assertEqual(fit["domain"], [50, 150])

    def test_wrong_direction_or_insufficient_consensus(self):
        points = [tick(50, 10), tick(100, 20), tick(150, 30)]
        self.assertIsNone(consensus(points, "v_bar")[0])
        self.assertIsNone(consensus(points[:2], "h_bar")[0])

    def test_conflicting_duplicate_position_is_not_a_vote(self):
        fit, _ = consensus([tick(50, 80), tick(51, 90), tick(100, 40), tick(150, 0)], "v_bar")
        self.assertIsNone(fit)

    def test_rejects_mixed_unconfirmed_symbol_fit(self):
        fit, reason = consensus([tick(50, 80, "%"), tick(100, 40), tick(150, 0, "%")], "v_bar")
        self.assertIsNone(fit)
        self.assertEqual(reason, "conflicting_or_unconfirmed_units")

    def test_range_guard_and_opt_in_preserve_ambiguous_cells(self):
        points = [tick(50, 100), tick(100, 50), tick(150, 0)]
        sample = result((40, 90, 155))
        prediction, diagnostic = recover(sample, "C1", [], points, [])
        self.assertEqual(diagnostic["recovered"], 1)
        self.assertEqual([r["value"] is not None for r in prediction["rows"]], [False, True, False])
        self.assertTrue(all(r["value"] is None for r in sample["rows"]))
        ambiguous, _ = recover(result(ambiguous=True), "C1", [], points, [])
        self.assertIsNone(ambiguous["rows"][0]["value"])

    def test_percent_guard_and_divergent_guard_persist(self):
        points = [tick(50, 100), tick(100, 50), tick(150, 0)]
        prediction, diagnostic = recover(result(errors=("Symboles % non reconnus",)), "C1", [], points, [])
        self.assertIsNone(prediction["rows"][0]["value"])
        self.assertEqual(diagnostic["reason"], "percent_guard_requires_visible_symbols")
        divergent = {**result(errors=("Barres divergentes",)), "rows": []}
        self.assertEqual(recover(divergent, "C4", [], points, [])[0], divergent)

    def test_c4_falls_back_to_independently_sufficient_filtered_ticks(self):
        original = [tick(50, 100), tick(100, 50), tick(150, 0)]
        prediction, diagnostic = recover(result(), "C4", trace(original), [tick(50, 100)], [])
        self.assertIsNotNone(prediction["rows"][0]["value"])
        self.assertEqual(diagnostic["source"], "filtered_saved_ocr_fallback")

    def test_existing_value_never_changed(self):
        sample = result()
        sample["rows"][0]["value"] = 4
        self.assertEqual(recover(sample, "C4", [], [], [])[0], sample)

    def test_normalized_protocol_keeps_units_and_uncertain_factors_separate(self):
        a, _ = normalized_reference({"raw_value": "4%", "series": "rate", "value": 4, "unit": "percent"})
        self.assertEqual((a["value"], a["unit"]), (4, "percent"))
        self.assertEqual(score_pair(a, {"value": .04, "unit": "proportion"})["numeric_status"], "incompatible_units")
        self.assertEqual(score_pair(a, {"value": 4, "unit": "percentage_point"})["numeric_status"], "incompatible_units")
        unknown, status = normalized_reference({"raw_value": "4", "series": "in millions", "value": 4, "unit": "scale:million"})
        self.assertIsNone(unknown["unit"])
        self.assertEqual(status, "reference_scale_or_rate_unresolved")


if __name__ == "__main__":
    unittest.main()
