"""Focused identity regression tests with explicit pixel and OCR evidence."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from cv.cv4_identity import category_ocr, legend, refine, spatial


def token(text, bbox, confidence=.99):
    return {"text": text, "bbox": bbox, "confidence": confidence}


def fixture(vertical_key=False, close=False, absent=False):
    rgb = np.full((180, 260, 3), 255, dtype=np.uint8)
    colors = [(50, 100, 169), (51, 102, 170) if close else (201, 92, 64), (40, 125, 76)]
    if close:
        colors = colors[:2]
    rows, tokens = [], []
    for i, color in enumerate(colors):
        x = 10+75*i if not vertical_key else 185
        y = 10 if not vertical_key else 10+20*i
        bx = 45 + i*15
        box = [bx, 85-i*4, bx+13, 145]
        rgb[box[1]:145, bx:bx+13] = color
        rows.append({"category": "West", "series": None, "series_id": f"series_{i}",
                     "bar_bbox": box, "value": i*2.5, "unit": "percent", "error": None})
        if not absent:
            rgb[y:y+10, x:x+18] = color
            tokens.append(token(("Blue", "Amber", "Green")[i], [x+22, y, x+52, y+10]))
    data = {"rows": rows, "chart_type": "v_bar", "geometry_diagnostics": {"class": "unstacked"},
            "calibration": {"slope": -1}, "baseline_pixel": 145,
            "categories": [token("West", [51, 152, 79, 163])]}
    return rgb, data, tokens


class IdentityTests(unittest.TestCase):
    def test_horizontal_and_vertical_keys_produce_three_named_series(self):
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                rgb, data, tokens = fixture(vertical_key=vertical)
                names, trace = legend(rgb, data, tokens, None)
                self.assertEqual(list(names.values()) if not vertical else set(names.values()),
                                 ["Blue", "Amber", "Green"] if not vertical else {"Blue", "Amber", "Green"})
                self.assertTrue(all(event["margin"] >= 8 for event in trace))

    def test_close_colors_abstain(self):
        rgb, data, tokens = fixture(close=True)
        names, trace = legend(rgb, data, tokens, None)
        self.assertEqual(names, {})
        self.assertTrue(trace)
        self.assertEqual({event["reason"] for event in trace}, {"ambiguous_color"})

    def test_no_key(self):
        rgb, data, tokens = fixture(absent=True)
        self.assertEqual(legend(rgb, data, tokens, None), ({}, []))

    def test_equally_plausible_legend_texts_abstain(self):
        rgb, data, tokens = fixture()
        tokens.append({**tokens[0], "text": "Conflicting"})
        names, trace = legend(rgb, data, tokens, None)
        self.assertNotIn("series_0", names)
        self.assertTrue(any(event["reason"] == "ambiguous_or_missing_text" for event in trace))

    @patch("cv.cv4_identity.roi_ocr")
    def test_multiline_consensus_preserves_tokens(self, read):
        rgb, data, _ = fixture()
        data["categories"] = [token("West", [42, 149, 88, 176], .48)]
        tokens = [token("West", [5, 3, 24, 13]), token("region", [2, 15, 30, 25])]
        read.side_effect = lambda *args, **kwargs: deepcopy(tokens)
        proposal, trace = category_ocr(rgb, data, object())
        self.assertEqual(proposal, {"West": "West region"})
        self.assertEqual(trace[0]["reads"][0]["tokens"][0]["bbox"], [44, 149, 63, 159])
        self.assertEqual(data["categories"][0]["text"], "West")

    @patch("cv.cv4_identity.roi_ocr")
    def test_disagreeing_recrops_preserve_baseline(self, read):
        rgb, data, _ = fixture()
        data["categories"][0]["confidence"] = .46
        read.side_effect = [[token("West", [5, 3, 24, 13])], [token("East", [5, 3, 24, 13])]]
        proposal, trace = category_ocr(rgb, data, object())
        self.assertEqual(proposal, {})
        self.assertEqual(trace[0]["reason"], "insufficient_or_conflicting_evidence")

    def test_group_midpoint_resolves_category(self):
        _, data, _ = fixture()
        data["rows"][1]["category"] = None
        data["categories"] = [token("West", [55, 151, 80, 166])]
        proposals, trace = spatial(data)
        self.assertEqual(proposals, {0: "West", 1: "West", 2: "West"})
        self.assertEqual(trace[0]["rows"], [0, 1, 2])

    def test_duplicate_keys_and_existing_numeric_state(self):
        rgb, data, tokens = fixture()
        data["rows"].append(deepcopy(data["rows"][0]))
        before = deepcopy(data)
        result, _ = refine(data, rgb, tokens, variant="I2")
        self.assertEqual(result["rows"][0], before["rows"][0])
        self.assertEqual(result["rows"][-1], before["rows"][-1])
        self.assertEqual(result["rows"][1]["series"], "Amber")
        self.assertEqual([row["value"] for row in result["rows"]], [row["value"] for row in before["rows"]])
        self.assertEqual(result["calibration"], before["calibration"])
        self.assertEqual(data, before)

    def test_group_with_conflicting_existing_categories_abstains(self):
        _, data, _ = fixture()
        data["rows"][0]["category"] = "East"
        proposals, trace = spatial(data)
        self.assertEqual(proposals, {})
        self.assertEqual(trace[0]["reason"], "existing_categories_conflict_with_group")

    def test_geometry_guards(self):
        rgb, data, tokens = fixture()
        for reason in ("diverging_unresolved", "stacked", "ambiguous_geometry"):
            data["geometry_diagnostics"]["class"] = reason
            result, trace = refine(data, rgb, tokens, variant="I4")
            self.assertEqual(result, data)
            self.assertEqual(trace, {"guard": "unchanged"})


if __name__ == "__main__":
    unittest.main()
