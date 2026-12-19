"""Targeted tests without OpenCV, PyTorch or reference-table injection."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from cv.qa.__main__ import run_export
from cv.qa.visual_evidence import enforce_visual_evidence

ROOT = Path("results/benchmark/day9_qa_20261210_final")


class VisualEvidenceTests(unittest.TestCase):
    def setUp(self):
        chart = "synthetic_simple_horizontal_1"
        manifest = json.loads((ROOT/"manifest.json").read_bytes())
        case = manifest["inputs"][chart]
        self.image = case["image"]
        self.review = case["review"]
        self.export = json.loads((ROOT/"exports/D4_live"/(chart+".json")).read_bytes())

    def ask(self):
        payload = run_export(self.export, 'Value "Atlas"', self.review, source="fixture")
        return enforce_visual_evidence(payload,self.export,self.review,self.image)["answer"]

    def test_valid_control(self):
        self.assertEqual(self.ask()["status"],"answered")

    def test_invalid_box(self):
        for box in (None, [-1,0,40,40]):
            with self.subTest(box=box):
                self.export["rows"][0]["bar_bbox"] = box if box is None else [1,0,40,40]
                self.assertEqual(self.ask()["reason"],"bar_box_missing_or_invalid")

    def test_image_hash_recomputed(self):
        self.image = ROOT/"demo/04_missing_value/image.png"
        self.assertEqual(self.ask()["reason"],"source_image_unverified")

    def test_endpoint_inconsistent_with_box_even_with_coherent_value(self):
        fit = self.export["calibration"]
        row = self.export["rows"][0]
        row["endpoint_pixel"] -= 20
        row["value"] = fit["slope"]*row["endpoint_pixel"]+fit["intercept"]
        self.assertEqual(self.ask()["reason"],"bar_endpoint_or_baseline_mismatch")

    def test_category_must_match_neighbor(self):
        self.export["rows"][0]["category"],self.export["rows"][1]["category"] = "Birch","Atlas"
        self.assertEqual(self.ask()["reason"],"category_geometry_unconfirmed")

    def test_tick_in_plot(self):
        tick = self.export["calibration"]["ticks"][1]
        region = tick["bbox"]
        tick["bbox"] = [region[0],100,region[2],111]
        self.assertEqual(self.ask()["reason"],"tick_overlaps_plot")

    def test_tick_ocr_disagreement(self):
        self.export["calibration"]["ticks"][1]["text"] = "999"
        self.assertEqual(self.ask()["reason"],"tick_transcription_mismatch")

    def test_unstable_fit(self):
        tick = self.export["calibration"]["ticks"][-1]
        tick["value"] += 2
        tick["text"] = str(tick["value"])
        self.assertEqual(self.ask()["reason"],"calibration_residual_exceeds_pixel_budget")

    def test_printed_value_disagreement(self):
        x,y,endpoint,bottom = self.export["rows"][0]["bar_bbox"]
        self.export["ocr_texts"].append({"text":"777","confidence":.99,
                                         "bbox":[endpoint+1,y+1,endpoint+15,bottom-1]})
        self.assertEqual(self.ask()["reason"],"printed_value_conflict")

    def test_review_required_and_contradiction(self):
        review = deepcopy(self.review)
        self.review = None
        self.assertEqual(self.ask()["reason"],"structure_review_required")
        self.review = {**review,"evidence":True}
        self.assertEqual(self.ask()["reason"],"structure_evidence_missing")
        self.review = {**review,"structure":"stacked"}
        self.assertEqual(self.ask()["status"],"unsupported_structure")

    def test_missing_image_evidence_abstains(self):
        self.image = None
        answer = self.ask()
        self.assertEqual(answer["reason"],"source_image_unverified")
        self.assertIsNone(answer["result"])
        self.assertFalse(answer["sources"])
