"""Régressions Phase 2B : petites barres, association de légende et zéro confirmé."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bar_extractor import confirmed_baseline_zero, detect_rectangles, group_baseline, legend_series


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1, area_a + area_b - inter)


def _legend_fixture():
    rgb = np.full((250, 400, 3), 255, dtype=np.uint8)
    blue, red = [30, 100, 210], [220, 40, 50]
    rgb[100:180, 50:70] = blue
    rgb[120:180, 300:320] = red
    rgb[210:218, 120:128] = blue
    rgb[210:218, 220:228] = red
    bars = [{'bbox': [50, 100, 70, 180], 'color': blue},
            {'bbox': [300, 120, 320, 180], 'color': red}]
    texts = [
        {'text': 'Blue', 'confidence': .99, 'bbox': [134, 208, 160, 221]},
        {'text': '8', 'confidence': .70, 'bbox': [234, 208, 242, 221]},
    ]
    targeted = [{'text': '2020', 'confidence': .99, 'bbox': [234, 208, 267, 221],
                 'source': 'CV4 targeted OCR, no reference text'}]
    return rgb, bars, texts, targeted


class Phase2BRegressionTests(unittest.TestCase):
    def test_small_bars_raise_recall_without_selected_clutter(self):
        rgb = np.full((400, 500, 3), 255, dtype=np.uint8)
        blue = np.array([30, 100, 210], dtype=np.uint8)
        baseline = 320
        heights = [100, 60, 30, 18, 4, 2]
        expected = []
        for x, height in zip((60, 110, 160, 210, 260, 310), heights):
            rgb[baseline-height:baseline, x:x+20] = blue
            expected.append([x, baseline-height, x+20, baseline])
        # Same-color filled distractors have a different, shared baseline.
        for x in (370, 410, 450):
            rgb[180:200, x:x+12] = blue

        candidates = detect_rectangles(rgb)
        new_bars, _ = group_baseline(candidates, 'v_bar')
        # Recreate the former 23 px / 70 px gates over the superset candidates.
        old_candidates = [r for r in candidates
            if r['bbox'][2]-r['bbox'][0] >= 4 and r['bbox'][3]-r['bbox'][1] >= 4
            and max(r['bbox'][2]-r['bbox'][0], r['bbox'][3]-r['bbox'][1]) >= 23
            and (r['bbox'][2]-r['bbox'][0])*(r['bbox'][3]-r['bbox'][1]) >= 70]
        old_bars, _ = group_baseline(old_candidates, 'v_bar')

        def counts(found):
            pairs = sorted((_iou(bar['bbox'], target), i, j)
                           for i, bar in enumerate(found)
                           for j, target in enumerate(expected))
            used_found, used_expected = set(), set()
            for score, i, j in reversed(pairs):
                if score < .5:
                    break
                if i not in used_found and j not in used_expected:
                    used_found.add(i); used_expected.add(j)
            return len(used_found), len(found), len(expected)

        old_matches, old_count, total = counts(old_bars)
        new_matches, new_count, _ = counts(new_bars)
        self.assertEqual((old_matches, old_count, total), (3, 3, 6))
        self.assertEqual((new_matches, new_count, total), (5, 5, 6))
        self.assertAlmostEqual(new_matches / new_count, 1.0)  # precision
        self.assertAlmostEqual(new_matches / total, 5/6)       # recall

    def test_targeted_legend_read_confirms_spatial_color_match(self):
        rgb, bars, texts, targeted = _legend_fixture()
        series = legend_series(rgb, texts, bars, targeted)
        self.assertEqual(series, {'series_1': 'Blue', 'series_2': '2020'})

    def test_conflicting_legend_reads_abstain(self):
        rgb, bars, texts, targeted = _legend_fixture()
        targeted[0]['confidence'] = .76
        series = legend_series(rgb, texts, bars, targeted)
        self.assertNotIn('series_2', series)
        self.assertIn('series_2', legend_series.last_ambiguous)

    def test_zero_is_added_only_when_ocr_and_geometry_confirm_baseline(self):
        ticks = [{'value': value, 'position': position,
                  'bbox': [60, position-6, 83, position+6]}
                 for value, position in ((500, 102), (400, 158.5), (300, 213.5),
                                         (200, 269), (100, 324))]
        calibration = {'slope': -1.80338692, 'intercept': 684.84277}
        class Reader:
            def readtext(self, image, **kwargs):
                return [([[40, 24], [64, 24], [64, 44], [40, 44]], '0', .999)]

        zero = confirmed_baseline_zero(Reader(), np.zeros((500, 800, 3), dtype=np.uint8),
                                       [], 380, ticks, calibration)
        self.assertIsNotNone(zero)
        self.assertEqual(zero['text'], '0')
        self.assertAlmostEqual(zero['position'], 377.5)
        self.assertIsNone(confirmed_baseline_zero(None, np.zeros((500, 800, 3), dtype=np.uint8),
                                                   [], 380, ticks, calibration))

    def test_zero_with_low_confidence_or_wrong_position_is_rejected(self):
        ticks = [{'value': value, 'position': position,
                  'bbox': [60, position-6, 83, position+6]}
                 for value, position in ((500, 102), (400, 158.5), (300, 213.5),
                                         (200, 269), (100, 324))]
        calibration = {'slope': -1.80338692, 'intercept': 684.84277}
        class Reader:
            def __init__(self, confidence, y): self.confidence, self.y = confidence, y
            def readtext(self, image, **kwargs):
                return [([[40, self.y], [64, self.y], [64, self.y+20], [40, self.y+20]],
                         '0', self.confidence)]

        image = np.zeros((500, 800, 3), dtype=np.uint8)
        self.assertIsNone(confirmed_baseline_zero(Reader(.7, 24), image, [], 380, ticks, calibration))
        self.assertIsNone(confirmed_baseline_zero(Reader(.99, 0), image, [], 380, ticks, calibration))


if __name__ == '__main__':
    unittest.main()
