"""Synthetic Matcher V2 tests with no ChartQA inputs."""
import unittest

from cv.benchmark.matcher_v2 import evaluate_chart, match_cells


def cell(category="A", series="North", value=10, unit="percent", **fields):
    return dict(category=category, series=series, value=value, unit=unit, **fields)


def evaluate(refs, preds, **kwargs):
    return evaluate_chart("synthetic", refs, preds, **kwargs)


class MatcherV2Tests(unittest.TestCase):
    def test_six_cells_and_shuffled_order(self):
        refs = [cell(category, series, index) for index, (category, series) in
                enumerate((c, s) for c in "ABC" for s in ("North", "South"))]
        for preds in (refs, refs[::-1]):
            with self.subTest(preds=preds):
                result = evaluate(refs, preds)
                self.assertEqual(result["matched"], 6)
                self.assertEqual(result["numeric_by_unit"]["percent"]["exact"], 6)
                for side in ("reference_indices", "prediction_indices"):
                    indices = [i for detail in result["details"] for i in detail[side]]
                    self.assertEqual(sorted(indices), list(range(6)))

    def test_repeated_single_series(self):
        rows = [cell(category) for category in "ABC"]
        self.assertEqual(evaluate(rows, rows)["matched"], 3)

    def test_category_repeated_across_two_series(self):
        rows = [cell(series=series) for series in ("North", "South")]
        self.assertEqual(evaluate(rows, rows)["matched"], 2)

    def test_missing_category_is_not_inferred(self):
        result = evaluate([cell()], [cell(category=None)])
        self.assertEqual((result["matched"], result["ambiguous_predictions"]), (0, 1))

    def test_incorrect_series_not_replaced(self):
        result = evaluate([cell()], [cell(series="South", series_id="series_1")], reference_series_columns=1)
        self.assertEqual((result["matched"], result["extra"]), (0, 1))

    def test_wrong_value_retains_identity_and_fails_tolerance(self):
        refs = [cell()]
        first, second = [cell(value=10)], [cell(value=12)]
        self.assertEqual(match_cells("synthetic", refs, first), match_cells("synthetic", refs, second))
        self.assertEqual(evaluate(refs, second)["identity_rates"], evaluate(refs, first)["identity_rates"])
        scores = evaluate(refs, second)["numeric_by_unit"]["percent"]
        self.assertEqual((scores["MAE"], scores["RMSE"], scores["MAPE_percent"], scores["within_tolerance"]),
                         (2, 2, 20, 0))

    def test_extra_prediction(self):
        self.assertEqual(evaluate([cell()], [cell(), cell("B")])["extra"], 1)

    def test_missing_reference(self):
        self.assertEqual(evaluate([cell(), cell("B")], [cell()])["missing"], 1)

    def test_duplicate_reference_key(self):
        result = evaluate([cell(), cell(value=100)], [cell()])
        self.assertEqual((result["matched"], result["ambiguous_references"], result["ambiguous_predictions"]), (0, 2, 1))

    def test_duplicate_prediction_key(self):
        result = evaluate([cell()], [cell(), cell(value=None)])
        self.assertEqual((result["matched"], result["ambiguous_references"], result["ambiguous_predictions"]), (0, 1, 2))

    def test_normalization_collision(self):
        result = evaluate([cell("Ａ* "), cell("a")], [cell("A")])
        self.assertEqual(result["details"][0]["status"], "ambiguous_duplicate_key")
        self.assertEqual(evaluate([cell("Ａ  B*")], [cell("a b")])["matched"], 1)

    def test_unknown_and_null_preserve_identity(self):
        for value in (None, "unknown", float("nan")):
            with self.subTest(value=value):
                result = evaluate([cell()], [cell(value=value)])
                self.assertEqual((result["matched"], result["matched_with_value"], result["abstentions"]), (1, 0, 1))
                self.assertEqual(result["numeric_by_unit"], {})

    def test_confirmed_zero_is_numeric_and_excluded_from_mape(self):
        result = evaluate([cell(value=0)], [cell(value=0)])
        stats = result["numeric_by_unit"]["percent"]
        self.assertEqual((stats["pairs"], stats["exact"], stats["MAPE_nonzero_pairs"]), (1, 1, 0))
        self.assertIsNone(stats["MAPE_percent"])

    def test_identical_units_and_tolerance(self):
        result = evaluate([cell(value=100)], [cell(value=104)])
        scores = result["numeric_by_unit"]["percent"]
        self.assertEqual((scores["pairs"], scores["exact"], scores["within_tolerance"]), (1, 0, 1))

    def test_unknown_units(self):
        for left, right in ((None, None), (None, "percent"), ("percent", None)):
            result = evaluate([cell(unit=left)], [cell(unit=right)])
            self.assertEqual((result["matched"], result["unknown_unit"], result["comparable"]), (1, 1, 0))

    def test_incompatible_units(self):
        result = evaluate([cell(unit="USD")], [cell(unit="EUR")])
        self.assertEqual((result["matched"], result["incompatible_units"], result["comparable"]), (1, 1, 0))

    def test_empty_sides_and_rate_bounds(self):
        for refs, preds in (([], []), ([], [cell()]), ([cell()], []), ([cell(), cell("B")], [cell()])):
            result = evaluate(refs, preds)
            self.assertLessEqual(result["matched"], min(len(refs), len(preds)))
            self.assertTrue(all(v is None or 0 <= v <= 1 for v in result["identity_rates"].values()))
        self.assertIsNone(evaluate([], [])["identity_rates"]["f1"])

    def test_mono_series_fallback_requires_columns_and_single_technical_id(self):
        refs = [cell(category) for category in "ABC"]
        preds = [cell(category, None, series_id="series_1") for category in "ABC"]
        self.assertEqual(evaluate(refs, preds, reference_series_columns=1)["matched"], 3)
        self.assertEqual(evaluate(refs, preds, reference_series_columns=2)["matched"], 0)
        varied = [*preds[:2], cell("C", None, series_id="series_2")]
        self.assertEqual(evaluate(refs, varied, reference_series_columns=1)["matched"], 0)

    def test_exact_and_fallback_collision_remains_ambiguous(self):
        preds = [cell(series_id="series_1"), cell(series=None, series_id="series_1")]
        self.assertEqual(evaluate([cell()], preds, reference_series_columns=1)["ambiguous_predictions"], 2)

    def test_wrong_chart_input_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([cell(chart_id="other")], [cell()])


if __name__ == "__main__":
    unittest.main()
