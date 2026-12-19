"""Unit tests for the independent matcher and metrics; no model/data needed."""
import unittest

try:
    from .metrics import evaluate_chart
except ImportError:
    from metrics import evaluate_chart


class MatcherMetricsTests(unittest.TestCase):
    def test_exact_multi_series_matching_and_unit_metrics(self):
        refs = [
            {"category": "A", "series": "North", "value": 10, "unit": "percent"},
            {"category": "A", "series": "South", "value": 20, "unit": "percent"},
        ]
        preds = [
            {"category": " A ", "series": "North", "value": 11, "unit": "percent"},
            {"category": "A", "series": "South", "value": 20, "unit": "percent"},
            {"category": "B", "series": "North", "value": 7, "unit": "percent"},
        ]
        result = evaluate_chart("c1", refs, preds)
        self.assertEqual(result["matched_cells"], 2)
        self.assertEqual(result["missing_values"], 0)
        self.assertEqual(result["extra_values"], 1)
        self.assertAlmostEqual(result["value_precision"], 2 / 3)
        self.assertEqual(result["numeric_metrics_by_unit"]["percent"]["MAE"], 0.5)

    def test_ambiguous_duplicate_keys_are_not_guessed(self):
        row = {"category": "A", "series": "S", "value": 1, "unit": None}
        result = evaluate_chart("c2", [row, row], [row])
        self.assertEqual(result["matched_cells"], 0)
        self.assertEqual(result["ambiguous_reference_rows"], [0, 1])
        self.assertEqual(result["ambiguous_prediction_rows"], [0])
        self.assertEqual(result["missing_values"], 2)
        self.assertEqual(result["extra_values"], 1)

    def test_single_unnamed_series_can_match_only_when_unique(self):
        refs = [{"category": "A", "series": "Population", "value": 4, "unit": None}]
        preds = [{"category": "A", "series": "series_1", "value": 5, "unit": None}]
        result = evaluate_chart("c3", refs, preds)
        self.assertEqual(result["matched_cells"], 1)

    def test_zero_reference_has_no_mape_and_unmatched_values_no_error(self):
        refs = [{"category": "A", "series": "S", "value": 0, "unit": "count"}]
        preds = [{"category": "A", "series": "S", "value": 1, "unit": "count"},
                 {"category": "B", "series": "S", "value": 1000, "unit": "count"}]
        result = evaluate_chart("c4", refs, preds)
        metric = result["numeric_metrics_by_unit"]["count"]
        self.assertIsNone(metric["MAPE_percent"])
        self.assertEqual(metric["MAPE_pairs"], 0)
        self.assertEqual(metric["numeric_pairs"], 1)
        self.assertEqual(result["extra_values"], 1)

    def test_incompatible_units_do_not_enter_numeric_metrics(self):
        refs = [{"category": "A", "series": "S", "value": 10, "unit": "percent"}]
        preds = [{"category": "A", "series": "S", "value": 0.1, "unit": "fraction"}]
        result = evaluate_chart("c5", refs, preds)
        self.assertEqual(result["matched_cells"], 1)
        self.assertIsNone(result["matches"][0]["error"])
        self.assertEqual(result["numeric_metrics_by_unit"], {})


if __name__ == "__main__":
    unittest.main()
