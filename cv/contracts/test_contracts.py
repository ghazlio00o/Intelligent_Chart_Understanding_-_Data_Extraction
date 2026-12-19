"""Synthetic tests for the independent chart contract."""
import ast
import copy
import unittest
from pathlib import Path

from cv.contracts.cv4_adapter import adapt_cv4
from cv.contracts.normalization import normalize_value, unit_evidence
from cv.contracts.validation import validate_chart


class ContractTests(unittest.TestCase):
    def test_scalar_numbers(self):
        for raw, expected in (("42", 42), ("3.14", 3.14), ("−12.5", -12.5), ("0", 0), (0, 0)):
            with self.subTest(raw=raw):
                result = normalize_value(raw)
                self.assertEqual(result["raw"], raw)
                self.assertEqual(result["value"], expected)
                self.assertEqual(result["value_status"], "normalized")

    def test_missing_and_nonfinite(self):
        for raw in (None, "", "N/A", "unknown", "—"):
            self.assertIsNone(normalize_value(raw)["value"])
            self.assertEqual(normalize_value(raw)["value_status"], "missing")
        with self.assertRaises(ValueError):
            normalize_value(float("inf"))

    def test_percent_proportion_percentage_points(self):
        for raw, value, unit in (("5%", 5, "percent"), ("0.05 proportion", .05, "proportion"),
                                  ("2 pp", 2, "percentage_point")):
            with self.subTest(raw=raw):
                normalized = normalize_value(raw)
                self.assertEqual((normalized["value"], normalized["unit"]), (value, unit))

    def test_explicit_thousands_millions_billions(self):
        for raw, result, factor in (("2 K", 2000, 1000), ("2 M", 2000000, 1000000),
                                    ("2 B", 2000000000, 1000000000)):
            proof = unit_evidence("axis_title", raw.split()[1], multiplier=factor)
            value = normalize_value(raw, scale_symbols={raw[-1]: factor}, evidence=[proof])
            self.assertEqual((value["value"], value["multiplier"], value["scale_applied"]), (result, factor, True))
        self.assertEqual(normalize_value("2 million")["value"], 2000000)

    def test_unresolved_symbols_and_conflicting_scales(self):
        self.assertEqual(normalize_value("2 M")["value_status"], "unknown_scale")
        proof = unit_evidence("axis_title", "thousands", multiplier=1000)
        self.assertEqual(normalize_value("2 million", evidence=[proof])["value_status"], "conflicting_scale")

    def test_explicit_currency(self):
        for raw, unit in (("CAD 10", "CAD"), ("10 USD", "USD"), ("€12", "EUR")):
            self.assertEqual(normalize_value(raw)["unit"], unit)

    def test_currency_ambiguity_and_resolution(self):
        self.assertEqual(normalize_value("$20")["unit_status"], "ambiguous")
        self.assertIsNone(normalize_value("$20")["unit"])
        proof = unit_evidence("axis_title", "Canadian dollars", unit="CAD")
        self.assertEqual(normalize_value("$20", evidence=[proof])["unit"], "CAD")

    def test_separators_and_locales(self):
        for raw in ("1,234", "1.234"):
            self.assertEqual(normalize_value(raw)["value_status"], "ambiguous_format")
        for raw, context, expected in (("1,234", ".", 1234), ("1,234", ",", 1.234),
                                       ("1 234,50", None, 1234.50), ("1,234.50", None, 1234.50),
                                       ("1.234,50", None, 1234.50), ("1,234,567", None, 1234567)):
            self.assertEqual(normalize_value(raw, decimal_mark=context)["value"], expected)
        self.assertIsNone(normalize_value("12 34")["value"])

    def test_absent_unit(self):
        self.assertEqual(normalize_value("25")["unit_status"], "unknown")
        self.assertEqual(normalize_value("25")["value"], 25)

    def test_conflicting_unit_evidence_is_retained(self):
        proof = unit_evidence("axis_title", "Canadian dollars", unit="CAD")
        value = normalize_value("USD 10", evidence=[proof])
        self.assertEqual((value["unit"], value["unit_status"], value["value"]), (None, "conflict", 10))
        self.assertIn(proof, value["evidence"])

    def test_base_value_not_scaled_twice(self):
        proof = unit_evidence("axis_title", "millions of euros", unit="EUR", multiplier=1000000)
        value = normalize_value(2_000_000, input_basis="base", evidence=[proof])
        self.assertEqual((value["value"], value["multiplier"], value["scale_applied"]), (2_000_000, 1_000_000, False))

    def fixture(self):
        return {"image": "sample.png", "chart_type": "h_bar", "status": "partial", "source_sha256": "a" * 64,
                "chart_probabilities": {"h_bar": .9},
                "rows": [
                    {"category": " Ａ  One ", "series": "Main", "series_id": "series_1", "unit": "percent",
                     "value": 4, "bar_bbox": [1, 2, 3, 4]},
                    {"category": "B", "series": None, "series_id": "series_1", "value": None, "error": "calibration_failed"},
                ]}

    def test_adapter_provenance_raw_value_labels_and_geometry(self):
        export = self.fixture()
        saved = copy.deepcopy(export)
        chart = adapt_cv4(export, source="extraction.json")
        cell = chart["cells"][0]
        self.assertEqual(export, saved)
        self.assertEqual((chart["schema_version"], chart["chart_id"]), ("1.0.0", "sample"))
        self.assertEqual(cell["category"], {"raw": " Ａ  One ", "normalized": "a one"})
        self.assertEqual((cell["series"]["raw"], cell["series_id"]), ("Main", "series_1"))
        self.assertEqual(cell["provenance"], {"source": "extraction.json", "source_index": 0, "source_sha256": "a" * 64})
        self.assertEqual(cell["value"]["raw"], 4)
        self.assertEqual(cell["geometry"]["bbox"], [1, 2, 3, 4])
        validate_chart(chart)

    def test_confidence_and_abstention_no_invention(self):
        first, second = adapt_cv4(self.fixture(), source="extraction.json")["cells"]
        self.assertIsNone(first["confidence"])
        self.assertIsNone(first["value"]["multiplier"])
        self.assertEqual(second["status"], "abstained")
        self.assertEqual(second["abstention_reason"], "calibration_failed")
        self.assertIsNone(second["series"]["normalized"])
        self.assertIsNone(second["geometry"])

    def test_invalid_document_is_rejected(self):
        for mutate in (lambda c: c.update(schema_version="2"), lambda c: c["cells"][0].update(confidence=2),
                       lambda c: c["cells"][0]["value"].update(unit_status="unknown"),
                       lambda c: c["cells"][0]["value"].update(evidence=[]),
                       lambda c: c["cells"][0].update(status="abstained")):
            chart = adapt_cv4(self.fixture(), source="extraction.json")
            mutate(chart)
            with self.assertRaises(ValueError):
                validate_chart(chart)

    def test_adapter_does_not_consume_reference_sources(self):
        export = self.fixture()
        export["rows"][0]["unit"] = None
        export["reference_table"] = {"unit": "USD"}
        chart = adapt_cv4(export, source="extraction.json")
        self.assertIsNone(chart["cells"][0]["value"]["unit"])
        directory = Path(__file__).parent
        for name in ("normalization.py", "cv4_adapter.py", "validation.py"):
            tree = ast.parse((directory / name).read_text(encoding="utf-8"))
            modules = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
            self.assertTrue(all("benchmark" not in module and "ground_truth" not in module for module in modules))


if __name__ == "__main__":
    unittest.main()
