"""Chart QA regression and handoff tests."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cv.benchmark.run_day4_ablation import read
from cv.benchmark.run_day7_ablation import DAY6
from cv.benchmark.run_day8_ablation import DAY7
from cv.qa.__main__ import run_export, run_image


def day6(name):
    return read(DAY6/"predictions/D4"/("synthetic_"+name)/"extraction.json")


def review(data, structure="simple", complete=True):
    visible=[{"category":name} for name in ("Atlas","Birch","Cedar","Delta")] if complete else None
    return {"image_sha256":data["source_sha256"],"structure":structure,
            "evidence":"Visual review in controlled test","visible_identities":visible}


def ask(data,question,assessment=None):
    return run_export(data,question,assessment,source="fixture")["answer"]


class QAEngineTests(unittest.TestCase):
    def setUp(self):
        self.data=day6("simple_horizontal_1")
        self.review=review(self.data)

    def test_lookup_and_provenance(self):
        a=ask(self.data,'Valeur "Atlas"',self.review)
        self.assertEqual(a["status"],"answered")
        self.assertAlmostEqual(a["result"],54,delta=.5)
        self.assertEqual(a["unit"],"count")
        self.assertEqual(a["sources"][0]["provenance"]["source_sha256"],self.data["source_sha256"])

    def test_partial_valid_lookup_and_missing_value_are_distinct(self):
        self.data["status"]="partial"
        self.data["rows"][1].update(value=None,error="calibration_failed")
        self.assertEqual(ask(self.data,'Value "Atlas"',self.review)["status"],"answered")
        missing=ask(self.data,'Value "Birch"',self.review)
        self.assertEqual(missing["reason"],"value_missing")
        self.assertIsNone(missing["result"])

    def test_complete_maximum_and_unknown_completeness(self):
        self.assertAlmostEqual(ask(self.data,"Maximum",self.review)["result"],56,delta=.5)
        a=ask(self.data,"Maximum",review(self.data,complete=False))
        self.assertEqual(a["reason"],"completeness_not_established")
        self.assertEqual(ask(self.data,"Maximum observé",review(self.data,complete=False))["status"],"partial_answer")

    def test_cropped_table_cannot_pass_completion_even_with_success(self):
        self.data["rows"].pop()
        self.assertEqual(ask(self.data,"Maximum",self.review)["reason"],"completeness_not_established")

    def test_sum_mean_comparison_and_directional_difference(self):
        for question,expected in (("Somme",157),("Moyenne",39.25),('Difference "Atlas" minus "Birch"',-2)):
            with self.subTest(question=question):
                self.assertAlmostEqual(ask(self.data,question,self.review)["result"],expected,delta=.5)
        self.assertEqual(ask(self.data,'Compare "Atlas" and "Birch"',self.review)["comparison"],"second_greater")

    def test_different_units_rejected(self):
        data=deepcopy(self.data)
        data.pop("unit_transport",None)
        data["rows"][1]["unit"]="percent"
        self.assertEqual(ask(data,'Compare "Atlas" and "Birch"',self.review)["reason"],"incompatible_units")

    def test_unknown_unit_and_calibration_mismatch(self):
        unknown=day6("simple_vertical_1")
        self.assertEqual(ask(unknown,'Value "Atlas"',review(unknown))["reason"],"unit_not_explicit")
        self.data["rows"][0]["value"]+=40
        self.assertEqual(ask(self.data,'Value "Atlas"',self.review)["reason"],"calibration_value_mismatch")

    def test_series_ambiguous_and_category_unknown(self):
        grouped=day6("grouped_1")
        self.assertEqual(ask(grouped,'Value "Atlas"',review(grouped,"grouped"))["status"],"ambiguous_question")
        self.assertEqual(ask(grouped,'Value "Atlas" series "North"',review(grouped,"grouped"))["reason"],
                         "series_not_resolved")
        self.assertEqual(ask(self.data,'Value "Unknown"',self.review)["reason"],"entity_not_observed")

    def test_duplicate_and_repeated_operand(self):
        self.assertEqual(ask(self.data,'Sum: "Atlas"; "Atlas"',self.review)["reason"],"repeated_operand")
        self.data["rows"].append(deepcopy(self.data["rows"][0]))
        self.assertEqual(ask(self.data,'Value "Atlas"',self.review)["reason"],"identity_not_unique")

    def test_question_syntax_and_operation_abstain(self):
        self.assertEqual(ask(self.data,"Valeur Atlas",self.review)["status"],"ambiguous_question")
        self.assertEqual(ask(self.data,"Médiane",self.review)["status"],"unsupported_operation")

    def test_stack_and_divergence_metadata_reject_even_with_review(self):
        for name in ("stacked_1","diverging_1"):
            data=day6(name)
            self.assertEqual(ask(data,"Maximum",review(data))["status"],"unsupported_structure")

    def test_known_missed_stack_blocks_without_review_and_with_visual_review(self):
        x=read(DAY7/"predictions/I0/multi_col_60860/extraction.json")
        self.assertEqual(x["geometry_diagnostics"]["class"],"unstacked")
        self.assertTrue(any(row["value"] is not None for row in x["rows"]))
        x["chart_id"]="arbitrary_renamed"
        self.assertEqual(ask(x,'Valeur "2012"')["reason"],"structure_review_required")
        self.assertEqual(ask(x,'Valeur "2012"',review(x,"stacked"))["status"],"unsupported_structure")

    def test_review_must_match_image(self):
        self.review["image_sha256"]="0"*64
        self.assertEqual(ask(self.data,'Value "Atlas"',self.review)["reason"],"structure_review_required")

    def test_invalid_image_abstains_before_loading_model(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/"broken.png"
            path.write_bytes(b"not an image")
            output=run_image(path,'Value "Atlas"')
        self.assertEqual(output["answer"]["status"],"invalid_image")
        self.assertIsNone(output["answer"]["result"])


if __name__=="__main__":
    unittest.main()
