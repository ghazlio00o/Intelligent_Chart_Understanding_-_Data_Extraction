"""Independent tests for Day 6 evaluation helpers."""
import unittest
from PIL import Image

from cv.benchmark.day6_identity_audit import iou, labelled_boxes, unique_best, decide
from cv.benchmark.day6_synthetic import annotate, bootstrapped_delta, dhash, semantic_pair


def reference(value=5, unit="percent", status="verified_generator"):
    return {"normalized_value":value,"canonical_unit":unit,"annotation_status":status}


class Day6EvaluationTests(unittest.TestCase):
    def test_comparable_values_require_validated_same_canonical_unit(self):
        paired = semantic_pair(reference(), {"unit":"percent","value":4.9})
        self.assertEqual(paired["numeric_status"],"comparable")
        self.assertTrue(paired["within_tolerance"])
        different = semantic_pair(reference(), {"unit":"proportion","value":.05})
        self.assertEqual(different["numeric_status"],"incompatible_units")
        different = semantic_pair(reference(), {"unit":"percentage_point","value":5})
        self.assertEqual(different["numeric_status"],"incompatible_units")
        self.assertEqual(semantic_pair(reference(status="pending"), {"unit":"percent","value":5})["numeric_status"],
                         "unknown_unit")

    def test_unknowns_nulls_and_zero_not_conflated(self):
        self.assertEqual(semantic_pair(reference(unit=None), {"unit":None,"value":5})["numeric_status"],"unknown_unit")
        self.assertEqual(semantic_pair(reference(), {"unit":"percent","value":None})["numeric_status"],"missing_value")
        paired = semantic_pair(reference(value=0), {"unit":"percent","value":0})
        self.assertTrue(paired["exact"])

    def test_generator_schema_keeps_truth_and_scale(self):
        rows = annotate("case","v_bar","percentage",[[0,10,20,30]],["Total"],"percent")
        self.assertEqual(len(rows),4)
        self.assertEqual((rows[0]["raw_value"],rows[0]["normalized_value"],rows[0]["scale_factor"]),("0",0,1))
        self.assertEqual(rows[1]["raw_unit"],"percent")

    def test_bootstrap_paired(self):
        self.assertEqual(bootstrapped_delta([(2,4),(1,4)],[(3,4),(2,4)]),[.25,.25])
        self.assertIsNone(bootstrapped_delta([],[]))
        with self.assertRaises(ValueError):
            bootstrapped_delta([(0,4)],[(0,5)])

    def test_dhash_same_and_different(self):
        flat=Image.new("L",(9,8),255)
        slanted=Image.new("L",(9,8))
        slanted.putdata([255-x*20 for _ in range(8) for x in range(9)])
        self.assertEqual(dhash(flat),dhash(flat.copy()))
        self.assertEqual((dhash(flat)^dhash(slanted)).bit_count(),64)

    def test_geometry_audit_does_not_choose_ties(self):
        self.assertEqual(iou([0,0,4,4],[0,0,4,4]),1)
        self.assertEqual(iou([0,0,4,4],[5,5,6,6]),0)
        self.assertEqual(unique_best([.8,.75]),(None,.8))
        self.assertEqual(unique_best([.8,.5]),(0,.8))

    def test_annotation_order_requires_label_alignment(self):
        b={"x":0,"y":0,"w":8,"h":2}
        refs=[{"category":"A","series":"Total"}]
        annotation={"models":[{"name":{},"x":["A"],"bboxes":[b]}]}
        self.assertEqual(labelled_boxes(annotation,refs),{("a","total"):[0,0,8,2]})
        annotation["models"][0]["labels"]=["B"]
        self.assertEqual(labelled_boxes(annotation,refs),{})

    def test_no_false_attribution_without_independent_geometry(self):
        cause, status = decide("extra","success","",None,{},None,None,set(),[])
        self.assertEqual((cause,status),("indeterminate_extra_identity","insufficient_geometry"))


if __name__ == "__main__":
    unittest.main()
