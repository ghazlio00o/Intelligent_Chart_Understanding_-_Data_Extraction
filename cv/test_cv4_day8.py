"""Pixel fixtures and handoff tests for the explicitly experimental geometry path."""
from copy import deepcopy
import unittest

import numpy as np

from cv.contracts.cv4_adapter import adapt_cv4
from cv.contracts.nlp_bundle import build_bundle
from cv.cv4_geometry import observe, refine_geometry


BLUE = [27, 96, 171]
RUST = [171, 63, 32]


def fixture():
    rgb = np.full((180, 260, 3), 255, dtype=np.uint8)
    rows, bars, labels = [], [], []
    for i,(x,y) in enumerate(((40,62),(100,87))):
        box=[x,y,x+9,130]
        rgb[y:130,x:x+9]=BLUE
        rows.append({"bar_bbox":box,"color":BLUE,"category":f"Group {i+1}","series_id":"s",
                     "series":None,"value":130-y,"unit":"count","error":None})
        bars.append({"bbox":box,"color":BLUE,"series_id":"s"})
    for x in (40,100,160):
        labels.append({"text":f"Group {len(labels)+1}","position":x+4.5,"confidence":.99,
                       "bbox":[x-10,135,x+20,148]})
    export={"image":"fixture.png","chart_type":"v_bar","status":"success",
            "baseline_pixel":130,"errors":[],"geometry_diagnostics":{"class":"unstacked"},
            "rows":rows,"bars":bars,"categories":labels,
            "calibration":{"slope":-1,"intercept":130,"unit":"count",
                           "ticks":[{"position":90},{"position":110},{"position":130}]}}
    return rgb,export


def run(rgb,export,arm,texts=()):
    return refine_geometry(export,rgb,texts,observe(rgb,export["chart_type"]),arm)


class GeometryTests(unittest.TestCase):
    def test_g1_recovers_short_rectangular_bar_with_existing_fit(self):
        rgb,export=fixture()
        rgb[127:130,160:169]=BLUE
        after,trace=run(rgb,export,"G1")
        self.assertEqual(after["rows"][:2],export["rows"])
        self.assertEqual(after["rows"][2]["value"],3)
        self.assertEqual(after["rows"][2]["category"],"Group 3")
        self.assertEqual(trace["added"][0]["bar_bbox"],[160,127,169,130])

    def test_absence_and_unaligned_artifact_leave_no_new_row(self):
        rgb,export=fixture()
        rgb[122:125,160:169]=BLUE
        self.assertEqual(run(rgb,export,"G4")[0],export)

    def test_incompatible_color_abstains(self):
        rgb,export=fixture()
        rgb[127:130,160:169]=RUST
        result,trace=run(rgb,export,"G1")
        self.assertEqual(result,export)
        self.assertIn("color_not_isolated",{e["reason"] for e in trace["decisions"]})

    def test_fragment_reconstruction_requires_local_preclose_seam(self):
        rgb,export=fixture()
        rgb[122:130,160:164]=BLUE
        rgb[122:130,165:169]=BLUE
        result,trace=run(rgb,export,"G2")
        self.assertEqual([row["value"] for row in result["rows"]],[68,43,8])
        self.assertEqual(trace["decisions"][0]["candidate"]["fragments"],
                         [[160,122,164,130],[165,122,169,130]])

    def test_distinct_color_fragments_do_not_join(self):
        rgb,export=fixture()
        rgb[122:130,160:164]=BLUE
        rgb[122:130,165:169]=RUST
        self.assertEqual(run(rgb,export,"G2")[0],export)

    def test_legend_peers_exclude_only_unvalued_unlabelled_shape(self):
        rgb,export=fixture()
        swatches=([36,67,44,75],[65,67,73,75])
        for box,color in zip(swatches,(RUST,BLUE)):
            x,y,r,b=box
            rgb[y:b,x:r]=color
        export["rows"].append({"bar_bbox":list(swatches[0]),"color":RUST,"category":None,
                               "series_id":"s2","series":None,"value":None,"error":"category_missing"})
        export["bars"].append({"bbox":list(swatches[0]),"color":RUST})
        texts=[{"bbox":[46,67,56,75],"confidence":.99,"text":"Retail"},
               {"bbox":[75,67,89,75],"confidence":.99,"text":"Direct"}]
        result,trace=run(rgb,export,"G3",texts)
        self.assertEqual(result["rows"],export["rows"][:2])
        self.assertEqual(len(trace["removed"]),1)
        self.assertTrue(any(flag["intersects_plot_envelope"] for flag in trace["legend_shapes"]))
        other=deepcopy(export)
        other["rows"][-1].update(category="Visible data",value=1,error=None)
        self.assertEqual(run(rgb,other,"G3",texts)[0],other)

    def test_guard_and_out_of_fit(self):
        rgb,export=fixture()
        rgb[127:130,160:169]=BLUE
        protected=deepcopy(export)
        protected["geometry_diagnostics"]["class"]="stacked"
        self.assertEqual(run(rgb,protected,"G4")[0],protected)
        export["calibration"]["ticks"]=[{"position":65},{"position":80},{"position":95}]
        after,_=run(rgb,export,"G1")
        self.assertIsNone(after["rows"][-1]["value"])
        self.assertEqual(after["rows"][-1]["error"],"endpoint_outside_validated_scale")


class BundleTests(unittest.TestCase):
    def test_lossless_v1_payload_and_zero_is_distinct_from_missing(self):
        _,export=fixture()
        export["rows"][0]["value"]=0
        export["rows"][1].update(value=None,error="calibration_failed")
        package=build_bundle(export,source="fixture.json")
        self.assertEqual(package["chart_data"],adapt_cv4(export,source="fixture.json"))
        self.assertEqual([cell["value"]["value"] for cell in package["chart_data"]["cells"]],[0,None])
        self.assertEqual([cell["numeric_lookup_eligible"] for cell in package["cv_evidence"]["cells"]],[True,False])

    def test_distinct_series_without_names_and_unknown_units(self):
        _,export=fixture()
        export["rows"][1]["series_id"]="s2"
        export["rows"][0]["unit"]=None
        bundle=build_bundle(export,source="fixture.json")
        evidence=bundle["cv_evidence"]["cells"]
        self.assertTrue(all("series_unresolved" in cell["identity_ambiguity"] for cell in evidence))
        self.assertTrue(all(not cell["numeric_lookup_eligible"] for cell in evidence))

    def test_duplicate_keys_are_exposed(self):
        _,export=fixture()
        export["rows"][1]["category"]=export["rows"][0]["category"]
        evidence=build_bundle(export,source="fixture.json")["cv_evidence"]["cells"]
        self.assertTrue(all("duplicate_identity" in cell["identity_ambiguity"] for cell in evidence))


if __name__=="__main__":
    unittest.main()
